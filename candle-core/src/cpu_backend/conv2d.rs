use std::borrow::Cow;

use rayon::prelude::*;

use crate::{
    conv::ParamsConv2D,
    cpu_backend::{copy_strided_src_, Im2Col, Map1, Map2, MatMul},
    shape::dims4,
    Layout, Result, WithDType,
};

pub(super) struct Conv2D<'a>(pub(super) &'a crate::conv::ParamsConv2D);

#[allow(dead_code)]
enum Conv2dImpl {
    TiledIm2Col,
    FullIm2Col,
    Direct,
}

const DEFAULT_CONV2D_IMPL: Conv2dImpl = Conv2dImpl::TiledIm2Col;

/// Flattened kernels at least this large (elements) are built in parallel.
const K_FLAT_PAR_MIN: usize = 1 << 18;

impl Map2 for Conv2D<'_> {
    const OP: &'static str = "conv2d";
    fn f<T: WithDType + num_traits::Num + Copy + 'static>(
        &self,
        inp: &[T],
        inp_l: &Layout,
        k: &[T],
        k_l: &Layout,
    ) -> Result<Vec<T>> {
        let p = self.0;

        // Specialization: pick the best algorithm based on parameters.
        // 1x1 convolutions with stride=1, padding=0, dilation=1
        if p.k_h == 1 && p.k_w == 1 && p.stride == 1 && p.padding == 0 && p.dilation == 1 {
            return conv2d_1x1(p, inp, inp_l, k, k_l);
        } else if p.k_h == 1 && p.k_w == 1 {
            // Other 1x1 convolutions for now are assumed faster with full im2col,
            // although with large enough input size, tiled will start beating it.
            return conv2d_im2col_gemm(p, inp, inp_l, k, k_l);
        }
        // TODO other cases

        // No fast path, fallback to default general impl.
        match DEFAULT_CONV2D_IMPL {
            Conv2dImpl::TiledIm2Col => conv2d_tiled(p, inp, inp_l, k, k_l),
            Conv2dImpl::Direct => conv2d_direct(p, inp, inp_l, k, k_l),
            Conv2dImpl::FullIm2Col => conv2d_im2col_gemm(p, inp, inp_l, k, k_l),
        }
    }
}

/// Fast kernel for 1x1 convolutions with stride=1, padding=0, dilation=1
/// These are just matrix multiplications: [c_out, c_in] @ [c_in, b*h*w] -> [c_out, b*h*w].
fn conv2d_1x1<T: WithDType + num_traits::Num + Copy + 'static>(
    p: &ParamsConv2D,
    inp: &[T],
    inp_l: &Layout,
    k: &[T],
    k_l: &Layout,
) -> Result<Vec<T>> {
    let inp = &inp[inp_l.start_offset()..];
    let inp_stride = inp_l.stride();
    let (inp_s0, inp_s1, inp_s2, inp_s3) =
        (inp_stride[0], inp_stride[1], inp_stride[2], inp_stride[3]);
    let k = &k[k_l.start_offset()..];
    let k_stride = k_l.stride();
    let (k_s0, k_s1) = (k_stride[0], k_stride[1]);
    let (out_h, out_w) = (p.out_h(), p.out_w());

    let spatial_size = out_h * out_w;
    let dst = vec![T::zero(); p.b_size * p.c_out * spatial_size];
    let k_reshaped: Cow<[T]> = if k_s0 == p.c_in && k_s1 == 1 {
        // Already contiguous, use slice directly
        Cow::Borrowed(&k[..p.c_out * p.c_in])
    } else {
        // Reshape kernel to [c_out, c_in]
        let mut k_reshaped = Vec::with_capacity(p.c_out * p.c_in);
        (0..p.c_out).for_each(|c_out_idx| {
            (0..p.c_in).for_each(|c_in_idx| {
                let k_idx = c_out_idx * k_s0 + c_in_idx * k_s1;
                k_reshaped.push(k[k_idx]);
            });
        });
        Cow::Owned(k_reshaped)
    };
    let k_layout = Layout::contiguous((p.c_out, p.c_in));

    // Process each batch
    (0..p.b_size).into_par_iter().try_for_each(|b_idx| {
        // Reshape input to [c_in, h*w] for this batch, one channel plane per
        // rayon task (the batch loop above is parallel too, but inference
        // batches are usually 1).
        let mut inp_reshaped = vec![T::zero(); p.c_in * spatial_size];
        if spatial_size > 0 {
            inp_reshaped
                .par_chunks_mut(spatial_size)
                .enumerate()
                .for_each(|(c_in_idx, plane)| {
                    let base = b_idx * inp_s0 + c_in_idx * inp_s1;
                    for h_idx in 0..p.i_h {
                        let src = base + h_idx * inp_s2;
                        let row = &mut plane[h_idx * p.i_w..(h_idx + 1) * p.i_w];
                        for (w_idx, d) in row.iter_mut().enumerate() {
                            *d = inp[src + w_idx * inp_s3];
                        }
                    }
                });
        }
        let inp_layout = Layout::contiguous((p.c_in, spatial_size));

        // Perform matmul: [c_out, c_in] @ [c_in, spatial_size] -> [c_out, spatial_size]
        let matmul = MatMul((1, p.c_out, spatial_size, p.c_in));
        let result = matmul.f(&k_reshaped, &k_layout, &inp_reshaped, &inp_layout)?;

        // Copy result to output
        let out_offset = b_idx * p.c_out * spatial_size;
        for (i, r) in result.iter().enumerate() {
            unsafe {
                let ptr = dst.as_ptr().add(out_offset + i) as *mut T;
                *ptr = *r;
            }
        }
        Ok::<(), crate::Error>(())
    })?;

    Ok(dst)
}

/// General tiled convolution implementation using gemm.
///
/// Similar to full im2col, but instead of materializing the full matrix, we process input/output in tiles, in parallel.
fn conv2d_tiled<T: WithDType + num_traits::Num + Copy + 'static>(
    p: &ParamsConv2D,
    inp: &[T],
    inp_l: &Layout,
    k: &[T],
    k_l: &Layout,
) -> Result<Vec<T>> {
    let inp = &inp[inp_l.start_offset()..];
    let (inp_s0, inp_s1, inp_s2, inp_s3) = dims4(inp_l.stride())?;
    let k = &k[k_l.start_offset()..];
    let (k_s0, k_s1, k_s2, k_s3) = dims4(k_l.stride())?;
    let (out_h, out_w) = (p.out_h(), p.out_w());

    // Output shape: [b_size, c_out, out_h, out_w].
    let dst = vec![T::zero(); p.b_size * p.c_out * out_h * out_w];

    // shape of k: [c_out, c_in, k_h, k_w]
    // strides of k: [k_s0, k_s1, k_s2, k_s3]
    // For matmul, we need flattened k in shape [c_out, k_h * k_w * c_in]
    // with stride [k_h * k_w * c_in, 1]
    let k_size = p.c_in * p.k_h * p.k_w;
    let mut k_flat = Vec::with_capacity(p.c_out * k_size);
    if p.c_out * k_size >= K_FLAT_PAR_MIN {
        // The kernel gradient of a conv is itself a conv whose "kernel" is the
        // output gradient (spatial = the image, channels = the batch): k_flat
        // is then as large as an activation and, serial, was the backward
        // pass's single-thread stretch. One output channel per rayon task;
        // inside it the input-channel loop is outermost so the reads run along
        // kw (contiguous for NCHW). A copy, so byte-identical either way.
        k_flat.resize(p.c_out * k_size, T::zero());
        k_flat
            .par_chunks_mut(k_size)
            .enumerate()
            .for_each(|(dst_c_idx, row)| {
                for c_in_idx in 0..p.c_in {
                    for kh in 0..p.k_h {
                        let src = dst_c_idx * k_s0 + c_in_idx * k_s1 + kh * k_s2;
                        let dst = kh * p.k_w * p.c_in + c_in_idx;
                        for kw in 0..p.k_w {
                            row[dst + kw * p.c_in] = k[src + kw * k_s3];
                        }
                    }
                }
            });
    } else {
        for dst_c_idx in 0..p.c_out {
            for kh in 0..p.k_h {
                for kw in 0..p.k_w {
                    for c_in_idx in 0..p.c_in {
                        let k_idx = dst_c_idx * k_s0 + c_in_idx * k_s1 + kh * k_s2 + kw * k_s3;
                        k_flat.push(k[k_idx]);
                    }
                }
            }
        }
    }
    // k_layout: [c_out, k_size] with stride [k_size, 1]
    let k_layout = Layout::contiguous((p.c_out, k_size));

    // TILE_SIZE is number of output pixels (out_h * out_w) per tile.
    // Higher tile size can be faster due to better usage of gemm,
    // but lower tile sizes enable bigger parallelism across tiles.
    // This parameter is impactful and may be dynamic or even runtime tunable in the future.
    const TILE_SIZE: usize = 512;

    let total_out_pixels = out_h * out_w;

    // Process batches and tiles in parallel using rayon.
    (0..p.b_size).into_par_iter().try_for_each(|b_idx| {
        let inp_offset = b_idx * inp_s0;
        let out_batch_offset = b_idx * (p.c_out * out_h * out_w);

        let num_tiles = total_out_pixels.div_ceil(TILE_SIZE);
        (0..num_tiles).into_par_iter().try_for_each(|tile_idx| {
            // Determine actual tile size (may be smaller at the end) {
            let tile_start = tile_idx * TILE_SIZE;
            let tile_end = (tile_start + TILE_SIZE).min(total_out_pixels);
            let tile_size = tile_end - tile_start;

            // The tile is a run of output pixels in raster order: cut it into
            // its pieces of output rows, (out_y, first out_x, end out_x, slot).
            let mut segments = Vec::new();
            let mut idx = tile_start;
            while idx < tile_end {
                let (out_y, x0) = (idx / out_w, idx % out_w);
                let x1 = (x0 + tile_end - idx).min(out_w);
                segments.push((out_y, x0, x1, idx - tile_start));
                idx += x1 - x0;
            }

            // Build im2col tile: [k_size, tile_size], rows ordered [kh][kw][c_in]
            // as k_flat's columns are. Read straight from the strided input, one
            // matrix row at a time: the writes are contiguous, and for a unit
            // stride over a row-contiguous input so are the reads. Only copies,
            // so the matrix, and with it the product, is what the pixel-by-pixel
            // gather from an NHWC copy made.
            let mut col_tile = vec![T::zero(); k_size * tile_size];
            for c_in in 0..p.c_in {
                let inp_c = inp_offset + c_in * inp_s1;
                for kh in 0..p.k_h {
                    for kw in 0..p.k_w {
                        let row = (kh * p.k_w + kw) * p.c_in + c_in;
                        let col_row = &mut col_tile[row * tile_size..][..tile_size];
                        // out_x with 0 <= out_x * stride + kw * dilation - padding < i_w.
                        let off = kw * p.dilation;
                        let x_lo = if off >= p.padding {
                            0
                        } else {
                            (p.padding - off).div_ceil(p.stride)
                        };
                        let x_hi = if p.i_w + p.padding > off {
                            (p.i_w + p.padding - off - 1) / p.stride + 1
                        } else {
                            0
                        };
                        for &(out_y, x0, x1, slot) in segments.iter() {
                            let in_y = out_y * p.stride + kh * p.dilation;
                            if in_y < p.padding || in_y - p.padding >= p.i_h {
                                continue; // Padding: already zero
                            }
                            let (lo, hi) = (x0.max(x_lo), x1.min(x_hi));
                            if lo >= hi {
                                continue;
                            }
                            let src_row = inp_c + (in_y - p.padding) * inp_s2;
                            let dst_seg = &mut col_row[slot + lo - x0..slot + hi - x0];
                            if p.stride == 1 && inp_s3 == 1 {
                                let src = src_row + lo + off - p.padding;
                                dst_seg.copy_from_slice(&inp[src..src + (hi - lo)]);
                            } else {
                                for (d, out_x) in dst_seg.iter_mut().zip(lo..hi) {
                                    let in_x = out_x * p.stride + off - p.padding;
                                    *d = inp[src_row + in_x * inp_s3];
                                }
                            }
                        }
                    }
                }
            }

            // Now perform matmul: k_cache [c_out, k_size] @ col_tile [k_size, tile_size]
            let matmul = MatMul((1, p.c_out, tile_size, k_size));

            // Layouts for matmul
            // k_flat layout: [c_out, k_size] with stride [k_size, 1]
            // col_tile layout: [k_size, tile_size] with stride [tile_size, 1]
            let col_layout = Layout::contiguous((k_size, tile_size));

            // Perform matmul
            let result = matmul.f(&k_flat, &k_layout, &col_tile, &col_layout)?;

            // Copy results to output: result is [c_out, tile_size], and the
            // tile's pixels are consecutive in each output channel's plane.
            for c_out_idx in 0..p.c_out {
                let dst_idx = out_batch_offset + c_out_idx * (out_h * out_w) + tile_start;
                // Bounds-checked: the copy below trusts this slice's length.
                let src = &result[c_out_idx * tile_size..][..tile_size];
                // SAFETY: Each batch processes a distinct region of the output buffer.
                // Within each batch, tiles process non-overlapping output positions.
                // Therefore, no two threads will write to the same dst_idx.
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        src.as_ptr(),
                        dst.as_ptr().add(dst_idx) as *mut T,
                        tile_size,
                    );
                }
            }
            Ok::<(), crate::Error>(())
        })
    })?;

    Ok(dst)
}

/// General direct convolution impl. Decently fast for small inputs and kernels, but loses to full/tiled gemm.
fn conv2d_direct<T: WithDType + num_traits::Num + Copy + 'static>(
    p: &ParamsConv2D,
    inp: &[T],
    inp_l: &Layout,
    k: &[T],
    k_l: &Layout,
) -> Result<Vec<T>> {
    let inp = &inp[inp_l.start_offset()..];
    let (inp_s0, inp_s1, inp_s2, inp_s3) = crate::shape::dims4(inp_l.stride())?;
    let k = &k[k_l.start_offset()..];
    let (k_s0, k_s1, k_s2, k_s3) = crate::shape::dims4(k_l.stride())?;
    let (out_h, out_w) = (p.out_h(), p.out_w());

    // Output shape: [b_size, c_out, out_h, out_w].
    let dst = vec![T::zero(); p.b_size * p.c_out * out_h * out_w];

    // Convert NCHW input to NHWC layout for direct convolution.
    let cont_s0 = p.i_h * p.i_w * p.c_in;
    let cont_s1 = p.i_w * p.c_in;
    let cont_s2 = p.c_in;
    // One destination row (all w, all c) per rayon task; inside a row the
    // channel loop is outermost so the source reads run along w (contiguous
    // for NCHW) and the strided writes land in a row that fits the cache.
    // Serial, this transpose was the single-thread bottleneck of large
    // convolutions: a 105 MB cache-hostile gather per conv call.
    let mut inp_cont = vec![T::zero(); p.b_size * p.c_in * p.i_h * p.i_w];
    debug_assert_eq!(cont_s0, p.i_h * cont_s1);
    if cont_s1 > 0 {
        inp_cont
            .par_chunks_mut(cont_s1)
            .enumerate()
            .for_each(|(row, dst_row)| {
                let (b_idx, h_idx) = (row / p.i_h, row % p.i_h);
                let src_row = b_idx * inp_s0 + h_idx * inp_s2;
                for c_idx in 0..p.c_in {
                    let src = src_row + c_idx * inp_s1;
                    for w_idx in 0..p.i_w {
                        dst_row[w_idx * cont_s2 + c_idx] = inp[src + w_idx * inp_s3];
                    }
                }
            });
    }
    let inp_cont_len = inp_cont.len();

    let k_cache: Vec<Vec<T>> = (0..p.c_out)
        .map(|dst_c_idx| {
            (0..p.k_h * p.k_w)
                .flat_map(|kw_kh| {
                    let offset_h = kw_kh / p.k_w;
                    let offset_w = kw_kh % p.k_w;
                    (0..p.c_in).map(move |c_in_idx| {
                        k[dst_c_idx * k_s0 + c_in_idx * k_s1 + offset_h * k_s2 + offset_w * k_s3]
                    })
                })
                .collect()
        })
        .collect();

    for b_idx in 0..p.b_size {
        for offset_h in 0..p.k_h {
            for offset_w in 0..p.k_w {
                let k_offset = offset_h * p.k_w + offset_w;

                (0..p.c_out).into_par_iter().for_each(|dst_c_idx| {
                    let k_cont = &k_cache[dst_c_idx][k_offset * p.c_in..(k_offset + 1) * p.c_in];
                    let base_dst_idx = dst_c_idx * out_w * out_h;
                    let batch_dst_idx = base_dst_idx + b_idx * p.c_out * out_h * out_w;
                    let batch_src_idx = b_idx * cont_s0;

                    for dst_h in 0..out_h {
                        let src_h = p.stride * dst_h + offset_h * p.dilation;
                        if src_h < p.padding || src_h >= p.i_h + p.padding {
                            continue;
                        }
                        let src_h = src_h - p.padding;
                        let h_dst_idx = batch_dst_idx + dst_h * out_w;
                        let h_src_idx = batch_src_idx + src_h * cont_s1;

                        for dst_w in 0..out_w {
                            let src_w = p.stride * dst_w + offset_w * p.dilation;
                            if src_w < p.padding || src_w >= p.i_w + p.padding {
                                continue;
                            }
                            let src_w = src_w - p.padding;
                            let dst_idx = h_dst_idx + dst_w;
                            let inp_idx_1 = h_src_idx + src_w * cont_s2;
                            let inp_idx_2 = (inp_idx_1 + p.c_in).min(inp_cont_len);
                            let inp_cont = &inp_cont[inp_idx_1..inp_idx_2];
                            let mut d = T::zero();
                            unsafe {
                                T::vec_dot(inp_cont.as_ptr(), k_cont.as_ptr(), &mut d, p.c_in);
                                let ptr = dst.as_ptr().add(dst_idx) as *mut T;
                                *ptr += d;
                            }
                        }
                    }
                });
            }
        }
    }

    Ok(dst)
}

#[allow(clippy::uninit_vec)]
fn alloc_uninit_vec<T: WithDType + Copy + 'static>(size: usize) -> Vec<T> {
    let mut v = Vec::with_capacity(size);
    unsafe { v.set_len(size) };
    v
}

/// Full im2col + gemm convolution implementation.
///
/// For large inputs im2col and copy_strided_src for output gets expensive.
fn conv2d_im2col_gemm<T: WithDType + num_traits::Num + Copy + 'static>(
    p: &ParamsConv2D,
    inp: &[T],
    inp_l: &Layout,
    kernel: &[T],
    kernel_l: &Layout,
) -> Result<Vec<T>> {
    let op = Im2Col {
        h_k: p.k_h,
        w_k: p.k_w,
        padding: p.padding,
        stride: p.stride,
        dilation: p.dilation,
    };
    let col = op.f(inp, inp_l)?;
    let b = p.b_size;
    let n = p.c_out;
    let (h_out, w_out) = (p.out_h(), p.out_w());
    let k = op.h_k * op.w_k * p.c_in;
    let m = h_out * w_out;
    let col_l = Layout::contiguous((b, m, k));
    let res: Vec<T> = if kernel_l.is_contiguous() {
        let kernel_l = Layout::contiguous_with_offset((1, n, k), kernel_l.start_offset())
            .transpose(1, 2)?
            .broadcast_as((b, k, n))?;
        MatMul((b, m, n, k)).f(&col, &col_l, kernel, &kernel_l)?
    } else {
        // copy_strided_src_ materializes the kernel into kernel_c starting at index 0, so the
        // matmul layout must use offset 0, not the original (strided) kernel's start offset.
        let mut kernel_c = alloc_uninit_vec(kernel_l.shape().elem_count());
        copy_strided_src_(kernel, &mut kernel_c, 0, kernel_l);
        let kernel_l = Layout::contiguous_with_offset((1, n, k), 0)
            .transpose(1, 2)?
            .broadcast_as((b, k, n))?;
        MatMul((b, m, n, k)).f(&col, &col_l, &kernel_c, &kernel_l)?
    };
    let res_l = Layout::contiguous((b, h_out, w_out, p.c_out))
        .transpose(1, 2)?
        .transpose(1, 3)?;
    let mut res_t = alloc_uninit_vec(res_l.shape().elem_count());
    copy_strided_src_(&res, &mut res_t, 0, &res_l);
    Ok(res_t)
}
