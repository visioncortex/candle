//! `layer_norm`, `rms_norm` and `softmax_last_dim` run as one kernel each.  They used to be
//! applied without a backward step, which cut the autograd graph silently: training
//! through `LayerNorm` gave no gradient to anything before it.  These tests hold each
//! fast op's gradients to those of its slow version, which is built from basic ops.

#[cfg(feature = "mkl")]
extern crate intel_mkl_src;

#[cfg(feature = "accelerate")]
extern crate accelerate_src;

use anyhow::{Context, Result};
use candle::{test_device, DType, Device, Tensor, Var, D};
use candle_nn::{ops, Module};

/// Largest absolute difference, relative to the largest value of `want`.
fn rel_diff(got: &Tensor, want: &Tensor) -> Result<f32> {
    assert_eq!(got.dims(), want.dims());
    let diff = (got - want)?
        .abs()?
        .flatten_all()?
        .max(0)?
        .to_scalar::<f32>()?;
    let size = want.abs()?.flatten_all()?.max(0)?.to_scalar::<f32>()?;
    Ok(diff / size.max(1e-12))
}

/// A loss that weights every output differently, so no gradient cancels by symmetry.
fn weighted_loss(y: &Tensor, device: &Device) -> Result<Tensor> {
    let w = Tensor::randn(0f32, 1., y.shape(), device)?.to_dtype(y.dtype())?;
    Ok((y * w)?.sum_all()?)
}

fn inputs(device: &Device) -> Result<(Var, Var, Var)> {
    let x = Var::from_tensor(&Tensor::randn(0f32, 1., (2, 3, 5, 8), device)?)?;
    let alpha = Var::from_tensor(&Tensor::randn(1f32, 0.3, 8, device)?)?;
    let beta = Var::from_tensor(&Tensor::randn(0f32, 0.3, 8, device)?)?;
    Ok((x, alpha, beta))
}

fn layer_norm_grad(device: &Device) -> Result<()> {
    let (x, alpha, beta) = inputs(device)?;
    let fast = ops::layer_norm(&x, &alpha, &beta, 1e-5)?;
    let slow = ops::layer_norm_slow(&x, &alpha, &beta, 1e-5)?;
    assert!(rel_diff(&fast, &slow)? < 1e-4);
    let w = Tensor::randn(0f32, 1., fast.shape(), device)?;
    let gf = (&fast * &w)?.sum_all()?.backward()?;
    let gs = (&slow * &w)?.sum_all()?.backward()?;
    for (name, v) in [("x", &x), ("alpha", &alpha), ("beta", &beta)] {
        let f = gf
            .get(v)
            .with_context(|| format!("layer_norm: no gradient for {name}"))?;
        let s = gs.get(v).context("slow path has no gradient")?;
        let d = rel_diff(f, s)?;
        assert!(d < 1e-3, "layer_norm gradient for {name} differs by {d}");
    }
    Ok(())
}

fn rms_norm_grad(device: &Device) -> Result<()> {
    let (x, alpha, _) = inputs(device)?;
    let fast = ops::rms_norm(&x, &alpha, 1e-5)?;
    let slow = ops::rms_norm_slow(&x, &alpha, 1e-5)?;
    assert!(rel_diff(&fast, &slow)? < 1e-4);
    let w = Tensor::randn(0f32, 1., fast.shape(), device)?;
    let gf = (&fast * &w)?.sum_all()?.backward()?;
    let gs = (&slow * &w)?.sum_all()?.backward()?;
    for (name, v) in [("x", &x), ("alpha", &alpha)] {
        let f = gf
            .get(v)
            .with_context(|| format!("rms_norm: no gradient for {name}"))?;
        let s = gs.get(v).context("slow path has no gradient")?;
        let d = rel_diff(f, s)?;
        assert!(d < 1e-3, "rms_norm gradient for {name} differs by {d}");
    }
    Ok(())
}

fn softmax_last_dim_grad(device: &Device) -> Result<()> {
    let (x, _, _) = inputs(device)?;
    let fast = ops::softmax_last_dim(&x)?;
    let slow = ops::softmax(&x, D::Minus1)?;
    assert!(rel_diff(&fast, &slow)? < 1e-4);
    let w = Tensor::randn(0f32, 1., fast.shape(), device)?;
    let gf = (&fast * &w)?.sum_all()?.backward()?;
    let gs = (&slow * &w)?.sum_all()?.backward()?;
    let f = gf.get(&x).context("softmax_last_dim: no gradient for x")?;
    let d = rel_diff(f, gs.get(&x).context("slow path has no gradient")?)?;
    assert!(d < 1e-3, "softmax_last_dim gradient differs by {d}");
    Ok(())
}

/// The case that went wrong in practice: a layer before a `LayerNorm` module must learn.
fn layer_norm_module_passes_gradient(device: &Device) -> Result<()> {
    let w = Var::from_tensor(&Tensor::randn(0f32, 1., (4, 8), device)?)?;
    let ln = candle_nn::LayerNorm::new(
        Tensor::ones(8, DType::F32, device)?,
        Tensor::zeros(8, DType::F32, device)?,
        1e-5,
    );
    let x = Tensor::randn(0f32, 1., (3, 4), device)?;
    let y = ln.forward(&x.matmul(&w)?)?;
    let grads = weighted_loss(&y, device)?.backward()?;
    let g = grads
        .get(&w)
        .context("no gradient reached the layer before LayerNorm")?;
    assert!(g.abs()?.sum_all()?.to_scalar::<f32>()? > 1e-3);
    Ok(())
}

/// Output and gradients of the three ops for one fixed input, on `device`.
/// The input is made on the cpu, so every device sees the same numbers.
fn outputs_and_grads(device: &Device) -> Result<Vec<(&'static str, Tensor)>> {
    let cpu = &Device::Cpu;
    let n = 2 * 3 * 5 * 8;
    let ramp = |scale: f32, shift: f32, len: usize| -> Vec<f32> {
        (0..len)
            .map(|i| (i as f32 * 0.37 + shift).sin() * scale)
            .collect()
    };
    let x = Var::from_tensor(
        &Tensor::from_vec(ramp(1.5, 0.1, n), (2, 3, 5, 8), cpu)?.to_device(device)?,
    )?;
    let alpha = Var::from_tensor(
        &Tensor::from_vec(ramp(0.4, 1.3, 8), 8, cpu)?
            .affine(1., 1.)?
            .to_device(device)?,
    )?;
    let beta = Var::from_tensor(&Tensor::from_vec(ramp(0.3, 2.9, 8), 8, cpu)?.to_device(device)?)?;
    let w = Tensor::from_vec(ramp(1.0, 4.7, n), (2, 3, 5, 8), cpu)?.to_device(device)?;

    let mut out = Vec::new();
    let mut keep = |name: &'static str, t: &Tensor| -> Result<()> {
        out.push((name, t.to_device(cpu)?));
        Ok(())
    };
    let y = ops::layer_norm(&x, &alpha, &beta, 1e-5)?;
    let g = (&y * &w)?.sum_all()?.backward()?;
    keep("layer_norm", &y)?;
    keep(
        "layer_norm d/dx",
        g.get(&x).context("layer_norm: no gradient for x")?,
    )?;
    keep(
        "layer_norm d/dalpha",
        g.get(&alpha).context("layer_norm: no gradient for alpha")?,
    )?;
    keep(
        "layer_norm d/dbeta",
        g.get(&beta).context("layer_norm: no gradient for beta")?,
    )?;

    let y = ops::rms_norm(&x, &alpha, 1e-5)?;
    let g = (&y * &w)?.sum_all()?.backward()?;
    keep("rms_norm", &y)?;
    keep(
        "rms_norm d/dx",
        g.get(&x).context("rms_norm: no gradient for x")?,
    )?;
    keep(
        "rms_norm d/dalpha",
        g.get(&alpha).context("rms_norm: no gradient for alpha")?,
    )?;

    let y = ops::softmax_last_dim(&x)?;
    let g = (&y * &w)?.sum_all()?.backward()?;
    keep("softmax_last_dim", &y)?;
    keep(
        "softmax_last_dim d/dx",
        g.get(&x).context("softmax_last_dim: no gradient for x")?,
    )?;
    Ok(out)
}

/// The accelerated backend must give the cpu's outputs and gradients.
#[allow(dead_code)]
fn matches_cpu(device: &Device) -> Result<()> {
    let want = outputs_and_grads(&Device::Cpu)?;
    let got = outputs_and_grads(device)?;
    for ((name, w), (_, g)) in want.iter().zip(&got) {
        let d = rel_diff(g, w)?;
        assert!(d < 1e-4, "{name}: differs from the cpu by {d}");
    }
    Ok(())
}

#[cfg(feature = "cuda")]
#[test]
fn matches_cpu_gpu() -> Result<()> {
    matches_cpu(&Device::new_cuda(0)?)
}

#[cfg(feature = "metal")]
#[test]
fn matches_cpu_metal() -> Result<()> {
    matches_cpu(&Device::new_metal(0)?)
}

#[cfg(feature = "rocm")]
#[test]
fn matches_cpu_rocm() -> Result<()> {
    matches_cpu(&Device::new_rocm(0)?)
}

test_device!(
    layer_norm_grad,
    layer_norm_grad_cpu,
    layer_norm_grad_gpu,
    layer_norm_grad_metal,
    layer_norm_grad_rocm
);
test_device!(
    rms_norm_grad,
    rms_norm_grad_cpu,
    rms_norm_grad_gpu,
    rms_norm_grad_metal,
    rms_norm_grad_rocm
);
test_device!(
    softmax_last_dim_grad,
    softmax_last_dim_grad_cpu,
    softmax_last_dim_grad_gpu,
    softmax_last_dim_grad_metal,
    softmax_last_dim_grad_rocm
);
test_device!(
    layer_norm_module_passes_gradient,
    layer_norm_module_passes_gradient_cpu,
    layer_norm_module_passes_gradient_gpu,
    layer_norm_module_passes_gradient_metal,
    layer_norm_module_passes_gradient_rocm
);
