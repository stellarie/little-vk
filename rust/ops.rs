//! Push-constant structs and dispatch helpers for Vulkan compute shaders.

use crate::host::{VkBuf, VkCmd};
use crate::shaders::ShaderLib;

pub fn ceil_div(a: u32, b: u32) -> u32 {
    (a + b - 1) / b
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct GemmFpPush {
    pub n: u32,
    pub m: u32,
    pub kloop: u32,
    pub lda4: u32,
    pub ldk4: u32,
    pub ldy: u32,
    pub wstride4: u32,
    pub up_off4: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct GemmQPush {
    pub n: u32,
    pub m: u32,
    pub nb: u32,
    pub ldy: u32,
    pub wstride: u32,
    pub pad0: u32,
    pub pad1: u32,
    pub pad2: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct GemmBwPush {
    pub r: u32,
    pub c: u32,
    pub l: u32,
    pub kloop: u32,
    pub lda4: u32,
    pub ldb4: u32,
    pub ldo: u32,
    pub pad_or_scale: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct RmsNormPush {
    pub kq: u32,
    pub eps: f32,
    pub kpq: u32,
    pub pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct SwiGluPush {
    pub f: u32,
    pub kp: u32,
    pub lda: u32,
    pub up_off: u32,
    pub ldo: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct SwiGluBwPush {
    pub f: u32,
    pub lda: u32,
    pub ldo: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct LionSlimPush {
    pub n: u32,
    pub lr: f32,
    pub wd: f32,
    pub scale: f32,
    pub b1: f32,
    pub b2: f32,
    pub pad0: u32,
    pub pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct T2QatQuantPush {
    pub n: u32,
    pub k: u32,
    pub nb: u32,
    pub pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct SoftmaxCePush {
    pub v: u32,
    pub ldl: u32,
    pub scale: f32,
    pub valid_v: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct SumSqPush {
    pub n: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct AdamWPush {
    pub n: u32,
    pub decay: f32,
    pub step: f32,
    pub scale: f32,
    pub b1: f32,
    pub omb1: f32,
    pub b2: f32,
    pub omb2: f32,
    pub c2: f32,
    pub eps: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct AxpyPush {
    pub n: u32,
    pub a: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct BwPush {
    pub n: u32,
    pub stride: u32,
    pub reps: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PeakPush {
    pub iters: u32,
    pub b: f32,
    pub c: f32,
    pub xi: i32,
    pub yi: i32,
}

pub fn sumsq_groups(n: u32) -> u32 {
    ceil_div(n, 256).min(64)
}

pub fn record_gemm_f32(
    cmd: &VkCmd<'_>,
    shaders: &mut ShaderLib<'_>,
    w: &VkBuf<'_>,
    x: &VkBuf<'_>,
    y: &VkBuf<'_>,
    dummy: &VkBuf<'_>,
    m: u32,
    n: u32,
    k: u32,
) -> Result<(), String> {
    let pipe = shaders.get("gemm_f32_b64x64_t8")?;
    let push = GemmFpPush {
        n,
        m,
        kloop: k / 16,
        lda4: k / 4,
        ldk4: k / 4,
        ldy: n,
        wstride4: 0,
        up_off4: 0,
    };
    cmd.dispatch(
        pipe,
        &[w, x, y, dummy, dummy, dummy],
        None,
        Some(&push),
        ceil_div(n, 64),
        ceil_div(m, 64),
        1,
    )
}

pub fn record_gemm_q8(
    cmd: &VkCmd<'_>,
    shaders: &mut ShaderLib<'_>,
    wq: &VkBuf<'_>,
    wsc: &VkBuf<'_>,
    xq: &VkBuf<'_>,
    xs: &VkBuf<'_>,
    y: &VkBuf<'_>,
    dummy: &VkBuf<'_>,
    m: u32,
    n: u32,
    kp: u32,
) -> Result<(), String> {
    let pipe = shaders.get("gemm_q8_b64x64_t8")?;
    let push = GemmQPush {
        n,
        m,
        nb: kp / 32,
        ldy: n,
        wstride: 0,
        pad0: 0,
        pad1: 0,
        pad2: 0,
    };
    cmd.dispatch(
        pipe,
        &[wq, wsc, xq, xs, y, dummy, dummy, dummy],
        None,
        Some(&push),
        ceil_div(n, 64),
        ceil_div(m, 64),
        1,
    )
}

pub fn record_gemm_t2(
    cmd: &VkCmd<'_>,
    shaders: &mut ShaderLib<'_>,
    wt: &VkBuf<'_>,
    wsc: &VkBuf<'_>,
    xq: &VkBuf<'_>,
    xs: &VkBuf<'_>,
    y: &VkBuf<'_>,
    dummy: &VkBuf<'_>,
    xsum: &VkBuf<'_>,
    m: u32,
    n: u32,
    kp: u32,
) -> Result<(), String> {
    let pipe = shaders.get("gemm_t2_b64x64_t8")?;
    let push = GemmQPush {
        n,
        m,
        nb: kp / 128,
        ldy: n,
        wstride: 0,
        pad0: 0,
        pad1: 0,
        pad2: 0,
    };
    cmd.dispatch(
        pipe,
        &[wt, wsc, xq, xs, y, dummy, dummy, dummy, xsum],
        None,
        Some(&push),
        ceil_div(n, 64),
        ceil_div(m, 64),
        1,
    )
}

pub fn record_t2_qat_quant(
    cmd: &VkCmd<'_>,
    shaders: &mut ShaderLib<'_>,
    w: &VkBuf<'_>,
    wq: &VkBuf<'_>,
    n: u32,
    k: u32,
) -> Result<(), String> {
    let pipe = shaders.get("t2_qat_quant")?;
    let nb = ceil_div(k, 128);
    let push = T2QatQuantPush { n, k, nb, pad: 0 };
    cmd.dispatch(pipe, &[w, wq], None, Some(&push), nb, n, 1)
}

pub fn record_gemm_bw_dx(
    cmd: &VkCmd<'_>,
    shaders: &mut ShaderLib<'_>,
    dy: &VkBuf<'_>,
    w: &VkBuf<'_>,
    dx: &VkBuf<'_>,
    m: u32,
    n: u32,
    k: u32,
) -> Result<(), String> {
    let pipe = shaders.get("gemm_bw_dx_b64x64_t8")?;
    let push = GemmBwPush {
        r: m,
        c: k,
        l: n,
        kloop: n / 16,
        lda4: n / 4,
        ldb4: k / 4,
        ldo: k,
        pad_or_scale: 0,
    };
    cmd.dispatch(pipe, &[dy, w, dx], None, Some(&push), ceil_div(k, 64), ceil_div(m, 64), 1)
}

pub fn record_gemm_bw_dw(
    cmd: &VkCmd<'_>,
    shaders: &mut ShaderLib<'_>,
    dy: &VkBuf<'_>,
    x: &VkBuf<'_>,
    dw: &VkBuf<'_>,
    m: u32,
    n: u32,
    k: u32,
    accum: bool,
) -> Result<(), String> {
    let name = if accum { "gemm_bw_dw_accum_b64x64_t8" } else { "gemm_bw_dw_b64x64_t8" };
    let pipe = shaders.get(name)?;
    let push = GemmBwPush {
        r: n,
        c: k,
        l: m,
        kloop: m / 16,
        lda4: n / 4,
        ldb4: k / 4,
        ldo: k,
        pad_or_scale: 0,
    };
    cmd.dispatch(pipe, &[dy, x, dw], None, Some(&push), ceil_div(k, 64), ceil_div(n, 64), 1)
}

pub fn record_swiglu(
    cmd: &VkCmd<'_>,
    shaders: &mut ShaderLib<'_>,
    gu: &VkBuf<'_>,
    out: &VkBuf<'_>,
    rows: u32,
    f: u32,
) -> Result<(), String> {
    let pipe = shaders.get("act_swiglu")?;
    let push = SwiGluPush { f, kp: f, lda: 2 * f, up_off: f, ldo: f };
    cmd.dispatch(pipe, &[gu, out], None, Some(&push), ceil_div(f, 256), rows, 1)
}

pub fn record_swiglu_bw(
    cmd: &VkCmd<'_>,
    shaders: &mut ShaderLib<'_>,
    gu: &VkBuf<'_>,
    dout: &VkBuf<'_>,
    dgu: &VkBuf<'_>,
    rows: u32,
    f: u32,
) -> Result<(), String> {
    let pipe = shaders.get("act_swiglu_bw")?;
    let push = SwiGluBwPush { f, lda: 2 * f, ldo: f };
    cmd.dispatch(pipe, &[gu, dout, dgu], None, Some(&push), ceil_div(f, 256), rows, 1)
}

pub fn record_axpy(
    cmd: &VkCmd<'_>,
    shaders: &mut ShaderLib<'_>,
    x: &VkBuf<'_>,
    y: &VkBuf<'_>,
    n: u32,
    a: f32,
) -> Result<(), String> {
    let pipe = shaders.get("axpy")?;
    let push = AxpyPush { n, a };
    cmd.dispatch(pipe, &[x, y], None, Some(&push), ceil_div(n, 256), 1, 1)
}
