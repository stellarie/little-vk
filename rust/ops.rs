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

#[repr(C)]
#[derive(Clone, Copy)]
pub struct L2NormPush {
    pub n: u32,
    pub d: u32,
    pub eps: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct CosFaceKlPush {
    pub b: u32,
    pub c: u32,
    pub total_batch: u32,
    pub s: f32,
    pub margin: f32,
    pub smooth: f32,
    pub kl_alpha: f32,
    pub kl_temp: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Q8SteQuantPush {
    pub rows: u32,
    pub cols: u32,
    pub nb: u32,
    pub pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct EmaUpdatePush {
    pub n: u32,
    pub decay: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct AttnMhaBidirPush {
    pub b: u32,
    pub s: u32,
    pub h: u32,
    pub d: u32,
    pub attn_scale: f32,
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

pub fn record_l2norm_fwd(
    cmd: &VkCmd<'_>,
    shaders: &mut ShaderLib<'_>,
    x: &VkBuf<'_>,
    x_norm: &VkBuf<'_>,
    inv_norm: &VkBuf<'_>,
    n: u32,
    d: u32,
    eps: f32,
) -> Result<(), String> {
    let pipe = shaders.get("l2norm_fwd")?;
    let push = L2NormPush { n, d, eps };
    cmd.dispatch(pipe, &[x, x_norm, inv_norm], None, Some(&push), n, 1, 1)
}

pub fn record_l2norm_bw(
    cmd: &VkCmd<'_>,
    shaders: &mut ShaderLib<'_>,
    g_norm: &VkBuf<'_>,
    x_norm: &VkBuf<'_>,
    inv_norm: &VkBuf<'_>,
    d_x: &VkBuf<'_>,
    n: u32,
    d: u32,
) -> Result<(), String> {
    let pipe = shaders.get("l2norm_bw")?;
    let push = L2NormPush { n, d, eps: 0.0 };
    cmd.dispatch(pipe, &[g_norm, x_norm, inv_norm, d_x], None, Some(&push), n, 1, 1)
}

pub fn record_cosface_kl_fwbw(
    cmd: &VkCmd<'_>,
    shaders: &mut ShaderLib<'_>,
    cos_sim: &VkBuf<'_>,
    teacher_logits: &VkBuf<'_>,
    labels: &VkBuf<'_>,
    use_kl: &VkBuf<'_>,
    d_cos: &VkBuf<'_>,
    loss: &VkBuf<'_>,
    push: CosFaceKlPush,
) -> Result<(), String> {
    let pipe = shaders.get("cosface_kl_fwbw")?;
    cmd.dispatch(
        pipe,
        &[cos_sim, teacher_logits, labels, use_kl, d_cos, loss],
        None,
        Some(&push),
        push.b,
        1,
        1,
    )
}

pub fn record_q8_ste_quant(
    cmd: &VkCmd<'_>,
    shaders: &mut ShaderLib<'_>,
    w: &VkBuf<'_>,
    w_q: &VkBuf<'_>,
    rows: u32,
    cols: u32,
) -> Result<(), String> {
    let pipe = shaders.get("q8_ste_quant")?;
    let nb = ceil_div(cols, 64);
    let push = Q8SteQuantPush { rows, cols, nb, pad: 0 };
    cmd.dispatch(pipe, &[w, w_q], None, Some(&push), nb, rows, 1)
}

pub fn record_ema_update(
    cmd: &VkCmd<'_>,
    shaders: &mut ShaderLib<'_>,
    shadow: &VkBuf<'_>,
    param: &VkBuf<'_>,
    n: u32,
    decay: f32,
) -> Result<(), String> {
    let pipe = shaders.get("ema_update")?;
    let push = EmaUpdatePush { n, decay };
    cmd.dispatch(pipe, &[shadow, param], None, Some(&push), ceil_div(n, 256), 1, 1)
}

pub fn record_attn_mha_bidir_fwd(
    cmd: &VkCmd<'_>,
    shaders: &mut ShaderLib<'_>,
    q: &VkBuf<'_>,
    k: &VkBuf<'_>,
    v: &VkBuf<'_>,
    o: &VkBuf<'_>,
    p: &VkBuf<'_>,
    b: u32,
    s: u32,
    h: u32,
    d: u32,
    attn_scale: f32,
) -> Result<(), String> {
    let pipe = shaders.get("attn_mha_bidir_fwd")?;
    let push = AttnMhaBidirPush { b, s, h, d, attn_scale };
    cmd.dispatch(pipe, &[q, k, v, o, p], None, Some(&push), h, b, 1)
}

pub fn record_attn_mha_bidir_bw(
    cmd: &VkCmd<'_>,
    shaders: &mut ShaderLib<'_>,
    q: &VkBuf<'_>,
    k: &VkBuf<'_>,
    v: &VkBuf<'_>,
    p: &VkBuf<'_>,
    d_o: &VkBuf<'_>,
    d_q: &VkBuf<'_>,
    d_k: &VkBuf<'_>,
    d_v: &VkBuf<'_>,
    b: u32,
    s: u32,
    h: u32,
    d: u32,
    attn_scale: f32,
) -> Result<(), String> {
    let pipe = shaders.get("attn_mha_bidir_bw")?;
    let push = AttnMhaBidirPush { b, s, h, d, attn_scale };
    cmd.dispatch(pipe, &[q, k, v, p, d_o, d_q, d_k, d_v], None, Some(&push), h, b, 1)
}

pub fn record_attn_mha_cls_fwd(
    cmd: &VkCmd<'_>,
    shaders: &mut ShaderLib<'_>,
    q_cls: &VkBuf<'_>,
    k: &VkBuf<'_>,
    v: &VkBuf<'_>,
    o_cls: &VkBuf<'_>,
    p_cls: &VkBuf<'_>,
    b: u32,
    s: u32,
    h: u32,
    d: u32,
    attn_scale: f32,
) -> Result<(), String> {
    let pipe = shaders.get("attn_mha_cls_fwd")?;
    let push = AttnMhaBidirPush { b, s, h, d, attn_scale };
    cmd.dispatch(pipe, &[q_cls, k, v, o_cls, p_cls], None, Some(&push), h, b, 1)
}

pub fn record_attn_mha_cls_bw(
    cmd: &VkCmd<'_>,
    shaders: &mut ShaderLib<'_>,
    q_cls: &VkBuf<'_>,
    k: &VkBuf<'_>,
    v: &VkBuf<'_>,
    p_cls: &VkBuf<'_>,
    d_o_cls: &VkBuf<'_>,
    d_q_cls: &VkBuf<'_>,
    d_k: &VkBuf<'_>,
    d_v: &VkBuf<'_>,
    b: u32,
    s: u32,
    h: u32,
    d: u32,
    attn_scale: f32,
) -> Result<(), String> {
    let pipe = shaders.get("attn_mha_cls_bw")?;
    let push = AttnMhaBidirPush { b, s, h, d, attn_scale };
    cmd.dispatch(pipe, &[q_cls, k, v, p_cls, d_o_cls, d_q_cls, d_k, d_v], None, Some(&push), h, b, 1)
}
