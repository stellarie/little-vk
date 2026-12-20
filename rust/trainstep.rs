//! Per-loop activation checkpointing for looped residual MLP blocks.
//! Saves only loop-boundary hidden states `x_l` and recomputes inner-loop activations (`gu`, `act`)
//! in-place into a single O(1) scratch buffer during backward.

use crate::host::{VkBuf, VkCtx};
use crate::log::log_event;
use crate::ops::{
    record_axpy, record_gemm_bw_dw, record_gemm_bw_dx, record_gemm_f32, record_swiglu,
    record_swiglu_bw,
};
use crate::shaders::ShaderLib;

pub struct LoopRunResult {
    pub out: Vec<f32>,
    pub dx: Vec<f32>,
    pub dw1: Vec<f32>,
    pub dw2: Vec<f32>,
    pub peak_vram_bytes: u64,
}

/// Runs `n_loops` of shared-weight residual SwiGLU MLP:
///   gu_l  = x_l @ W1^T          (W1: [2F, H])
///   act_l = swiglu(gu_l)        ([M, F])
///   x_{l+1} = x_l + act_l @ W2^T (W2: [H, F])
///
/// When `checkpoint == true`, only `x_0..x_{L-1}` are saved; `gu` and `act` use a single
/// shared scratch buffer recomputed per loop during backward.
pub fn run_looped_mlp(
    ctx: &VkCtx,
    shaders: &mut ShaderLib<'_>,
    x0: &[f32],
    w1: &[f32],
    w2: &[f32],
    dout: &[f32],
    m: u32,
    h: u32,
    f: u32,
    n_loops: usize,
    checkpoint: bool,
) -> Result<LoopRunResult, String> {
    let base_bytes = ctx.device_bytes();
    let mut peak_delta = 0u64;
    let mut track = |c: &VkCtx| {
        let d = c.device_bytes().saturating_sub(base_bytes);
        if d > peak_delta {
            peak_delta = d;
        }
    };

    let dummy = ctx.alloc_zeros(64, "loop.dummy")?;
    let w1_buf = ctx.alloc_slice(w1, "loop.w1")?;
    let w2_buf = ctx.alloc_slice(w2, "loop.w2")?;
    let dw1_buf = ctx.alloc_zeros((2 * f * h * 4) as u64, "loop.dw1")?;
    let dw2_buf = ctx.alloc_zeros((h * f * 4) as u64, "loop.dw2")?;

    // Loop-boundary hidden states x_0 .. x_L
    let mut xs: Vec<VkBuf<'_>> = Vec::with_capacity(n_loops + 1);
    xs.push(ctx.alloc_slice(x0, "loop.x0")?);
    for l in 1..=n_loops {
        xs.push(ctx.alloc_zeros((m * h * 4) as u64, &format!("loop.x{}", l))?);
    }

    // Inner-loop activations: O(1) scratch if checkpointed, O(L) if not
    let n_inner = if checkpoint { 1 } else { n_loops };
    let mut gus: Vec<VkBuf<'_>> = Vec::with_capacity(n_inner);
    let mut acts: Vec<VkBuf<'_>> = Vec::with_capacity(n_inner);
    for i in 0..n_inner {
        gus.push(ctx.alloc_zeros((m * 2 * f * 4) as u64, &format!("loop.gu{}", i))?);
        acts.push(ctx.alloc_zeros((m * f * 4) as u64, &format!("loop.act{}", i))?);
    }

    // Backward scratch
    let dx_cur = ctx.alloc_slice(dout, "loop.dx_cur")?;
    let dact = ctx.alloc_zeros((m * f * 4) as u64, "loop.dact")?;
    let dgu = ctx.alloc_zeros((m * 2 * f * 4) as u64, "loop.dgu")?;
    let dx_tmp = ctx.alloc_zeros((m * h * 4) as u64, "loop.dx_tmp")?;
    track(ctx);

    // Forward pass
    let fwd = ctx.cmd()?;
    fwd.begin(false)?;
    for l in 0..n_loops {
        let slot = if checkpoint { 0 } else { l };
        record_gemm_f32(&fwd, shaders, &w1_buf, &xs[l], &gus[slot], &dummy, m, 2 * f, h)?;
        fwd.barrier()?;
        record_swiglu(&fwd, shaders, &gus[slot], &acts[slot], m, f)?;
        fwd.barrier()?;
        record_gemm_f32(&fwd, shaders, &w2_buf, &acts[slot], &xs[l + 1], &dummy, m, h, f)?;
        fwd.barrier()?;
        record_axpy(&fwd, shaders, &xs[l], &xs[l + 1], m * h, 1.0)?;
        fwd.barrier()?;
    }
    fwd.end()?;
    fwd.submit(true)?;

    // Backward pass
    let bwd = ctx.cmd()?;
    bwd.begin(false)?;
    for l in (0..n_loops).rev() {
        let slot = if checkpoint { 0 } else { l };
        if checkpoint {
            // Recompute gu_l and act_l from saved boundary x_l
            record_gemm_f32(&bwd, shaders, &w1_buf, &xs[l], &gus[0], &dummy, m, 2 * f, h)?;
            bwd.barrier()?;
            record_swiglu(&bwd, shaders, &gus[0], &acts[0], m, f)?;
            bwd.barrier()?;
        }
        let accum = l < n_loops - 1;
        // dW2 += dx_cur^T @ act_l
        record_gemm_bw_dw(&bwd, shaders, &dx_cur, &acts[slot], &dw2_buf, m, h, f, accum)?;
        // dact = dx_cur @ W2
        record_gemm_bw_dx(&bwd, shaders, &dx_cur, &w2_buf, &dact, m, h, f)?;
        bwd.barrier()?;
        // dgu = swiglu_bw(gu_l, dact)
        record_swiglu_bw(&bwd, shaders, &gus[slot], &dact, &dgu, m, f)?;
        bwd.barrier()?;
        // dW1 += dgu^T @ x_l
        record_gemm_bw_dw(&bwd, shaders, &dgu, &xs[l], &dw1_buf, m, 2 * f, h, accum)?;
        // dx_tmp = dgu @ W1
        record_gemm_bw_dx(&bwd, shaders, &dgu, &w1_buf, &dx_tmp, m, 2 * f, h)?;
        bwd.barrier()?;
        // dx_cur += dx_tmp (residual skip)
        record_axpy(&bwd, shaders, &dx_tmp, &dx_cur, m * h, 1.0)?;
        bwd.barrier()?;
    }
    bwd.end()?;
    bwd.submit(true)?;

    log_event(
        "loop_checkpoint_run",
        &[
            ("n_loops", format!("{}", n_loops)),
            ("checkpoint", format!("{}", checkpoint)),
            ("peak_vram_bytes", format!("{}", peak_delta)),
            ("fwd_us", format!("{:.2}", fwd.gpu_us())),
            ("bwd_us", format!("{:.2}", bwd.gpu_us())),
        ],
    );

    Ok(LoopRunResult {
        out: xs[n_loops].read_vec(0, (m * h) as usize)?,
        dx: dx_cur.read_vec(0, (m * h) as usize)?,
        dw1: dw1_buf.read_vec(0, (2 * f * h) as usize)?,
        dw2: dw2_buf.read_vec(0, (h * f) as usize)?,
        peak_vram_bytes: peak_delta,
    })
}
