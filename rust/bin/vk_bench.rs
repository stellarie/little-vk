//! Native Vulkan 1.3 benchmark & hardware probe with structured JSON-lines logging.

use std::path::PathBuf;

use little_vk::host::VkCtx;
use little_vk::log::{json_str, log_event};
use little_vk::ops::{record_gemm_f32, record_gemm_q8, record_gemm_t2, BwPush};
use little_vk::pack::{pack_t2, quant_act, quant_q8, quant_t2};
use little_vk::shaders::ShaderLib;

fn lcg_f32(seed: &mut u64) -> f32 {
    *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    let u = ((*seed >> 33) as u32) as f32 / (u32::MAX as f32 / 2.0);
    (u - 1.0) * 0.5
}

fn main() -> Result<(), String> {
    let repo_root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let ctx = VkCtx::new(-1, 0, true)?;
    let mut shaders = ShaderLib::load(&ctx, &repo_root)?;

    // 1. Memory bandwidth microbenchmark (bw_copy)
    {
        let n_uvec4: u32 = 4 * 1024 * 1024; // 64 MB per buffer
        let bytes = n_uvec4 as u64 * 16;
        let src = ctx.alloc_zeros(bytes, "bench.bw_src")?;
        let dst = ctx.alloc_zeros(bytes, "bench.bw_dst")?;
        let cmd = ctx.cmd()?;
        let gx = 4096u32;
        let push = BwPush { n: n_uvec4, stride: gx * 256, reps: 4 };
        cmd.begin(false)?;
        let pipe = shaders.get("bw_copy")?;
        cmd.dispatch(pipe, &[&src, &dst], None, Some(&push), gx, 1, 1)?;
        cmd.end()?;
        cmd.submit(true)?; // warmup
        cmd.submit(true)?;
        let us = cmd.gpu_us();
        let gb_s = if us > 0.0 {
            (bytes as f64 * 2.0 * push.reps as f64) / (us * 1e3)
        } else {
            0.0
        };
        log_event(
            "bench_bw",
            &[
                ("op", json_str("bw_copy")),
                ("bytes", format!("{}", bytes)),
                ("gpu_us", format!("{:.2}", us)),
                ("gb_per_s", format!("{:.2}", gb_s)),
            ],
        );
    }

    // 2. GEMM benchmarks (f32, q8, t2) at M=512, N=1024, K=1024
    let (m, n, k) = (512usize, 1024usize, 1024usize);
    let mut seed = 0x1234_5678_9abc_def0u64;
    let x: Vec<f32> = (0..m * k).map(|_| lcg_f32(&mut seed)).collect();
    let w: Vec<f32> = (0..n * k).map(|_| lcg_f32(&mut seed)).collect();
    let dummy = ctx.alloc_zeros(64, "bench.dummy")?;
    let y_buf = ctx.alloc_zeros((m * n * 4) as u64, "bench.y")?;
    let flops = 2.0 * m as f64 * n as f64 * k as f64;

    // gemm_f32
    {
        let x_buf = ctx.alloc_slice(&x, "bench.x_f32")?;
        let w_buf = ctx.alloc_slice(&w, "bench.w_f32")?;
        let cmd = ctx.cmd()?;
        cmd.begin(false)?;
        record_gemm_f32(&cmd, &mut shaders, &w_buf, &x_buf, &y_buf, &dummy, m as u32, n as u32, k as u32)?;
        cmd.end()?;
        cmd.submit(true)?;
        cmd.submit(true)?;
        let us = cmd.gpu_us();
        log_event(
            "bench_gemm",
            &[
                ("op", json_str("gemm_f32_b64x64_t8")),
                ("shape", json_str(&format!("{}x{}x{}", m, n, k))),
                ("gpu_us", format!("{:.2}", us)),
                ("gflops", format!("{:.2}", if us > 0.0 { flops / (us * 1e3) } else { 0.0 })),
            ],
        );
    }

    // gemm_q8
    {
        let (wq, wsc, kp) = quant_q8(&w, n, k);
        let (xq, xs, _) = quant_act(&x, m, kp);
        let wq_buf = ctx.alloc_slice(&wq, "bench.wq")?;
        let wsc_buf = ctx.alloc_slice(&wsc, "bench.wsc_q8")?;
        let xq_buf = ctx.alloc_slice(&xq, "bench.xq")?;
        let xs_buf = ctx.alloc_slice(&xs, "bench.xs")?;
        let cmd = ctx.cmd()?;
        cmd.begin(false)?;
        record_gemm_q8(&cmd, &mut shaders, &wq_buf, &wsc_buf, &xq_buf, &xs_buf, &y_buf, &dummy, m as u32, n as u32, kp as u32)?;
        cmd.end()?;
        cmd.submit(true)?;
        cmd.submit(true)?;
        let us = cmd.gpu_us();
        log_event(
            "bench_gemm",
            &[
                ("op", json_str("gemm_q8_b64x64_t8")),
                ("shape", json_str(&format!("{}x{}x{}", m, n, kp))),
                ("gpu_us", format!("{:.2}", us)),
                ("gflops", format!("{:.2}", if us > 0.0 { flops / (us * 1e3) } else { 0.0 })),
            ],
        );
    }

    // gemm_t2
    {
        let (codes, wsc, kp) = quant_t2(&w, n, k);
        let wt = pack_t2(&codes, n, kp);
        let (xq, xs, xsum) = quant_act(&x, m, kp);
        let wt_buf = ctx.alloc_slice(&wt, "bench.wt")?;
        let wsc_buf = ctx.alloc_slice(&wsc, "bench.wsc_t2")?;
        let xq_buf = ctx.alloc_slice(&xq, "bench.xq_t2")?;
        let xs_buf = ctx.alloc_slice(&xs, "bench.xs_t2")?;
        let xsum_buf = ctx.alloc_slice(&xsum, "bench.xsum_t2")?;
        let cmd = ctx.cmd()?;
        cmd.begin(false)?;
        record_gemm_t2(&cmd, &mut shaders, &wt_buf, &wsc_buf, &xq_buf, &xs_buf, &y_buf, &dummy, &xsum_buf, m as u32, n as u32, kp as u32)?;
        cmd.end()?;
        cmd.submit(true)?;
        cmd.submit(true)?;
        let us = cmd.gpu_us();
        log_event(
            "bench_gemm",
            &[
                ("op", json_str("gemm_t2_b64x64_t8")),
                ("shape", json_str(&format!("{}x{}x{}", m, n, kp))),
                ("gpu_us", format!("{:.2}", us)),
                ("gflops", format!("{:.2}", if us > 0.0 { flops / (us * 1e3) } else { 0.0 })),
            ],
        );
    }

    log_event(
        "bench_summary",
        &[
            ("peak_device_bytes", format!("{}", ctx.peak_device_bytes())),
            ("status", json_str("ok")),
        ],
    );
    Ok(())
}
