//! Native Rust numerical parity & Vulkan host integration tests with structured logging.

use std::path::PathBuf;

use little_vk::host::VkCtx;
use little_vk::log::{json_str, log_event};
use little_vk::ops::{
    ceil_div, record_gemm_bw_dw, record_gemm_bw_dx, record_gemm_f32, record_gemm_q8,
    record_gemm_t2, record_t2_qat_quant, GemmBwPush, RmsNormPush, SoftmaxCePush, SwiGluPush,
};
use little_vk::optim::{DeviceAdamW, DeviceSlimOptim, ParamSpec, CLIP_EPS};
use little_vk::pack::{
    f16_to_f32, pack_t2, pack_t2_gemm, quant_act, quant_q8, quant_t2, ref_gemm, ref_q8, ref_t2,
    repack_t2_gemm_to_vk, repack_t2_vk_to_gemm, T2_BLOCK,
};
use little_vk::shaders::ShaderLib;
use little_vk::trainstep::run_looped_mlp;

fn lcg_f32(seed: &mut u64) -> f32 {
    *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    let u = ((*seed >> 33) as u32) as f32 / (u32::MAX as f32 / 2.0);
    (u - 1.0) * 0.5
}

fn max_abs_err(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

#[test]
fn test_vk_device_and_buffers() {
    let ctx = VkCtx::new(-1, 0, true).expect("vkh_create failed");
    let info = ctx.info().expect("vkh_get_info failed");
    assert!(!info.name.is_empty());
    assert!(info.subgroup_size >= 4);

    let data: Vec<f32> = (0..1024).map(|i| i as f32 * 0.25).collect();
    let buf = ctx.alloc_slice(&data, "test.roundtrip").unwrap();
    assert!(ctx.device_bytes() >= 4096);
    let back: Vec<f32> = buf.read_vec(0, data.len()).unwrap();
    assert_eq!(data, back);
    drop(buf);
    assert_eq!(ctx.device_bytes(), 0);
}

#[test]
fn test_gemm_f32_q8_t2_parity() {
    let ctx = VkCtx::new(-1, 0, true).expect("vkh_create failed");
    let mut shaders = ShaderLib::load(&ctx, &repo_root()).unwrap();
    let (m, n, k) = (64usize, 128usize, 256usize);
    let mut seed = 42u64;
    let x: Vec<f32> = (0..m * k).map(|_| lcg_f32(&mut seed)).collect();
    let w: Vec<f32> = (0..n * k).map(|_| lcg_f32(&mut seed)).collect();
    let dummy = ctx.alloc_zeros(64, "test.dummy").unwrap();
    let y_buf = ctx.alloc_zeros((m * n * 4) as u64, "test.y").unwrap();

    // 1. gemm_f32
    {
        let x_buf = ctx.alloc_slice(&x, "test.x_f32").unwrap();
        let w_buf = ctx.alloc_slice(&w, "test.w_f32").unwrap();
        let cmd = ctx.cmd().unwrap();
        cmd.begin(false).unwrap();
        record_gemm_f32(&cmd, &mut shaders, &w_buf, &x_buf, &y_buf, &dummy, m as u32, n as u32, k as u32).unwrap();
        cmd.end().unwrap();
        cmd.submit(true).unwrap();
        let got: Vec<f32> = y_buf.read_vec(0, m * n).unwrap();
        let expected = ref_gemm(&x, &w, m, n, k);
        let err = max_abs_err(&got, &expected);
        log_event(
            "parity_check",
            &[
                ("op", json_str("gemm_f32")),
                ("shape", json_str(&format!("{}x{}x{}", m, n, k))),
                ("max_abs_err", format!("{:.6e}", err)),
                ("pass", format!("{}", err < 1e-4)),
            ],
        );
        assert!(err < 1e-4, "gemm_f32 max_abs_err={}", err);
    }

    // 2. gemm_q8
    {
        let (wq, wsc, kp) = quant_q8(&w, n, k);
        let (xq, xs, _) = quant_act(&x, m, kp);
        let wq_buf = ctx.alloc_slice(&wq, "test.wq").unwrap();
        let wsc_buf = ctx.alloc_slice(&wsc, "test.wsc_q8").unwrap();
        let xq_buf = ctx.alloc_slice(&xq, "test.xq").unwrap();
        let xs_buf = ctx.alloc_slice(&xs, "test.xs").unwrap();
        let cmd = ctx.cmd().unwrap();
        cmd.begin(false).unwrap();
        record_gemm_q8(&cmd, &mut shaders, &wq_buf, &wsc_buf, &xq_buf, &xs_buf, &y_buf, &dummy, m as u32, n as u32, kp as u32).unwrap();
        cmd.end().unwrap();
        cmd.submit(true).unwrap();
        let got: Vec<f32> = y_buf.read_vec(0, m * n).unwrap();
        let expected = ref_q8(&xq, &xs, &wq, &wsc, m, n, kp);
        let err = max_abs_err(&got, &expected);
        log_event(
            "parity_check",
            &[
                ("op", json_str("gemm_q8")),
                ("shape", json_str(&format!("{}x{}x{}", m, n, kp))),
                ("max_abs_err", format!("{:.6e}", err)),
                ("pass", format!("{}", err < 1e-4)),
            ],
        );
        assert!(err < 1e-4, "gemm_q8 max_abs_err={}", err);
    }

    // 3. gemm_t2 (ternary 2-bit)
    {
        let (codes, wsc, kp) = quant_t2(&w, n, k);
        let wt = pack_t2(&codes, n, kp);
        let (xq, xs, xsum) = quant_act(&x, m, kp);
        let wt_buf = ctx.alloc_slice(&wt, "test.wt").unwrap();
        let wsc_buf = ctx.alloc_slice(&wsc, "test.wsc_t2").unwrap();
        let xq_buf = ctx.alloc_slice(&xq, "test.xq_t2").unwrap();
        let xs_buf = ctx.alloc_slice(&xs, "test.xs_t2").unwrap();
        let xsum_buf = ctx.alloc_slice(&xsum, "test.xsum_t2").unwrap();
        let cmd = ctx.cmd().unwrap();
        cmd.begin(false).unwrap();
        record_gemm_t2(&cmd, &mut shaders, &wt_buf, &wsc_buf, &xq_buf, &xs_buf, &y_buf, &dummy, &xsum_buf, m as u32, n as u32, kp as u32).unwrap();
        cmd.end().unwrap();
        cmd.submit(true).unwrap();
        let got: Vec<f32> = y_buf.read_vec(0, m * n).unwrap();
        let expected = ref_t2(&xq, &xs, &codes, &wsc, m, n, kp);
        let err = max_abs_err(&got, &expected);
        log_event(
            "parity_check",
            &[
                ("op", json_str("gemm_t2")),
                ("shape", json_str(&format!("{}x{}x{}", m, n, kp))),
                ("max_abs_err", format!("{:.6e}", err)),
                ("pass", format!("{}", err < 1e-4)),
            ],
        );
        assert!(err < 1e-4, "gemm_t2 max_abs_err={}", err);
    }
}

#[test]
fn test_gemm_bw_and_elementwise_parity() {
    let ctx = VkCtx::new(-1, 0, true).expect("vkh_create failed");
    let mut shaders = ShaderLib::load(&ctx, &repo_root()).unwrap();
    let mut seed = 1337u64;

    // 1. gemm_bw_dx: dX[M, K] = dY[M, N] @ W[N, K]
    let (m, n, k) = (64usize, 64usize, 128usize);
    let dy: Vec<f32> = (0..m * n).map(|_| lcg_f32(&mut seed)).collect();
    let w: Vec<f32> = (0..n * k).map(|_| lcg_f32(&mut seed)).collect();
    let dy_buf = ctx.alloc_slice(&dy, "test.dy").unwrap();
    let w_buf = ctx.alloc_slice(&w, "test.w_bw").unwrap();
    let dx_buf = ctx.alloc_zeros((m * k * 4) as u64, "test.dx").unwrap();
    {
        let pipe = shaders.get("gemm_bw_dx_b64x64_t8").unwrap();
        let push = GemmBwPush {
            r: m as u32,
            c: k as u32,
            l: n as u32,
            kloop: (n / 16) as u32,
            lda4: (n / 4) as u32,
            ldb4: (k / 4) as u32,
            ldo: k as u32,
            pad_or_scale: 0,
        };
        let cmd = ctx.cmd().unwrap();
        cmd.begin(false).unwrap();
        cmd.dispatch(pipe, &[&dy_buf, &w_buf, &dx_buf], None, Some(&push), ceil_div(k as u32, 64), ceil_div(m as u32, 64), 1).unwrap();
        cmd.end().unwrap();
        cmd.submit(true).unwrap();
        let got: Vec<f32> = dx_buf.read_vec(0, m * k).unwrap();
        let mut expected = vec![0.0f32; m * k];
        for i in 0..m {
            for j in 0..k {
                let mut acc = 0.0f64;
                for l in 0..n {
                    acc += dy[i * n + l] as f64 * w[l * k + j] as f64;
                }
                expected[i * k + j] = acc as f32;
            }
        }
        let err = max_abs_err(&got, &expected);
        log_event("parity_check", &[("op", json_str("gemm_bw_dx")), ("max_abs_err", format!("{:.6e}", err)), ("pass", format!("{}", err < 1e-4))]);
        assert!(err < 1e-4, "gemm_bw_dx max_abs_err={}", err);
    }

    // 2. rmsnorm
    {
        let (rows, cols) = (16usize, 128usize);
        let x: Vec<f32> = (0..rows * cols).map(|_| lcg_f32(&mut seed)).collect();
        let g: Vec<f32> = (0..cols).map(|_| 1.0 + 0.1 * lcg_f32(&mut seed)).collect();
        let eps = 1e-5f32;
        let x_buf = ctx.alloc_slice(&x, "test.rms_x").unwrap();
        let g_buf = ctx.alloc_slice(&g, "test.rms_g").unwrap();
        let y_buf = ctx.alloc_zeros((rows * cols * 4) as u64, "test.rms_y").unwrap();
        let dummy = ctx.alloc_zeros(64, "test.rms_dummy").unwrap();
        let pipe = shaders.get("rmsnorm").unwrap();
        let push = RmsNormPush { kq: (cols / 4) as u32, eps, kpq: (cols / 4) as u32, pad: 0 };
        let cmd = ctx.cmd().unwrap();
        cmd.begin(false).unwrap();
        cmd.dispatch(pipe, &[&x_buf, &g_buf, &y_buf, &dummy, &dummy, &dummy], None, Some(&push), rows as u32, 1, 1).unwrap();
        cmd.end().unwrap();
        cmd.submit(true).unwrap();
        let got: Vec<f32> = y_buf.read_vec(0, rows * cols).unwrap();
        let mut expected = vec![0.0f32; rows * cols];
        for r in 0..rows {
            let ms: f64 = (0..cols).map(|c| (x[r * cols + c] as f64).powi(2)).sum::<f64>() / cols as f64;
            let rinv = 1.0 / (ms + eps as f64).sqrt();
            for c in 0..cols {
                expected[r * cols + c] = (x[r * cols + c] as f64 * rinv * g[c] as f64) as f32;
            }
        }
        let err = max_abs_err(&got, &expected);
        log_event("parity_check", &[("op", json_str("rmsnorm")), ("max_abs_err", format!("{:.6e}", err)), ("pass", format!("{}", err < 1e-5))]);
        assert!(err < 1e-5, "rmsnorm max_abs_err={}", err);
    }

    // 3. act_swiglu
    {
        let (rows, f) = (8usize, 64usize);
        let gu: Vec<f32> = (0..rows * 2 * f).map(|_| lcg_f32(&mut seed)).collect();
        let gu_buf = ctx.alloc_slice(&gu, "test.gu").unwrap();
        let out_buf = ctx.alloc_zeros((rows * f * 4) as u64, "test.swiglu_out").unwrap();
        let pipe = shaders.get("act_swiglu").unwrap();
        let push = SwiGluPush { f: f as u32, kp: f as u32, lda: (2 * f) as u32, up_off: f as u32, ldo: f as u32 };
        let cmd = ctx.cmd().unwrap();
        cmd.begin(false).unwrap();
        cmd.dispatch(pipe, &[&gu_buf, &out_buf], None, Some(&push), ceil_div(f as u32, 256), rows as u32, 1).unwrap();
        cmd.end().unwrap();
        cmd.submit(true).unwrap();
        let got: Vec<f32> = out_buf.read_vec(0, rows * f).unwrap();
        let mut expected = vec![0.0f32; rows * f];
        for r in 0..rows {
            for c in 0..f {
                let g = gu[r * 2 * f + c];
                let u = gu[r * 2 * f + f + c];
                expected[r * f + c] = (g / (1.0 + (-g).exp())) * u;
            }
        }
        let err = max_abs_err(&got, &expected);
        log_event("parity_check", &[("op", json_str("act_swiglu")), ("max_abs_err", format!("{:.6e}", err)), ("pass", format!("{}", err < 1e-5))]);
        assert!(err < 1e-5, "act_swiglu max_abs_err={}", err);
    }

    // 4. softmax_ce
    {
        let (rows, v) = (8usize, 64usize);
        let logits: Vec<f32> = (0..rows * v).map(|_| lcg_f32(&mut seed)).collect();
        let tgt: Vec<i32> = (0..rows).map(|r| ((r * 7 + 3) % v) as i32).collect();
        let scale = 1.0f32 / rows as f32;
        let l_buf = ctx.alloc_slice(&logits, "test.logits").unwrap();
        let t_buf = ctx.alloc_slice(&tgt, "test.tgt").unwrap();
        let loss_buf = ctx.alloc_zeros((rows * 4) as u64, "test.loss").unwrap();
        let pipe = shaders.get("softmax_ce").unwrap();
        let push = SoftmaxCePush { v: v as u32, ldl: v as u32, scale, valid_v: v as u32 };
        let cmd = ctx.cmd().unwrap();
        cmd.begin(false).unwrap();
        cmd.dispatch(pipe, &[&l_buf, &t_buf, &loss_buf], None, Some(&push), rows as u32, 1, 1).unwrap();
        cmd.end().unwrap();
        cmd.submit(true).unwrap();
        let got_loss: Vec<f32> = loss_buf.read_vec(0, rows).unwrap();
        let mut exp_loss = vec![0.0f32; rows];
        for r in 0..rows {
            let row = &logits[r * v..(r + 1) * v];
            let mx = row.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let sum_exp: f64 = row.iter().map(|&x| ((x - mx) as f64).exp()).sum();
            let t = tgt[r] as usize;
            exp_loss[r] = (-(row[t] - mx) as f64 + sum_exp.ln()) as f32;
        }
        let err = max_abs_err(&got_loss, &exp_loss);
        log_event("parity_check", &[("op", json_str("softmax_ce")), ("max_abs_err", format!("{:.6e}", err)), ("pass", format!("{}", err < 1e-5))]);
        assert!(err < 1e-5, "softmax_ce max_abs_err={}", err);
    }
}

#[test]
fn test_device_adamw_parity() {
    let ctx = VkCtx::new(-1, 0, true).expect("vkh_create failed");
    let mut shaders = ShaderLib::load(&ctx, &repo_root()).unwrap();
    let mut seed = 999u64;
    let n = 4096usize;
    let mut p_cpu: Vec<f32> = (0..n).map(|_| lcg_f32(&mut seed)).collect();
    let g_cpu: Vec<f32> = (0..n).map(|_| lcg_f32(&mut seed)).collect();

    let p_buf = ctx.alloc_slice(&p_cpu, "test.adamw_p").unwrap();
    let g_buf = ctx.alloc_slice(&g_cpu, "test.adamw_g").unwrap();

    let (lr, wd, b1, b2, eps, clip) = (1e-3f64, 0.01f64, 0.9f64, 0.95f64, 1e-8f64, 1.0f64);
    let mut opt = DeviceAdamW::new(
        &ctx,
        vec![ParamSpec { name: "w".to_string(), len: n as u32, decay: true }],
        wd,
        b1,
        b2,
        eps,
    )
    .unwrap();

    let norm_gpu = opt.step(&mut shaders, &[&p_buf], &[&g_buf], lr, clip).unwrap();

    // CPU reference
    let norm_cpu = g_cpu.iter().map(|&x| (x as f64).powi(2)).sum::<f64>().sqrt();
    assert!((norm_gpu - norm_cpu).abs() < 1e-4, "norm_gpu={} norm_cpu={}", norm_gpu, norm_cpu);
    let scale = (clip / (norm_cpu + CLIP_EPS)).min(1.0);
    let c1 = 1.0 - b1;
    let c2 = 1.0 - b2;
    for i in 0..n {
        let gr = g_cpu[i] as f64 * scale;
        let m = (1.0 - b1) * gr;
        let v = (1.0 - b2) * gr * gr;
        p_cpu[i] = (p_cpu[i] as f64 * (1.0 - lr * wd) - (lr / c1) * m / ((v / c2).sqrt() + eps)) as f32;
    }

    let p_gpu: Vec<f32> = p_buf.read_vec(0, n).unwrap();
    let err = max_abs_err(&p_gpu, &p_cpu);
    log_event(
        "parity_check",
        &[
            ("op", json_str("device_adamw")),
            ("n", format!("{}", n)),
            ("max_abs_err", format!("{:.6e}", err)),
            ("pass", format!("{}", err < 1e-5)),
        ],
    );
    assert!(err < 1e-5, "device_adamw max_abs_err={}", err);
}

#[test]
fn test_slim_optim_parity() {
    let ctx = VkCtx::new(-1, 0, true).expect("vkh_create failed");
    let mut shaders = ShaderLib::load(&ctx, &repo_root()).unwrap();
    let mut seed = 2026u64;
    let n = 4096usize;
    let mut p_cpu: Vec<f32> = (0..n).map(|_| lcg_f32(&mut seed)).collect();
    let g1: Vec<f32> = (0..n).map(|_| lcg_f32(&mut seed)).collect();
    let g2: Vec<f32> = (0..n).map(|_| lcg_f32(&mut seed)).collect();

    let p_buf = ctx.alloc_slice(&p_cpu, "test.slim_p").unwrap();
    let g_buf = ctx.alloc_slice(&g1, "test.slim_g").unwrap();

    let (lr, wd, b1, b2, clip) = (1e-3f64, 0.01f64, 0.9f64, 0.99f64, 1.0f64);
    let mut opt = DeviceSlimOptim::new(
        &ctx,
        vec![ParamSpec { name: "w".to_string(), len: n as u32, decay: true }],
        wd,
        b1,
        b2,
    )
    .unwrap();

    // Verify ~1.03125 B/param state (vs 8 B/param for FP32 AdamW)
    let adamw_state_bytes = (n * 8) as u64;
    assert_eq!(opt.state_bytes, (n + (n / 128) * 4) as u64);
    assert!(opt.state_bytes * 7 < adamw_state_bytes);

    // CPU reference for 2 steps of 8-bit block-quantized Lion
    let mut mq_cpu = vec![0i8; n];
    let mut msc_cpu = vec![0.0f32; n / 128];

    for g_step in [&g1, &g2] {
        g_buf.write_slice(0, g_step).unwrap();
        let norm_gpu = opt.step(&mut shaders, &[&p_buf], &[&g_buf], lr, clip).unwrap();
        let norm_cpu = g_step.iter().map(|&x| (x as f64).powi(2)).sum::<f64>().sqrt();
        assert!((norm_gpu - norm_cpu).abs() < 1e-4);
        let scale = (clip / (norm_cpu + CLIP_EPS)).min(1.0) as f32;

        for blk in 0..(n / 128) {
            let mut m_new_blk = [0.0f32; 128];
            let mut amax = 0.0f32;
            for tid in 0..128 {
                let i = blk * 128 + tid;
                let m_old = mq_cpu[i] as f32 * msc_cpu[blk];
                let gr = g_step[i] * scale;
                let c = b1 as f32 * m_old + (1.0 - b1 as f32) * gr;
                let upd = if c > 0.0 { 1.0 } else if c < 0.0 { -1.0 } else { 0.0 };
                p_cpu[i] = p_cpu[i] * (1.0 - (lr * wd) as f32) - lr as f32 * upd;
                let mn = b2 as f32 * m_old + (1.0 - b2 as f32) * gr;
                m_new_blk[tid] = mn;
                amax = amax.max(mn.abs());
            }
            let new_sc = amax / 127.0;
            let inv = if amax > 0.0 { 127.0 / amax } else { 0.0 };
            for tid in 0..128 {
                mq_cpu[blk * 128 + tid] = (m_new_blk[tid] * inv).round().clamp(-127.0, 127.0) as i8;
            }
            msc_cpu[blk] = new_sc;
        }
    }

    let p_gpu: Vec<f32> = p_buf.read_vec(0, n).unwrap();
    let err = max_abs_err(&p_gpu, &p_cpu);
    log_event(
        "parity_check",
        &[
            ("op", json_str("device_slim_optim_lion8")),
            ("n", format!("{}", n)),
            ("state_bytes", format!("{}", opt.state_bytes)),
            ("adamw_state_bytes", format!("{}", adamw_state_bytes)),
            ("max_abs_err", format!("{:.6e}", err)),
            ("pass", format!("{}", err < 1e-5)),
        ],
    );
    assert!(err < 1e-5, "device_slim_optim max_abs_err={}", err);
}

#[test]
fn test_t2_ste_qat_parity() {
    let ctx = VkCtx::new(-1, 0, true).expect("vkh_create failed");
    let mut shaders = ShaderLib::load(&ctx, &repo_root()).unwrap();
    let mut seed = 777u64;
    let (m, n, k) = (64usize, 64usize, 256usize);
    let x: Vec<f32> = (0..m * k).map(|_| lcg_f32(&mut seed)).collect();
    let w: Vec<f32> = (0..n * k).map(|_| lcg_f32(&mut seed)).collect();
    let dy: Vec<f32> = (0..m * n).map(|_| lcg_f32(&mut seed)).collect();

    let dummy = ctx.alloc_zeros(64, "qat.dummy").unwrap();
    let x_buf = ctx.alloc_slice(&x, "qat.x").unwrap();
    let w_buf = ctx.alloc_slice(&w, "qat.w_master").unwrap();
    let wq_buf = ctx.alloc_zeros((n * k * 4) as u64, "qat.wq").unwrap();
    let y_buf = ctx.alloc_zeros((m * n * 4) as u64, "qat.y").unwrap();
    let dy_buf = ctx.alloc_slice(&dy, "qat.dy").unwrap();
    let dx_buf = ctx.alloc_zeros((m * k * 4) as u64, "qat.dx").unwrap();
    let dw_buf = ctx.alloc_zeros((n * k * 4) as u64, "qat.dw_master").unwrap();

    // Forward: on-the-fly t2 quantize -> GEMM(X, Wq); Backward: dX = dY @ Wq, dW_master = dY^T @ X (STE)
    let cmd = ctx.cmd().unwrap();
    cmd.begin(false).unwrap();
    record_t2_qat_quant(&cmd, &mut shaders, &w_buf, &wq_buf, n as u32, k as u32).unwrap();
    cmd.barrier().unwrap();
    record_gemm_f32(&cmd, &mut shaders, &wq_buf, &x_buf, &y_buf, &dummy, m as u32, n as u32, k as u32).unwrap();
    cmd.barrier().unwrap();
    record_gemm_bw_dx(&cmd, &mut shaders, &dy_buf, &wq_buf, &dx_buf, m as u32, n as u32, k as u32).unwrap();
    record_gemm_bw_dw(&cmd, &mut shaders, &dy_buf, &x_buf, &dw_buf, m as u32, n as u32, k as u32, false).unwrap();
    cmd.end().unwrap();
    cmd.submit(true).unwrap();

    // CPU reference using quant_t2
    let (codes, sc, kp) = quant_t2(&w, n, k);
    assert_eq!(kp, k);
    let nb = k / T2_BLOCK;
    let mut wq_ref = vec![0.0f32; n * k];
    for r in 0..n {
        for b in 0..nb {
            let s = f16_to_f32(sc[r * nb + b]);
            for j in 0..T2_BLOCK {
                let c = codes[r * k + b * T2_BLOCK + j] as f32 - 1.0;
                wq_ref[r * k + b * T2_BLOCK + j] = c * s;
            }
        }
    }
    let wq_gpu: Vec<f32> = wq_buf.read_vec(0, n * k).unwrap();
    let exact_matches = wq_gpu
        .iter()
        .zip(wq_ref.iter())
        .filter(|(a, b)| (*a - *b).abs() < 5e-4)
        .count();
    let match_ratio = exact_matches as f64 / (n * k) as f64;

    // Verify forward GEMM and STE backward against the quantized weights Wq
    let y_ref = ref_gemm(&x, &wq_gpu, m, n, k);
    let mut dx_ref = vec![0.0f32; m * k];
    for i in 0..m {
        for j in 0..k {
            let mut acc = 0.0f64;
            for l in 0..n {
                acc += dy[i * n + l] as f64 * wq_gpu[l * k + j] as f64;
            }
            dx_ref[i * k + j] = acc as f32;
        }
    }
    let mut dw_ref = vec![0.0f32; n * k];
    for i in 0..n {
        for j in 0..k {
            let mut acc = 0.0f64;
            for l in 0..m {
                acc += dy[l * n + i] as f64 * x[l * k + j] as f64;
            }
            dw_ref[i * k + j] = acc as f32;
        }
    }

    let y_err = max_abs_err(&y_buf.read_vec::<f32>(0, m * n).unwrap(), &y_ref);
    let dx_err = max_abs_err(&dx_buf.read_vec::<f32>(0, m * k).unwrap(), &dx_ref);
    let dw_err = max_abs_err(&dw_buf.read_vec::<f32>(0, n * k).unwrap(), &dw_ref);

    log_event(
        "parity_check",
        &[
            ("op", json_str("t2_ste_qat")),
            ("wq_match_ratio", format!("{:.6}", match_ratio)),
            ("y_err", format!("{:.6e}", y_err)),
            ("dx_err", format!("{:.6e}", dx_err)),
            ("dw_err", format!("{:.6e}", dw_err)),
            ("pass", format!("{}", match_ratio >= 0.999 && y_err < 1e-4 && dx_err < 1e-4 && dw_err < 1e-4)),
        ],
    );
    assert!(match_ratio >= 0.999, "wq_match_ratio={}", match_ratio);
    assert!(y_err < 1e-4, "y_err={}", y_err);
    assert!(dx_err < 1e-4, "dx_err={}", dx_err);
    assert!(dw_err < 1e-4, "dw_err={}", dw_err);
}

#[test]
fn test_loop_checkpoint_parity() {
    let ctx = VkCtx::new(-1, 0, true).expect("vkh_create failed");
    let mut shaders = ShaderLib::load(&ctx, &repo_root()).unwrap();
    let mut seed = 31415u64;
    let (m, h, f, n_loops) = (64u32, 64u32, 128u32, 4usize);
    let x0: Vec<f32> = (0..(m * h) as usize).map(|_| lcg_f32(&mut seed)).collect();
    let w1: Vec<f32> = (0..(2 * f * h) as usize).map(|_| lcg_f32(&mut seed) * 0.25).collect();
    let w2: Vec<f32> = (0..(h * f) as usize).map(|_| lcg_f32(&mut seed) * 0.25).collect();
    let dout: Vec<f32> = (0..(m * h) as usize).map(|_| lcg_f32(&mut seed)).collect();

    let full = run_looped_mlp(&ctx, &mut shaders, &x0, &w1, &w2, &dout, m, h, f, n_loops, false).unwrap();
    let ckpt = run_looped_mlp(&ctx, &mut shaders, &x0, &w1, &w2, &dout, m, h, f, n_loops, true).unwrap();

    let out_err = max_abs_err(&full.out, &ckpt.out);
    let dx_err = max_abs_err(&full.dx, &ckpt.dx);
    let dw1_err = max_abs_err(&full.dw1, &ckpt.dw1);
    let dw2_err = max_abs_err(&full.dw2, &ckpt.dw2);

    log_event(
        "parity_check",
        &[
            ("op", json_str("loop_checkpoint")),
            ("n_loops", format!("{}", n_loops)),
            ("full_peak_vram", format!("{}", full.peak_vram_bytes)),
            ("ckpt_peak_vram", format!("{}", ckpt.peak_vram_bytes)),
            ("vram_saved_bytes", format!("{}", full.peak_vram_bytes.saturating_sub(ckpt.peak_vram_bytes))),
            ("out_err", format!("{:.6e}", out_err)),
            ("dx_err", format!("{:.6e}", dx_err)),
            ("dw1_err", format!("{:.6e}", dw1_err)),
            ("dw2_err", format!("{:.6e}", dw2_err)),
            ("pass", format!("{}", ckpt.peak_vram_bytes < full.peak_vram_bytes && dx_err < 1e-5)),
        ],
    );

    assert!(ckpt.peak_vram_bytes < full.peak_vram_bytes);
    assert!(out_err < 1e-6, "out_err={}", out_err);
    assert!(dx_err < 1e-5, "dx_err={}", dx_err);
    assert!(dw1_err < 1e-5, "dw1_err={}", dw1_err);
    assert!(dw2_err < 1e-5, "dw2_err={}", dw2_err);
}

#[test]
fn test_t2_repacker_roundtrip() {
    let mut seed = 555u64;
    let (n, k) = (32usize, 256usize);
    let w: Vec<f32> = (0..n * k).map(|_| lcg_f32(&mut seed)).collect();
    let (codes, _sc, kp) = quant_t2(&w, n, k);

    let vk_words = pack_t2(&codes, n, kp);
    let gemm_direct = pack_t2_gemm(&codes, n, kp);
    let gemm_repacked = repack_t2_vk_to_gemm(&vk_words, n, kp);
    let vk_roundtrip = repack_t2_gemm_to_vk(&gemm_repacked, n, kp);

    assert_eq!(gemm_repacked, gemm_direct, "vk->gemm repacker mismatch");
    assert_eq!(vk_roundtrip, vk_words, "gemm->vk roundtrip mismatch");
    log_event(
        "parity_check",
        &[
            ("op", json_str("t2_repacker_vk_gemm")),
            ("shape", json_str(&format!("{}x{}", n, kp))),
            ("bit_exact", "true".to_string()),
            ("pass", "true".to_string()),
        ],
    );
}
