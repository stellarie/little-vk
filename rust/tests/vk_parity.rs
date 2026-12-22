//! Native Rust numerical parity & Vulkan host integration tests with structured logging.

use std::path::PathBuf;

use little_vk::host::VkCtx;
use little_vk::log::{json_str, log_event};
use little_vk::ops::{
    ceil_div, record_attn_mha_bidir_bw, record_attn_mha_bidir_fwd, record_attn_mha_cls_bw,
    record_attn_mha_cls_fwd, record_cosface_kl_fwbw, record_ema_update, record_gemm_bw_dw,
    record_gemm_bw_dx, record_gemm_f32, record_gemm_q8, record_gemm_t2, record_l2norm_bw,
    record_l2norm_fwd, record_q8_ste_quant, record_t2_qat_quant, CosFaceKlPush, GemmBwPush,
    RmsNormPush, SoftmaxCePush, SwiGluPush,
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

fn f32_round_f16(v: f32) -> f32 {
    // IEEE 754 binary32 -> binary16 round-to-nearest-even -> binary32
    let bits = v.to_bits();
    let sign = (bits >> 16) & 0x8000;
    let exp = ((bits >> 23) & 0xff) as i32 - 127 + 15;
    let frac = bits & 0x007f_ffff;
    let h: u16 = if exp <= 0 {
        if exp < -10 {
            sign as u16
        } else {
            let m = (frac | 0x0080_0000) >> (1 - exp);
            let round = (m & 0x1fff) > 0x1000 || ((m & 0x1fff) == 0x1000 && ((m >> 13) & 1) != 0);
            (sign | ((m >> 13) + round as u32)) as u16
        }
    } else if exp >= 31 {
        (sign | 0x7c00) as u16
    } else {
        let round = (frac & 0x1fff) > 0x1000 || ((frac & 0x1fff) == 0x1000 && ((frac >> 13) & 1) != 0);
        let h_val = (exp as u32) << 10 | (frac >> 13);
        (sign | (h_val + round as u32)) as u16
    };
    f16_to_f32(h)
}

#[test]
fn test_l2norm_parity() {
    let ctx = VkCtx::new(-1, 0, true).expect("vkh_create failed");
    let mut shaders = ShaderLib::load(&ctx, &repo_root()).unwrap();
    let mut seed = 101u64;
    let (n, d) = (16usize, 192usize);
    let eps = 1e-12f32;
    let mut x: Vec<f32> = (0..n * d).map(|_| lcg_f32(&mut seed)).collect();
    // Make row 0 all zeros to verify eps clamping.
    for j in 0..d {
        x[j] = 0.0;
    }
    let g_norm: Vec<f32> = (0..n * d).map(|_| lcg_f32(&mut seed)).collect();

    let x_buf = ctx.alloc_slice(&x, "test.l2_x").unwrap();
    let x_norm_buf = ctx.alloc_zeros((n * d * 4) as u64, "test.l2_xnorm").unwrap();
    let inv_norm_buf = ctx.alloc_zeros((n * 4) as u64, "test.l2_inv").unwrap();
    let g_norm_buf = ctx.alloc_slice(&g_norm, "test.l2_gnorm").unwrap();
    let d_x_buf = ctx.alloc_zeros((n * d * 4) as u64, "test.l2_dx").unwrap();

    let cmd = ctx.cmd().unwrap();
    cmd.begin(false).unwrap();
    record_l2norm_fwd(&cmd, &mut shaders, &x_buf, &x_norm_buf, &inv_norm_buf, n as u32, d as u32, eps).unwrap();
    cmd.barrier().unwrap();
    record_l2norm_bw(&cmd, &mut shaders, &g_norm_buf, &x_norm_buf, &inv_norm_buf, &d_x_buf, n as u32, d as u32).unwrap();
    cmd.end().unwrap();
    cmd.submit(true).unwrap();

    let got_xnorm: Vec<f32> = x_norm_buf.read_vec(0, n * d).unwrap();
    let got_inv: Vec<f32> = inv_norm_buf.read_vec(0, n).unwrap();
    let got_dx: Vec<f32> = d_x_buf.read_vec(0, n * d).unwrap();

    let mut exp_xnorm = vec![0.0f32; n * d];
    let mut exp_inv = vec![0.0f32; n];
    let mut exp_dx = vec![0.0f32; n * d];
    for r in 0..n {
        let ss: f64 = (0..d).map(|j| (x[r * d + j] as f64).powi(2)).sum();
        let inv_n = 1.0 / ss.sqrt().max(eps as f64);
        exp_inv[r] = inv_n as f32;
        let mut dot_gx = 0.0f64;
        for j in 0..d {
            let xn = x[r * d + j] as f64 * inv_n;
            exp_xnorm[r * d + j] = xn as f32;
            dot_gx += g_norm[r * d + j] as f64 * xn;
        }
        for j in 0..d {
            exp_dx[r * d + j] = (inv_n * (g_norm[r * d + j] as f64 - dot_gx * exp_xnorm[r * d + j] as f64)) as f32;
        }
    }

    let xn_err = max_abs_err(&got_xnorm, &exp_xnorm);
    let inv_err = max_abs_err(&got_inv[1..], &exp_inv[1..]);
    let inv0_rel = (got_inv[0] - exp_inv[0]).abs() / exp_inv[0].abs();
    let dx_err_nz = max_abs_err(&got_dx[d..], &exp_dx[d..]);
    let dx0_rel = got_dx[..d]
        .iter()
        .zip(exp_dx[..d].iter())
        .map(|(a, b)| (a - b).abs() / b.abs().max(1.0))
        .fold(0.0f32, f32::max);
    assert!(xn_err < 1e-5, "l2norm_fwd x_norm err={}", xn_err);
    assert!(inv_err < 1e-5, "l2norm_fwd inv_norm err={}", inv_err);
    assert!(inv0_rel < 1e-5, "l2norm_fwd zero-row inv_norm rel_err={}", inv0_rel);
    assert!(dx_err_nz < 1e-5, "l2norm_bw d_x err={}", dx_err_nz);
    assert!(dx0_rel < 1e-5, "l2norm_bw zero-row d_x rel_err={}", dx0_rel);
}

#[test]
fn test_cosface_kl_parity() {
    let ctx = VkCtx::new(-1, 0, true).expect("vkh_create failed");
    let mut shaders = ShaderLib::load(&ctx, &repo_root()).unwrap();
    let mut seed = 202u64;
    let (b, c) = (8usize, 300usize);
    let total_batch = 16u32;
    let cos_sim: Vec<f32> = (0..b * c).map(|_| lcg_f32(&mut seed)).collect();
    let teacher_logits: Vec<f32> = (0..b * c).map(|_| lcg_f32(&mut seed) * 10.0).collect();
    let labels: Vec<u32> = (0..b).map(|i| ((i * 37 + 11) % c) as u32).collect();
    let use_kl: Vec<u32> = (0..b).map(|i| (i % 2) as u32).collect();

    let cs_buf = ctx.alloc_slice(&cos_sim, "test.cf_cs").unwrap();
    let tl_buf = ctx.alloc_slice(&teacher_logits, "test.cf_tl").unwrap();
    let lb_buf = ctx.alloc_slice(&labels, "test.cf_lb").unwrap();
    let uk_buf = ctx.alloc_slice(&use_kl, "test.cf_uk").unwrap();
    let dcos_buf = ctx.alloc_zeros((b * c * 4) as u64, "test.cf_dcos").unwrap();
    let loss_buf = ctx.alloc_zeros((b * 4) as u64, "test.cf_loss").unwrap();

    for &(kl_alpha, smooth) in &[(0.0f32, 0.0f32), (0.35f32, 0.1f32)] {
        let push = CosFaceKlPush {
            b: b as u32,
            c: c as u32,
            total_batch,
            s: 24.0,
            margin: 0.25,
            smooth,
            kl_alpha,
            kl_temp: 2.0,
        };
        let cmd = ctx.cmd().unwrap();
        cmd.begin(false).unwrap();
        record_cosface_kl_fwbw(&cmd, &mut shaders, &cs_buf, &tl_buf, &lb_buf, &uk_buf, &dcos_buf, &loss_buf, push).unwrap();
        cmd.end().unwrap();
        cmd.submit(true).unwrap();

        let got_dcos: Vec<f32> = dcos_buf.read_vec(0, b * c).unwrap();
        let got_loss: Vec<f32> = loss_buf.read_vec(0, b).unwrap();

        let mut exp_dcos = vec![0.0f32; b * c];
        let mut exp_loss = vec![0.0f32; b];
        for i in 0..b {
            let lbl = labels[i] as usize;
            let do_kl = use_kl[i] != 0 && kl_alpha > 0.0;
            let ce_w = if do_kl { 1.0 - kl_alpha as f64 } else { 1.0 };
            let logits_ce: Vec<f64> = (0..c)
                .map(|j| push.s as f64 * (cos_sim[i * c + j] as f64 - if j == lbl { push.margin as f64 } else { 0.0 }))
                .collect();
            let mx_ce = logits_ce.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
            let lse_ce = mx_ce + logits_ce.iter().map(|&v| (v - mx_ce).exp()).sum::<f64>().ln();

            let mut loss_ce = 0.0f64;
            for j in 0..c {
                let tgt = if j == lbl {
                    1.0 - smooth as f64 + smooth as f64 / c as f64
                } else {
                    smooth as f64 / c as f64
                };
                let log_p = logits_ce[j] - lse_ce;
                let p = log_p.exp();
                loss_ce += -ce_w * tgt * log_p;
                exp_dcos[i * c + j] = ((p - tgt) * (ce_w * push.s as f64 / total_batch as f64)) as f32;
            }

            let mut loss_kl = 0.0f64;
            if do_kl {
                let inv_t = 1.0 / push.kl_temp as f64;
                let lt: Vec<f64> = (0..c).map(|j| teacher_logits[i * c + j] as f64 * inv_t).collect();
                let ls: Vec<f64> = (0..c).map(|j| push.s as f64 * cos_sim[i * c + j] as f64 * inv_t).collect();
                let mx_t = lt.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
                let mx_s = ls.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
                let lse_t = mx_t + lt.iter().map(|&v| (v - mx_t).exp()).sum::<f64>().ln();
                let lse_s = mx_s + ls.iter().map(|&v| (v - mx_s).exp()).sum::<f64>().ln();
                for j in 0..c {
                    let log_pt = lt[j] - lse_t;
                    let pt = log_pt.exp();
                    let log_ps = ls[j] - lse_s;
                    let ps = log_ps.exp();
                    loss_kl += kl_alpha as f64 * (push.kl_temp as f64).powi(2) * pt * (log_pt - log_ps);
                    exp_dcos[i * c + j] += ((ps - pt) * (kl_alpha as f64 * push.kl_temp as f64 * push.s as f64 / total_batch as f64)) as f32;
                }
            }
            exp_loss[i] = (loss_ce + loss_kl) as f32;
        }

        let loss_err = max_abs_err(&got_loss, &exp_loss);
        let dcos_err = max_abs_err(&got_dcos, &exp_dcos);
        assert!(loss_err < 1e-4, "cosface_kl (alpha={}) loss err={}", kl_alpha, loss_err);
        assert!(dcos_err < 1e-5, "cosface_kl (alpha={}) d_cos err={}", kl_alpha, dcos_err);
    }
}

fn f32_trunc_f16(v: f32) -> f32 {
    let bits = v.to_bits();
    let sign = (bits >> 16) & 0x8000;
    let exp = ((bits >> 23) & 0xff) as i32 - 127 + 15;
    let frac = bits & 0x007f_ffff;
    let h: u16 = if exp <= 0 {
        if exp < -10 {
            sign as u16
        } else {
            let m = (frac | 0x0080_0000) >> (1 - exp);
            (sign | (m >> 13)) as u16
        }
    } else if exp >= 31 {
        (sign | 0x7c00) as u16
    } else {
        (sign | ((exp as u32) << 10) | (frac >> 13)) as u16
    };
    f16_to_f32(h)
}

#[test]
fn test_q8_ste_quant_parity() {
    let ctx = VkCtx::new(-1, 0, true).expect("vkh_create failed");
    let mut shaders = ShaderLib::load(&ctx, &repo_root()).unwrap();
    let mut seed = 303u64;
    let (rows, cols) = (8usize, 150usize);
    let mut w: Vec<f32> = (0..rows * cols).map(|_| lcg_f32(&mut seed)).collect();
    // Zero out block 1 of row 0 to test zero-block handling.
    for c in 64..128 {
        w[c] = 0.0;
    }

    let w_buf = ctx.alloc_slice(&w, "test.q8_w").unwrap();
    let wq_buf = ctx.alloc_zeros((rows * cols * 4) as u64, "test.q8_wq").unwrap();

    let cmd = ctx.cmd().unwrap();
    cmd.begin(false).unwrap();
    record_q8_ste_quant(&cmd, &mut shaders, &w_buf, &wq_buf, rows as u32, cols as u32).unwrap();
    cmd.end().unwrap();
    cmd.submit(true).unwrap();

    let got: Vec<f32> = wq_buf.read_vec(0, rows * cols).unwrap();
    let nb = (cols + 63) / 64;
    for r in 0..rows {
        for blk in 0..nb {
            let c0 = blk * 64;
            let c1 = (c0 + 64).min(cols);
            let mut amax = 0.0f32;
            for c in c0..c1 {
                amax = amax.max(w[r * cols + c].abs());
            }
            let sc_rte = f32_round_f16(amax / 127.0);
            let sc_rtz = f32_trunc_f16(amax / 127.0);
            let eval_blk = |scale: f32| -> f32 {
                let mut max_d = 0.0f32;
                for c in c0..c1 {
                    let idx = r * cols + c;
                    let exp = if scale == 0.0 {
                        0.0
                    } else {
                        (w[idx] / scale).round_ties_even().clamp(-127.0, 127.0) * scale
                    };
                    max_d = max_d.max((got[idx] - exp).abs());
                }
                max_d
            };
            let err = eval_blk(sc_rte).min(eval_blk(sc_rtz));
            assert!(err < 1e-6, "q8_ste_quant mismatch at row={} blk={}: err={}", r, blk, err);
        }
    }
}

#[test]
fn test_ema_update_parity() {
    let ctx = VkCtx::new(-1, 0, true).expect("vkh_create failed");
    let mut shaders = ShaderLib::load(&ctx, &repo_root()).unwrap();
    let mut seed = 404u64;
    let n = 1029usize;
    let decay = 0.995f32;
    let shadow: Vec<f32> = (0..n).map(|_| lcg_f32(&mut seed)).collect();
    let param: Vec<f32> = (0..n).map(|_| lcg_f32(&mut seed)).collect();

    let shadow_buf = ctx.alloc_slice(&shadow, "test.ema_shadow").unwrap();
    let param_buf = ctx.alloc_slice(&param, "test.ema_param").unwrap();

    let cmd = ctx.cmd().unwrap();
    cmd.begin(false).unwrap();
    record_ema_update(&cmd, &mut shaders, &shadow_buf, &param_buf, n as u32, decay).unwrap();
    cmd.end().unwrap();
    cmd.submit(true).unwrap();

    let got: Vec<f32> = shadow_buf.read_vec(0, n).unwrap();
    let expected: Vec<f32> = shadow
        .iter()
        .zip(param.iter())
        .map(|(&s, &p)| decay * s + (1.0 - decay) * p)
        .collect();
    let err = max_abs_err(&got, &expected);
    assert!(err < 1e-6, "ema_update max_abs_err={}", err);
}

#[test]
fn test_attn_mha_bidir_parity() {
    let ctx = VkCtx::new(-1, 0, true).expect("vkh_create failed");
    let mut shaders = ShaderLib::load(&ctx, &repo_root()).unwrap();
    let mut seed = 505u64;
    let (b, s, h, d) = (8usize, 17usize, 6usize, 32usize);
    let scale = 1.0f32 / (d as f32).sqrt();
    let bshd = b * s * h * d;
    let bhss = b * h * s * s;

    let q: Vec<f32> = (0..bshd).map(|_| lcg_f32(&mut seed)).collect();
    let k: Vec<f32> = (0..bshd).map(|_| lcg_f32(&mut seed)).collect();
    let v: Vec<f32> = (0..bshd).map(|_| lcg_f32(&mut seed)).collect();
    let d_o: Vec<f32> = (0..bshd).map(|_| lcg_f32(&mut seed)).collect();

    let q_buf = ctx.alloc_slice(&q, "test.att_q").unwrap();
    let k_buf = ctx.alloc_slice(&k, "test.att_k").unwrap();
    let v_buf = ctx.alloc_slice(&v, "test.att_v").unwrap();
    let o_buf = ctx.alloc_zeros((bshd * 4) as u64, "test.att_o").unwrap();
    let p_buf = ctx.alloc_zeros((bhss * 4) as u64, "test.att_p").unwrap();
    let do_buf = ctx.alloc_slice(&d_o, "test.att_do").unwrap();
    let dq_buf = ctx.alloc_zeros((bshd * 4) as u64, "test.att_dq").unwrap();
    let dk_buf = ctx.alloc_zeros((bshd * 4) as u64, "test.att_dk").unwrap();
    let dv_buf = ctx.alloc_zeros((bshd * 4) as u64, "test.att_dv").unwrap();

    let cmd = ctx.cmd().unwrap();
    cmd.begin(false).unwrap();
    record_attn_mha_bidir_fwd(&cmd, &mut shaders, &q_buf, &k_buf, &v_buf, &o_buf, &p_buf, b as u32, s as u32, h as u32, d as u32, scale).unwrap();
    cmd.barrier().unwrap();
    record_attn_mha_bidir_bw(&cmd, &mut shaders, &q_buf, &k_buf, &v_buf, &p_buf, &do_buf, &dq_buf, &dk_buf, &dv_buf, b as u32, s as u32, h as u32, d as u32, scale).unwrap();
    cmd.end().unwrap();
    cmd.submit(true).unwrap();

    let got_o: Vec<f32> = o_buf.read_vec(0, bshd).unwrap();
    let got_p: Vec<f32> = p_buf.read_vec(0, bhss).unwrap();
    let got_dq: Vec<f32> = dq_buf.read_vec(0, bshd).unwrap();
    let got_dk: Vec<f32> = dk_buf.read_vec(0, bshd).unwrap();
    let got_dv: Vec<f32> = dv_buf.read_vec(0, bshd).unwrap();

    let idx = |bi: usize, si: usize, hi: usize, di: usize| ((bi * s + si) * h + hi) * d + di;
    let mut exp_o = vec![0.0f32; bshd];
    let mut exp_p = vec![0.0f32; bhss];
    let mut exp_dq = vec![0.0f32; bshd];
    let mut exp_dk = vec![0.0f32; bshd];
    let mut exp_dv = vec![0.0f32; bshd];

    for bi in 0..b {
        for hi in 0..h {
            let mut p_mat = vec![0.0f64; s * s];
            for qi in 0..s {
                let mut scores = vec![0.0f64; s];
                let mut mx = f64::NEG_INFINITY;
                for ki in 0..s {
                    let mut dot = 0.0f64;
                    for di in 0..d {
                        dot += q[idx(bi, qi, hi, di)] as f64 * k[idx(bi, ki, hi, di)] as f64;
                    }
                    scores[ki] = dot * scale as f64;
                    mx = mx.max(scores[ki]);
                }
                let se: f64 = scores.iter().map(|&sc| (sc - mx).exp()).sum();
                for ki in 0..s {
                    let pv = (scores[ki] - mx).exp() / se;
                    p_mat[qi * s + ki] = pv;
                    exp_p[((bi * h + hi) * s + qi) * s + ki] = pv as f32;
                }
                for di in 0..d {
                    let mut acc = 0.0f64;
                    for ki in 0..s {
                        acc += p_mat[qi * s + ki] * v[idx(bi, ki, hi, di)] as f64;
                    }
                    exp_o[idx(bi, qi, hi, di)] = acc as f32;
                }
            }
            let mut ds_mat = vec![0.0f64; s * s];
            for qi in 0..s {
                let mut dp = vec![0.0f64; s];
                let mut dot_p_dp = 0.0f64;
                for ki in 0..s {
                    let mut acc = 0.0f64;
                    for di in 0..d {
                        acc += d_o[idx(bi, qi, hi, di)] as f64 * v[idx(bi, ki, hi, di)] as f64;
                    }
                    dp[ki] = acc;
                    dot_p_dp += p_mat[qi * s + ki] * acc;
                }
                for ki in 0..s {
                    ds_mat[qi * s + ki] = p_mat[qi * s + ki] * (dp[ki] - dot_p_dp) * scale as f64;
                }
                for di in 0..d {
                    let mut acc = 0.0f64;
                    for ki in 0..s {
                        acc += ds_mat[qi * s + ki] * k[idx(bi, ki, hi, di)] as f64;
                    }
                    exp_dq[idx(bi, qi, hi, di)] = acc as f32;
                }
            }
            for ki in 0..s {
                for di in 0..d {
                    let mut dk = 0.0f64;
                    let mut dv = 0.0f64;
                    for qi in 0..s {
                        dk += ds_mat[qi * s + ki] * q[idx(bi, qi, hi, di)] as f64;
                        dv += p_mat[qi * s + ki] * d_o[idx(bi, qi, hi, di)] as f64;
                    }
                    exp_dk[idx(bi, ki, hi, di)] = dk as f32;
                    exp_dv[idx(bi, ki, hi, di)] = dv as f32;
                }
            }
        }
    }

    assert!(max_abs_err(&got_o, &exp_o) < 1e-5, "bidir_fwd O err={}", max_abs_err(&got_o, &exp_o));
    assert!(max_abs_err(&got_p, &exp_p) < 1e-5, "bidir_fwd P err={}", max_abs_err(&got_p, &exp_p));
    assert!(max_abs_err(&got_dq, &exp_dq) < 1e-5, "bidir_bw dQ err={}", max_abs_err(&got_dq, &exp_dq));
    assert!(max_abs_err(&got_dk, &exp_dk) < 1e-5, "bidir_bw dK err={}", max_abs_err(&got_dk, &exp_dk));
    assert!(max_abs_err(&got_dv, &exp_dv) < 1e-5, "bidir_bw dV err={}", max_abs_err(&got_dv, &exp_dv));
}

#[test]
fn test_attn_mha_cls_parity() {
    let ctx = VkCtx::new(-1, 0, true).expect("vkh_create failed");
    let mut shaders = ShaderLib::load(&ctx, &repo_root()).unwrap();
    let mut seed = 606u64;
    let (b, s, h, d) = (8usize, 17usize, 6usize, 32usize);
    let scale = 1.0f32 / (d as f32).sqrt();
    let bhd = b * h * d;
    let bshd = b * s * h * d;
    let bhs = b * h * s;

    let q_cls: Vec<f32> = (0..bhd).map(|_| lcg_f32(&mut seed)).collect();
    let k: Vec<f32> = (0..bshd).map(|_| lcg_f32(&mut seed)).collect();
    let v: Vec<f32> = (0..bshd).map(|_| lcg_f32(&mut seed)).collect();
    let d_o_cls: Vec<f32> = (0..bhd).map(|_| lcg_f32(&mut seed)).collect();

    let qc_buf = ctx.alloc_slice(&q_cls, "test.cls_q").unwrap();
    let k_buf = ctx.alloc_slice(&k, "test.cls_k").unwrap();
    let v_buf = ctx.alloc_slice(&v, "test.cls_v").unwrap();
    let oc_buf = ctx.alloc_zeros((bhd * 4) as u64, "test.cls_o").unwrap();
    let pc_buf = ctx.alloc_zeros((bhs * 4) as u64, "test.cls_p").unwrap();
    let doc_buf = ctx.alloc_slice(&d_o_cls, "test.cls_do").unwrap();
    let dqc_buf = ctx.alloc_zeros((bhd * 4) as u64, "test.cls_dq").unwrap();
    let dk_buf = ctx.alloc_zeros((bshd * 4) as u64, "test.cls_dk").unwrap();
    let dv_buf = ctx.alloc_zeros((bshd * 4) as u64, "test.cls_dv").unwrap();

    let cmd = ctx.cmd().unwrap();
    cmd.begin(false).unwrap();
    record_attn_mha_cls_fwd(&cmd, &mut shaders, &qc_buf, &k_buf, &v_buf, &oc_buf, &pc_buf, b as u32, s as u32, h as u32, d as u32, scale).unwrap();
    cmd.barrier().unwrap();
    record_attn_mha_cls_bw(&cmd, &mut shaders, &qc_buf, &k_buf, &v_buf, &pc_buf, &doc_buf, &dqc_buf, &dk_buf, &dv_buf, b as u32, s as u32, h as u32, d as u32, scale).unwrap();
    cmd.end().unwrap();
    cmd.submit(true).unwrap();

    let got_o: Vec<f32> = oc_buf.read_vec(0, bhd).unwrap();
    let got_p: Vec<f32> = pc_buf.read_vec(0, bhs).unwrap();
    let got_dq: Vec<f32> = dqc_buf.read_vec(0, bhd).unwrap();
    let got_dk: Vec<f32> = dk_buf.read_vec(0, bshd).unwrap();
    let got_dv: Vec<f32> = dv_buf.read_vec(0, bshd).unwrap();

    let idx = |bi: usize, si: usize, hi: usize, di: usize| ((bi * s + si) * h + hi) * d + di;
    let idxc = |bi: usize, hi: usize, di: usize| (bi * h + hi) * d + di;
    let mut exp_o = vec![0.0f32; bhd];
    let mut exp_p = vec![0.0f32; bhs];
    let mut exp_dq = vec![0.0f32; bhd];
    let mut exp_dk = vec![0.0f32; bshd];
    let mut exp_dv = vec![0.0f32; bshd];

    for bi in 0..b {
        for hi in 0..h {
            let mut scores = vec![0.0f64; s];
            let mut mx = f64::NEG_INFINITY;
            for ki in 0..s {
                let mut dot = 0.0f64;
                for di in 0..d {
                    dot += q_cls[idxc(bi, hi, di)] as f64 * k[idx(bi, ki, hi, di)] as f64;
                }
                scores[ki] = dot * scale as f64;
                mx = mx.max(scores[ki]);
            }
            let se: f64 = scores.iter().map(|&sc| (sc - mx).exp()).sum();
            let mut pv = vec![0.0f64; s];
            for ki in 0..s {
                pv[ki] = (scores[ki] - mx).exp() / se;
                exp_p[(bi * h + hi) * s + ki] = pv[ki] as f32;
            }
            for di in 0..d {
                let mut acc = 0.0f64;
                for ki in 0..s {
                    acc += pv[ki] * v[idx(bi, ki, hi, di)] as f64;
                }
                exp_o[idxc(bi, hi, di)] = acc as f32;
            }
            let mut dp = vec![0.0f64; s];
            let mut dot_p_dp = 0.0f64;
            for ki in 0..s {
                let mut acc = 0.0f64;
                for di in 0..d {
                    acc += d_o_cls[idxc(bi, hi, di)] as f64 * v[idx(bi, ki, hi, di)] as f64;
                }
                dp[ki] = acc;
                dot_p_dp += pv[ki] * acc;
            }
            let mut ds = vec![0.0f64; s];
            for ki in 0..s {
                ds[ki] = pv[ki] * (dp[ki] - dot_p_dp) * scale as f64;
            }
            for di in 0..d {
                let mut dq = 0.0f64;
                for ki in 0..s {
                    dq += ds[ki] * k[idx(bi, ki, hi, di)] as f64;
                }
                exp_dq[idxc(bi, hi, di)] = dq as f32;
            }
            for ki in 0..s {
                for di in 0..d {
                    exp_dk[idx(bi, ki, hi, di)] = (ds[ki] * q_cls[idxc(bi, hi, di)] as f64) as f32;
                    exp_dv[idx(bi, ki, hi, di)] = (pv[ki] * d_o_cls[idxc(bi, hi, di)] as f64) as f32;
                }
            }
        }
    }

    assert!(max_abs_err(&got_o, &exp_o) < 1e-5, "cls_fwd O err={}", max_abs_err(&got_o, &exp_o));
    assert!(max_abs_err(&got_p, &exp_p) < 1e-5, "cls_fwd P err={}", max_abs_err(&got_p, &exp_p));
    assert!(max_abs_err(&got_dq, &exp_dq) < 1e-5, "cls_bw dQ err={}", max_abs_err(&got_dq, &exp_dq));
    assert!(max_abs_err(&got_dk, &exp_dk) < 1e-5, "cls_bw dK err={}", max_abs_err(&got_dk, &exp_dk));
    assert!(max_abs_err(&got_dv, &exp_dv) < 1e-5, "cls_bw dV err={}", max_abs_err(&got_dv, &exp_dv));
}
