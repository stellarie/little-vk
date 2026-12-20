//! Native Rust numerical parity & Vulkan host integration tests with structured logging.

use std::path::PathBuf;

use little_vk::host::VkCtx;
use little_vk::log::{json_str, log_event};
use little_vk::ops::{
    ceil_div, record_gemm_f32, record_gemm_q8, record_gemm_t2, GemmBwPush, RmsNormPush,
    SoftmaxCePush, SwiGluPush,
};
use little_vk::optim::{DeviceAdamW, ParamSpec, CLIP_EPS};
use little_vk::pack::{pack_t2, quant_act, quant_q8, quant_t2, ref_gemm, ref_q8, ref_t2};
use little_vk::shaders::ShaderLib;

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
