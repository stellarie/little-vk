//! Device-resident AdamW optimizer with global-norm gradient clipping.
//! Zero parameter/gradient host transfers; only tiny partial-sum buffers (~KB) cross to host.

use crate::host::{VkBuf, VkCmd, VkCtx};
use crate::log::log_event;
use crate::ops::{ceil_div, sumsq_groups, AdamWPush, SumSqPush};
use crate::shaders::ShaderLib;

pub const CLIP_EPS: f64 = 1e-6;

pub struct ParamSpec {
    pub name: String,
    pub len: u32,
    pub decay: bool,
}

pub struct DeviceAdamW<'a> {
    ctx: &'a VkCtx,
    specs: Vec<ParamSpec>,
    m: Vec<VkBuf<'a>>,
    v: Vec<VkBuf<'a>>,
    partial: Vec<VkBuf<'a>>,
    groups: Vec<u32>,
    host_partial: VkBuf<'a>,
    total_slots: u32,
    pub t: u64,
    pub weight_decay: f64,
    pub beta1: f64,
    pub beta2: f64,
    pub eps: f64,
    pub state_bytes: u64,
}

impl<'a> DeviceAdamW<'a> {
    pub fn new(
        ctx: &'a VkCtx,
        specs: Vec<ParamSpec>,
        weight_decay: f64,
        beta1: f64,
        beta2: f64,
        eps: f64,
    ) -> Result<Self, String> {
        let mut m = Vec::with_capacity(specs.len());
        let mut v = Vec::with_capacity(specs.len());
        let mut partial = Vec::with_capacity(specs.len());
        let mut groups = Vec::with_capacity(specs.len());
        let mut total_slots = 0u32;
        let mut state_bytes = 0u64;

        for s in &specs {
            let bytes = s.len as u64 * 4;
            m.push(ctx.alloc_zeros(bytes, &format!("adamw.m.{}", s.name))?);
            v.push(ctx.alloc_zeros(bytes, &format!("adamw.v.{}", s.name))?);
            state_bytes += bytes * 2;
            let g = sumsq_groups(s.len);
            groups.push(g);
            partial.push(ctx.alloc(g as u64 * 4, false, &format!("adamw.part.{}", s.name))?);
            total_slots += g;
        }
        let host_partial = ctx.alloc(total_slots as u64 * 4, true, "adamw.host_partial")?;

        log_event(
            "adamw_init",
            &[
                ("n_params", format!("{}", specs.len())),
                ("state_bytes", format!("{}", state_bytes)),
                ("host_partial_bytes", format!("{}", total_slots * 4)),
            ],
        );

        Ok(Self {
            ctx,
            specs,
            m,
            v,
            partial,
            groups,
            host_partial,
            total_slots,
            t: 0,
            weight_decay,
            beta1,
            beta2,
            eps,
            state_bytes,
        })
    }

    pub fn step(
        &mut self,
        shaders: &mut ShaderLib<'a>,
        params: &[&VkBuf<'a>],
        grads: &[&VkBuf<'a>],
        lr: f64,
        clip: f64,
    ) -> Result<f64, String> {
        // 1. Global L2 norm via sumsq -> copy partial sums to host
        let norm_cmd: VkCmd<'a> = self.ctx.cmd()?;
        norm_cmd.begin(false)?;
        {
            let sumsq_pipe = shaders.get("sumsq")?;
            for (i, s) in self.specs.iter().enumerate() {
                let push = SumSqPush { n: s.len };
                norm_cmd.dispatch(sumsq_pipe, &[grads[i], &self.partial[i]], None, Some(&push), self.groups[i], 1, 1)?;
            }
        }
        let mut at = 0u64;
        for i in 0..self.specs.len() {
            let bytes = self.groups[i] as u64 * 4;
            norm_cmd.copy_to_host(&self.partial[i], 0, &self.host_partial, at, bytes)?;
            at += bytes;
        }
        norm_cmd.end()?;
        norm_cmd.submit(true)?;

        let partials: Vec<f32> = self.host_partial.read_vec(0, self.total_slots as usize)?;
        let sum_sq: f64 = partials.iter().map(|&x| x as f64).sum();
        let norm = sum_sq.sqrt();
        if !norm.is_finite() {
            return Err(format!("non-finite gradient norm: {}", norm));
        }

        // 2. AdamW update in-place
        self.t += 1;
        let c1 = 1.0 - self.beta1.powi(self.t as i32);
        let c2 = 1.0 - self.beta2.powi(self.t as i32);
        let scale = (clip / (norm + CLIP_EPS)).min(1.0);

        let upd_cmd = self.ctx.cmd()?;
        upd_cmd.begin(false)?;
        {
            let adamw_pipe = shaders.get("adamw")?;
            for (i, s) in self.specs.iter().enumerate() {
                let wd = if s.decay { self.weight_decay } else { 0.0 };
                let push = AdamWPush {
                    n: s.len,
                    decay: (1.0 - lr * wd) as f32,
                    step: (lr / c1) as f32,
                    scale: scale as f32,
                    b1: self.beta1 as f32,
                    omb1: (1.0 - self.beta1) as f32,
                    b2: self.beta2 as f32,
                    omb2: (1.0 - self.beta2) as f32,
                    c2: c2 as f32,
                    eps: self.eps as f32,
                };
                upd_cmd.dispatch(
                    adamw_pipe,
                    &[params[i], grads[i], &self.m[i], &self.v[i]],
                    None,
                    Some(&push),
                    ceil_div(s.len, 256),
                    1,
                    1,
                )?;
            }
        }
        upd_cmd.end()?;
        upd_cmd.submit(true)?;

        log_event(
            "adamw_step",
            &[
                ("step", format!("{}", self.t)),
                ("grad_norm", format!("{:.6}", norm)),
                ("clip_scale", format!("{:.6}", scale)),
                ("gpu_us", format!("{:.2}", norm_cmd.gpu_us() + upd_cmd.gpu_us())),
            ],
        );
        Ok(norm)
    }
}
