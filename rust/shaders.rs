//! Shader variant registry (`shaders/variants.txt`) and SPIR-V pipeline loader.

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};

use crate::host::{VkCtx, VkPipe};
use crate::log::{json_str, log_event};

#[derive(Debug, Clone)]
pub struct VariantSpec {
    pub name: String,
    pub source: String,
    pub n_bufs: i32,
    pub push_bytes: i32,
    pub defines: String,
}

pub struct ShaderLib<'a> {
    ctx: &'a VkCtx,
    spv_dir: PathBuf,
    specs: HashMap<String, VariantSpec>,
    pipes: HashMap<String, VkPipe<'a>>,
}

impl<'a> ShaderLib<'a> {
    pub fn load(ctx: &'a VkCtx, repo_root: &Path) -> Result<Self, String> {
        let variants_path = repo_root.join("shaders").join("variants.txt");
        let spv_dir = repo_root.join("build").join("shaders");
        let text = fs::read_to_string(&variants_path)
            .map_err(|e| format!("failed to read {}: {}", variants_path.display(), e))?;
        let mut specs = HashMap::new();
        for line in text.lines() {
            let line = line.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            let parts: Vec<&str> = line.split('|').collect();
            if parts.len() < 4 {
                continue;
            }
            let name = parts[0].trim().to_string();
            let source = parts[1].trim().to_string();
            let n_bufs: i32 = parts[2].trim().parse().map_err(|e| format!("bad n_bufs for {}: {}", name, e))?;
            let push_bytes: i32 = parts[3].trim().parse().map_err(|e| format!("bad push_bytes for {}: {}", name, e))?;
            let defines = parts.get(4).map(|s| s.trim().to_string()).unwrap_or_default();
            specs.insert(
                name.clone(),
                VariantSpec { name, source, n_bufs, push_bytes, defines },
            );
        }
        log_event(
            "shader_registry_loaded",
            &[
                ("variants", format!("{}", specs.len())),
                ("spv_dir", json_str(&spv_dir.display().to_string())),
            ],
        );
        Ok(Self {
            ctx,
            spv_dir,
            specs,
            pipes: HashMap::new(),
        })
    }

    pub fn get(&mut self, name: &str) -> Result<&VkPipe<'a>, String> {
        if !self.pipes.contains_key(name) {
            let spec = self
                .specs
                .get(name)
                .ok_or_else(|| format!("unknown shader variant: {}", name))?
                .clone();
            let spv_path = self.spv_dir.join(format!("{}.spv", name));
            let spv = fs::read(&spv_path)
                .map_err(|e| format!("failed to read SPIR-V {}: {}", spv_path.display(), e))?;
            let pipe = self.ctx.pipe(&spv, spec.n_bufs, spec.push_bytes, 0)?;
            log_event(
                "shader_load",
                &[
                    ("name", json_str(name)),
                    ("spv_bytes", format!("{}", spv.len())),
                    ("n_bufs", format!("{}", spec.n_bufs)),
                    ("push_bytes", format!("{}", spec.push_bytes)),
                ],
            );
            self.pipes.insert(name.to_string(), pipe);
        }
        Ok(self.pipes.get(name).unwrap())
    }
}
