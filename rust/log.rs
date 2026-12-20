//! Structured JSON-lines logging for automated benchmark and parity loops.

use std::sync::atomic::{AtomicBool, Ordering};

static VERBOSE: AtomicBool = AtomicBool::new(true);

pub fn set_verbose(v: bool) {
    VERBOSE.store(v, Ordering::Relaxed);
}

pub fn log_event(event: &str, fields: &[(&str, String)]) {
    if !VERBOSE.load(Ordering::Relaxed) {
        return;
    }
    let mut out = String::with_capacity(256);
    out.push_str("{\"event\":\"");
    out.push_str(event);
    out.push('"');
    for (k, v) in fields {
        out.push_str(",\"");
        out.push_str(k);
        out.push_str("\":");
        out.push_str(v);
    }
    out.push('}');
    eprintln!("[little-vk] {}", out);
}

pub fn json_str(s: &str) -> String {
    let escaped = s.replace('\\', "\\\\").replace('"', "\\\"");
    format!("\"{}\"", escaped)
}
