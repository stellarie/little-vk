//! Weight formats (q8, t2 ternary), activation quantizer, and FP64 references.

pub const Q8_BLOCK: usize = 32;
pub const T2_BLOCK: usize = 128;

pub fn pad_to(k: usize, m: usize) -> usize {
    ((k + m - 1) / m) * m
}

/// IEEE 754 float32 -> float16 (round-to-nearest-even).
pub fn f32_to_f16(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let frac = bits & 0x007f_ffff;
    if exp == 255 {
        return sign | 0x7c00 | if frac != 0 { 0x0200 } else { 0 };
    }
    let new_exp = exp - 127 + 15;
    if new_exp >= 31 {
        return sign | 0x7c00;
    }
    if new_exp <= 0 {
        if new_exp < -10 {
            return sign;
        }
        let mant = frac | 0x0080_0000;
        let shift = (14 - new_exp) as u32;
        let round_bit = 1u32 << (shift - 1);
        let mut h = mant >> shift;
        if (mant & (round_bit - 1)) != 0 || (h & 1) != 0 {
            if (mant & round_bit) != 0 {
                h += 1;
            }
        }
        return sign | (h as u16);
    }
    let mut h = ((new_exp as u32) << 10) | (frac >> 13);
    let rem = frac & 0x1fff;
    if rem > 0x1000 || (rem == 0x1000 && (h & 1) != 0) {
        h += 1;
    }
    sign | (h as u16)
}

/// IEEE 754 float16 -> float32.
pub fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h as u32) & 0x8000) << 16;
    let exp = ((h >> 10) & 0x1f) as u32;
    let frac = (h & 0x03ff) as u32;
    let bits = if exp == 0 {
        if frac == 0 {
            sign
        } else {
            let mut f = frac;
            let mut e = 127 - 14;
            while (f & 0x0400) == 0 {
                f <<= 1;
                e -= 1;
            }
            f &= 0x03ff;
            sign | (e << 23) | (f << 13)
        }
    } else if exp == 31 {
        sign | 0x7f80_0000 | (frac << 13)
    } else {
        sign | ((exp + 127 - 15) << 23) | (frac << 13)
    };
    f32::from_bits(bits)
}

/// Quantize W[N, K] fp32 -> (q int8 [N, Kp], scales fp16 [N, Kp/32]).
pub fn quant_q8(w: &[f32], n: usize, k: usize) -> (Vec<i8>, Vec<u16>, usize) {
    let kp = pad_to(k, Q8_BLOCK);
    let nb = kp / Q8_BLOCK;
    let mut q = vec![0i8; n * kp];
    let mut sc = vec![0u16; n * nb];
    for r in 0..n {
        for b in 0..nb {
            let mut amax = 0.0f32;
            for j in 0..Q8_BLOCK {
                let col = b * Q8_BLOCK + j;
                let v = if col < k { w[r * k + col] } else { 0.0 };
                amax = amax.max(v.abs());
            }
            let s16 = f32_to_f16(amax / 127.0);
            let sf = f16_to_f32(s16);
            sc[r * nb + b] = s16;
            let safe = if sf > 0.0 { sf } else { 1.0 };
            for j in 0..Q8_BLOCK {
                let col = b * Q8_BLOCK + j;
                let v = if col < k { w[r * k + col] } else { 0.0 };
                let qi = (v / safe).round().clamp(-127.0, 127.0) as i8;
                q[r * kp + col] = qi;
            }
        }
    }
    (q, sc, kp)
}

/// Quantize W[N, K] fp32 -> (codes u8 [N, Kp] in {0,1,2}, scales fp16 [N, Kp/128]).
pub fn quant_t2(w: &[f32], n: usize, k: usize) -> (Vec<u8>, Vec<u16>, usize) {
    let kp = pad_to(k, T2_BLOCK);
    let nb = kp / T2_BLOCK;
    let mut codes = vec![1u8; n * kp];
    let mut sc = vec![0u16; n * nb];
    for r in 0..n {
        for b in 0..nb {
            let start = b * T2_BLOCK;
            let valid = k.saturating_sub(start).min(T2_BLOCK).max(1);
            let mut asum = 0.0f32;
            for j in 0..valid {
                asum += w[r * k + start + j].abs();
            }
            let s16 = f32_to_f16(asum / valid as f32);
            let sf = f16_to_f32(s16);
            sc[r * nb + b] = s16;
            let safe = if sf > 0.0 { sf } else { 1.0 };
            for j in 0..valid {
                let v = w[r * k + start + j];
                let t = (v / safe).round_ties_even().clamp(-1.0, 1.0) as i8;
                codes[r * kp + start + j] = (t + 1) as u8;
            }
        }
    }
    (codes, sc, kp)
}

/// Pack t2 codes [N, Kp] -> u32 [N, Kp/16] matching `gemm_t2.comp` dotPacked4x8 layout:
/// value `16*w + 4*p + b` sits at bits `8*b + 2*p`.
pub fn pack_t2(codes: &[u8], n: usize, kp: usize) -> Vec<u32> {
    let nw = kp / 16;
    let mut words = vec![0u32; n * nw];
    for r in 0..n {
        for w in 0..nw {
            let mut word = 0u32;
            let base = r * kp + w * 16;
            for p in 0..4 {
                for b in 0..4 {
                    let c = codes[base + 4 * p + b] as u32;
                    word |= c << (8 * b + 2 * p);
                }
            }
            words[r * nw + w] = word;
        }
    }
    words
}

/// Pack t2 codes [N, Kp] -> u8 [N, Kp/4] matching `little-gemm` (`gemm/src/t2.c`) AVX2 layout:
/// inside each 128-value block (32 bytes), value `j + 32*s` sits in byte `j`, shift `2*s`.
pub fn pack_t2_gemm(codes: &[u8], n: usize, kp: usize) -> Vec<u8> {
    let nb = kp / T2_BLOCK;
    let mut out = vec![0u8; n * nb * 32];
    for r in 0..n {
        for blk in 0..nb {
            let cbase = r * kp + blk * T2_BLOCK;
            let obase = (r * nb + blk) * 32;
            for j in 0..32 {
                let mut byte = 0u8;
                for s in 0..4 {
                    byte |= (codes[cbase + j + 32 * s] & 3) << (2 * s);
                }
                out[obase + j] = byte;
            }
        }
    }
    out
}

/// Repack `little-vk` u32 dot4 layout -> `little-gemm` u8 128-block layout (bit-exact).
pub fn repack_t2_vk_to_gemm(vk_words: &[u32], n: usize, kp: usize) -> Vec<u8> {
    let nb = kp / T2_BLOCK;
    let nw = kp / 16;
    let mut out = vec![0u8; n * nb * 32];
    for r in 0..n {
        for blk in 0..nb {
            let wbase = r * nw + blk * 8;
            let obase = (r * nb + blk) * 32;
            for s in 0..4 {
                for j in 0..32 {
                    let idx = j + 32 * s;
                    let w = idx / 16;
                    let rem = idx % 16;
                    let p = rem / 4;
                    let b = rem % 4;
                    let code = ((vk_words[wbase + w] >> (8 * b + 2 * p)) & 3) as u8;
                    out[obase + j] |= code << (2 * s);
                }
            }
        }
    }
    out
}

/// Repack `little-gemm` u8 128-block layout -> `little-vk` u32 dot4 layout (bit-exact).
pub fn repack_t2_gemm_to_vk(gemm_bytes: &[u8], n: usize, kp: usize) -> Vec<u32> {
    let nb = kp / T2_BLOCK;
    let nw = kp / 16;
    let mut out = vec![0u32; n * nw];
    for r in 0..n {
        for blk in 0..nb {
            let wbase = r * nw + blk * 8;
            let gbase = (r * nb + blk) * 32;
            for w in 0..8 {
                let mut word = 0u32;
                for p in 0..4 {
                    for b in 0..4 {
                        let idx = w * 16 + p * 4 + b;
                        let s = idx / 32;
                        let j = idx % 32;
                        let code = ((gemm_bytes[gbase + j] >> (2 * s)) & 3) as u32;
                        word |= code << (8 * b + 2 * p);
                    }
                }
                out[wbase + w] = word;
            }
        }
    }
    out
}

/// Quantize activations X[M, Kp] -> (xq i8 [M, Kp], xs f32 [M], xsum i32 [M, Kp/128]).
pub fn quant_act(x: &[f32], m: usize, kp: usize) -> (Vec<i8>, Vec<f32>, Vec<i32>) {
    let nb = (kp + T2_BLOCK - 1) / T2_BLOCK;
    let mut xq = vec![0i8; m * kp];
    let mut xs = vec![0.0f32; m];
    let mut xsum = vec![0i32; m * nb];
    for r in 0..m {
        let mut amax = 0.0f32;
        for c in 0..kp {
            amax = amax.max(x[r * kp + c].abs());
        }
        let inv = if amax > 0.0 { 127.0 / amax } else { 0.0 };
        xs[r] = amax / 127.0;
        for c in 0..kp {
            let q = (x[r * kp + c] * inv).round().clamp(-127.0, 127.0) as i8;
            xq[r * kp + c] = q;
            xsum[r * nb + c / T2_BLOCK] += q as i32;
        }
    }
    (xq, xs, xsum)
}

/// FP64 reference: Y[M, N] = X[M, K] @ W[N, K]^T.
pub fn ref_gemm(x: &[f32], w: &[f32], m: usize, n: usize, k: usize) -> Vec<f32> {
    let mut y = vec![0.0f32; m * n];
    for i in 0..m {
        for j in 0..n {
            let mut acc = 0.0f64;
            for l in 0..k {
                acc += x[i * k + l] as f64 * w[j * k + l] as f64;
            }
            y[i * n + j] = acc as f32;
        }
    }
    y
}

/// Integer-accurate q8 reference.
pub fn ref_q8(xq: &[i8], xs: &[f32], q: &[i8], sc: &[u16], m: usize, n: usize, kp: usize) -> Vec<f32> {
    let nb = kp / Q8_BLOCK;
    let mut y = vec![0.0f32; m * n];
    for i in 0..m {
        for j in 0..n {
            let mut acc = 0.0f64;
            for b in 0..nb {
                let mut dot = 0i64;
                for l in 0..Q8_BLOCK {
                    dot += xq[i * kp + b * Q8_BLOCK + l] as i64 * q[j * kp + b * Q8_BLOCK + l] as i64;
                }
                acc += dot as f64 * f16_to_f32(sc[j * nb + b]) as f64;
            }
            y[i * n + j] = (acc * xs[i] as f64) as f32;
        }
    }
    y
}

/// Integer-accurate t2 reference.
pub fn ref_t2(xq: &[i8], xs: &[f32], codes: &[u8], sc: &[u16], m: usize, n: usize, kp: usize) -> Vec<f32> {
    let nb = kp / T2_BLOCK;
    let mut y = vec![0.0f32; m * n];
    for i in 0..m {
        for j in 0..n {
            let mut acc = 0.0f64;
            for b in 0..nb {
                let mut dot = 0i64;
                for l in 0..T2_BLOCK {
                    let t = codes[j * kp + b * T2_BLOCK + l] as i64 - 1;
                    dot += xq[i * kp + b * T2_BLOCK + l] as i64 * t;
                }
                acc += dot as f64 * f16_to_f32(sc[j * nb + b]) as f64;
            }
            y[i * n + j] = (acc * xs[i] as f64) as f32;
        }
    }
    y
}
