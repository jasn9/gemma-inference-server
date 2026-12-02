//! Native `.safetensors` binary weight loader in pure Rust.
//!
//! File layout:
//! - `[0..8)`     : `u64` little-endian JSON header byte length `N`
//! - `[8..8+N)`   : UTF-8 JSON mapping tensor names -> `{ dtype, shape, data_offsets }`
//! - `[8+N..EOF)` : Raw little-endian tensor bytes (`F32`, `BF16`, `F16`)

use serde::Deserialize;
use std::collections::HashMap;
use std::fs;
use std::path::Path;

#[derive(Debug, Deserialize)]
struct TensorHeaderEntry {
    dtype: String,
    #[allow(dead_code)]
    shape: Vec<usize>,
    data_offsets: [usize; 2],
}

pub struct SafeTensorsFile {
    raw: Vec<u8>,
    data_base: usize,
    tensors: HashMap<String, TensorHeaderEntry>,
}

fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h & 0x8000) as u32) << 16;
    let mut exp = ((h >> 10) & 0x1F) as u32;
    let mut mant = (h & 0x03FF) as u32;
    let bits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            exp = 1;
            while (mant & 0x0400) == 0 {
                mant <<= 1;
                exp -= 1;
            }
            mant &= 0x03FF;
            sign | ((exp + 112) << 23) | (mant << 13)
        }
    } else if exp == 31 {
        sign | 0x7F80_0000 | (mant << 13)
    } else {
        sign | ((exp + 112) << 23) | (mant << 13)
    };
    f32::from_bits(bits)
}

impl SafeTensorsFile {
    pub fn open<P: AsRef<Path>>(path: P) -> Result<Self, String> {
        let raw = fs::read(path.as_ref())
            .map_err(|e| format!("Failed to read safetensors file {:?}: {e}", path.as_ref()))?;
        if raw.len() < 8 {
            return Err("Safetensors file too small".to_string());
        }
        let header_len = u64::from_le_bytes(raw[0..8].try_into().unwrap()) as usize;
        if 8 + header_len > raw.len() {
            return Err("Corrupt safetensors header length".to_string());
        }
        let header_str = std::str::from_utf8(&raw[8..8 + header_len])
            .map_err(|e| format!("Invalid UTF-8 in safetensors header: {e}"))?;
        let raw_map: HashMap<String, serde_json::Value> = serde_json::from_str(header_str)
            .map_err(|e| format!("Failed to parse safetensors JSON header: {e}"))?;

        let mut tensors = HashMap::new();
        for (name, val) in raw_map {
            if name == "__metadata__" {
                continue;
            }
            let entry: TensorHeaderEntry = serde_json::from_value(val)
                .map_err(|e| format!("Invalid tensor metadata for '{name}': {e}"))?;
            tensors.insert(name, entry);
        }

        Ok(Self {
            raw,
            data_base: 8 + header_len,
            tensors,
        })
    }

    pub fn load_f32(&self, name: &str) -> Result<Vec<f32>, String> {
        let entry = self
            .tensors
            .get(name)
            .or_else(|| self.tensors.get(&format!("model.{name}")))
            .ok_or_else(|| format!("Missing tensor '{name}' in safetensors"))?;

        let start = self.data_base + entry.data_offsets[0];
        let end = self.data_base + entry.data_offsets[1];
        if end > self.raw.len() || end < start {
            return Err(format!("Out-of-bounds offsets for tensor '{name}'"));
        }
        let slice = &self.raw[start..end];

        match entry.dtype.as_str() {
            "F32" => {
                let mut out = Vec::with_capacity(slice.len() / 4);
                for chunk in slice.chunks_exact(4) {
                    out.push(f32::from_le_bytes(chunk.try_into().unwrap()));
                }
                Ok(out)
            }
            "BF16" => {
                let mut out = Vec::with_capacity(slice.len() / 2);
                for chunk in slice.chunks_exact(2) {
                    out.push(bf16_to_f32(u16::from_le_bytes(chunk.try_into().unwrap())));
                }
                Ok(out)
            }
            "F16" => {
                let mut out = Vec::with_capacity(slice.len() / 2);
                for chunk in slice.chunks_exact(2) {
                    out.push(f16_to_f32(u16::from_le_bytes(chunk.try_into().unwrap())));
                }
                Ok(out)
            }
            other => Err(format!("Unsupported dtype '{other}' for tensor '{name}'")),
        }
    }
}
