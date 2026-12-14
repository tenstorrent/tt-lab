// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

//! A read-only view of a Hugging Face checkpoint directory: every shard model.safetensors.index.json names, mapped
//! (platform.rs), and its header's tensors: dtype, shape and byte range in the data after the header, each checked
//! against the data's size. Untrusted input.

use crate::json::{self, Error, Value, error};
use crate::platform::{FileMapping, os_error};
use std::collections::{BTreeSet, HashMap};
use std::os::unix::ffi::OsStrExt;

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Dtype {
    Bf16,
    F32,
    U8,
}

pub struct Tensor {
    pub dtype: Dtype,
    pub shape: Vec<u64>, // Row-major: the contiguous dimension is last.
    shard: usize,
    // The tensor's bytes in its shard's file.
    begin: usize,
    end: usize,
}

pub struct Checkpoint {
    shards: Vec<FileMapping>,
    tensors: Vec<Tensor>,
    names: HashMap<Vec<u8>, usize>,
}

/// A message with the OS's text for `error`.
fn os_failure(parts: &[&[u8]], error: std::io::Error) -> Error {
    json::error(parts) + &os_error("", error)
}

impl Checkpoint {
    /// The checkpoint in `directory`: its index's shards, opened in name order.
    pub fn open(directory: &str) -> Result<Checkpoint, Error> {
        if cfg!(target_endian = "big") {
            return Err("only little-endian hosts are supported".to_string());
        }
        let index_path = format!("{directory}/model.safetensors.index.json");
        let index = json::parse_value(&crate::read_file(&index_path)?, index_path.as_bytes())?;
        let index_path = index_path.as_bytes();
        let weight_map = index.at(b"weight_map")?;
        let mut shards = BTreeSet::new();
        for (_, shard) in weight_map.members() {
            let shard = shard.string()?;
            if shard.is_empty() || shard.contains(&b'/') || shard[0] == b'.' {
                return Err(error(&[index_path, b": unsupported shard name ", shard]));
            }
            shards.insert(shard);
        }
        if shards.is_empty() {
            return Err(error(&[index_path, b": empty weight_map"]));
        }
        let mut checkpoint = Checkpoint { shards: Vec::new(), tensors: Vec::new(), names: HashMap::new() };
        for shard in shards {
            checkpoint.open_shard(&[directory.as_bytes(), b"/", shard].concat())?;
        }
        for (name, shard) in weight_map.members() {
            if checkpoint.find(name).is_none() {
                return Err(error(&[index_path, b": ", name, b" is not in ", shard.string()?]));
            }
        }
        Ok(checkpoint)
    }

    /// The index of the tensor named `name`.
    pub fn find(&self, name: &[u8]) -> Option<usize> {
        self.names.get(name).copied()
    }

    pub fn tensor(&self, i: usize) -> &Tensor {
        &self.tensors[i]
    }

    pub fn data(&self, tensor: &Tensor) -> &[u8] {
        &self.shards[tensor.shard].bytes()[tensor.begin..tensor.end]
    }

    /// Drops a tensor's pages, rounded out to whole pages, from this process (platform.rs's FileMapping::release).
    pub fn release(&self, tensor: &Tensor) -> Result<(), Error> {
        self.shards[tensor.shard]
            .release(tensor.begin, tensor.end)
            .map_err(|e| os_failure(&[b"cannot release checkpoint pages"], e))
    }

    fn open_shard(&mut self, path: &[u8]) -> Result<(), Error> {
        let opened = std::fs::File::open(std::ffi::OsStr::from_bytes(path));
        let file = opened.map_err(|e| os_failure(&[b"cannot open ", path], e))?;
        let size = match file.metadata() {
            Ok(status) if status.len() >= 8 => status.len() as usize,
            _ => return Err(error(&[b"cannot use ", path, b": not a safetensors file"])),
        };
        let mapping = FileMapping::new(&file, size).map_err(|e| os_failure(&[b"cannot mmap ", path], e))?;
        drop(file);
        let bytes = mapping.bytes();
        let header_size = u64::from_le_bytes(bytes[..8].try_into().unwrap());
        if header_size > size as u64 - 8 {
            return Err(error(&[path, b": safetensors header is larger than the file"]));
        }
        let data = 8 + header_size as usize;
        let header = json::parse_value(&bytes[8..data], path)?;
        let shard = self.shards.len();
        if !matches!(header, Value::Object(_)) {
            return Err(error(&[path, b": safetensors header is not an object"]));
        }
        for (name, entry) in header.members() {
            if name[..] == *b"__metadata__" {
                continue;
            }
            let dtype = entry.at(b"dtype")?.string()?;
            let mut shape = Vec::new();
            for dimension in entry.at(b"shape")?.items() {
                shape.push(dimension.integer()?);
            }
            let offsets = entry.at(b"data_offsets")?.items();
            let data_size = (size - data) as u64;
            if offsets.len() != 2 || offsets[0].integer()? > offsets[1].integer()? || offsets[1].integer()? > data_size
            {
                return Err(error(&[path, b": bad data offsets for ", name]));
            }
            let mut elements: u64 = 1;
            for &dimension in &shape {
                if dimension != 0 && elements > u64::MAX / dimension {
                    return Err(error(&[path, b": tensor too large: ", name]));
                }
                elements *= dimension;
            }
            let begin = offsets[0].integer()?;
            let bytes = offsets[1].integer()? - begin;
            let (dtype, element_bytes) = match dtype {
                b"BF16" => (Dtype::Bf16, 2),
                b"F32" => (Dtype::F32, 4),
                b"U8" => (Dtype::U8, 1),
                _ => (Dtype::U8, 0),
            };
            if element_bytes == 0 || elements > bytes || bytes != elements * element_bytes {
                return Err(error(&[path, b": unsupported dtype or size for ", name]));
            }
            if self.names.contains_key(name) {
                return Err(error(&[path, b": duplicate tensor ", name]));
            }
            let begin = data + begin as usize;
            self.names.insert(name.clone(), self.tensors.len());
            self.tensors.push(Tensor { dtype, shape, shard, begin, end: begin + bytes as usize });
        }
        self.shards.push(mapping);
        Ok(())
    }
}
