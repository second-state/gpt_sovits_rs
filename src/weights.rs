// Copyright 2026 Claude Code on behalf of Michael Yuan.
// SPDX-License-Identifier: MIT

//! Model weight loading.
//!
//! GPT-SoVITS publishes its weights as PyTorch checkpoints (`.ckpt`, `.pth`,
//! `pytorch_model.bin`), and fine-tuned voices come in the same form. This
//! module reads them directly, with no Python and without executing the
//! pickle inside (see [`pickle`]). It also reads `.safetensors` files.
//!
//! Tensors are first read to host memory as [`HostTensor`]s. Layers take them
//! from a [`Weights`] set, which moves each one to the compute device as it
//! is claimed, so a checkpoint is never held twice. Half-precision tensors,
//! which is what the published checkpoints hold, are not read at all until
//! then: they stay in the mapped file ([`HalfData`]).

pub mod pickle;

use crate::error::{GptSovitsError, Result};
use crate::tensor::{DType, Device, Tensor};
use pickle::{Element, TensorRef, Value};
use std::collections::HashMap;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;
use std::sync::Arc;

/// A file mapped into memory for reading. A checkpoint read this way costs
/// no heap memory, which matters because the macOS allocator keeps freed
/// blocks of this size and counts them against the process.
struct FileMap {
    start: *const u8,
    len: usize,
}

// SAFETY: the mapping is read-only and lives until the value is dropped.
unsafe impl Send for FileMap {}
unsafe impl Sync for FileMap {}

#[cfg(unix)]
extern "C" {
    fn mmap(addr: *mut u8, len: usize, prot: i32, flags: i32, fd: i32, offset: i64) -> *mut u8;
    fn munmap(addr: *mut u8, len: usize) -> i32;
}

impl FileMap {
    #[cfg(unix)]
    fn open(file: &std::fs::File) -> std::io::Result<Self> {
        use std::os::fd::AsRawFd;
        let len = file.metadata()?.len() as usize;
        const PROT_READ: i32 = 1;
        const MAP_PRIVATE: i32 = 2;
        // SAFETY: a new private read-only mapping of an open file; the
        // result is checked before use.
        let start = unsafe {
            mmap(
                std::ptr::null_mut(),
                len,
                PROT_READ,
                MAP_PRIVATE,
                file.as_raw_fd(),
                0,
            )
        };
        if start as isize == -1 {
            return Err(std::io::Error::last_os_error());
        }
        Ok(Self { start, len })
    }

    /// Without `mmap` the file is read to the heap.
    #[cfg(not(unix))]
    fn open(mut file: &std::fs::File) -> std::io::Result<Self> {
        let mut bytes = Vec::new();
        file.seek(SeekFrom::Start(0))?;
        file.read_to_end(&mut bytes)?;
        let bytes = Box::leak(bytes.into_boxed_slice());
        Ok(Self {
            start: bytes.as_ptr(),
            len: bytes.len(),
        })
    }

    fn bytes(&self) -> &[u8] {
        // SAFETY: `start` and `len` describe the mapping made in `open`.
        unsafe { std::slice::from_raw_parts(self.start, self.len) }
    }
}

impl Drop for FileMap {
    fn drop(&mut self) {
        // SAFETY: undoes what `open` did, once.
        unsafe {
            #[cfg(unix)]
            munmap(self.start as *mut u8, self.len);
            #[cfg(not(unix))]
            drop(Box::from_raw(std::slice::from_raw_parts_mut(
                self.start as *mut u8,
                self.len,
            )));
        }
    }
}

/// IEEE half-precision values as a checkpoint file stores them: a packed
/// little-endian range of the mapped file.
#[derive(Clone)]
pub struct HalfData {
    file: Arc<FileMap>,
    start: usize,
    count: usize,
}

impl HalfData {
    /// A range of `count` values at byte `start`, if the file holds it.
    fn new(file: &Arc<FileMap>, start: usize, count: usize) -> Option<Self> {
        (start.checked_add(count.checked_mul(2)?)? <= file.len).then(|| Self {
            file: file.clone(),
            start,
            count,
        })
    }

    /// The values as little-endian bytes, two per value.
    pub fn bytes(&self) -> &[u8] {
        &self.file.bytes()[self.start..self.start + 2 * self.count]
    }

    /// The values, widened.
    pub fn values(&self) -> impl Iterator<Item = f32> + '_ {
        self.bytes()
            .chunks_exact(2)
            .map(|b| pickle::f16_to_f32(u16::from_le_bytes([b[0], b[1]])))
    }
}

impl std::fmt::Debug for HalfData {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "HalfData({} values)", self.count)
    }
}

impl PartialEq for HalfData {
    fn eq(&self, other: &Self) -> bool {
        self.bytes() == other.bytes()
    }
}

/// Tensor data in host memory.
#[derive(Debug, Clone, PartialEq)]
pub enum HostData {
    /// Floating point values.
    F32(Vec<f32>),
    /// Half-precision values still in the checkpoint file.
    F16(HalfData),
    /// Integer and boolean values.
    I64(Vec<i64>),
}

/// A tensor in host memory, in row-major order.
#[derive(Debug, Clone, PartialEq)]
pub struct HostTensor {
    /// Dimensions.
    pub shape: Vec<i64>,
    /// Values.
    pub data: HostData,
}

impl HostTensor {
    /// A float tensor of `shape`.
    pub fn new(data: Vec<f32>, shape: &[i64]) -> Self {
        debug_assert_eq!(data.len() as i64, shape.iter().product::<i64>());
        Self {
            shape: shape.to_vec(),
            data: HostData::F32(data),
        }
    }

    /// Number of elements.
    pub fn numel(&self) -> usize {
        self.shape.iter().product::<i64>() as usize
    }

    /// The float values. Half-precision and integer tensors are converted.
    pub fn f32(&self) -> std::borrow::Cow<'_, [f32]> {
        match &self.data {
            HostData::F32(v) => std::borrow::Cow::Borrowed(v),
            HostData::F16(v) => std::borrow::Cow::Owned(v.values().collect()),
            HostData::I64(v) => std::borrow::Cow::Owned(v.iter().map(|&x| x as f32).collect()),
        }
    }

    /// The integer values. Float tensors are truncated.
    pub fn i64(&self) -> std::borrow::Cow<'_, [i64]> {
        match &self.data {
            HostData::I64(v) => std::borrow::Cow::Borrowed(v),
            HostData::F32(v) => std::borrow::Cow::Owned(v.iter().map(|&x| x as i64).collect()),
            HostData::F16(v) => std::borrow::Cow::Owned(v.values().map(|x| x as i64).collect()),
        }
    }

    /// Move to `device` as `dtype` (integer tensors stay 64-bit integers).
    pub fn to_tensor(&self, device: Device, dtype: DType) -> Tensor {
        match &self.data {
            HostData::F32(v) => Tensor::from_slice_f32(v)
                .view(&self.shape)
                .to_device(device)
                .to_dtype(dtype),
            // MLX takes the half-precision values as they are and widens
            // them on the device, which is much faster than on the host.
            #[cfg(feature = "mlx")]
            HostData::F16(v) => {
                let tensor = Tensor::from_half_bytes(v.bytes())
                    .view(&self.shape)
                    .to_dtype(dtype);
                // Convert now, so that the half-precision copy is released
                // here and not when the weight is first used.
                tensor.eval();
                tensor
            }
            #[cfg(not(feature = "mlx"))]
            HostData::F16(_) => Tensor::from_slice_f32(&self.f32())
                .view(&self.shape)
                .to_device(device)
                .to_dtype(dtype),
            HostData::I64(v) => Tensor::from_slice_i64(v)
                .view(&self.shape)
                .to_device(device),
        }
    }
}

/// A checkpoint: named tensors plus whatever plain configuration it carries.
#[derive(Debug, Default)]
pub struct Checkpoint {
    /// Tensors by parameter name.
    pub tensors: HashMap<String, HostTensor>,
    /// The checkpoint's `config` entry as JSON, or `null`.
    pub config: serde_json::Value,
    /// The checkpoint's `info` string, if any.
    pub info: Option<String>,
    /// LoRA rank recorded by a fine-tuned v3/v4/v5 checkpoint.
    pub lora_rank: Option<i64>,
    /// The two version bytes a SoVITS checkpoint may carry in place of the
    /// zip signature (`b"05"` for v2Pro and so on).
    pub head: Option<[u8; 2]>,
}

/// Presents a file whose first two bytes were overwritten with a version tag
/// as the zip archive it was before.
struct ZipHead<R> {
    inner: R,
    pos: u64,
}

impl<R: Read + Seek> Read for ZipHead<R> {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        let n = self.inner.read(buf)?;
        for (i, byte) in buf[..n].iter_mut().enumerate() {
            match self.pos + i as u64 {
                0 => *byte = b'P',
                1 => *byte = b'K',
                _ => break,
            }
        }
        self.pos += n as u64;
        Ok(n)
    }
}

impl<R: Read + Seek> Seek for ZipHead<R> {
    fn seek(&mut self, pos: SeekFrom) -> std::io::Result<u64> {
        self.pos = self.inner.seek(pos)?;
        Ok(self.pos)
    }
}

fn load_err(path: &Path, detail: impl std::fmt::Display) -> GptSovitsError {
    GptSovitsError::ModelLoad(format!("{}: {detail}", path.display()))
}

fn contiguous_strides(shape: &[usize]) -> Vec<usize> {
    let mut strides = vec![1; shape.len()];
    for d in (0..shape.len().saturating_sub(1)).rev() {
        strides[d] = strides[d + 1] * shape[d + 1];
    }
    strides
}

/// Decode the view `t` of a raw storage. `at` says where in the checkpoint
/// file the storage starts, when the file holds it as it is: a packed
/// half-precision view then stays in the file.
fn read_view(
    at: Option<(&Arc<FileMap>, usize)>,
    bytes: &[u8],
    element: Element,
    shape: &[usize],
    t: &TensorRef,
) -> Option<HostData> {
    if let (Some((file, at)), Element::F16) = (at, element) {
        let numel: usize = shape.iter().product();
        if t.stride == contiguous_strides(shape) {
            bytes.get(t.offset * 2..(t.offset + numel) * 2)?;
            return HalfData::new(file, at + t.offset * 2, numel).map(HostData::F16);
        }
    }
    decode(bytes, element, shape, t)
}

/// Decode the view `t` of a raw storage to host memory.
fn decode(bytes: &[u8], element: Element, shape: &[usize], t: &TensorRef) -> Option<HostData> {
    let size = element.size();
    let numel: usize = shape.iter().product();
    // Element positions in storage order for this view.
    let positions: Box<dyn Iterator<Item = usize>> = if t.stride == contiguous_strides(shape) {
        Box::new(t.offset..t.offset + numel)
    } else {
        let shape = shape.to_vec();
        let stride = t.stride.clone();
        let offset = t.offset;
        Box::new((0..numel).map(move |mut flat| {
            let mut pos = offset;
            for d in (0..shape.len()).rev() {
                pos += (flat % shape[d]) * stride[d];
                flat /= shape[d];
            }
            pos
        }))
    };
    let at = |pos: usize| bytes.get(pos * size..pos * size + size);
    // The common case of single precision, a packed view, is read in one pass.
    if element == Element::F32 && t.stride == contiguous_strides(shape) {
        let packed = bytes.get(t.offset * size..(t.offset + numel) * size)?;
        return Some(HostData::F32(
            packed
                .chunks_exact(4)
                .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                .collect(),
        ));
    }
    Some(match element {
        Element::F16 => HostData::F32(
            positions
                .map(|p| at(p).map(|b| pickle::f16_to_f32(u16::from_le_bytes([b[0], b[1]]))))
                .collect::<Option<_>>()?,
        ),
        Element::BF16 => HostData::F32(
            positions
                .map(|p| {
                    at(p).map(|b| f32::from_bits((u16::from_le_bytes([b[0], b[1]]) as u32) << 16))
                })
                .collect::<Option<_>>()?,
        ),
        Element::F32 => HostData::F32(
            positions
                .map(|p| at(p).map(|b| f32::from_le_bytes(b.try_into().unwrap())))
                .collect::<Option<_>>()?,
        ),
        Element::F64 => HostData::F32(
            positions
                .map(|p| at(p).map(|b| f64::from_le_bytes(b.try_into().unwrap()) as f32))
                .collect::<Option<_>>()?,
        ),
        Element::I64 => HostData::I64(
            positions
                .map(|p| at(p).map(|b| i64::from_le_bytes(b.try_into().unwrap())))
                .collect::<Option<_>>()?,
        ),
        Element::I32 => HostData::I64(
            positions
                .map(|p| at(p).map(|b| i32::from_le_bytes(b.try_into().unwrap()) as i64))
                .collect::<Option<_>>()?,
        ),
        Element::I16 => HostData::I64(
            positions
                .map(|p| at(p).map(|b| i16::from_le_bytes(b.try_into().unwrap()) as i64))
                .collect::<Option<_>>()?,
        ),
        Element::I8 => HostData::I64(
            positions
                .map(|p| at(p).map(|b| b[0] as i8 as i64))
                .collect::<Option<_>>()?,
        ),
        Element::U8 | Element::Bool => HostData::I64(
            positions
                .map(|p| at(p).map(|b| b[0] as i64))
                .collect::<Option<_>>()?,
        ),
    })
}

/// Collect every tensor under `value`, naming nested dict entries `a.b`.
fn collect<'v>(value: &'v Value, prefix: &str, out: &mut Vec<(String, &'v TensorRef)>) {
    match value {
        Value::Tensor(t) => out.push((prefix.to_string(), t)),
        Value::Dict(items) => {
            for (k, v) in items {
                if let Value::Str(k) = k {
                    let name = if prefix.is_empty() {
                        k.clone()
                    } else {
                        format!("{prefix}.{k}")
                    };
                    collect(v, &name, out);
                }
            }
        }
        _ => {}
    }
}

/// Read a PyTorch zip checkpoint.
fn load_torch(path: &Path) -> Result<Checkpoint> {
    let mut file = std::fs::File::open(path)?;
    let mut head = [0u8; 2];
    file.read_exact(&mut head)
        .map_err(|e| load_err(path, format!("file too short: {e}")))?;
    file.seek(SeekFrom::Start(0))?;
    let reader = std::io::BufReader::with_capacity(
        1 << 20,
        ZipHead {
            inner: file,
            pos: 0,
        },
    );
    let mut archive = zip::ZipArchive::new(reader).map_err(|e| {
        load_err(
            path,
            format!("not a PyTorch zip checkpoint ({e}). Legacy (pre-1.6) files are not supported"),
        )
    })?;

    let pickle_name = archive
        .file_names()
        .flatten()
        .find(|n| n.ends_with("/data.pkl") || n == "data.pkl")
        .map(String::from)
        .ok_or_else(|| load_err(path, "no data.pkl in archive"))?;
    let root = pickle_name.trim_end_matches("data.pkl").to_string();
    let mut pickled = Vec::new();
    archive
        .by_name(&pickle_name)
        .map_err(|e| load_err(path, e))?
        .read_to_end(&mut pickled)?;
    let value = pickle::unpickle(&pickled).map_err(|e| load_err(path, e))?;

    // Either {"weight": state_dict, "config": ..., "info": ...} or a bare state_dict.
    let (state, config, info, lora_rank) = match value.get("weight") {
        Some(weight @ Value::Dict(_)) => (
            weight,
            value
                .get("config")
                .map_or(serde_json::Value::Null, Value::to_json),
            match value.get("info") {
                Some(Value::Str(s)) => Some(s.clone()),
                _ => None,
            },
            match value.get("lora_rank") {
                Some(Value::Int(rank)) => Some(*rank),
                _ => None,
            },
        ),
        _ => (&value, serde_json::Value::Null, None, None),
    };
    let mut refs = Vec::new();
    collect(state, "", &mut refs);
    if refs.is_empty() {
        return Err(load_err(path, "checkpoint holds no tensors"));
    }

    // Read each storage once, in archive order.
    let mut by_storage: HashMap<&str, Vec<(&str, &TensorRef)>> = HashMap::new();
    for (name, t) in &refs {
        by_storage
            .entry(t.storage.key.as_str())
            .or_default()
            .push((name.as_str(), t));
    }
    let mut tensors = HashMap::with_capacity(refs.len());
    let file = Arc::new(FileMap::open(&std::fs::File::open(path)?)?);
    let mut inflated = Vec::new();
    for (key, users) in by_storage {
        let mut entry = archive
            .by_name(&format!("{root}data/{key}"))
            .map_err(|e| load_err(path, format!("storage {key}: {e}")))?;
        // Storages are normally stored as they are, so the file holds them.
        let at = entry.data_start().unwrap_or(u64::MAX) as usize;
        let stored = (entry.compression() == zip::CompressionMethod::Stored)
            .then(|| file.bytes().get(at..at.checked_add(entry.size() as usize)?))
            .flatten();
        let bytes = match stored {
            Some(bytes) => bytes,
            None => {
                inflated.clear();
                entry.read_to_end(&mut inflated)?;
                &inflated[..]
            }
        };
        let at = stored.map(|_| (&file, at));
        for (name, t) in users {
            let data = read_view(at, bytes, t.storage.element, &t.shape, t)
                .ok_or_else(|| load_err(path, format!("tensor {name} reads past its storage")))?;
            tensors.insert(
                name.to_string(),
                HostTensor {
                    shape: t.shape.iter().map(|&d| d as i64).collect(),
                    data,
                },
            );
        }
    }
    Ok(Checkpoint {
        tensors,
        config,
        info,
        lora_rank,
        head: (&head != b"PK").then_some(head),
    })
}

/// Read a `.safetensors` file.
fn load_safetensors(path: &Path) -> Result<Checkpoint> {
    let mut file = std::fs::File::open(path)?;
    let mut len = [0u8; 8];
    file.read_exact(&mut len)?;
    let len = u64::from_le_bytes(len) as usize;
    if len > 256 << 20 {
        return Err(load_err(path, "implausible safetensors header length"));
    }
    let mut header = vec![0u8; len];
    file.read_exact(&mut header)?;
    let header: serde_json::Value = serde_json::from_slice(&header)?;
    let file = Arc::new(FileMap::open(&file)?);
    let body_at = 8 + len;
    let body = file.bytes().get(body_at..).unwrap_or_default();

    let mut tensors = HashMap::new();
    let entries = header
        .as_object()
        .ok_or_else(|| load_err(path, "malformed safetensors header"))?;
    for (name, entry) in entries {
        if name == "__metadata__" {
            continue;
        }
        let bad = || load_err(path, format!("malformed safetensors entry {name}"));
        let shape: Vec<usize> = entry["shape"]
            .as_array()
            .ok_or_else(bad)?
            .iter()
            .map(|d| d.as_u64().map(|d| d as usize))
            .collect::<Option<_>>()
            .ok_or_else(bad)?;
        let offsets = entry["data_offsets"].as_array().ok_or_else(bad)?;
        let (start, end) = match offsets.as_slice() {
            [a, b] => (
                a.as_u64().ok_or_else(bad)? as usize,
                b.as_u64().ok_or_else(bad)? as usize,
            ),
            _ => return Err(bad()),
        };
        let element = match entry["dtype"].as_str().ok_or_else(bad)? {
            "F16" => Element::F16,
            "BF16" => Element::BF16,
            "F32" => Element::F32,
            "F64" => Element::F64,
            "I64" => Element::I64,
            "I32" => Element::I32,
            "I16" => Element::I16,
            "I8" => Element::I8,
            "U8" => Element::U8,
            "BOOL" => Element::Bool,
            other => {
                return Err(load_err(
                    path,
                    format!("unsupported dtype {other} for {name}"),
                ))
            }
        };
        let bytes = body.get(start..end).ok_or_else(bad)?;
        let view = TensorRef {
            storage: pickle::StorageRef {
                element,
                key: String::new(),
            },
            offset: 0,
            stride: contiguous_strides(&shape),
            shape: shape.clone(),
        };
        let at = Some((&file, body_at + start));
        let data = read_view(at, bytes, element, &shape, &view).ok_or_else(bad)?;
        tensors.insert(
            name.clone(),
            HostTensor {
                shape: shape.iter().map(|&d| d as i64).collect(),
                data,
            },
        );
    }
    Ok(Checkpoint {
        tensors,
        ..Default::default()
    })
}

/// Read a checkpoint in either format, chosen by its content.
pub fn load_checkpoint(path: &Path) -> Result<Checkpoint> {
    if !path.exists() {
        return Err(load_err(path, "file not found"));
    }
    if path.extension().is_some_and(|e| e == "safetensors") {
        load_safetensors(path)
    } else {
        load_torch(path)
    }
}

/// The tensors of one checkpoint, handed out to layers by name.
///
/// Each tensor leaves the set when a layer claims it. [`Weights::finish`]
/// then reports what no layer asked for, which catches a mismatch between
/// the checkpoint and the model code.
pub struct Weights {
    tensors: HashMap<String, HostTensor>,
    /// Device the tensors are moved to.
    pub device: Device,
    /// Floating point type the tensors are converted to.
    pub dtype: DType,
    source: String,
    keep_half: bool,
}

impl Weights {
    /// Hand out `tensors` on `device` as `dtype`.
    pub fn new(
        tensors: HashMap<String, HostTensor>,
        device: Device,
        dtype: DType,
        source: impl Into<String>,
    ) -> Self {
        Self {
            tensors,
            device,
            dtype,
            source: source.into(),
            keep_half: false,
        }
    }

    /// Leave half-precision tensors in half precision on the device, where
    /// the backend widens them each time they are used (MLX only; elsewhere
    /// this changes nothing). The results are the same and the model takes
    /// half the memory, at the cost of the conversion on every use: for
    /// models that run once per sentence or per voice, not per step.
    pub fn keep_half(mut self) -> Self {
        self.keep_half = cfg!(feature = "mlx");
        self
    }

    /// Whether a tensor of this name is still unclaimed.
    pub fn contains(&self, name: &str) -> bool {
        self.tensors.contains_key(name)
    }

    /// Shape of an unclaimed tensor.
    pub fn shape(&self, name: &str) -> Option<&[i64]> {
        self.tensors.get(name).map(|t| t.shape.as_slice())
    }

    /// Names still unclaimed.
    pub fn names(&self) -> impl Iterator<Item = &str> {
        self.tensors.keys().map(String::as_str)
    }

    fn missing(&self, name: &str) -> GptSovitsError {
        GptSovitsError::ModelLoad(format!("{}: no tensor named {name}", self.source))
    }

    /// Claim a tensor as host data.
    pub fn host(&mut self, name: &str) -> Result<HostTensor> {
        self.tensors.remove(name).ok_or_else(|| self.missing(name))
    }

    /// Claim a tensor on the compute device.
    pub fn tensor(&mut self, name: &str) -> Result<Tensor> {
        let host = self.host(name)?;
        Ok(self.upload(&host))
    }

    /// Claim a tensor if it exists.
    pub fn optional(&mut self, name: &str) -> Option<Tensor> {
        let host = self.tensors.remove(name)?;
        Some(self.upload(&host))
    }

    /// Move host data to the compute device with this set's dtype.
    pub fn upload(&self, host: &HostTensor) -> Tensor {
        #[cfg(feature = "mlx")]
        if let (true, HostData::F16(half)) = (self.keep_half, &host.data) {
            return Tensor::from_half_bytes(half.bytes()).view(&host.shape);
        }
        host.to_tensor(self.device, self.dtype)
    }

    /// Claim the weight of a layer that may be stored under weight
    /// normalization: as `weight`, as `weight_g`/`weight_v`, or as
    /// `parametrizations.weight.original0`/`original1`. Returns the
    /// effective weight `g * v / ||v||`.
    pub fn weight_host(&mut self, prefix: &str) -> Result<HostTensor> {
        let plain = format!("{prefix}.weight");
        if self.contains(&plain) {
            return self.host(&plain);
        }
        let (g, v) = if self.contains(&format!("{prefix}.weight_g")) {
            (format!("{prefix}.weight_g"), format!("{prefix}.weight_v"))
        } else {
            (
                format!("{prefix}.parametrizations.weight.original0"),
                format!("{prefix}.parametrizations.weight.original1"),
            )
        };
        if !self.contains(&g) {
            return Err(self.missing(&plain));
        }
        let g = self.host(&g)?;
        let v = self.host(&v)?;
        Ok(fuse_weight_norm(&g, &v))
    }

    /// [`Weights::weight_host`] moved to the compute device.
    pub fn weight(&mut self, prefix: &str) -> Result<Tensor> {
        let host = self.weight_host(prefix)?;
        Ok(self.upload(&host))
    }

    /// Drop every unclaimed tensor whose name starts with `prefix`
    /// (training-only modules, for example).
    pub fn discard(&mut self, prefix: &str) {
        self.tensors.retain(|name, _| !name.starts_with(prefix));
    }

    /// Check that every tensor was claimed. Unclaimed names are an error,
    /// because they mean the model code and the checkpoint disagree.
    pub fn finish(self) -> Result<()> {
        if self.tensors.is_empty() {
            return Ok(());
        }
        let mut names: Vec<&str> = self.tensors.keys().map(String::as_str).collect();
        names.sort_unstable();
        let shown = names.iter().take(8).copied().collect::<Vec<_>>().join(", ");
        Err(GptSovitsError::ModelLoad(format!(
            "{}: {} tensors not used by the model: {shown}{}",
            self.source,
            names.len(),
            if names.len() > 8 { ", ..." } else { "" }
        )))
    }
}

/// `g * v / ||v||`, where the norm runs over every axis on which `g` has
/// length one.
pub fn fuse_weight_norm(g: &HostTensor, v: &HostTensor) -> HostTensor {
    let shape: Vec<usize> = v.shape.iter().map(|&d| d as usize).collect();
    let g_shape: Vec<usize> = g.shape.iter().map(|&d| d as usize).collect();
    let gv = g.f32();
    let vv = v.f32();
    // Index into g for each flat index of v.
    let g_index = |mut flat: usize| {
        let mut index = 0;
        let mut scale = 1;
        for d in (0..shape.len()).rev() {
            let i = flat % shape[d];
            flat /= shape[d];
            if g_shape.get(d).copied().unwrap_or(1) > 1 {
                index += i * scale;
                scale *= g_shape[d];
            }
        }
        index
    };
    let mut norms = vec![0f64; gv.len()];
    for (flat, &x) in vv.iter().enumerate() {
        norms[g_index(flat)] += (x as f64) * (x as f64);
    }
    let scale: Vec<f32> = norms
        .iter()
        .zip(gv.iter())
        .map(|(n, &g)| (g as f64 / n.sqrt()) as f32)
        .collect();
    let data = vv
        .iter()
        .enumerate()
        .map(|(flat, &x)| x * scale[g_index(flat)])
        .collect();
    HostTensor::new(data, &v.shape)
}

/// Print summary of a checkpoint.
pub fn print_weight_summary(path: &Path) -> Result<()> {
    let checkpoint = load_checkpoint(path)?;
    let mut names: Vec<&String> = checkpoint.tensors.keys().collect();
    names.sort();
    println!("Loaded {} tensors from {:?}", names.len(), path);
    let parameters: usize = checkpoint.tensors.values().map(HostTensor::numel).sum();
    println!("Total elements: {parameters}");
    if let Some(info) = &checkpoint.info {
        println!("Info: {info}");
    }
    if let Some(head) = checkpoint.head {
        println!("Version bytes: {}", String::from_utf8_lossy(&head));
    }
    println!("First 20 tensors:");
    for (i, name) in names.iter().take(20).enumerate() {
        println!("  {}: {} {:?}", i, name, checkpoint.tensors[*name].shape);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn weight_norm_scales_each_output_channel_to_its_gain() {
        // Conv1d weight [out=2, in=1, k=2], g [2, 1, 1].
        let v = HostTensor::new(vec![3., 4., 0., 2.], &[2, 1, 2]);
        let g = HostTensor::new(vec![10., 1.], &[2, 1, 1]);
        let w = fuse_weight_norm(&g, &v);
        assert_eq!(w.f32().as_ref(), [6., 8., 0., 1.]);
        // HuBERT's positional convolution normalizes over the kernel axis: g [1, 1, k].
        let g = HostTensor::new(vec![5., 2.], &[1, 1, 2]);
        let w = fuse_weight_norm(&g, &v);
        assert_eq!(
            w.f32().as_ref(),
            [5., 4. * 2. / 20f32.sqrt(), 0., 2. * 2. / 20f32.sqrt()]
        );
    }

    #[test]
    fn strided_views_decode_in_logical_order() {
        // Storage 0..6 as f32, viewed as the transpose of a 2x3 matrix.
        let bytes: Vec<u8> = (0..6).flat_map(|i| (i as f32).to_le_bytes()).collect();
        let view = TensorRef {
            storage: pickle::StorageRef {
                element: Element::F32,
                key: "0".into(),
            },
            offset: 0,
            shape: vec![3, 2],
            stride: vec![1, 3],
        };
        let data = decode(&bytes, Element::F32, &view.shape, &view).unwrap();
        assert_eq!(data, HostData::F32(vec![0., 3., 1., 4., 2., 5.]));
        // Reading past the end is reported, not a panic.
        let long = TensorRef {
            offset: 4,
            stride: vec![2, 1],
            ..view
        };
        assert!(decode(&bytes, Element::F32, &long.shape, &long).is_none());
    }

    #[test]
    fn unclaimed_tensors_fail_the_finish_check() {
        let mut map = HashMap::new();
        map.insert("a.weight".to_string(), HostTensor::new(vec![1.], &[1]));
        map.insert("b.weight".to_string(), HostTensor::new(vec![2.], &[1]));
        let mut weights = Weights::new(map, Device::Cpu, DType::Float32, "test");
        assert!(weights.host("a.weight").is_ok());
        assert!(weights.host("a.weight").is_err());
        let error = weights.finish().unwrap_err().to_string();
        assert!(error.contains("b.weight"), "{error}");
    }
}
