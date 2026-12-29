// Copyright 2026 Claude Code on behalf of Michael Yuan.
// SPDX-License-Identifier: MIT

//! A reader for the tensor dictionaries that `torch.save` writes.
//!
//! PyTorch checkpoints are zip archives holding `data.pkl`, a Python pickle
//! describing the object, and one raw little-endian file per tensor storage.
//! Unpickling in Python can run arbitrary code. This reader runs none: it
//! understands the handful of opcodes a state dictionary uses, rebuilds
//! tensors and plain containers, and keeps anything else as an inert
//! [`Value::Object`].

use std::collections::HashMap;

/// A value read from a pickle stream.
#[derive(Debug, Clone, PartialEq)]
pub enum Value {
    /// Python `None`.
    None,
    /// `True` or `False`.
    Bool(bool),
    /// An integer.
    Int(i64),
    /// A float.
    Float(f64),
    /// A string.
    Str(String),
    /// A byte string.
    Bytes(Vec<u8>),
    /// A tuple.
    Tuple(Vec<Value>),
    /// A list.
    List(Vec<Value>),
    /// A dict or `OrderedDict`, in insertion order.
    Dict(Vec<(Value, Value)>),
    /// A class or function named by `module` and `name`.
    Global(String, String),
    /// A tensor storage: element type and the archive key of its data file.
    Storage(StorageRef),
    /// A tensor that views a storage.
    Tensor(TensorRef),
    /// Any other constructed object. Kept for inspection, never executed.
    Object {
        /// `module.name` of the callable that would have built it.
        class: String,
        /// Its constructor arguments.
        args: Vec<Value>,
        /// The state a `BUILD` opcode attached, if any.
        state: Option<Box<Value>>,
    },
}

/// Element type of a tensor storage.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Element {
    /// 16-bit IEEE float.
    F16,
    /// 16-bit brain float.
    BF16,
    /// 32-bit float.
    F32,
    /// 64-bit float.
    F64,
    /// 64-bit signed integer.
    I64,
    /// 32-bit signed integer.
    I32,
    /// 16-bit signed integer.
    I16,
    /// 8-bit signed integer.
    I8,
    /// 8-bit unsigned integer.
    U8,
    /// Boolean stored as one byte.
    Bool,
}

impl Element {
    /// Bytes per element.
    pub fn size(self) -> usize {
        match self {
            Element::F16 | Element::BF16 | Element::I16 => 2,
            Element::F32 | Element::I32 => 4,
            Element::F64 | Element::I64 => 8,
            Element::I8 | Element::U8 | Element::Bool => 1,
        }
    }

    fn from_storage_class(name: &str) -> Option<Self> {
        Some(match name {
            "HalfStorage" => Element::F16,
            "BFloat16Storage" => Element::BF16,
            "FloatStorage" => Element::F32,
            "DoubleStorage" => Element::F64,
            "LongStorage" => Element::I64,
            "IntStorage" => Element::I32,
            "ShortStorage" => Element::I16,
            "CharStorage" => Element::I8,
            "ByteStorage" => Element::U8,
            "BoolStorage" => Element::Bool,
            _ => return None,
        })
    }
}

/// A storage named by a persistent id.
#[derive(Debug, Clone, PartialEq)]
pub struct StorageRef {
    /// Element type.
    pub element: Element,
    /// Name of the file under `<archive>/data/`.
    pub key: String,
}

/// A tensor: a strided view of a storage.
#[derive(Debug, Clone, PartialEq)]
pub struct TensorRef {
    /// The storage it reads.
    pub storage: StorageRef,
    /// Offset of the first element, in elements.
    pub offset: usize,
    /// Dimensions.
    pub shape: Vec<usize>,
    /// Element strides per dimension.
    pub stride: Vec<usize>,
}

impl Value {
    /// The entries of a dict, or `None` for any other value.
    pub fn as_dict(&self) -> Option<&[(Value, Value)]> {
        match self {
            Value::Dict(items) => Some(items),
            _ => None,
        }
    }

    /// Look up a string key in a dict.
    pub fn get(&self, key: &str) -> Option<&Value> {
        self.as_dict()?
            .iter()
            .find(|(k, _)| matches!(k, Value::Str(s) if s == key))
            .map(|(_, v)| v)
    }

    /// Convert plain data (no tensors) to JSON. Tensors and objects become `null`.
    pub fn to_json(&self) -> serde_json::Value {
        use serde_json::Value as J;
        match self {
            Value::None | Value::Global(..) | Value::Storage(_) | Value::Tensor(_) => J::Null,
            Value::Object { .. } => J::Null,
            Value::Bool(b) => J::Bool(*b),
            Value::Int(i) => J::from(*i),
            Value::Float(f) => serde_json::Number::from_f64(*f).map_or(J::Null, J::Number),
            Value::Str(s) => J::String(s.clone()),
            Value::Bytes(b) => J::String(String::from_utf8_lossy(b).into_owned()),
            Value::Tuple(items) | Value::List(items) => {
                J::Array(items.iter().map(Value::to_json).collect())
            }
            Value::Dict(items) => J::Object(
                items
                    .iter()
                    .map(|(k, v)| {
                        let key = match k {
                            Value::Str(s) => s.clone(),
                            Value::Int(i) => i.to_string(),
                            other => format!("{other:?}"),
                        };
                        (key, v.to_json())
                    })
                    .collect(),
            ),
        }
    }
}

/// Stack entries: values plus the marker that variable-length opcodes pop to.
enum Item {
    Mark,
    Value(Value),
}

struct Reader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
        let end = self
            .pos
            .checked_add(n)
            .filter(|&end| end <= self.data.len())
            .ok_or("pickle ends inside an opcode")?;
        let out = &self.data[self.pos..end];
        self.pos = end;
        Ok(out)
    }

    fn u8(&mut self) -> Result<u8, String> {
        Ok(self.take(1)?[0])
    }

    fn u16(&mut self) -> Result<u16, String> {
        Ok(u16::from_le_bytes(self.take(2)?.try_into().unwrap()))
    }

    fn u32(&mut self) -> Result<u32, String> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }

    fn u64(&mut self) -> Result<u64, String> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }

    fn line(&mut self) -> Result<String, String> {
        let rest = &self.data[self.pos..];
        let end = rest
            .iter()
            .position(|&b| b == b'\n')
            .ok_or("unterminated line in pickle")?;
        let out = String::from_utf8_lossy(&rest[..end]).into_owned();
        self.pos += end + 1;
        Ok(out)
    }

    fn string(&mut self, n: usize) -> Result<String, String> {
        Ok(String::from_utf8_lossy(self.take(n)?).into_owned())
    }
}

fn pop(stack: &mut Vec<Item>) -> Result<Value, String> {
    match stack.pop() {
        Some(Item::Value(v)) => Ok(v),
        Some(Item::Mark) => Err("unexpected mark on the pickle stack".into()),
        None => Err("pickle stack underflow".into()),
    }
}

fn pop_to_mark(stack: &mut Vec<Item>) -> Result<Vec<Value>, String> {
    let mut items = Vec::new();
    loop {
        match stack.pop() {
            Some(Item::Mark) => break,
            Some(Item::Value(v)) => items.push(v),
            None => return Err("no mark on the pickle stack".into()),
        }
    }
    items.reverse();
    Ok(items)
}

fn top(stack: &mut [Item]) -> Result<&mut Value, String> {
    match stack.last_mut() {
        Some(Item::Value(v)) => Ok(v),
        _ => Err("pickle stack underflow".into()),
    }
}

fn pairs(items: Vec<Value>) -> Result<Vec<(Value, Value)>, String> {
    if !items.len().is_multiple_of(2) {
        return Err("odd number of dict items in pickle".into());
    }
    let mut out = Vec::with_capacity(items.len() / 2);
    let mut iter = items.into_iter();
    while let (Some(k), Some(v)) = (iter.next(), iter.next()) {
        out.push((k, v));
    }
    Ok(out)
}

fn as_usize(v: &Value) -> Result<usize, String> {
    match v {
        Value::Int(i) if *i >= 0 => Ok(*i as usize),
        other => Err(format!("expected a non-negative integer, got {other:?}")),
    }
}

fn as_usize_list(v: &Value) -> Result<Vec<usize>, String> {
    match v {
        Value::Tuple(items) | Value::List(items) => items.iter().map(as_usize).collect(),
        other => Err(format!("expected a tuple of integers, got {other:?}")),
    }
}

/// What a `REDUCE` (call `callable(*args)`) stands for.
fn reduce(callable: Value, args: Value) -> Result<Value, String> {
    let Value::Global(module, name) = callable else {
        return Err(format!("pickle calls a non-global: {callable:?}"));
    };
    let args = match args {
        Value::Tuple(items) => items,
        other => vec![other],
    };
    match (module.as_str(), name.as_str()) {
        ("collections", "OrderedDict") => Ok(Value::Dict(match args.into_iter().next() {
            Some(Value::List(items)) => items
                .into_iter()
                .filter_map(|item| match item {
                    Value::Tuple(kv) | Value::List(kv) if kv.len() == 2 => {
                        let mut kv = kv.into_iter();
                        Some((kv.next()?, kv.next()?))
                    }
                    _ => None,
                })
                .collect(),
            _ => Vec::new(),
        })),
        ("torch._utils", "_rebuild_tensor_v2") | ("torch._utils", "_rebuild_tensor") => {
            let [Value::Storage(storage), offset, shape, stride, ..] = args.as_slice() else {
                return Err("malformed tensor record in pickle".into());
            };
            Ok(Value::Tensor(TensorRef {
                storage: storage.clone(),
                offset: as_usize(offset)?,
                shape: as_usize_list(shape)?,
                stride: as_usize_list(stride)?,
            }))
        }
        // nn.Parameter saved whole: (tensor, requires_grad, backward_hooks).
        ("torch._utils", "_rebuild_parameter") => args
            .into_iter()
            .next()
            .ok_or_else(|| "malformed parameter record in pickle".to_string()),
        _ => Ok(Value::Object {
            class: format!("{module}.{name}"),
            args,
            state: None,
        }),
    }
}

/// `('storage', torch.HalfStorage, '0', 'cpu', numel)` names a data file.
fn persistent_load(id: Value) -> Result<Value, String> {
    let Value::Tuple(items) = id else {
        return Err("persistent id is not a tuple".into());
    };
    match items.as_slice() {
        [Value::Str(kind), Value::Global(_, class), Value::Str(key), ..] if kind == "storage" => {
            let element = Element::from_storage_class(class)
                .ok_or_else(|| format!("unsupported storage type {class}"))?;
            Ok(Value::Storage(StorageRef {
                element,
                key: key.clone(),
            }))
        }
        _ => Err("unsupported persistent id in pickle".into()),
    }
}

/// Read one pickled object.
pub fn unpickle(data: &[u8]) -> Result<Value, String> {
    let mut r = Reader { data, pos: 0 };
    let mut stack: Vec<Item> = Vec::new();
    let mut memo: HashMap<u32, Value> = HashMap::new();
    loop {
        let op = r.u8()?;
        match op {
            0x80 => {
                r.u8()?; // PROTO
            }
            0x95 => {
                r.u64()?; // FRAME
            }
            b'.' => return pop(&mut stack),
            b'(' => stack.push(Item::Mark),
            b'N' => stack.push(Item::Value(Value::None)),
            0x88 => stack.push(Item::Value(Value::Bool(true))),
            0x89 => stack.push(Item::Value(Value::Bool(false))),
            b'K' => {
                let v = r.u8()? as i64;
                stack.push(Item::Value(Value::Int(v)));
            }
            b'M' => {
                let v = r.u16()? as i64;
                stack.push(Item::Value(Value::Int(v)));
            }
            b'J' => {
                let v = r.u32()? as i32 as i64;
                stack.push(Item::Value(Value::Int(v)));
            }
            0x8a => {
                // LONG1: little-endian two's complement of n bytes.
                let n = r.u8()? as usize;
                let bytes = r.take(n)?;
                if n > 8 {
                    return Err("integer too large in pickle".into());
                }
                let mut buf = if bytes.last().is_some_and(|b| b & 0x80 != 0) {
                    [0xffu8; 8]
                } else {
                    [0u8; 8]
                };
                buf[..n].copy_from_slice(bytes);
                stack.push(Item::Value(Value::Int(i64::from_le_bytes(buf))));
            }
            b'G' => {
                let v = f64::from_be_bytes(r.take(8)?.try_into().unwrap());
                stack.push(Item::Value(Value::Float(v)));
            }
            b'X' => {
                let n = r.u32()? as usize;
                stack.push(Item::Value(Value::Str(r.string(n)?)));
            }
            0x8c => {
                let n = r.u8()? as usize;
                stack.push(Item::Value(Value::Str(r.string(n)?)));
            }
            0x8d => {
                let n = r.u64()? as usize;
                stack.push(Item::Value(Value::Str(r.string(n)?)));
            }
            b'U' => {
                let n = r.u8()? as usize;
                stack.push(Item::Value(Value::Str(r.string(n)?)));
            }
            b'T' => {
                let n = r.u32()? as usize;
                stack.push(Item::Value(Value::Str(r.string(n)?)));
            }
            b'B' => {
                let n = r.u32()? as usize;
                stack.push(Item::Value(Value::Bytes(r.take(n)?.to_vec())));
            }
            b'C' => {
                let n = r.u8()? as usize;
                stack.push(Item::Value(Value::Bytes(r.take(n)?.to_vec())));
            }
            b'c' => {
                let module = r.line()?;
                let name = r.line()?;
                stack.push(Item::Value(Value::Global(module, name)));
            }
            0x93 => {
                let name = pop(&mut stack)?;
                let module = pop(&mut stack)?;
                match (module, name) {
                    (Value::Str(module), Value::Str(name)) => {
                        stack.push(Item::Value(Value::Global(module, name)))
                    }
                    _ => return Err("malformed STACK_GLOBAL in pickle".into()),
                }
            }
            b'q' => {
                let id = r.u8()? as u32;
                memo.insert(id, top(&mut stack)?.clone());
            }
            b'r' => {
                let id = r.u32()?;
                memo.insert(id, top(&mut stack)?.clone());
            }
            0x94 => {
                let id = memo.len() as u32;
                memo.insert(id, top(&mut stack)?.clone());
            }
            b'h' => {
                let id = r.u8()? as u32;
                let v = memo.get(&id).ok_or("pickle reads an unset memo slot")?;
                stack.push(Item::Value(v.clone()));
            }
            b'j' => {
                let id = r.u32()?;
                let v = memo.get(&id).ok_or("pickle reads an unset memo slot")?;
                stack.push(Item::Value(v.clone()));
            }
            b'}' => stack.push(Item::Value(Value::Dict(Vec::new()))),
            b']' => stack.push(Item::Value(Value::List(Vec::new()))),
            b')' => stack.push(Item::Value(Value::Tuple(Vec::new()))),
            b't' => {
                let items = pop_to_mark(&mut stack)?;
                stack.push(Item::Value(Value::Tuple(items)));
            }
            0x85 => {
                let a = pop(&mut stack)?;
                stack.push(Item::Value(Value::Tuple(vec![a])));
            }
            0x86 => {
                let b = pop(&mut stack)?;
                let a = pop(&mut stack)?;
                stack.push(Item::Value(Value::Tuple(vec![a, b])));
            }
            0x87 => {
                let c = pop(&mut stack)?;
                let b = pop(&mut stack)?;
                let a = pop(&mut stack)?;
                stack.push(Item::Value(Value::Tuple(vec![a, b, c])));
            }
            b'l' => {
                let items = pop_to_mark(&mut stack)?;
                stack.push(Item::Value(Value::List(items)));
            }
            b'd' => {
                let items = pairs(pop_to_mark(&mut stack)?)?;
                stack.push(Item::Value(Value::Dict(items)));
            }
            b'a' => {
                let item = pop(&mut stack)?;
                match top(&mut stack)? {
                    Value::List(items) => items.push(item),
                    _ => return Err("APPEND to a non-list in pickle".into()),
                }
            }
            b'e' => {
                let new = pop_to_mark(&mut stack)?;
                match top(&mut stack)? {
                    Value::List(items) => items.extend(new),
                    _ => return Err("APPENDS to a non-list in pickle".into()),
                }
            }
            b's' => {
                let v = pop(&mut stack)?;
                let k = pop(&mut stack)?;
                match top(&mut stack)? {
                    Value::Dict(items) => items.push((k, v)),
                    // Item assignment on an opaque object: ignored.
                    Value::Object { .. } => {}
                    _ => return Err("SETITEM on a non-dict in pickle".into()),
                }
            }
            b'u' => {
                let new = pairs(pop_to_mark(&mut stack)?)?;
                match top(&mut stack)? {
                    Value::Dict(items) => items.extend(new),
                    Value::Object { .. } => {}
                    _ => return Err("SETITEMS on a non-dict in pickle".into()),
                }
            }
            b'R' => {
                let args = pop(&mut stack)?;
                let callable = pop(&mut stack)?;
                stack.push(Item::Value(reduce(callable, args)?));
            }
            0x81 => {
                // NEWOBJ: cls.__new__(cls, *args). Never a tensor.
                let args = pop(&mut stack)?;
                let class = pop(&mut stack)?;
                let class = match class {
                    Value::Global(module, name) => format!("{module}.{name}"),
                    other => format!("{other:?}"),
                };
                let args = match args {
                    Value::Tuple(items) => items,
                    other => vec![other],
                };
                stack.push(Item::Value(Value::Object {
                    class,
                    args,
                    state: None,
                }));
            }
            b'b' => {
                let new_state = pop(&mut stack)?;
                // State applied to a dict (an OrderedDict subclass's
                // attributes) or a tensor carries no data we need.
                if let Value::Object { state, .. } = top(&mut stack)? {
                    *state = Some(Box::new(new_state));
                }
            }
            b'Q' => {
                let id = pop(&mut stack)?;
                stack.push(Item::Value(persistent_load(id)?));
            }
            other => {
                return Err(format!(
                    "unsupported pickle opcode 0x{other:02x} at byte {}",
                    r.pos - 1
                ))
            }
        }
    }
}

/// Convert IEEE half-precision bits to `f32`.
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits >> 15) as u32) << 31;
    let exponent = ((bits >> 10) & 0x1f) as u32;
    let fraction = (bits & 0x3ff) as u32;
    let value = match exponent {
        0 if fraction == 0 => 0,
        0 => {
            // Subnormal: renormalize.
            let shift = fraction.leading_zeros() - 21;
            let fraction = (fraction << shift) & 0x3ff;
            ((113 - shift) << 23) | (fraction << 13)
        }
        0x1f => 0x7f80_0000 | (fraction << 13),
        _ => ((exponent + 112) << 23) | (fraction << 13),
    };
    f32::from_bits(sign | value)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn half_floats_convert_exactly() {
        for (bits, expected) in [
            (0x0000u16, 0.0f32),
            (0x3c00, 1.0),
            (0xc000, -2.0),
            (0x3555, 0.333_251_95),
            (0x7bff, 65504.0),
            (0x0001, 5.960_464_5e-8),
            (0x03ff, 6.097_555e-5),
            (0x0400, 6.103_515_6e-5),
        ] {
            assert_eq!(f16_to_f32(bits), expected, "{bits:#06x}");
        }
        assert!(f16_to_f32(0x7c00).is_infinite());
        assert!(f16_to_f32(0x7e00).is_nan());
        assert_eq!(f16_to_f32(0x8000).to_bits(), (-0.0f32).to_bits());
    }

    // pickle.dumps({"a": 1, "b": [1.5, None, True], "c": (2, "x")}, protocol=2)
    #[test]
    fn plain_containers_round_trip() {
        let data: &[u8] = b"\x80\x02}q\x00(X\x01\x00\x00\x00aq\x01K\x01X\x01\x00\x00\x00bq\x02]q\x03(G?\xf8\x00\x00\x00\x00\x00\x00N\x88eX\x01\x00\x00\x00cq\x04K\x02X\x01\x00\x00\x00xq\x05\x86q\x06u.";
        let value = unpickle(data).unwrap();
        assert_eq!(value.get("a"), Some(&Value::Int(1)));
        assert_eq!(
            value.get("b"),
            Some(&Value::List(vec![
                Value::Float(1.5),
                Value::None,
                Value::Bool(true)
            ]))
        );
        assert_eq!(
            value.to_json(),
            serde_json::json!({"a": 1, "b": [1.5, null, true], "c": [2, "x"]})
        );
    }

    #[test]
    fn unknown_callables_stay_inert() {
        // pickle of os.system("true") style payload: GLOBAL, arg tuple, REDUCE.
        let data: &[u8] = b"\x80\x02cos\nsystem\nq\x00X\x04\x00\x00\x00trueq\x01\x85q\x02Rq\x03.";
        let value = unpickle(data).unwrap();
        assert!(matches!(value, Value::Object { ref class, .. } if class == "os.system"));
    }

    #[test]
    fn truncated_input_is_an_error() {
        assert!(unpickle(b"\x80\x02}q\x00(X\x01\x00").is_err());
        assert!(unpickle(b"").is_err());
    }
}
