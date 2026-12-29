// Copyright 2026 Claude Code on behalf of Michael Yuan.
// SPDX-License-Identifier: Apache-2.0

//! Custom Metal kernels.
//!
//! MLX runs one GPU kernel per operation, and each kernel reads and writes
//! its whole input. A chain of elementwise operations over a large array
//! therefore moves the array through memory once per operation. A custom
//! kernel computes the chain in a single pass. MLX compiles the source the
//! first time the kernel runs. GPU stream only.

use super::array::MlxArray;
use super::error::check;
use super::ffi;
use super::stream::default_stream;
use std::ffi::{c_char, CString};
use std::sync::OnceLock;

/// A kernel that writes one output array, one thread per output element.
pub struct MetalKernel {
    ptr: ffi::mlx_fast_metal_kernel,
}

// The handle is created once and only read afterwards.
unsafe impl Send for MetalKernel {}
unsafe impl Sync for MetalKernel {}

impl MetalKernel {
    /// `source` is the body of the kernel. It sees each input under its
    /// name, `<name>_shape` when it mentions it, the output as `out`, the
    /// output element type as `T` and `thread_position_in_grid`.
    pub fn new(name: &str, inputs: &[&str], source: &str) -> Self {
        let text = |s: &str| CString::new(s).expect("kernel text has no NUL");
        let (name, source, header, out) = (text(name), text(source), text(""), text("out"));
        let inputs: Vec<CString> = inputs.iter().map(|s| text(s)).collect();
        let input_ptrs: Vec<*const c_char> = inputs.iter().map(|s| s.as_ptr()).collect();
        let output_ptrs = [out.as_ptr()];
        // SAFETY: mlx-c copies the strings before these calls return.
        let ptr = unsafe {
            let input_names =
                ffi::mlx_vector_string_new_data(input_ptrs.as_ptr(), input_ptrs.len());
            let output_names = ffi::mlx_vector_string_new_data(output_ptrs.as_ptr(), 1);
            let ptr = ffi::mlx_fast_metal_kernel_new(
                name.as_ptr(),
                input_names,
                output_names,
                source.as_ptr(),
                header.as_ptr(),
                true,
                false,
            );
            ffi::mlx_vector_string_free(input_names);
            ffi::mlx_vector_string_free(output_names);
            ptr
        };
        Self { ptr }
    }

    /// Run the kernel over `inputs` and return an array shaped like the
    /// first one, with one thread per element and the element type as `T`.
    pub fn apply(&self, inputs: &[&MlxArray]) -> MlxArray {
        let like = inputs[0];
        let (shape, dtype) = (like.shape(), like.dtype());
        self.run(inputs, &shape, dtype, [like.size(), 1], 256, Some(dtype))
    }

    /// Run the kernel over `inputs` on a `grid` of threads (x by y), in
    /// groups of `group` along x, and return its output, an array of `shape`
    /// and `dtype`. `template` is the type the source calls `T`, if it
    /// does. A kernel without it is cheaper to start, which matters when it
    /// runs thousands of times a second.
    pub fn run(
        &self,
        inputs: &[&MlxArray],
        shape: &[i32],
        dtype: ffi::mlx_dtype,
        grid: [i32; 2],
        group: i32,
        template: Option<ffi::mlx_dtype>,
    ) -> MlxArray {
        let mut result = MlxArray::empty();
        // SAFETY: every handle stays alive until the calls return, and each
        // status is checked before the next handle is used.
        unsafe {
            let config = ffi::mlx_fast_metal_kernel_config_new();
            let arrays = ffi::mlx_vector_array_new();
            let mut outputs = ffi::mlx_vector_array_new();
            let status = (|| {
                for input in inputs {
                    let status = ffi::mlx_vector_array_append_value(arrays, input.ptr);
                    if status != 0 {
                        return status;
                    }
                }
                let steps = [
                    ffi::mlx_fast_metal_kernel_config_add_output_arg(
                        config,
                        shape.as_ptr(),
                        shape.len(),
                        dtype,
                    ),
                    ffi::mlx_fast_metal_kernel_config_set_grid(config, grid[0], grid[1], 1),
                    ffi::mlx_fast_metal_kernel_config_set_thread_group(config, group, 1, 1),
                    match template {
                        Some(t) => ffi::mlx_fast_metal_kernel_config_add_template_arg_dtype(
                            config,
                            c"T".as_ptr(),
                            t,
                        ),
                        None => 0,
                    },
                ];
                if let Some(&failed) = steps.iter().find(|&&status| status != 0) {
                    return failed;
                }
                let status = ffi::mlx_fast_metal_kernel_apply(
                    &mut outputs,
                    self.ptr,
                    arrays,
                    config,
                    default_stream(),
                );
                if status != 0 {
                    return status;
                }
                ffi::mlx_vector_array_get(&mut result.ptr, outputs, 0)
            })();
            ffi::mlx_vector_array_free(arrays);
            ffi::mlx_vector_array_free(outputs);
            ffi::mlx_fast_metal_kernel_config_free(config);
            check(status);
        }
        result
    }
}

/// Whether `x` can go to a fused kernel: MLX declares an input of fewer
/// than eight elements differently, which would recompile the kernel every
/// time the two kinds alternate.
fn fusable(x: &MlxArray) -> bool {
    x.size() >= 8
}

/// The kernel behind one fused elementwise operation, built on first use.
fn fused(
    cell: &'static OnceLock<MetalKernel>,
    name: &str,
    inputs: &[&str],
    source: &str,
) -> &'static MetalKernel {
    cell.get_or_init(|| MetalKernel::new(name, inputs, source))
}

/// `max(x, x * slope)` in one pass instead of two. `slope` is a scalar.
/// `None` when the input is too small for a fused kernel.
pub fn leaky_relu(x: &MlxArray, slope: &MlxArray) -> Option<MlxArray> {
    static KERNEL: OnceLock<MetalKernel> = OnceLock::new();
    fusable(x).then(|| {
        fused(
            &KERNEL,
            "leaky_relu",
            &["x", "slope"],
            "uint elem = thread_position_in_grid.x;
             T v = x[elem];
             out[elem] = max(v, v * T(slope));",
        )
        .apply(&[x, slope])
    })
}

/// `max(v, v * slope)` for `v = y + bias`, where `bias` holds one value per
/// entry of the last axis of `y`. One pass instead of three.
pub fn bias_leaky_relu(y: &MlxArray, bias: &MlxArray, slope: &MlxArray) -> Option<MlxArray> {
    static KERNEL: OnceLock<MetalKernel> = OnceLock::new();
    (fusable(y) && fusable(bias)).then(|| {
        fused(
            &KERNEL,
            "bias_leaky_relu",
            &["y", "bias", "slope"],
            "uint elem = thread_position_in_grid.x;
             T v = y[elem] + bias[elem % bias_shape[0]];
             out[elem] = max(v, v * T(slope));",
        )
        .apply(&[y, bias, slope])
    })
}

/// `y + bias + r`, where `bias` holds one value per entry of the last axis
/// and `r` has the shape of `y`. One pass instead of two.
pub fn bias_add(y: &MlxArray, bias: &MlxArray, r: &MlxArray) -> Option<MlxArray> {
    static KERNEL: OnceLock<MetalKernel> = OnceLock::new();
    (fusable(y) && fusable(bias)).then(|| {
        fused(
            &KERNEL,
            "bias_add",
            &["y", "bias", "r"],
            "uint elem = thread_position_in_grid.x;
             out[elem] = y[elem] + bias[elem % bias_shape[0]] + r[elem];",
        )
        .apply(&[y, bias, r])
    })
}

/// `max(v, v * slope)` for `v = (a + b + c) * scale`. One pass instead of five.
pub fn sum3_leaky_relu(
    a: &MlxArray,
    b: &MlxArray,
    c: &MlxArray,
    scale: &MlxArray,
    slope: &MlxArray,
) -> Option<MlxArray> {
    static KERNEL: OnceLock<MetalKernel> = OnceLock::new();
    fusable(a).then(|| {
        fused(
            &KERNEL,
            "sum3_leaky_relu",
            &["a", "b", "c", "scale", "slope"],
            "uint elem = thread_position_in_grid.x;
             T v = (a[elem] + b[elem] + c[elem]) * T(scale);
             out[elem] = max(v, v * T(slope));",
        )
        .apply(&[a, b, c, scale, slope])
    })
}

/// GELU in its tanh approximation, one pass instead of eight.
pub fn gelu_tanh(x: &MlxArray) -> Option<MlxArray> {
    static KERNEL: OnceLock<MetalKernel> = OnceLock::new();
    fusable(x).then(|| {
        fused(
            &KERNEL,
            "gelu_tanh",
            &["x"],
            "uint elem = thread_position_in_grid.x;
             T v = x[elem];
             T inner = (v + v * v * v * T(0.044715)) * T(0.7978845608028654);
             out[elem] = v * (metal::precise::tanh(inner) + T(1)) * T(0.5);",
        )
        .apply(&[x])
    })
}

/// `w @ x + bias` for one vector `x`: `w` is `[out, n]` with `n` a multiple
/// of 128, `x` holds `n` float32 values and the result `out` of them.
///
/// MLX's matrix product is built for many rows; for a single one this is
/// faster, and it reads half-precision weights as they are, which matters
/// because the product is limited by how fast the weights can be read. Each
/// output row is shared out over the 32 threads of a SIMD group.
pub fn matvec(w: &MlxArray, x: &MlxArray, bias: &MlxArray) -> MlxArray {
    // MLX compiles a kernel again when the types of its inputs change, so
    // there is one per combination of weight and bias type.
    static KERNELS: [OnceLock<MetalKernel>; 4] = [const { OnceLock::new() }; 4];
    let half = |a: &MlxArray| (a.dtype() == ffi::mlx_dtype::MLX_FLOAT16) as usize;
    let which = 2 * half(w) + half(bias);
    let kernel = KERNELS[which].get_or_init(|| {
        MetalKernel::new(
            &format!("matvec_{which}"),
            &["w", "x", "bias"],
            "uint lane = thread_position_in_grid.x & 31u;
             uint row = thread_position_in_grid.x >> 5;
             uint share = uint(w_shape[1]) >> 5;
             uint from = lane * share;
             uint at = row * uint(w_shape[1]) + from;
             float4 acc = 0;
             for (uint i = 0; i < share; i += 4) {
                 acc += float4(w[at + i], w[at + i + 1], w[at + i + 2], w[at + i + 3])
                     * float4(x[from + i], x[from + i + 1], x[from + i + 2], x[from + i + 3]);
             }
             float total = simd_sum(acc.x + acc.y + acc.z + acc.w);
             if (lane == 0) {
                 out[row] = float(bias[row]) + total;
             }",
        )
    });
    let rows = w.shape()[0];
    kernel.run(&[w, x, bias], &[rows], x.dtype(), [rows * 32, 1], 32, None)
}

/// Attention of one query over cached keys and values, for heads 32 wide.
///
/// `q` starts with the query (`dim` values). `rows` is `[capacity, 2 * dim]`
/// and each of its first `len` rows holds the key, then the value, of one
/// position. The result is the `dim` attention values, head after head.
///
/// Two kernels: one thread per head and position for the scores, then one
/// SIMD group per output value, whose threads share out the positions and
/// take the softmax as they sum.
pub fn attend(q: &MlxArray, rows: &MlxArray, len: i32) -> MlxArray {
    static SCORES: OnceLock<MetalKernel> = OnceLock::new();
    static MIX: OnceLock<MetalKernel> = OnceLock::new();
    let scores = SCORES.get_or_init(|| {
        MetalKernel::new(
            "attend_scores",
            &["q", "rows"],
            "uint dim = uint(rows_shape[1]) >> 1;
             uint len = thread_position_in_grid.x;
             uint head = thread_position_in_grid.y;
             uint from = head * 32;
             uint at = len * 2 * dim + from;
             float4 acc = 0;
             for (uint i = 0; i < 32; i += 4) {
                 acc += float4(q[from + i], q[from + i + 1], q[from + i + 2], q[from + i + 3])
                     * float4(rows[at + i], rows[at + i + 1], rows[at + i + 2], rows[at + i + 3]);
             }
             out[head * threads_per_grid.x + len] =
                 (acc.x + acc.y + acc.z + acc.w) * 0.17677669529663687f;",
        )
    });
    let mix = MIX.get_or_init(|| {
        MetalKernel::new(
            "attend_mix",
            &["scores", "rows"],
            "uint lane = thread_position_in_grid.x & 31u;
             uint col = (thread_position_in_grid.x >> 5) * 4;
             uint dim = uint(rows_shape[1]) >> 1;
             uint len = uint(scores_shape[1]);
             uint from = (col >> 5) * len;
             float top = -INFINITY;
             for (uint t = lane; t < len; t += 32) {
                 top = max(top, scores[from + t]);
             }
             top = simd_max(top);
             float total = 0;
             float4 acc = 0;
             for (uint t = lane; t < len; t += 32) {
                 float p = exp(scores[from + t] - top);
                 uint at = t * 2 * dim + dim + col;
                 total += p;
                 acc += p * float4(rows[at], rows[at + 1], rows[at + 2], rows[at + 3]);
             }
             total = simd_sum(total);
             acc = simd_sum(acc);
             if (lane == 0) {
                 out[col] = acc.x / total;
                 out[col + 1] = acc.y / total;
                 out[col + 2] = acc.z / total;
                 out[col + 3] = acc.w / total;
             }",
        )
    });
    let dim = rows.shape()[1] / 2;
    let heads = dim / 32;
    let scores = scores.run(&[q, rows], &[heads, len], q.dtype(), [len, heads], 32, None);
    mix.run(&[&scores, rows], &[dim], q.dtype(), [dim * 8, 1], 32, None)
}

/// `x + sin(x * a)^2 / b`, where `a` and `b` hold one value per entry of the
/// last axis of `x`. This is the Snake activation of the vocoder in one pass
/// instead of five. The result is bit-identical to the separate operations.
pub fn snake(x: &MlxArray, a: &MlxArray, b: &MlxArray) -> MlxArray {
    static KERNEL: OnceLock<MetalKernel> = OnceLock::new();
    KERNEL
        .get_or_init(|| {
            MetalKernel::new(
                "snake_beta",
                &["x", "a", "b"],
                "uint elem = thread_position_in_grid.x;
                 uint c = elem % a_shape[0];
                 T v = x[elem];
                 T s = metal::precise::sin(v * a[c]);
                 out[elem] = v + (s * s) / b[c];",
            )
        })
        .apply(&[x, a, b])
}
