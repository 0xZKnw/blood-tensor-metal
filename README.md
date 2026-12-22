# blood-tensor-metal

Small FP32 tensor kernels for Apple Metal, packaged as `tensor_metal` for Blood
0.0.19. Requires macOS on a Metal-capable GPU (32-lane SIMD, at least 256
threads per threadgroup). The [blood-metal](https://github.com/0xZKnw/blood-metal)
FFI package is fetched at the revision pinned in `package.lock`.

The Makefile uses `~/.blood/bin/blood` by default; set `BLOOD=/path/to/blood`
if the compiler is installed elsewhere. `make check` and `make test` fetch the
pinned dependency with `git` on first use, so they need network access initially.

```sh
make test        # blood pkg fetch && blood test --release
make check       # blood pkg fetch && blood check
make integration # optional CPU-vs-GPU smoke test against blood-tensor/tensor
```

## Optional integration smoke test

`make integration` checks the GPU kernels against the CPU `tensor` package from
[blood-tensor](https://github.com/0xZKnw/blood-tensor). If a sibling checkout is
present at `../blood-tensor/tensor`, the script uses it; otherwise it clones the
public repository at `de137ab` into the throwaway scratch directory. To use another local
checkout, set `TENSOR_UPSTREAM=/path/to/tensor`; to test another public
repository or revision, set `TENSOR_REPO` or `TENSOR_REV` to bypass sibling
discovery. An explicit `TENSOR_UPSTREAM` takes precedence. The
script locates the compiler at `~/.blood/bin/blood` (override with
`BLOOD=/path/to/blood`), then creates a throwaway workspace under `mktemp -d`,
copies the CPU `tensor` package and this `tensor_metal` package into it, reuses
this repository's `package.lock` for the pinned Metal dependency, and removes
the scratch directory on exit via a path-checked cleanup trap. No upstream
`tensor` source is copied into this repository.

In the scratch workspace the integration entry uses deterministic inputs and
compares the CPU chain `tensor.from_f32(...).matmul(...).softmax()` with the
GPU chain `Kernels.matmul` then `Kernels.softmax` through device buffers on one
`metal.Encoder`. It prints per-shape and overall maximum finite absolute error,
requires every result to be finite and within `0.0005`, and covers four small
shapes: `17x19x23`, `5x37x32` (vocab32), `33x65x31` and `1x3x32`.

This smoke test is optional and not part of `make test`: it depends on the
upstream CPU package staying buildable and API-compatible, needs a Metal GPU,
and is a correctness check rather than a benchmark. If the upstream checkout
cannot be found or cloned, or its API has changed, the target fails with a
build/report error instead of modifying upstream sources; fix or update the
checkout via `TENSOR_UPSTREAM`, `TENSOR_REPO` or `TENSOR_REV` and rerun.

All operations encode into a caller-owned `metal.Encoder` and operate on
`metal.Buffer` values from offset 0. The caller ends the encoder, commits,
waits before CPU reads, and closes all resources.

## Kernels

Create the compiled pipeline bundle once per device and reuse it:

```blood
let dev = metal.Device.system_default()?
let kernels = tensor_metal.Kernels.new(dev)?
defer kernels.close()
```

`Kernels.new` compiles the MSL source once with fast-math disabled and keeps
three pipelines (`gemm_tiled`, `add_vec`, `softmax_rows`). Encoding binds
buffers with `Encoder.set_buffers` and passes fixed `[u32; N]` parameter blocks
with `Encoder.set_u32s`, so a valid encode path performs no Blood heap
allocations (covered by a `@budget(max_heap_allocs: 0)` test helper). Closing
the bundle releases those pipelines; close it only after all command buffers
referring to them have completed.

- `Gemm.new(m, k, n, trans_b)` validates a dense GEMM problem with positive
  dimensions and 32-bit element indexing. A is `m x k` row-major; B is `k x n`
  row-major, or `n x k` when `trans_b` is true (computing `A B^T`); C is
  `m x n` row-major. Fields are private and dimensions are revalidated inside
  `Kernels.gemm`, so an invalid value constructed in-package cannot bypass the
  guards.
- `kernels.gemm(enc, a, b, c, g, alpha, beta)` computes
  `C = alpha * op(A) * op(B) + beta * C`. The GEMM kernel uses 32x32 output
  tiles, BK=16 reduction steps, 16x16 threads per group with 2x2 outputs per
  thread, threadgroup-memory tiles, zero-padded edge loads and guarded stores.
  Non-multiple `m`, `k` and `n` work without padded caller buffers. With
  `beta == 0` existing C contents are not read.
- `kernels.matmul(enc, a, b, c, m, k, n)` is `C = A B`.
- `kernels.matmul_transposed_b(enc, a, b, c, m, k, n)` is `C = A B^T` with B
  stored as `n x k`.
- `kernels.add(enc, a, b, c, count)` computes elementwise `C = A + B` over
  `count` FP32 elements.
- `kernels.softmax(enc, x, y, rows, cols)` normalizes each row of a `rows x cols`
  row-major matrix over its last axis. One 256-thread threadgroup handles a row,
  subtracting the row maximum before `exp` and reducing max and sum in
  threadgroup memory, so arbitrary positive `cols` works.
- `matmul(a, b, m, k, n) -> Vec<f32>` is a host convenience function that
  creates and closes its own device, queue, buffers and kernel bundle. It is
  intended for tests and one-off calls, not throughput.

Inputs and outputs must be distinct, non-overlapping buffers for each call.
`Kernels` methods validate shapes and buffer lengths before encoding, so a
validation failure leaves the caller's encoder untouched and usable.

## Limits

- FP32 only; no FP16/BF16, quantization, broadcasting, batching or arbitrary
  leading-dimension strides. Only contiguous row-major layouts and the RHS
  transpose flag are supported.
- Element counts use 32-bit GPU indexing. Each GEMM dimension must be positive
  and `m*k`, `k*n`, `m*n` must each be at most `4294967295`; `add` requires
  `1 <= count <= 4294967295`; `softmax` requires positive `rows` and `cols` with
  `rows*cols <= 4294967295`.
- Buffers must be at least the required byte size; longer buffers are accepted
  and extra elements are ignored (the host `matmul` also accepts longer input
  slices and uses the needed prefix). Kernels bind buffers at offset 0.
- Softmax is numerically stable for finite logits of any magnitude, but does
  not special-case `NaN` or infinities. Very small tail probabilities may
  underflow to zero as usual.
- The host `matmul` convenience allocates and compiles per call. Reuse a
  `Kernels` bundle and caller-managed buffers for repeated work.
- Shader reduction loops use `ulong` counters so dimensions near
  `UINT32_MAX` cannot wrap the loop index; validated element products still
  keep every actual buffer index within 32 bits.
- Tests compare GPU results against an independent CPU reference (f64
  accumulation for GEMM and softmax) on small odd and boundary shapes plus
  validation-error cases; they are correctness tests, not benchmarks.

## Layout

- `tensor_metal/package.blood` — package manifest and pinned Metal dependency.
- `package.lock` — lockfile for the pinned `metal` dependency.
- `tensor_metal/tensor_metal.blood` — typed API (`Gemm`, `Kernels`, `matmul`).
- `tensor_metal/kernels.blood` — Metal Shading Language kernel source.
- `tensor_metal/tensor_metal_tests.blood` — GPU-vs-CPU and error-path tests.
- `integration/package.blood`, `integration/main.blood` — scratch-workspace
  integration entry source (no upstream source vendored).
- `scripts/integration.sh` — optional `make integration` runner.
