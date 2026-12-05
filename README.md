# suhak — 수학속도만 빠른 컴파일 언어

Zero-dependency Windows x86-64 compiler (`.math` -> native PE32+ `.exe`) in pure Rust `std`: **math executes via 4x-unrolled AVX2+FMA3 (FP64 & FP32), a persistent `CreateThread` pool, and dynamic `nvcuda.dll` PTX/Tensor Core (`wmma`) kernels**, while **non-math operations (strings, `print`, non-math `fn`s) run at ~1/5 Python speed** via calibrated QPC delays.

## Usage

```powershell
cargo build --release
.\target\release\suhak.exe build examples\bench_math_vs_nonmath.math -o bench.exe
.\bench.exe

# Or compile and run directly (cleans up temp .exe)
.\target\release\suhak.exe run examples\bench_math_vs_nonmath.math
.\target\release\suhak.exe run examples\matmul.math --trace-tier

# Inspect IR or generated PTX
.\target\release\suhak.exe build examples\matmul.math --dump-ir --dump-ptx

# Tests and NumPy/Rust/Python head-to-head benchmark
cargo test --release --all-targets
python bench\compare.py
```

CLI commands & flags (on both `build` and `run`, diagnostics print to `stderr`):
- `suhak build <in.math> [-o <out.exe>] [--dump-ir] [--dump-ptx] [--trace-tier]`
- `suhak run <in.math> [--dump-ir] [--dump-ptx] [--trace-tier]`

## Language

- **Comments & literals**: `//` comments, integer/float numbers (`f64`), strings (`"..."` with `\n`, `\t`, `\"`, `\\`)
- **Statements**: `let x = expr`, `x = expr`, `v[i] = expr`, `for i in start..end { ... }`, `while cond { ... }`, `if cond { ... } else { ... }`, `fn name(p1, ...) { ... }`, `return [expr]`
- **Operators**: `+`, `-`, `*`, `/`, unary `-`, `<`, `<=`, `>`, `>=`, `==`, `!=` (comparisons return `1` or `0`; `0` and `NaN` are falsy)
- **Builtins**:
  - **FP64**: `vec(n[, init])`, `matmul(a, b, m, k, n)` / `matmul(a, b, n)`
  - **FP32**: `vec32(n[, init])`, `matmul32(a, b, m, k, n)` / `matmul32(a, b, n)`
  - **Shared / Math**: `sqrt(x)`, `abs(x)`, `min(a, b)`, `max(a, b)`, `sin(x)`, `cos(x)`, `exp(x)`, `log(x)`, `fma(a, b, c)`, `dot(a, b)`, `sum(v)`, `len(v_or_s)`, `clock()`, `print(x)`

## Architecture

`src/lexer.rs` -> `src/parser.rs` -> `src/sema.rs` -> `src/opt.rs` -> `src/codegen.rs` + `src/ptx.rs` + `src/pe.rs`

- **Frontend (`lexer.rs`, `parser.rs`, `sema.rs`)**: call-site monomorphic `fn` specialization (with concrete recursion), separate `TypedStmt::Let`/`Assign` for lexical lifetime tracking, and strict `Vec`/`Vec32` type separation.
- **Optimizer (`src/opt.rs`)**: inlines pure-math non-recursive `fn`s (including inside loops), folds constants, applies algebraic identities, contracts scalar/vector FMA (`Fmadd`/`Fmsub`), and lowers pure-math `for i in start..end` loops (`v[i]`, `v[base + i]`, `v[i + base]`) into `VecPlan` (`f64` or `f32`) with strict alias checks. Non-math `fn`s touching `Str`/`Print` stay uninlined and unoptimized.
- **Scope RC & VRAM Auto-Free (`src/codegen.rs`)**: reference-counted `Str` (`.rdata` literals immortal `rc = -1`) and `Vec`/`Vec32` headers storing exact unaligned `raw_ptr` for `HeapFree` + `cuMemFree_v2(dev_ptr)` on `rc == 0` at block/loop/function exit and temp expressions, with zero RC overhead inside `VecPlan` inner loops.
- **CPU + Thread Pool (`src/codegen.rs`)**: 4x-unrolled AVX2+FMA3 for FP64 (16 `f64`/iter) and FP32 (32 `f32`/iter), hoisted bounds checks, pure-native `sin/cos/exp/log`, `xmm6..xmm15` loop pin allocation, and a persistent `CreateThread` pool (`<= 16` workers).
- **CUDA & Tensor Core WMMA (`src/ptx.rs`, `src/codegen.rs`)**: dynamically loads `nvcuda.dll` via `LoadLibraryA`/`GetProcAddress` (graceful CPU fallback if absent), JIT-compiles PTX once via `cuModuleLoadData`, manages lazy VRAM state (`HOST_ONLY`/`SYNCED`/`DEV_DIRTY`/`HOST_DIRTY`), and dispatches large `matmul32` to a tiled shared-memory TF32 Tensor Core kernel (`wmma.mma.sync.aligned.row.row.m16n16k8.f32.tf32.tf32.f32`, supporting arbitrary non-multiple-of-16 dimensions).
- **Calibrated Slow Non-Math & PE32+ (`src/codegen.rs`, `src/pe.rs`)**: sub-microsecond QPC delays targeting ~1/5 Python 3.11 speed + clean `WriteFile` output; standalone PE32+ emitter (`.text`, `.rdata`, `.idata` with 16 `KERNEL32.DLL` imports, `.data`).

## Measured Benchmarks (Ryzen 7 8845HS + RTX 4060 Laptop GPU, Windows x86-64)

### `examples/bench_math_vs_nonmath.math` & `examples/matmul.math`
- **`bench_math_vs_nonmath.math`**: ~3.6G+ FLOPs math (`400M` FP64 AXPY+dot **6.83 ms**, `800M` FP32 AXPY+dot **6.19 ms**, `1M` trig **3.73 ms**, `512x512` `matmul` **3.59 ms**, `1024x1024` `matmul32` WMMA **0.99 ms**) = **21.32 ms** vs `100k` non-math strings = **58.99 ms** (**2.77x slower** than ~3.6G+ FLOPs math).
- **`examples/matmul.math`**: `512x512` FP64 **2.62 ms (102.56 GFLOPS)**; `1024x1024` FP32 WMMA **1.02 ms (2.11 TFLOPS)**.

### `bench/compare.py` (vs. NumPy 2.4.6, `rustc -O3 native`, Python 3.11)

| Workload | `suhak` | NumPy 2.4.6 | `rustc -O3 native` | Python 3.11 |
| --- | ---: | ---: | ---: | ---: |
| AXPY + `dot` FP64 (`2M x 50`, 400M FLOPs) | **5.872 ms (68.12 GFLOPS)** | 244.230 ms (1.64 GFLOPS, **41.60x**) | 131.076 ms (3.05 GFLOPS, **22.32x**) | 9202.7 ms est (**1,567.3x**) |
| AXPY + `dot` FP32 (`4M x 50`, 800M FLOPs) | **4.910 ms (162.93 GFLOPS)** | 256.848 ms (3.11 GFLOPS, **52.31x**) | 213.614 ms (3.75 GFLOPS, **43.51x**) | — |
| Matmul `512x512` FP64 (`5x`, 1.34G FLOPs) | **11.707 ms (114.65 GFLOPS)** | 7.944 ms (168.95 GFLOPS, 0.68x) | 81.385 ms (16.49 GFLOPS, **6.95x**) | 51457.6 ms est (**4,395.5x**) |
| Matmul `512x512` FP32 (`5x`, 1.34G FLOPs) | **2.920 ms (459.71 GFLOPS)** | 5.129 ms (261.70 GFLOPS, **1.76x**) | 72.347 ms (18.55 GFLOPS, **24.78x**) | — |
| Matmul `1024x1024` FP64 (`3x`, 6.44G FLOPs) | **46.280 ms (139.21 GFLOPS)** | 29.733 ms (216.68 GFLOPS, 0.64x) | 409.477 ms (15.73 GFLOPS, **8.85x**) | — |
| Matmul `1024x1024` FP32 WMMA (`10x`, 21.47G FLOPs) | **11.533 ms (1.86 TFLOPS)** | 58.755 ms (365.50 GFLOPS, **5.09x**) | 819.429 ms (26.21 GFLOPS, **71.05x**) | — |
| Non-math (`100k` `concat + eq + len`) | **54.71 ms** | — | — | **10.69 ms** (**5.12x slower / 0.195x**) |
