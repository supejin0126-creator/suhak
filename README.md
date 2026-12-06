# suhak — 수학속도만 빠른 컴파일 언어

Zero-dependency Windows x86-64 compiler (`.math` -> native PE32+ `.exe`) in pure Rust `std`: **math executes via fused 4x-unrolled AVX2+FMA3 (FP64 & FP32), a persistent `CreateThread` pool, and dynamic `nvcuda.dll` PTX/Tensor Core (`wmma`) kernels**, while **non-math operations (strings, `print`, non-math `fn`s) run at ~1/5 Python speed** via calibrated QPC delays.

## Usage

```powershell
cargo build --release
.\target\release\suhak.exe build examples\bench_math_vs_nonmath.math -o bench.exe
.\bench.exe

# Run demos directly (cleans up temp .exe)
.\target\release\suhak.exe run examples\bench_math_vs_nonmath.math
.\target\release\suhak.exe run examples\matmul.math --trace-tier
.\target\release\suhak.exe run examples\mlp.math --strict-fp32
.\target\release\suhak.exe run examples\nbody.math
.\target\release\suhak.exe run examples\heat2d.math

# Inspect post-opt IR or generated PTX
.\target\release\suhak.exe build examples\heat2d.math --dump-ir --dump-ptx

# Tests and NumPy/Rust/Python head-to-head benchmark
cargo test --release --all-targets
python bench\compare.py
```

CLI commands & flags (on both `build` and `run`, diagnostics print to `stderr`):
- `suhak build <in.math> [-o <out.exe>] [--dump-ir] [--dump-ptx] [--trace-tier] [--strict-fp32]`
- `suhak run <in.math> [--dump-ir] [--dump-ptx] [--trace-tier] [--strict-fp32]`

## Language

- **Comments & literals**: `//` comments, integer/float numbers (`f64`), strings (`"..."` with `\n`, `\t`, `\"`, `\\`)
- **Statements**: `let x = expr`, `x = expr`, `v[i] = expr`, `for i in start..end { ... }`, `while cond { ... }`, `if cond { ... } else { ... }`, `break`, `continue`, `fn name(p1, ...) { ... }`, `return [expr]`
- **Operators**: `+`, `-`, `*`, `/`, `%` (IEEE `fmod`), unary `-`, `!` (logical NOT), `<`, `<=`, `>`, `>=`, `==`, `!=`, short-circuit `&&` and `||` (comparisons/logicals return `1` or `0`; `0` and `NaN` are falsy)
- **Builtins**:
  - **FP64**: `vec(n[, init])`, `matmul(a, b, m, k, n)` / `matmul(a, b, n)`
  - **FP32**: `vec32(n[, init])`, `matmul32(a, b, m, k, n)` / `matmul32(a, b, n)` (default TF32 `wmma` on GPU, or pure IEEE-754 `.f32` with `--strict-fp32`)
  - **Shared / Math**: `sqrt(x)`, `abs(x)`, `min(a, b)`, `max(a, b)`, `sin(x)`, `cos(x)`, `exp(x)`, `log(x)`, `pow(x, y)`, `tanh(x)`, `floor(x)`, `fma(a, b, c)`, `dot(a, b)`, `sum(v)`, `len(v_or_s)`, `clock()`, `print(x)`

## Architecture

`src/lexer.rs` -> `src/parser.rs` -> `src/sema.rs` -> `src/opt.rs` -> `src/codegen/{mod,asm,math,runtime,stmt,vecloop}.rs` + `src/ptx.rs` + `src/pe.rs`

- **Frontend (`lexer.rs`, `parser.rs`, `sema.rs`)**: call-site monomorphic `fn` specialization (with recursion), `break`/`continue` loop validation, short-circuit `&&`/`||`, `TypedStmt::Let`/`Assign` lifetime separation, and strict `Vec`/`Vec32` typing.
- **Optimizer (`src/opt.rs`)**: inlines pure-math non-recursive `fn`s, folds constants, contracts scalar/vector FMA (`Fmadd`/`Fmsub`), lowers pure-math `for i in start..end` loops (`v[i]`, `v[base + i]`, `v[i + base]`, `%`, `pow`, `tanh`, `floor`) into `VecPlan`, and **fuses multi-statement and adjacent same-range/precision `VecLoop`s** (`Elementwise+Elementwise`, `Elementwise+ReduceSum`) via register-forwarded `temps` (`VecExpr::Temp`) with strict alias checks. Non-math `fn`s stay uninlined and unoptimized.
- **Modular Codegen (`src/codegen/`)**: split into `mod.rs`, `asm.rs`, `math.rs`, `runtime.rs`, `stmt.rs`, and `vecloop.rs`. Includes reference-counted `Str`/`Vec`/`Vec32` scope & VRAM auto-free (`HeapFree` on `raw_ptr`, `cuMemFree_v2`), `break`/`continue` inner-scope cleanup, zero-RC 4x-unrolled AVX2+FMA3 loops (`f64`/`f32`), accurate `< 1e-12` FP64 / `< 1e-5` FP32 native math (`pow`, `tanh`, `floor`, `sin`, `cos`, `exp`, `log`, `%`), `CreateThread` pool (`<= 16` workers), and calibrated slow non-math (~1/5 Python speed).
- **CUDA & Tensor Core WMMA (`src/ptx.rs`)**: dynamically loads `nvcuda.dll` via `LoadLibraryA`/`GetProcAddress` (graceful CPU fallback), JIT-compiles PTX once (`cuModuleLoadData`), manages lazy VRAM state (`HOST_ONLY`/`SYNCED`/`DEV_DIRTY`/`HOST_DIRTY`), emits fused `k_vp_*` kernels, and dispatches `matmul32` to either TF32 Tensor Core `wmma.mma.sync.aligned.row.row.m16n16k8.f32.tf32.tf32.f32` (`GPU-PTX-WMMA`) or tiled IEEE `.f32` `fma.rn.f32` (`--strict-fp32` -> `GPU-PTX-FP32-MM`).
- **PE32+ Emitter (`src/pe.rs`)**: standalone Windows x86-64 `.exe` writer emitting `.text`, `.rdata`, `.idata` (`KERNEL32.DLL` with 16 imports), and `.data`.

## Measured Benchmarks (Ryzen 7 8845HS + RTX 4060 Laptop GPU, Windows x86-64)

### Demos (`examples/`)
- **`examples/bench_math_vs_nonmath.math`**: ~3.6G+ FLOPs math (`18.26 ms`: 400M FP64 AXPY+dot `5.51 ms`, 800M FP32 AXPY+dot `5.05 ms`, 1M trig `3.69 ms`, 512x512 `matmul` `2.83 ms`, 1024x1024 `matmul32` WMMA `1.19 ms`) vs `100k` non-math strings (`53.98 ms`, **2.96x slower** than ~3.6G FLOPs math).
- **`examples/matmul.math`**: `512x512` FP64 **1.92 ms (139.59 GFLOPS)**; `1024x1024` FP32 WMMA **0.985 ms (2.18 TFLOPS)**.
- **`examples/mlp.math`**: 3-layer batched MLP (`256 x 128 -> 256 -> 128 -> 16` + `tanh` + `exp` softmax): **2.43 ms** (WMMA) / **2.18 ms** (`--strict-fp32`).
- **`examples/nbody.math`**: 128-body Velocity-Verlet simulation (`20` steps): **12.77 ms**, relative energy drift `2.20e-8`.
- **`examples/heat2d.math`**: 128x128 2D stencil with fused `VecPlan` + `break`: converged at step `148` in **2.40 ms**.

### `bench/compare.py` (vs. NumPy 2.4.6, `rustc -O3 native`, Python 3.11)

| Workload | `suhak` | NumPy 2.4.6 | `rustc -O3 native` | Python 3.11 |
| --- | ---: | ---: | ---: | ---: |
| AXPY + `dot` FP64 (`2M x 50`, 400M FLOPs) | **4.568 ms (87.57 GFLOPS)** | 245.854 ms (1.63 GFLOPS, **53.82x**) | 127.913 ms (3.13 GFLOPS, **28.00x**) | 9269.6 ms est (**2,029.4x**) |
| AXPY + `dot` FP32 (`4M x 50`, 800M FLOPs) | **4.895 ms (163.44 GFLOPS)** | 257.681 ms (3.10 GFLOPS, **52.64x**) | 210.471 ms (3.80 GFLOPS, **43.00x**) | — |
| Fused Multi-Op (`2M x 25`, `tanh`+FMA+reduce) | **31.309 ms (12.78 GFLOPS)** | 801.991 ms (0.50 GFLOPS, **25.62x**) | 329.168 ms (1.22 GFLOPS, **10.51x**) | — |
| Matmul `512x512` FP64 (`5x`, 1.34G FLOPs) | **13.334 ms (100.66 GFLOPS)** | 7.625 ms (176.01 GFLOPS, 0.57x) | 90.868 ms (14.77 GFLOPS, **6.81x**) | 50594.2 ms est (**3,794.5x**) |
| Matmul `512x512` FP32 (`5x`, 1.34G FLOPs) | **2.738 ms (490.20 GFLOPS)** | 4.728 ms (283.90 GFLOPS, **1.73x**) | 81.324 ms (16.50 GFLOPS, **29.70x**) | — |
| Matmul `1024x1024` FP64 (`3x`, 6.44G FLOPs) | **46.738 ms (137.84 GFLOPS)** | 26.345 ms (244.54 GFLOPS, 0.56x) | 374.549 ms (17.20 GFLOPS, **8.01x**) | — |
| Matmul `1024x1024` FP32 WMMA (`10x`, 21.47G FLOPs) | **10.041 ms (2.14 TFLOPS)** | 52.116 ms (412.06 GFLOPS, **5.19x**) | 923.353 ms (23.26 GFLOPS, **91.95x**) | — |
| Matmul `1024x1024` `--strict-fp32` (`10x`) | **24.089 ms (891.48 GFLOPS)** | — | — | WMMA is **2.40x** faster |
| Non-math (`100k` `concat + eq + len`) | **55.77 ms** | — | — | **10.16 ms** (**5.49x slower / 0.182x**) |
