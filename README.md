# suhak — 수학속도만 빠른 컴파일 언어

Zero-dependency Windows x86-64 compiler (`.math` -> native PE32+ `.exe`) in pure Rust `std`: **math executes via fused 4x-unrolled AVX2+FMA3 (FP64 & FP32), a persistent `CreateThread` pool, and dynamic `nvcuda.dll` PTX/Tensor Core (`wmma` TF32 & FP16) kernels**, while **non-math operations (strings, `print`, non-math `fn`s) run at ~1/5 Python speed** via calibrated QPC delays.

## Usage

```powershell
cargo build --release
.\target\release\suhak.exe build examples\bench_math_vs_nonmath.math -o bench.exe
.\bench.exe

# Typecheck/parse only (multi-error diagnostics, no .exe emitted)
.\target\release\suhak.exe check examples\mlp.math

# Run demos directly (cleans up temp .exe)
.\target\release\suhak.exe run examples\bench_math_vs_nonmath.math
.\target\release\suhak.exe run examples\matmul.math --fp16-tc --trace-tier
.\target\release\suhak.exe run examples\mlp.math
.\target\release\suhak.exe run examples\montecarlo.math
.\target\release\suhak.exe run examples\nbody.math
.\target\release\suhak.exe run examples\heat2d.math

# Inspect post-opt IR or generated PTX
.\target\release\suhak.exe build examples\matmul.math --fp16-tc --dump-ir --dump-ptx

# Tests and NumPy/Rust/Python head-to-head benchmark
cargo test --release --all-targets
python bench\compare.py
```

CLI commands & flags (diagnostics print to `stderr`; `--fp16-tc` and `--strict-fp32` are mutually exclusive):
- `suhak check <in.math>`
- `suhak build <in.math> [-o <out.exe>] [--dump-ir] [--dump-ptx] [--trace-tier] [--strict-fp32 | --fp16-tc]`
- `suhak run <in.math> [--dump-ir] [--dump-ptx] [--trace-tier] [--strict-fp32 | --fp16-tc]`

## Language

- **Comments & literals**: `//` comments, integer/float numbers (`f64`), strings (`"..."` with `\n`, `\t`, `\"`, `\\`)
- **Statements**: `let x = expr`, `x = expr`, `v[i] = expr`, `for i in start..end { ... }`, `while cond { ... }`, `if cond { ... } else { ... }`, `break`, `continue`, `fn name(p1, ...) { ... }`, `return [expr]`
- **Operators**: `+`, `-`, `*`, `/`, `%` (IEEE `fmod`), unary `-`, `!` (logical NOT), `<`, `<=`, `>`, `>=`, `==`, `!=`, short-circuit `&&` and `||` (comparisons/logicals return `1` or `0`; `0` and `NaN` are falsy)
- **Builtins**:
  - **FP64**: `vec(n[, init])`, `matmul(a, b, m, k, n)` / `matmul(a, b, n)`, `rand([n[, seed]])`, `randn([n[, seed]])`
  - **FP32**: `vec32(n[, init])`, `matmul32(a, b, m, k, n)` / `matmul32(a, b, n)` (default TF32 `wmma`, `--fp16-tc` FP16 `wmma`, or `--strict-fp32` IEEE `.f32`), `rand32(n[, seed])`, `randn32(n[, seed])`
  - **Linalg & Shared Math**: `matmul_into(c, a, b, m, k, n[, beta])` / `matmul_into(c, a, b, n)`, `transpose(a, rows, cols)`, `argmax(v)`, `sqrt(x)`, `abs(x)`, `min(a, b)`, `max(a, b)`, `sin(x)`, `cos(x)`, `exp(x)`, `log(x)`, `pow(x, y)`, `tanh(x)`, `floor(x)`, `fma(a, b, c)`, `dot(a, b)`, `sum(v)`, `len(v_or_s)`, `clock()`, `print(x)`

## Architecture

`src/lexer.rs` -> `src/parser.rs` -> `src/sema.rs` -> `src/opt.rs` -> `src/codegen/{mod,asm,math,runtime,stmt,vecloop}.rs` + `src/ptx.rs` + `src/pe.rs`

- **Frontend (`lexer.rs`, `parser.rs`, `sema.rs`)**: multi-error recovery across statements/functions without cascade poison spam, monomorphic `fn` specialization (with recursion), `break`/`continue`, short-circuit `&&`/`||`, `TypedStmt::Let`/`Assign` lifetime separation, and strict `Vec`/`Vec32` typing.
- **Optimizer (`src/opt.rs`)**: inlines pure-math non-recursive `fn`s, folds constants, contracts scalar/vector FMA (`Fmadd`/`Fmsub`), lowers pure-math `for i in start..end` loops into `VecPlan`, and fuses multi-statement and adjacent same-range/precision `VecLoop`s (`Elementwise+Elementwise`, `Elementwise+ReduceSum`) via register-forwarded `temps` (`VecExpr::Temp`) with strict alias checks. Non-math `fn`s stay uninlined and unoptimized.
- **Modular Codegen (`src/codegen/`)**: reference-counted `Str`/`Vec`/`Vec32` scope & VRAM auto-free (`HeapFree` on `raw_ptr`, `cuMemFree_v2`), `break`/`continue` cleanup, 4x-unrolled AVX2+FMA3 loops, deterministic SplitMix64 + Box-Muller PRNG, blocked `transpose`/`argmax`/`matmul_into`, `CreateThread` pool (`<= 16` workers), and calibrated slow non-math (~1/5 Python speed).
- **CUDA & Double-Buffered WMMA (`src/ptx.rs`)**: dynamically loads `nvcuda.dll` via `LoadLibraryA`/`GetProcAddress` (graceful CPU fallback), JIT-compiles PTX once (`cuModuleLoadData`), manages lazy VRAM state (`HOST_ONLY`/`SYNCED`/`DEV_DIRTY`/`HOST_DIRTY`), keeps GPU PRNG/transpose/argmax/fused `VecPlan`s VRAM-resident, and runs 2-stage double-buffered tiled Tensor Core kernels (`k_matmul32` TF32 `m16n16k8` default, `k_matmul32_fp16` FP16 `m16n16k16` `.f32.f32` via `--fp16-tc`, or IEEE `k_matmul32_fp32` via `--strict-fp32`).
- **PE32+ Emitter (`src/pe.rs`)**: standalone Windows x86-64 `.exe` writer emitting `.text`, `.rdata`, `.idata` (`KERNEL32.DLL` with 16 imports), and `.data`.

## Measured Benchmarks (Ryzen 7 8845HS + RTX 4060 Laptop GPU, Windows x86-64)

### Demos (`examples/`)
- **`examples/montecarlo.math`**: 4M GPU Monte Carlo Pi = `3.141` (**2.07 ms**), 4M Black-Scholes call option = `8.007535` (**27.17 ms**).
- **`examples/mlp.math`**: 40-epoch MLP forward + backpropagation training (`17.75 ms`), loss `1.527856 -> 0.006773`, accuracy `0.1172 -> 1.0`, `argmax` class `0`.
- **`examples/matmul.math`**: `512x512` FP64 **1.82 ms (147.56 GFLOPS)**; `1024x1024` TF32 WMMA **1.09 ms (1.97 TFLOPS)**; `1024x1024` `--fp16-tc` **0.620 ms (3.46 TFLOPS)**.
- **`examples/nbody.math`**: 128-body Velocity-Verlet (`20` steps): **15.31 ms**, relative energy drift `2.20e-8`.
- **`examples/heat2d.math`**: 128x128 2D stencil with fused `VecPlan` + `break`: converged at step `148` in **2.99 ms**.
- **`examples/bench_math_vs_nonmath.math`**: ~3.6G+ FLOPs math (`21.96 ms`) vs `100k` non-math strings (`57.30 ms`, **2.61x slower** than ~3.6G+ FLOPs math).

### `bench/compare.py` (vs. NumPy 2.4.6, `rustc -O3 native`, Python 3.11)

| Workload | `suhak` | NumPy 2.4.6 | `rustc -O3 native` | Python 3.11 |
| --- | ---: | ---: | ---: | ---: |
| AXPY + `dot` FP64 (`2M x 50`, 400M FLOPs) | **4.663 ms (85.78 GFLOPS)** | 260.163 ms (1.54 GFLOPS, **55.79x**) | 144.654 ms (2.77 GFLOPS, **31.02x**) | 11483.0 ms est (**2,462.6x**) |
| AXPY + `dot` FP32 (`4M x 50`, 800M FLOPs) | **5.456 ms (146.62 GFLOPS)** | 276.238 ms (2.90 GFLOPS, **50.63x**) | 234.566 ms (3.41 GFLOPS, **42.99x**) | — |
| Fused Multi-Op (`2M x 25`, `tanh`+FMA+reduce) | **23.936 ms (16.71 GFLOPS)** | 880.191 ms (0.45 GFLOPS, **36.77x**) | 411.705 ms (0.97 GFLOPS, **17.20x**) | — |
| Matmul `512x512` FP64 (`5x`, 1.34G FLOPs) | **11.917 ms (112.62 GFLOPS)** | 7.391 ms (181.60 GFLOPS, 0.62x) | 98.535 ms (13.62 GFLOPS, **8.27x**) | 55455.9 ms est (**4,653.3x**) |
| Matmul `512x512` FP32 (`5x`, 1.34G FLOPs) | **15.248 ms (88.02 GFLOPS)** | 4.230 ms (317.29 GFLOPS, 0.28x) | 95.482 ms (14.06 GFLOPS, **6.26x**) | — |
| Matmul `1024x1024` FP64 (`3x`, 6.44G FLOPs) | **49.121 ms (131.16 GFLOPS)** | 29.484 ms (218.50 GFLOPS, 0.60x) | 459.961 ms (14.01 GFLOPS, **9.36x**) | — |
| `matmul_into` `1024x1024` `--fp16-tc` (`10x`) | **1.235 ms (17.39 TFLOPS)** | 53.462 ms (401.68 GFLOPS, **43.30x**) | 1271.187 ms (16.89 GFLOPS, **1029.6x**) | — |
| `matmul_into` `1024x1024` TF32 / `--strict-fp32` | **2.226 ms (9.65 TFLOPS)** / 25.679 ms (836.27 GFLOPS) | 53.462 ms (TF32 **24.02x**) | — | — |
| `matmul_into` `2048x2048` TF32 / `--fp16-tc` (`5x`) | **8.596 ms (9.99 TFLOPS)** / **15.909 ms (5.40 TFLOPS)** | 171.154 ms (501.88 GFLOPS, **19.91x** / **10.76x**) | — | `--strict-fp32`: 79.826 ms (1.08 TFLOPS) |
| Non-math (`100k` `concat + eq + len`) | **56.57 ms** | — | — | **11.30 ms** (**5.01x slower / 0.200x**) |
