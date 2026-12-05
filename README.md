# suhak — 수학속도만 빠른 컴파일 언어

Zero-dependency Windows x86-64 compiler (`.math` -> native PE32+ `.exe`) in pure Rust `std`: **math executes via single/multi-threaded AVX2+FMA3 and dynamic `nvcuda.dll` PTX CUDA kernels**, while **non-math operations (strings, `print`, non-math functions) run at ~1/5 Python speed** via calibrated QPC delays.

## Usage

```powershell
cargo build --release
.\target\release\suhak.exe build examples\bench_math_vs_nonmath.math -o bench.exe
.\bench.exe

# Or compile and run directly (cleans up temp .exe)
.\target\release\suhak.exe run examples\bench_math_vs_nonmath.math
.\target\release\suhak.exe run examples\matmul.math

# Tests and comparison benchmark
cargo test --release
python bench\compare.py
```

CLI commands:
- `suhak build <in.math> [-o <out.exe>]`
- `suhak run <in.math>`

## Language

- **Comments & literals**: `//` comments, integer/float numbers (`f64`), strings (`"..."` with `\n`, `\t`, `\"`, `\\`)
- **Statements**: `let x = expr`, `x = expr`, `v[i] = expr`, `for i in start..end { ... }`, `while cond { ... }`, `if cond { ... } else { ... }`, `fn name(p1, ...) { ... }`, `return [expr]`
- **Operators**: `+`, `-`, `*`, `/`, unary `-`, `<`, `<=`, `>`, `>=`, `==`, `!=` (comparisons return `1` or `0`; `0` and `NaN` are falsy)
- **Builtins**: `vec(n[, init])`, `sqrt(x)`, `abs(x)`, `min(a, b)`, `max(a, b)`, `sin(x)`, `cos(x)`, `exp(x)`, `log(x)`, `fma(a, b, c)`, `dot(a, b)`, `sum(v)`, `matmul(a, b, m, k, n)` / `matmul(a, b, n)`, `len(v_or_s)`, `clock()`, `print(x)`

## Architecture

`src/lexer.rs` -> `src/parser.rs` -> `src/sema.rs` -> `src/opt.rs` -> `src/codegen.rs` + `src/ptx.rs` + `src/pe.rs`

- **Frontend (`lexer.rs`, `parser.rs`, `sema.rs`)**: call-site monomorphic specialization for `fn`s (including recursive math functions with concrete arg types) and runtime-checked builtin typing.
- **Optimizer (`src/opt.rs`)**: inlines pure-math non-recursive `fn`s (including inside loops), folds constants (`sin/cos/exp/log` included), applies algebraic identities (`/ const -> * (1/const)`, `* 2 -> +`), contracts scalar/vector FMA (`Fmadd`/`Fmsub`), and lowers pure-math `for i in start..end` loops with `v[i]` / `v[base + i]` / `v[i + base]` into `VecPlan` with strict `Vec` alias checks. Non-math `fn`s touching `Str` or `Print` stay uninlined and unoptimized.
- **CPU + Thread Pool (`src/codegen.rs`)**: Win64 ABI x86-64 + 4x-unrolled AVX2+FMA3 (`ymm`) with hoisted bounds checks, `< 1e-12` pure-native FP64 `sin/cos/exp/log`, `xmm6..xmm15` loop register allocation, and a persistent Win32 `CreateThread` pool (`<= 16` workers) for medium/large CPU fallback.
- **CUDA GPU (`src/ptx.rs`, `src/codegen.rs`)**: dynamically loads `nvcuda.dll` via `LoadLibraryA`/`GetProcAddress` (gracefully falling back to CPU MT+AVX2 if unavailable), compiles generated FP64 PTX kernels once via `cuModuleLoadData` (including tiled shared-memory `matmul` and `< 1e-12` `sin/cos/exp/log`), and manages 32-byte `Vec` headers `{host_ptr, len, dev_ptr, state}` (`HOST_ONLY`/`SYNCED`/`DEV_DIRTY`/`HOST_DIRTY`) for lazy VRAM residency and minimal PCIe transfers.
- **Calibrated Slow Non-Math**: calibrated QPC sub-microsecond delays (`str + str`, `==`/`!=`, `len(str)`, `print`, unoptimized non-math `fn`s) + single `WriteFile` output targeting ~1/5 Python 3.11 speed.
- **PE32+ Emitter (`src/pe.rs`)**: standalone Windows x86-64 `.exe` writer emitting `.text`, `.rdata`, `.idata` (`KERNEL32.DLL` with 16 imports), and `.data`.

## Measured Benchmarks (Ryzen 7 8845HS + RTX 4060 Laptop GPU, Windows x86-64)

### Math vs. Non-Math (`examples/bench_math_vs_nonmath.math`)
- **400M vector FLOPs** (50x 2M AXPY via inlined `fn` + `dot`): **5.68 ms**
- **1M trig evaluations** (`sin^2 + cos^2`): **4.46 ms** (`trig_sum = 999999.999999999884`)
- **512 x 512 `matmul`** (268.4M FLOPs): **3.25 ms**
- **Total math (~670M+ FLOPs)**: **13.38 ms**
- **100k non-math string loop** (`concat + eq + len`): **47.63 ms** (**3.56x slower** than ~670M+ FLOPs math)

### Dense Matrix Multiply (`examples/matmul.math`, 512 x 512, 268.4M FLOPs)
- Elapsed: **2.20 ms** (**121.98 GFLOPS**)

### `bench/compare.py`

| Workload | `suhak` | `rustc -O3 native` | Python 3.11 | Comparison |
| --- | ---: | ---: | ---: | --- |
| AXPY + `dot` (`N=2M`, 400M FLOPs) | **5.107 ms (78.32 GFLOPS)** | 134.218 ms (2.98 GFLOPS) | 9014.2 ms (est, 0.0444 GFLOPS) | **1,765.0x faster** than Python |
| Matmul (`512x512`, 268.4M FLOPs) | **2.178 ms (123.25 GFLOPS)** | 14.714 ms (18.24 GFLOPS) | 10328.1 ms (est, 0.0260 GFLOPS) | **4,742.0x faster** than Python |
| 100k non-math (`concat + eq + len`) | **44.96 ms** | — | **10.37 ms** | **4.34x slower** (**0.231x** Python speed) |
