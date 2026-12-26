# suhak

[한국어](README.ko.md)

**A small compiled language where math is fast and everything else is deliberately slow.** `.math` source compiles straight to a Windows x86-64 `.exe`, using AVX2+FMA3, a thread pool and, if available, an NVIDIA GPU.

![Platform: Windows x86-64](https://img.shields.io/badge/platform-Windows%20x86--64-blue)
![Written in Rust](https://img.shields.io/badge/written%20in-Rust-orange)
![Crate dependencies: 0](https://img.shields.io/badge/crate%20dependencies-0-brightgreen)

```text
// 4M-sample Monte Carlo estimate of Pi
let n = 4000000
let u = rand32(n, 101)
let v = rand32(n, 202)
let hits = 0.0
for i in 0..n {
    hits = hits + max(0.0, 1.0 - floor(u[i] * u[i] + v[i] * v[i]))
}
print(4.0 * hits / n)
```

The loop is plain scalar-looking code. The compiler turns it into a vectorized plan that can run on the GPU.

> "suhak" (수학) is Korean for "math". Strings, `print` and non-math functions are slowed on purpose with calibrated busy-waits, targeting about 1/5 of Python 3.11 speed. Don't use it for text processing.

## Quick start

You need Windows x86-64, a CPU with AVX2 and FMA3, and Rust. An NVIDIA GPU is optional: without `nvcuda.dll`, math falls back to the CPU.

```powershell
git clone https://github.com/supejin0126-creator/suhak
cd suhak
cargo build --release
.\target\release\suhak.exe run examples\montecarlo.math
```

The example prints an estimate of Pi, a European call option price, and the time each took.

Or write your own `hello.math`:

```text
let n = 100
let v = vec(n)
for i in 0..n { v[i] = (i + 1) * (i + 1) }
print(sum(v))   // sum of squares: 338350
```

```powershell
.\target\release\suhak.exe run hello.math
```

## Why suhak

- **No toolchain behind the compiler.** It writes PE32+ executables and PTX itself, in Rust `std` only. No LLVM, assembler, linker or CUDA SDK.
- **Automatic vectorization and fusion.** Pure-math `for` loops become 4x-unrolled AVX2+FMA3 or CUDA kernels, and adjacent compatible loops are fused.
- **Automatic tiering.** Size thresholds pick single-thread CPU, multi-thread CPU or GPU. They were tuned on a Ryzen 7 8845HS + RTX 4060 Laptop. Use `--trace-tier` to see the choice.
- **Tensor Core matmul.** `matmul32` uses TF32 by default, FP16 with `--fp16-tc`, or IEEE FP32 with `--strict-fp32`.
- **No manual memory management.** Strings and vectors, including VRAM, are reference-counted and freed automatically.

## Benchmarks

Measured by the author on a Ryzen 7 8845HS + RTX 4060 Laptop GPU, against NumPy 2.4.6, `rustc -O3` (native) and Python 3.11. Reproduce with `python bench\compare.py` (needs NumPy).

**Read this first:** the workloads below are large enough for `suhak` to use the **GPU**, while NumPy, Rust and Python run on the **CPU**. The Rust baseline is a plain hand-written loop. These numbers do not compare compilers on equal hardware. NumPy is faster on three of the matmul rows.

| Workload | `suhak` | NumPy | `rustc -O3` | Python |
| --- | ---: | ---: | ---: | ---: |
| AXPY + dot, FP64 (2M x 50) | **4.663 ms** | 260.163 ms | 144.654 ms | 11483.0 ms (est.) |
| AXPY + dot, FP32 (4M x 50) | **5.456 ms** | 276.238 ms | 234.566 ms | — |
| Fused tanh + FMA + reduce (2M x 25) | **23.936 ms** | 880.191 ms | 411.705 ms | — |
| Matmul 512² FP64 (x5) | 11.917 ms | **7.391 ms** | 98.535 ms | 55455.9 ms (est.) |
| Matmul 512² FP32 (x5) | 15.248 ms | **4.230 ms** | 95.482 ms | — |
| Matmul 1024² FP64 (x3) | 49.121 ms | **29.484 ms** | 459.961 ms | — |
| `matmul_into` 1024² FP32 (x10), FP16 mode | **1.235 ms** | 53.462 ms | 1271.187 ms | — |
| `matmul_into` 1024² FP32 (x10), TF32 / strict | **2.226 / 25.679 ms** | 53.462 ms | — | — |
| `matmul_into` 2048² FP32 (x5), TF32 / FP16 / strict | **8.596** / 15.909 / 79.826 ms | 171.154 ms | — | — |
| 100k string concat + eq + len | 56.57 ms | — | — | **11.30 ms** |

TF32 and FP16 trade precision for speed; compare `--strict-fp32` when you need IEEE FP32.

## Examples

| File | What it does |
| --- | --- |
| [`montecarlo.math`](examples/montecarlo.math) | Pi and Black-Scholes option pricing with 4M samples |
| [`mlp.math`](examples/mlp.math) | Trains a 2-layer neural network for 40 epochs |
| [`matmul.math`](examples/matmul.math) | FP64 and FP32 matrix multiplication |
| [`nbody.math`](examples/nbody.math) | 128-body Velocity-Verlet simulation |
| [`heat2d.math`](examples/heat2d.math) | 2D heat stencil with early exit |
| [`bench_math_vs_nonmath.math`](examples/bench_math_vs_nonmath.math) | Fast math next to slow strings |

## CLI

```text
suhak check <in.math>
suhak build <in.math> [-o <out.exe>] [--dump-ir] [--dump-ptx] [--trace-tier] [--strict-fp32 | --fp16-tc]
suhak run   <in.math> [--dump-ir] [--dump-ptx] [--trace-tier] [--strict-fp32 | --fp16-tc]
```

`check` only parses and type-checks, reporting multiple errors. Diagnostics go to `stderr`.

## Language reference

- **Literals and comments:** `//` comments, numbers (`f64`), strings with `\n`, `\t`, `\"`, `\\`
- **Statements:** `let x = expr`, `x = expr`, `v[i] = expr`, `for i in start..end {}`, `while cond {}`, `if cond {} else {}`, `break`, `continue`, `fn name(p1, ...) {}`, `return [expr]`
- **Operators:** `+ - * /`, `%` (IEEE `fmod`), unary `-`, `!`, `< <= > >= == !=`, short-circuit `&&` `||`. Comparisons return `1` or `0`; `0` and `NaN` are falsy.
- **FP64:** `vec(n[, init])`, `matmul(a, b, m, k, n)` / `matmul(a, b, n)`, `rand([n[, seed]])`, `randn([n[, seed]])`
- **FP32:** `vec32(n[, init])`, `matmul32(a, b, m, k, n)` / `matmul32(a, b, n)`, `rand32(n[, seed])`, `randn32(n[, seed])`
- **Shared:** `matmul_into(c, a, b, m, k, n[, beta])` / `matmul_into(c, a, b, n)`, `transpose(a, rows, cols)`, `argmax`, `sqrt`, `abs`, `min`, `max`, `sin`, `cos`, `exp`, `log`, `pow`, `tanh`, `floor`, `fma`, `dot`, `sum`, `len`, `clock`, `print`

## How it works

```text
lexer → parser → sema → opt → codegen (+ ptx) → pe → .exe
```

| Part | Role |
| --- | --- |
| `lexer.rs`, `parser.rs`, `sema.rs` | Error recovery, type checking, function specialization |
| `opt.rs` | Inlining, constant folding, FMA contraction, vectorization, loop fusion |
| `codegen/` | x86-64 machine code, thread pool, memory management |
| `ptx.rs` | CUDA kernels; loads `nvcuda.dll` at run time and manages VRAM |
| `pe.rs` | PE32+ writer |

## Development

```powershell
cargo test --release --all-targets
```

Bug reports and pull requests are welcome. Benchmark results from other hardware are especially useful.

## License

Licensed under the [GNU General Public License v3.0](LICENSE).

---

If this experiment made you curious, a star helps others find it.
