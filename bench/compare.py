"""Head-to-head benchmark: `suhak` v5 (--fp16-tc / TF32 WMMA / --strict-fp32 / Fusion) vs NumPy 2.4, rustc -O3, and Python 3.11."""

from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

try:
    import numpy as np
except ImportError:
    np = None

ROOT = Path(__file__).resolve().parent.parent

V64_N, V64_REPS, PY_V64_REPS = 2_000_000, 50, 2
V32_N, V32_REPS = 4_000_000, 50
FUSE_N, FUSE_REPS = 2_000_000, 25
MM512_REPS = 5
MM1024_F64_REPS = 3
MM1024_F32_REPS = 10
MM2048_F32_REPS = 5
PY_MM_N = 128
NONMATH_ITERS = 100_000

SUHAK_MATH_SRC = f"""
// 1a. Warmup + FP64 AXPY + dot
let n64 = {V64_N}
let x64 = vec(n64, 1.25)
let y64 = vec(n64, 0.75)
let a = 0.001
for i in 0..n64 {{ y64[i] = a * x64[i] + y64[i] }}
let w64 = dot(x64, y64)

let t0 = clock()
let acc64 = 0.0
for r in 0..{V64_REPS} {{
    for i in 0..n64 {{ y64[i] = a * x64[i] + y64[i] }}
    acc64 = acc64 + dot(x64, y64)
}}
let t1 = clock()

// 1b. Warmup + FP32 AXPY + dot
let n32 = {V32_N}
let x32 = vec32(n32, 1.25)
let y32 = vec32(n32, 0.75)
for i in 0..n32 {{ y32[i] = a * x32[i] + y32[i] }}
let w32 = dot(x32, y32)

let t2 = clock()
let acc32 = 0.0
for r in 0..{V32_REPS} {{
    for i in 0..n32 {{ y32[i] = a * x32[i] + y32[i] }}
    acc32 = acc32 + dot(x32, y32)
}}
let t3 = clock()

// 1c. Fused multi-op vector pipeline: tmp = 1.5*u + v; out = tanh(tmp)*0.5 + tmp; acc += out*u
let fn_len = {FUSE_N}
let fu = vec(fn_len, 0.4)
let fv = vec(fn_len, 0.2)
let ftmp = vec(fn_len)
let fout = vec(fn_len)
for i in 0..fn_len {{ ftmp[i] = 1.5 * fu[i] + fv[i] }}
for i in 0..fn_len {{ fout[i] = tanh(ftmp[i]) * 0.5 + ftmp[i] }}
let wf = 0.0
for i in 0..fn_len {{ wf = wf + fout[i] * fu[i] }}

let t_f0 = clock()
let facc = 0.0
for r in 0..{FUSE_REPS} {{
    for i in 0..fn_len {{ ftmp[i] = 1.5 * fu[i] + fv[i] }}
    for i in 0..fn_len {{ fout[i] = tanh(ftmp[i]) * 0.5 + ftmp[i] }}
    for i in 0..fn_len {{ facc = facc + fout[i] * fu[i] }}
}}
let t_f1 = clock()

// 2. Matmul 512x512 f64 & f32
let a512_64 = vec(512 * 512, 0.5)
let b512_64 = vec(512 * 512, 0.25)
let wm = matmul(a512_64, b512_64, 512)
let wm0 = wm[0]
let t4 = clock()
let s512_64 = 0.0
for r in 0..{MM512_REPS} {{
    let c = matmul(a512_64, b512_64, 512)
    s512_64 = sum(c)
}}
let t5 = clock()

let a512_32 = vec32(512 * 512, 0.5)
let b512_32 = vec32(512 * 512, 0.25)
let wm32 = matmul32(a512_32, b512_32, 512)
let wm32_0 = wm32[0]
let t6 = clock()
let s512_32 = 0.0
for r in 0..{MM512_REPS} {{
    let c = matmul32(a512_32, b512_32, 512)
    s512_32 = sum(c)
}}
let t7 = clock()

// 3. Matmul 1024x1024 f64
let a1024_64 = vec(1024 * 1024, 0.5)
let b1024_64 = vec(1024 * 1024, 0.25)
let t8 = clock()
let s1024_64 = 0.0
for r in 0..{MM1024_F64_REPS} {{
    let c = matmul(a1024_64, b1024_64, 1024)
    s1024_64 = sum(c)
}}
let t9 = clock()

print(t1 - t0)
print(acc64 + 0.0 * w64)
print(t3 - t2)
print(acc32 + 0.0 * w32)
print(t_f1 - t_f0)
print(facc + 0.0 * wf)
print(t5 - t4)
print(s512_64 + 0.0 * wm0)
print(t7 - t6)
print(s512_32 + 0.0 * wm32_0)
print(t9 - t8)
print(s1024_64)
"""

SUHAK_MM32_MODES_SRC = f"""
// In-place matmul_into eliminates alloc/free overhead to measure pure kernel + WMMA throughput
let a1024 = vec32(1024 * 1024, 0.5)
let b1024 = vec32(1024 * 1024, 0.25)
let c1024 = vec32(1024 * 1024, 0.0)
matmul_into(c1024, a1024, b1024, 1024)
let w1024 = c1024[0]
let t0 = clock()
for r in 0..{MM1024_F32_REPS} {{
    matmul_into(c1024, a1024, b1024, 1024)
}}
let s1024 = sum(c1024)
let t1 = clock()

let a2048 = vec32(2048 * 2048, 0.5)
let b2048 = vec32(2048 * 2048, 0.25)
let c2048 = vec32(2048 * 2048, 0.0)
matmul_into(c2048, a2048, b2048, 2048)
let w2048 = c2048[0]
let t2 = clock()
for r in 0..{MM2048_F32_REPS} {{
    matmul_into(c2048, a2048, b2048, 2048)
}}
let s2048 = sum(c2048)
let t3 = clock()

print(t1 - t0)
print(s1024 + 0.0 * w1024)
print(t3 - t2)
print(s2048 + 0.0 * w2048)
"""

SUHAK_NONMATH_SRC = f"""
let base = "suhak"
let t0 = clock()
let acc = 0.0
for i in 0..{NONMATH_ITERS} {{
    let s = base + "!"
    let eq = s == "suhak!"
    acc = acc + eq + len(s)
}}
let t1 = clock()
print(t1 - t0)
print(acc)
"""

RUST_MATH_SRC = f"""
use std::time::Instant;

fn matmul_f64(a: &[f64], b: &[f64], n: usize) -> f64 {{
    let mut c = vec![0.0_f64; n * n];
    for i in 0..n {{
        for k in 0..n {{
            let aik = a[i * n + k];
            for j in 0..n {{ c[i * n + j] += aik * b[k * n + j]; }}
        }}
    }}
    c.iter().sum()
}}

fn matmul_f32(a: &[f32], b: &[f32], n: usize) -> f64 {{
    let mut c = vec![0.0_f32; n * n];
    for i in 0..n {{
        for k in 0..n {{
            let aik = a[i * n + k];
            for j in 0..n {{ c[i * n + j] += aik * b[k * n + j]; }}
        }}
    }}
    c.iter().map(|&v| v as f64).sum()
}}

fn main() {{
    let n64 = {V64_N}usize;
    let x64 = vec![1.25_f64; n64];
    let mut y64 = vec![0.75_f64; n64];
    let a64 = 0.001_f64;
    for i in 0..n64 {{ y64[i] = a64.mul_add(x64[i], y64[i]); }}
    let w64: f64 = x64.iter().zip(y64.iter()).map(|(u, v)| u * v).sum();
    let t0 = Instant::now();
    let mut acc64 = 0.0_f64;
    for _ in 0..{V64_REPS} {{
        for i in 0..n64 {{ y64[i] = a64.mul_add(x64[i], y64[i]); }}
        let mut s = 0.0_f64;
        for i in 0..n64 {{ s += x64[i] * y64[i]; }}
        acc64 += s;
    }}
    let dt_v64 = t0.elapsed().as_secs_f64();

    let n32 = {V32_N}usize;
    let x32 = vec![1.25_f32; n32];
    let mut y32 = vec![0.75_f32; n32];
    let a32 = 0.001_f32;
    for i in 0..n32 {{ y32[i] = a32.mul_add(x32[i], y32[i]); }}
    let w32: f32 = x32.iter().zip(y32.iter()).map(|(u, v)| u * v).sum();
    let t1 = Instant::now();
    let mut acc32 = 0.0_f64;
    for _ in 0..{V32_REPS} {{
        for i in 0..n32 {{ y32[i] = a32.mul_add(x32[i], y32[i]); }}
        let mut s = 0.0_f32;
        for i in 0..n32 {{ s += x32[i] * y32[i]; }}
        acc32 += s as f64;
    }}
    let dt_v32 = t1.elapsed().as_secs_f64();

    let fn_len = {FUSE_N}usize;
    let fu = vec![0.4_f64; fn_len];
    let fv = vec![0.2_f64; fn_len];
    let mut ftmp = vec![0.0_f64; fn_len];
    let mut fout = vec![0.0_f64; fn_len];
    let tf0 = Instant::now();
    let mut facc = 0.0_f64;
    for _ in 0..{FUSE_REPS} {{
        for i in 0..fn_len {{ ftmp[i] = 1.5 * fu[i] + fv[i]; }}
        for i in 0..fn_len {{ fout[i] = ftmp[i].tanh() * 0.5 + ftmp[i]; }}
        for i in 0..fn_len {{ facc += fout[i] * fu[i]; }}
    }}
    let dt_fuse = tf0.elapsed().as_secs_f64();

    let a512_64 = vec![0.5_f64; 512 * 512];
    let b512_64 = vec![0.25_f64; 512 * 512];
    let t2 = Instant::now();
    let mut s512_64 = 0.0;
    for _ in 0..{MM512_REPS} {{ s512_64 = matmul_f64(&a512_64, &b512_64, 512); }}
    let dt_m512_64 = t2.elapsed().as_secs_f64();

    let a512_32 = vec![0.5_f32; 512 * 512];
    let b512_32 = vec![0.25_f32; 512 * 512];
    let t3 = Instant::now();
    let mut s512_32 = 0.0;
    for _ in 0..{MM512_REPS} {{ s512_32 = matmul_f32(&a512_32, &b512_32, 512); }}
    let dt_m512_32 = t3.elapsed().as_secs_f64();

    let a1024_64 = vec![0.5_f64; 1024 * 1024];
    let b1024_64 = vec![0.25_f64; 1024 * 1024];
    let t4 = Instant::now();
    let s1024_64 = matmul_f64(&a1024_64, &b1024_64, 1024);
    let dt_m1024_64 = t4.elapsed().as_secs_f64();

    let a1024_32 = vec![0.5_f32; 1024 * 1024];
    let b1024_32 = vec![0.25_f32; 1024 * 1024];
    let t5 = Instant::now();
    let s1024_32 = matmul_f32(&a1024_32, &b1024_32, 1024);
    let dt_m1024_32 = t5.elapsed().as_secs_f64();

    println!("{{dt_v64:.9}}");
    println!("{{:.2}}", acc64 + 0.0 * w64);
    println!("{{dt_v32:.9}}");
    println!("{{:.2}}", acc32 + 0.0 * (w32 as f64));
    println!("{{dt_fuse:.9}}");
    println!("{{facc:.2}}");
    println!("{{dt_m512_64:.9}}");
    println!("{{s512_64:.1}}");
    println!("{{dt_m512_32:.9}}");
    println!("{{s512_32:.1}}");
    println!("{{dt_m1024_64:.9}}");
    println!("{{s1024_64:.1}}");
    println!("{{dt_m1024_32:.9}}");
    println!("{{s1024_32:.1}}");
}}
"""


def run(cmd: list[str], cwd: Path | None = None) -> str:
    res = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, check=True)
    return res.stdout.strip()


def bench_python_vec64() -> float:
    x = [1.25] * V64_N
    y = [0.75] * V64_N
    a = 0.001
    t0 = time.perf_counter()
    acc = 0.0
    for _ in range(PY_V64_REPS):
        for i in range(V64_N):
            y[i] = a * x[i] + y[i]
        s = 0.0
        for xi, yi in zip(x, y):
            s += xi * yi
        acc += s
    _ = acc
    return time.perf_counter() - t0


def bench_python_matmul() -> float:
    n = PY_MM_N
    a = [0.5] * (n * n)
    b = [0.25] * (n * n)
    c = [0.0] * (n * n)
    t0 = time.perf_counter()
    for i in range(n):
        row = i * n
        for k in range(n):
            aik = a[row + k]
            bk = k * n
            for j in range(n):
                c[row + j] += aik * b[bk + j]
    return time.perf_counter() - t0


def bench_python_nonmath() -> tuple[float, float]:
    base = "suhak"
    t0 = time.perf_counter()
    acc = 0
    for _ in range(NONMATH_ITERS):
        s = base + "!"
        eq = 1 if s == "suhak!" else 0
        acc += eq + len(s)
    return time.perf_counter() - t0, float(acc)


def bench_numpy() -> dict[str, tuple[float, float]] | None:
    if np is None:
        return None
    out: dict[str, tuple[float, float]] = {}

    x64 = np.full(V64_N, 1.25, dtype=np.float64)
    y64 = np.full(V64_N, 0.75, dtype=np.float64)
    a64 = np.float64(0.001)
    y64 += a64 * x64
    _ = float(np.dot(x64, y64))
    t0 = time.perf_counter()
    acc64 = 0.0
    for _ in range(V64_REPS):
        y64 += a64 * x64
        acc64 += float(np.dot(x64, y64))
    out["v64"] = (time.perf_counter() - t0, acc64)

    x32 = np.full(V32_N, 1.25, dtype=np.float32)
    y32 = np.full(V32_N, 0.75, dtype=np.float32)
    a32 = np.float32(0.001)
    y32 += a32 * x32
    _ = float(np.dot(x32, y32))
    t0 = time.perf_counter()
    acc32 = 0.0
    for _ in range(V32_REPS):
        y32 += a32 * x32
        acc32 += float(np.dot(x32, y32))
    out["v32"] = (time.perf_counter() - t0, acc32)

    fu = np.full(FUSE_N, 0.4, dtype=np.float64)
    fv = np.full(FUSE_N, 0.2, dtype=np.float64)
    _ = float(np.dot(np.tanh(1.5 * fu + fv) * 0.5 + (1.5 * fu + fv), fu))
    t0 = time.perf_counter()
    facc = 0.0
    for _ in range(FUSE_REPS):
        ft = 1.5 * fu + fv
        fo = np.tanh(ft) * 0.5 + ft
        facc += float(np.dot(fo, fu))
    out["fuse"] = (time.perf_counter() - t0, facc)

    for key, n, dtype, reps in [
        ("m512_64", 512, np.float64, MM512_REPS),
        ("m512_32", 512, np.float32, MM512_REPS),
        ("m1024_64", 1024, np.float64, MM1024_F64_REPS),
        ("m1024_32", 1024, np.float32, MM1024_F32_REPS),
        ("m2048_32", 2048, np.float32, MM2048_F32_REPS),
    ]:
        ma = np.full((n, n), 0.5, dtype=dtype)
        mb = np.full((n, n), 0.25, dtype=dtype)
        mc = np.empty((n, n), dtype=dtype)
        np.matmul(ma, mb, out=mc)
        t0 = time.perf_counter()
        for _ in range(reps):
            np.matmul(ma, mb, out=mc)
        s = float(mc.sum())
        out[key] = (time.perf_counter() - t0, s)

    return out


def fmt_rate(flops: float, dt: float) -> str:
    g = flops / dt / 1e9
    return f"{g / 1000.0:6.2f} TFLOPS" if g >= 1000.0 else f"{g:6.2f} GFLOPS"


def main() -> int:
    print("Building suhak release binary...")
    subprocess.run(["cargo", "build", "--release"], cwd=ROOT, check=True)
    suhak_bin = ROOT / "target" / "release" / "suhak.exe"
    if not suhak_bin.exists():
        print(f"Missing {suhak_bin}", file=sys.stderr)
        return 1

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        math_src = tmp_dir / "math.math"
        math_exe = tmp_dir / "math_suhak.exe"
        math_src.write_text(SUHAK_MATH_SRC, encoding="utf-8")

        mm_src = tmp_dir / "mm32.math"
        mm_src.write_text(SUHAK_MM32_MODES_SRC, encoding="utf-8")
        mm_tf32_exe = tmp_dir / "mm_tf32.exe"
        mm_fp16_exe = tmp_dir / "mm_fp16.exe"
        mm_strict_exe = tmp_dir / "mm_strict.exe"

        str_src = tmp_dir / "nonmath.math"
        str_exe = tmp_dir / "nonmath_suhak.exe"
        str_src.write_text(SUHAK_NONMATH_SRC, encoding="utf-8")

        t_b0 = time.perf_counter()
        run([str(suhak_bin), "build", str(math_src), "-o", str(math_exe)])
        run([str(suhak_bin), "build", str(mm_src), "-o", str(mm_tf32_exe)])
        run([str(suhak_bin), "build", str(mm_src), "-o", str(mm_fp16_exe), "--fp16-tc"])
        run([str(suhak_bin), "build", str(mm_src), "-o", str(mm_strict_exe), "--strict-fp32"])
        run([str(suhak_bin), "build", str(str_src), "-o", str(str_exe)])
        build_ms = (time.perf_counter() - t_b0) * 1000.0

        ml = [float(x) for x in run([str(math_exe)]).splitlines()]
        suhak = {
            "v64": (ml[0], ml[1]),
            "v32": (ml[2], ml[3]),
            "fuse": (ml[4], ml[5]),
            "m512_64": (ml[6], ml[7]),
            "m512_32": (ml[8], ml[9]),
            "m1024_64": (ml[10], ml[11]),
        }

        mm_modes = {}
        for label, exe in [("tf32", mm_tf32_exe), ("fp16", mm_fp16_exe), ("strict", mm_strict_exe)]:
            vals = [float(x) for x in run([str(exe)]).splitlines()]
            mm_modes[label] = {
                "m1024_32": (vals[0], vals[1]),
                "m2048_32": (vals[2], vals[3]),
            }

        sl = [float(x) for x in run([str(str_exe)]).splitlines()]
        suhak_str_dt, suhak_str_acc = sl[0], sl[1]

        np_res = bench_numpy()
        py_v64_dt = bench_python_vec64()
        py_mm_dt = bench_python_matmul()
        py_str_dt, py_str_acc = bench_python_nonmath()

        rs_res = None
        if shutil.which("rustc"):
            rs_file = tmp_dir / "bench.rs"
            rs_exe = tmp_dir / "bench_rust.exe"
            rs_file.write_text(RUST_MATH_SRC, encoding="utf-8")
            run(
                [
                    "rustc",
                    "-C",
                    "opt-level=3",
                    "-C",
                    "target-cpu=native",
                    str(rs_file),
                    "-o",
                    str(rs_exe),
                ]
            )
            rl = [float(x) for x in run([str(rs_exe)]).splitlines()]
            rs_res = {
                "v64": (rl[0], rl[1]),
                "v32": (rl[2], rl[3]),
                "fuse": (rl[4], rl[5]),
                "m512_64": (rl[6], rl[7]),
                "m512_32": (rl[8], rl[9]),
                "m1024_64": (rl[10], rl[11]),
                "m1024_32": (rl[12], rl[13]),
            }

        np_ver = f"NumPy {np.__version__}" if np is not None else "NumPy (missing)"
        print(f"\nsuhak compile time (5 programs): {build_ms:.1f} ms")
        print("=" * 80)

        sections = [
            (
                f"1a. AXPY + dot FP64 (N={V64_N:,}, {V64_REPS} reps = 400M FLOPs)",
                "v64",
                4.0 * V64_N * V64_REPS,
                1,
                (4.0 * V64_N * PY_V64_REPS) / py_v64_dt,
            ),
            (
                f"1b. AXPY + dot FP32 (N={V32_N:,}, {V32_REPS} reps = 800M FLOPs)",
                "v32",
                4.0 * V32_N * V32_REPS,
                1,
                None,
            ),
            (
                f"1c. Fused Multi-Op Pipeline (N={FUSE_N:,}, {FUSE_REPS} reps, tanh+FMA+reduce)",
                "fuse",
                8.0 * FUSE_N * FUSE_REPS,
                1,
                None,
            ),
            (
                f"2a. Matmul 512x512 FP64 ({MM512_REPS} reps = {MM512_REPS*2*512**3/1e9:.2f} GFLOPs)",
                "m512_64",
                MM512_REPS * 2.0 * 512**3,
                1,
                (2.0 * PY_MM_N**3) / py_mm_dt,
            ),
            (
                f"2b. Matmul 512x512 FP32 ({MM512_REPS} reps = {MM512_REPS*2*512**3/1e9:.2f} GFLOPs)",
                "m512_32",
                MM512_REPS * 2.0 * 512**3,
                1,
                None,
            ),
            (
                f"3a. Matmul 1024x1024 FP64 ({MM1024_F64_REPS} reps = {MM1024_F64_REPS*2*1024**3/1e9:.2f} GFLOPs)",
                "m1024_64",
                MM1024_F64_REPS * 2.0 * 1024**3,
                MM1024_F64_REPS,
                None,
            ),
        ]

        for title, key, flops, rs_scale, py_flops_per_s in sections:
            s_dt, s_chk = suhak[key]
            print(title)
            print(f"   suhak            : {s_dt*1000:8.3f} ms  ({fmt_rate(flops, s_dt)})  chk={s_chk:.1f}")
            if np_res is not None:
                n_dt, n_chk = np_res[key]
                ratio = (flops / s_dt) / (flops / n_dt)
                print(
                    f"   {np_ver:<16} : {n_dt*1000:8.3f} ms  ({fmt_rate(flops, n_dt)})  chk={n_chk:.1f}  [suhak {ratio:.2f}x]"
                )
            if rs_res is not None:
                r_dt, _ = rs_res[key]
                r_dt_scaled = r_dt * rs_scale
                ratio = (flops / s_dt) / (flops / r_dt_scaled)
                print(
                    f"   rustc -O3 native : {r_dt_scaled*1000:8.3f} ms  ({fmt_rate(flops, r_dt_scaled)})  [suhak {ratio:.2f}x]"
                )
            if py_flops_per_s is not None:
                py_est_ms = (flops / py_flops_per_s) * 1000.0
                ratio = (flops / s_dt) / py_flops_per_s
                print(
                    f"   Python 3.11 (est): {py_est_ms:8.1f} ms  ({py_flops_per_s/1e9:6.4f} GFLOPS)  [suhak {ratio:,.1f}x]"
                )
            print("-" * 80)

        for key, n, reps in [("m1024_32", 1024, MM1024_F32_REPS), ("m2048_32", 2048, MM2048_F32_REPS)]:
            flops = reps * 2.0 * (n ** 3)
            fp16_dt, fp16_chk = mm_modes["fp16"][key]
            tf32_dt, tf32_chk = mm_modes["tf32"][key]
            str_dt, str_chk = mm_modes["strict"][key]
            print(f"3b. Matmul {n}x{n} FP32 Modes ({reps} reps = {flops/1e9:.2f} GFLOPs)")
            print(f"   suhak --fp16-tc  : {fp16_dt*1000:8.3f} ms  ({fmt_rate(flops, fp16_dt)})  chk={fp16_chk:.1f}")
            print(f"   suhak TF32 WMMA  : {tf32_dt*1000:8.3f} ms  ({fmt_rate(flops, tf32_dt)})  chk={tf32_chk:.1f}")
            print(f"   suhak --strict32 : {str_dt*1000:8.3f} ms  ({fmt_rate(flops, str_dt)})  chk={str_chk:.1f}")
            if np_res is not None:
                n_dt, n_chk = np_res[key]
                print(
                    f"   {np_ver:<16} : {n_dt*1000:8.3f} ms  ({fmt_rate(flops, n_dt)})  chk={n_chk:.1f}  [fp16 {n_dt/fp16_dt:.2f}x / tf32 {n_dt/tf32_dt:.2f}x]"
                )
            if rs_res is not None and key in rs_res:
                r_dt = rs_res[key][0] * reps
                print(
                    f"   rustc -O3 native : {r_dt*1000:8.3f} ms  ({fmt_rate(flops, r_dt)})  [fp16 {r_dt/fp16_dt:.1f}x / tf32 {r_dt/tf32_dt:.1f}x]"
                )
            print("-" * 80)

        print(f"4. Non-math strings ({NONMATH_ITERS:,}x concat + eq + len)")
        print(f"   suhak            : {suhak_str_dt*1000:8.2f} ms  acc={suhak_str_acc:.0f}")
        print(f"   Python 3.11      : {py_str_dt*1000:8.2f} ms  acc={py_str_acc:.0f}")
        print(
            f"   -> suhak non-math vs Python: {suhak_str_dt / py_str_dt:.2f}x slower (Python {py_str_dt / suhak_str_dt:.3f}x speed)"
        )
        print("=" * 80)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
