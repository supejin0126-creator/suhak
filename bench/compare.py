"""Compare compiled `suhak` (AVX2/MT/CUDA math + ~1/5x Python strings) vs Python 3 and Rust."""

from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

VEC_N = 2_000_000
VEC_REPS = 50
PY_VEC_REPS = 2
VEC_FLOPS_PER_REP = 4 * VEC_N

MM_N = 512
PY_MM_N = 128
NONMATH_ITERS = 100_000

SUHAK_MATH_SRC = f"""
let n = {VEC_N}
let reps = {VEC_REPS}
let x = vec(n, 1.25)
let y = vec(n, 0.75)
let a = 0.001
// Warmup
for i in 0..n {{
    y[i] = a * x[i] + y[i]
}}
let w0 = dot(x, y)

let t0 = clock()
let acc = 0.0
for r in 0..reps {{
    for i in 0..n {{
        y[i] = a * x[i] + y[i]
    }}
    acc = acc + dot(x, y)
}}
let t1 = clock()

let mn = {MM_N}
let ma = vec(mn * mn, 0.5)
let mb = vec(mn * mn, 0.25)
let mc_warm = matmul(ma, mb, mn)
let mw = mc_warm[0]

let t2 = clock()
let mc = matmul(ma, mb, mn)
let ms = sum(mc)
let t3 = clock()

print(t1 - t0)
print(acc + 0.0 * w0)
print(t3 - t2)
print(ms + 0.0 * mw)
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
fn main() {{
    let n = {VEC_N}usize;
    let reps = {VEC_REPS}usize;
    let x = vec![1.25_f64; n];
    let mut y = vec![0.75_f64; n];
    let a = 0.001_f64;
    for i in 0..n {{ y[i] = a.mul_add(x[i], y[i]); }}
    let w0: f64 = x.iter().zip(y.iter()).map(|(u, v)| u * v).sum();

    let t0 = Instant::now();
    let mut acc = 0.0_f64;
    for _ in 0..reps {{
        for i in 0..n {{ y[i] = a.mul_add(x[i], y[i]); }}
        let mut s = 0.0_f64;
        for i in 0..n {{ s += x[i] * y[i]; }}
        acc += s;
    }}
    let dt_vec = t0.elapsed().as_secs_f64();

    let mn = {MM_N}usize;
    let ma = vec![0.5_f64; mn * mn];
    let mb = vec![0.25_f64; mn * mn];
    let mut mc = vec![0.0_f64; mn * mn];
    let t1 = Instant::now();
    for i in 0..mn {{
        for k in 0..mn {{
            let aik = ma[i * mn + k];
            for j in 0..mn {{
                mc[i * mn + j] += aik * mb[k * mn + j];
            }}
        }}
    }}
    let ms: f64 = mc.iter().sum();
    let dt_mm = t1.elapsed().as_secs_f64();

    println!("{{dt_vec:.9}}");
    println!("{{:.6}}", acc + 0.0 * w0);
    println!("{{dt_mm:.9}}");
    println!("{{ms:.6}}");
}}
"""


def run(cmd: list[str], cwd: Path | None = None) -> str:
    res = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, check=True)
    return res.stdout.strip()


def bench_python_math() -> tuple[float, float]:
    x = [1.25] * VEC_N
    y = [0.75] * VEC_N
    a = 0.001
    t0 = time.perf_counter()
    acc = 0.0
    for _ in range(PY_VEC_REPS):
        for i in range(VEC_N):
            y[i] = a * x[i] + y[i]
        s = 0.0
        for xi, yi in zip(x, y):
            s += xi * yi
        acc += s
    return time.perf_counter() - t0, acc


def bench_python_matmul() -> tuple[float, float]:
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
    return time.perf_counter() - t0, sum(c)


def bench_python_nonmath() -> tuple[float, float]:
    base = "suhak"
    t0 = time.perf_counter()
    acc = 0
    for _ in range(NONMATH_ITERS):
        s = base + "!"
        eq = 1 if s == "suhak!" else 0
        acc += eq + len(s)
    return time.perf_counter() - t0, float(acc)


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

        str_src = tmp_dir / "nonmath.math"
        str_exe = tmp_dir / "nonmath_suhak.exe"
        str_src.write_text(SUHAK_NONMATH_SRC, encoding="utf-8")

        t_b0 = time.perf_counter()
        run([str(suhak_bin), "build", str(math_src), "-o", str(math_exe)])
        run([str(suhak_bin), "build", str(str_src), "-o", str(str_exe)])
        build_ms = (time.perf_counter() - t_b0) * 1000.0

        mlines = run([str(math_exe)]).splitlines()
        suhak_vec_dt = float(mlines[0])
        suhak_vec_acc = float(mlines[1])
        suhak_mm_dt = float(mlines[2])
        suhak_mm_sum = float(mlines[3])

        slines = run([str(str_exe)]).splitlines()
        suhak_str_dt = float(slines[0])
        suhak_str_acc = float(slines[1])

        py_vec_dt, py_vec_acc = bench_python_math()
        py_mm_dt, _ = bench_python_matmul()
        py_str_dt, py_str_acc = bench_python_nonmath()

        suhak_vec_gflops = (VEC_REPS * VEC_FLOPS_PER_REP) / suhak_vec_dt / 1e9
        py_vec_gflops = (PY_VEC_REPS * VEC_FLOPS_PER_REP) / py_vec_dt / 1e9

        mm_flops = 2.0 * (MM_N ** 3)
        suhak_mm_gflops = mm_flops / suhak_mm_dt / 1e9
        py_mm_gflops = (2.0 * (PY_MM_N ** 3)) / py_mm_dt / 1e9

        rs_vec_dt = rs_mm_dt = None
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
            rlines = run([str(rs_exe)]).splitlines()
            rs_vec_dt = float(rlines[0])
            rs_mm_dt = float(rlines[2])

        print(f"\nsuhak compile time (2 programs): {build_ms:.1f} ms")
        print("=" * 72)
        print(f"1. Vector AXPY + dot (N={VEC_N:,}, {VEC_REPS * VEC_FLOPS_PER_REP / 1e6:.0f}M FLOPs)")
        print(f"   suhak            : {suhak_vec_dt*1000:8.3f} ms  ({suhak_vec_gflops:7.2f} GFLOPS)  acc={suhak_vec_acc:.2f}")
        if rs_vec_dt is not None:
            print(f"   rustc -O3 native : {rs_vec_dt*1000:8.3f} ms  ({(VEC_REPS*VEC_FLOPS_PER_REP)/rs_vec_dt/1e9:7.2f} GFLOPS)")
        print(f"   Python 3.11 (est): {py_vec_dt*(VEC_REPS/PY_VEC_REPS)*1000:8.1f} ms  ({py_vec_gflops:7.4f} GFLOPS)  acc_sample={py_vec_acc:.2f}")
        print(f"   -> suhak vs Python: {suhak_vec_gflops / py_vec_gflops:,.1f}x faster")

        print("-" * 72)
        print(f"2. Dense Matmul ({MM_N}x{MM_N}, {mm_flops / 1e6:.1f}M FLOPs)")
        print(f"   suhak            : {suhak_mm_dt*1000:8.3f} ms  ({suhak_mm_gflops:7.2f} GFLOPS)  sum={suhak_mm_sum:.1f}")
        if rs_mm_dt is not None:
            print(f"   rustc -O3 native : {rs_mm_dt*1000:8.3f} ms  ({mm_flops/rs_mm_dt/1e9:7.2f} GFLOPS)")
        print(f"   Python 3.11 (est): {mm_flops/(py_mm_gflops*1e9)*1000:8.1f} ms  ({py_mm_gflops:7.4f} GFLOPS, from {PY_MM_N}x{PY_MM_N})")
        print(f"   -> suhak vs Python: {suhak_mm_gflops / py_mm_gflops:,.1f}x faster")

        print("-" * 72)
        print(f"3. Non-math strings ({NONMATH_ITERS:,}x concat + eq + len)")
        print(f"   suhak            : {suhak_str_dt*1000:8.2f} ms  acc={suhak_str_acc:.0f}")
        print(f"   Python 3.11      : {py_str_dt*1000:8.2f} ms  acc={py_str_acc:.0f}")
        print(f"   -> suhak non-math vs Python: {suhak_str_dt / py_str_dt:.2f}x slower (Python {py_str_dt / suhak_str_dt:.3f}x speed)")
        print("=" * 72)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
