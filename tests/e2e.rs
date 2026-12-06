use std::env;
use std::fs;
use std::path::PathBuf;
use std::process::{Command, Output};
use std::sync::atomic::{AtomicU64, Ordering};

static COUNTER: AtomicU64 = AtomicU64::new(0);

fn suhak_bin() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_suhak"))
}

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        let id = COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = env::temp_dir().join(format!("suhak_e2e_{tag}_{}_{}", std::process::id(), id));
        fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }

    fn write(&self, name: &str, src: &str) -> PathBuf {
        let p = self.0.join(name);
        fs::write(&p, src).unwrap();
        p
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn compile_and_run(tag: &str, src: &str) -> Output {
    let dir = TempDir::new(tag);
    let math_path = dir.write("prog.math", src);
    let exe_path = dir.0.join("prog.exe");
    let build = Command::new(suhak_bin())
        .arg("build")
        .arg(&math_path)
        .arg("-o")
        .arg(&exe_path)
        .output()
        .unwrap();
    assert!(
        build.status.success(),
        "build failed: {}",
        String::from_utf8_lossy(&build.stderr)
    );
    Command::new(&exe_path).output().unwrap()
}

fn run_ok_lines(tag: &str, src: &str) -> Vec<String> {
    let out = compile_and_run(tag, src);
    assert!(
        out.status.success(),
        "program exited {:?}, stderr: {}",
        out.status.code(),
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8(out.stdout)
        .unwrap()
        .lines()
        .map(|s| s.trim_end_matches('\r').to_string())
        .collect()
}

fn assert_num_eq(line: &str, expected: f64, tol: f64) {
    let val: f64 = line
        .trim()
        .parse()
        .unwrap_or_else(|e| panic!("expected float in '{line}': {e}"));
    assert!(
        (val - expected).abs() <= tol,
        "got {val}, expected {expected} (line='{line}')"
    );
}

#[test]
fn arithmetic_precedence_and_control_flow() {
    let lines = run_ok_lines(
        "ctrl",
        r#"
let x = -2 + 3 * 4
print(x)
print((2 + 3) * 4)
print(1 < 2)
print(2 <= 2)
print(3 > 4)
print(2 == 2)
print(2 != 3)

if 0.0 {
    print(999)
} else if 0.0 / 0.0 {
    print(888)
} else if -0.5 {
    print(777)
}

let i = 0
let s = 0
while i < 5 {
    s = s + i
    i = i + 1
}
print(s)
"#,
    );
    assert_num_eq(&lines[0], 10.0, 1e-9);
    assert_num_eq(&lines[1], 20.0, 1e-9);
    assert_num_eq(&lines[2], 1.0, 1e-9);
    assert_num_eq(&lines[3], 1.0, 1e-9);
    assert_num_eq(&lines[4], 0.0, 1e-9);
    assert_num_eq(&lines[5], 1.0, 1e-9);
    assert_num_eq(&lines[6], 1.0, 1e-9);
    assert_num_eq(&lines[7], 777.0, 1e-9);
    assert_num_eq(&lines[8], 10.0, 1e-9);
}

#[test]
fn vector_tail_lengths_and_vecplan() {
    let lines = run_ok_lines(
        "vec_tails",
        r#"
let lens = vec(8)
lens[0] = 0
lens[1] = 1
lens[2] = 3
lens[3] = 5
lens[4] = 15
lens[5] = 16
lens[6] = 17
lens[7] = 33

for idx in 0..8 {
    let n = lens[idx]
    let a = vec(n, 2.0)
    let b = vec(n, 3.0)
    let c = vec(n)
    for i in 0..n {
        c[i] = 2.0 * a[i] + b[i]
    }
    let r = 0.0
    for i in 0..n {
        r = r + a[i] * c[i]
    }
    print(sum(c))
    print(dot(a, c))
    print(r)
    print(len(c))
}
"#,
    );
    let expected_lens = [0.0, 1.0, 3.0, 5.0, 15.0, 16.0, 17.0, 33.0];
    for (idx, &n) in expected_lens.iter().enumerate() {
        let base = idx * 4;
        assert_num_eq(&lines[base], n * 7.0, 1e-9);
        assert_num_eq(&lines[base + 1], n * 14.0, 1e-9);
        assert_num_eq(&lines[base + 2], n * 14.0, 1e-9);
        assert_num_eq(&lines[base + 3], n, 1e-9);
    }
}

#[test]
fn offset_vecplan_and_aliasing_safety() {
    let lines = run_ok_lines(
        "offset_alias",
        r#"
// Non-zero start and offset indexing v[base + i] / v[i + base]
let dst = vec(30, 1.0)
let src = vec(30, 3.0)
let base_d = 2
let base_s = 1
for i in 3..20 {
    dst[base_d + i] = 2.0 * src[i + base_s] + dst[base_d + i]
}
// Indices 5..22 updated from 1.0 to 7.0 (17 elems); remaining 13 elems stay 1.0
print(dst[4])
print(dst[5])
print(dst[21])
print(dst[22])
print(sum(dst))

let red = 0.0
for i in 2..19 {
    red = red + src[i + 1] * dst[2 + i]
}
print(red)

// Aliasing hazard: dst alias read at different offset MUST NOT vectorize
let seq = vec(10, 1.0)
let alias = seq
for i in 0..8 {
    seq[i + 1] = alias[i] + 1.0
}
print(seq[0])
print(seq[8])
print(seq[9])
"#,
    );
    assert_num_eq(&lines[0], 1.0, 1e-9);
    assert_num_eq(&lines[1], 7.0, 1e-9);
    assert_num_eq(&lines[2], 7.0, 1e-9);
    assert_num_eq(&lines[3], 1.0, 1e-9);
    assert_num_eq(&lines[4], 17.0 * 7.0 + 13.0 * 1.0, 1e-9);
    // red: i in 2..19 => dst indices 4..21 (dst[4]=1, dst[5..21]=7 (16 elems))
    assert_num_eq(&lines[5], 3.0 * (1.0 + 16.0 * 7.0), 1e-9);
    assert_num_eq(&lines[6], 1.0, 1e-9);
    assert_num_eq(&lines[7], 9.0, 1e-9);
    assert_num_eq(&lines[8], 1.0, 1e-9);
}

#[test]
fn transcendental_builtins_scalar_and_vector_cpu_gpu() {
    let lines = run_ok_lines(
        "trig_exp_log",
        r#"
// Scalar accuracy checks
print(sin(0.5))
print(cos(0.5))
print(sin(-12.345))
print(cos(123.456))
print(exp(1.5))
print(exp(-20.0))
print(log(2.5))
print(log(1e-8))

// Edge cases
print(log(0.0))
print(log(-1.0))
print(exp(1000.0))
print(exp(-1000.0))
print(sin(1.0 / 0.0))

// Vectorized trig+exp+log on small (17) and large (120000 -> GPU/MT tier)
let s_in = vec(17, 0.4)
let s_out = vec(17)
for i in 0..17 {
    s_out[i] = sin(s_in[i]) * sin(s_in[i]) + cos(s_in[i]) * cos(s_in[i]) + log(exp(s_in[i]))
}
print(sum(s_out))

let l_in = vec(120000, 0.6)
let l_out = vec(120000)
for i in 0..120000 {
    l_out[i] = sin(l_in[i]) * sin(l_in[i]) + cos(l_in[i]) * cos(l_in[i]) + log(exp(l_in[i]))
}
print(sum(l_out))
"#,
    );
    assert_num_eq(&lines[0], 0.5_f64.sin(), 1e-12);
    assert_num_eq(&lines[1], 0.5_f64.cos(), 1e-12);
    assert_num_eq(&lines[2], (-12.345_f64).sin(), 1e-12);
    assert_num_eq(&lines[3], 123.456_f64.cos(), 1e-12);
    assert_num_eq(&lines[4], 1.5_f64.exp(), 1e-12);
    assert_num_eq(&lines[5], (-20.0_f64).exp(), 1e-12);
    assert_num_eq(&lines[6], 2.5_f64.ln(), 1e-12);
    assert_num_eq(&lines[7], 1e-8_f64.ln(), 1e-12);

    assert_eq!(lines[8], "-Inf");
    assert_eq!(lines[9], "NaN");
    assert_eq!(lines[10], "Inf");
    assert_eq!(lines[11], "0");
    assert_eq!(lines[12], "NaN");

    assert_num_eq(&lines[13], 17.0 * 1.4, 1e-10);
    assert_num_eq(&lines[14], 120000.0 * 1.6, 1e-6);
}

#[test]
fn matmul_builtin_and_vram_coherency() {
    let lines = run_ok_lines(
        "matmul_gpu",
        r#"
// Rectangular 2x3 * 3x4
let ra = vec(6)
ra[0] = 1; ra[1] = 2; ra[2] = 3
ra[3] = 4; ra[4] = 5; ra[5] = 6
let rb = vec(12, 1.0)
rb[0] = 2; rb[4] = 0; rb[8] = -1
let rc = matmul(ra, rb, 2, 3, 4)
print(rc[0])
print(rc[1])
print(rc[4])
print(rc[5])
print(len(rc))

// Large square 256x256 (GPU/MT) + CPU write-back coherency check
let n = 256
let a = vec(n * n, 0.5)
let b = vec(n * n, 0.25)
let c = matmul(a, b, n)
print(c[0])
print(sum(c))
// Mutate on CPU after GPU/MT read, then run dot on mutated vec
c[0] = 100.0
let ones = vec(n * n, 1.0)
print(dot(c, ones))
"#,
    );
    assert_num_eq(&lines[0], -1.0, 1e-9);
    assert_num_eq(&lines[1], 6.0, 1e-9);
    assert_num_eq(&lines[2], 2.0, 1e-9);
    assert_num_eq(&lines[3], 15.0, 1e-9);
    assert_num_eq(&lines[4], 8.0, 1e-9);

    let expected_c0 = 256.0 * 0.5 * 0.25;
    let expected_sum = 256.0 * 256.0 * expected_c0;
    assert_num_eq(&lines[5], expected_c0, 1e-9);
    assert_num_eq(&lines[6], expected_sum, 1e-6);
    assert_num_eq(&lines[7], expected_sum - expected_c0 + 100.0, 1e-6);

    let bad_dims = compile_and_run(
        "matmul_bad",
        "let a = vec(4, 1.0)\nlet b = vec(5, 1.0)\nlet c = matmul(a, b, 2)\n",
    );
    assert!(!bad_dims.status.success());
}

#[test]
fn functions_specialization_inlining_and_recursion() {
    let lines = run_ok_lines(
        "fns",
        r#"
fn add(x, y) {
    return x + y
}

fn axpy_kern(a, x, y) {
    let t = a * x
    return t + y
}

fn set_elem(v, idx, val) {
    if idx < 0 { return }
    v[idx] = val
}

// Recursive call preceding base return
fn fact(n) {
    if n > 1 {
        return n * fact(n - 1)
    }
    return 1
}

fn fib(n) {
    if n <= 1 { return n }
    return fib(n - 1) + fib(n - 2)
}

print(add(3, 4))
print(add("su", "hak"))

let x = vec(32, 2.0)
let y = vec(32, 1.0)
for i in 0..32 {
    y[i] = axpy_kern(3.0, x[i], y[i])
}
set_elem(y, 0, 100.0)
set_elem(y, -1, 999.0)
print(y[0])
print(sum(y))
print(fact(6))
print(fib(10))
"#,
    );
    assert_num_eq(&lines[0], 7.0, 1e-9);
    assert_eq!(lines[1], "suhak");
    assert_num_eq(&lines[2], 100.0, 1e-9);
    assert_num_eq(&lines[3], 100.0 + 31.0 * 7.0, 1e-9);
    assert_num_eq(&lines[4], 720.0, 1e-9);
    assert_num_eq(&lines[5], 55.0, 1e-9);
}

#[test]
fn zero_and_reversed_loops_and_vec_builtins() {
    let lines = run_ok_lines(
        "zero_loops",
        r#"
let acc = 42.0
for i in 0..0 {
    acc = acc + 1.0
}
for i in 5..2 {
    acc = acc + 1.0
}
let neg = vec(-4, 9.0)
print(acc)
print(len(neg))
print(sum(neg))
print(dot(neg, neg))

let v = vec(5, -4.0)
let u = vec(5)
for i in 0..len(v) {
    u[i] = max(min(abs(v[i]), 9.0), 1.0)
}
print(sum(u))
print(sqrt(16.0))
print(fma(2.0, 3.0, 4.0))
"#,
    );
    assert_num_eq(&lines[0], 42.0, 1e-9);
    assert_num_eq(&lines[1], 0.0, 1e-9);
    assert_num_eq(&lines[2], 0.0, 1e-9);
    assert_num_eq(&lines[3], 0.0, 1e-9);
    assert_num_eq(&lines[4], 20.0, 1e-9);
    assert_num_eq(&lines[5], 4.0, 1e-9);
    assert_num_eq(&lines[6], 10.0, 1e-9);
}

#[test]
fn negative_zero_large_and_special_float_formatting() {
    let lines = run_ok_lines(
        "floats",
        r#"
print(0.0)
print(-0.0)
print(-42.0)
print(-3.125)
print(1.5e-8)
print(1e15)
print(-1e15)
print(1.0 / 0.0)
print(-1.0 / 0.0)
print(0.0 / 0.0)
"#,
    );
    assert_eq!(lines[0], "0");
    assert_eq!(lines[1], "0");
    assert_eq!(lines[2], "-42");
    assert_eq!(lines[3], "-3.125");
    assert_num_eq(&lines[4], 1.5e-8, 1e-16);
    assert_eq!(lines[5], "1e+15");
    assert_eq!(lines[6], "-1e+15");
    assert_eq!(lines[7], "Inf");
    assert_eq!(lines[8], "-Inf");
    assert_eq!(lines[9], "NaN");
}

#[test]
fn strings_and_escapes() {
    let lines = run_ok_lines(
        "strings",
        r#"
let a = "hi"
let b = a + "\t\"world\"\\"
print(b)
print(len(b))
print(a == "hi")
print(a == "bye")
print(a != "bye")
"#,
    );
    assert_eq!(lines[0], "hi\t\"world\"\\");
    assert_num_eq(&lines[1], 11.0, 1e-9);
    assert_num_eq(&lines[2], 1.0, 1e-9);
    assert_num_eq(&lines[3], 0.0, 1e-9);
    assert_num_eq(&lines[4], 1.0, 1e-9);
}

#[test]
fn runtime_bounds_and_dot_mismatch_fail() {
    let oob = compile_and_run(
        "oob",
        r#"
let v = vec(3, 1.0)
print(v[3])
"#,
    );
    assert!(!oob.status.success());

    let neg_idx = compile_and_run(
        "neg_idx",
        r#"
let v = vec(3, 1.0)
v[-1] = 2.0
"#,
    );
    assert!(!neg_idx.status.success());

    let mismatch = compile_and_run(
        "dot_mismatch",
        r#"
let a = vec(3, 1.0)
let b = vec(4, 1.0)
print(dot(a, b))
"#,
    );
    assert!(!mismatch.status.success());
}

fn count_suhak_temps_in(dir: &std::path::Path) -> usize {
    fs::read_dir(dir)
        .unwrap()
        .filter_map(|e| e.ok())
        .filter(|e| {
            let name = e.file_name();
            let s = name.to_string_lossy();
            s.starts_with("suhak_") && s.ends_with(".exe")
        })
        .count()
}

#[test]
fn cli_run_and_compile_errors_cleanup() {
    let dir = TempDir::new("cli");
    let ok_path = dir.write("ok.math", "print(7 * 6)\n");

    let out = Command::new(suhak_bin())
        .env("TEMP", &dir.0)
        .env("TMP", &dir.0)
        .arg("run")
        .arg(&ok_path)
        .output()
        .unwrap();
    assert!(out.status.success());
    let stdout = String::from_utf8(out.stdout).unwrap();
    assert_num_eq(stdout.trim(), 42.0, 1e-9);
    assert_eq!(0, count_suhak_temps_in(&dir.0), "temp exe leaked in TEMP");

    let bad_path = dir.write("bad.math", "let x = \"a\" + 1\n");
    let bad = Command::new(suhak_bin())
        .env("TEMP", &dir.0)
        .env("TMP", &dir.0)
        .arg("run")
        .arg(&bad_path)
        .output()
        .unwrap();
    assert!(!bad.status.success());
    let stderr = String::from_utf8_lossy(&bad.stderr);
    assert!(stderr.contains("1:"), "expected line:col error, got {stderr}");

    let rt_err_path = dir.write("rt_err.math", "let v = vec(2, 1.0)\nprint(v[9])\n");
    let rt_err = Command::new(suhak_bin())
        .env("TEMP", &dir.0)
        .env("TMP", &dir.0)
        .arg("run")
        .arg(&rt_err_path)
        .output()
        .unwrap();
    assert!(!rt_err.status.success());
    assert_eq!(
        0,
        count_suhak_temps_in(&dir.0),
        "temp exe leaked after runtime failure"
    );
}

#[test]
fn heavy_math_is_much_faster_than_tiny_strings() {
    let lines = run_ok_lines(
        "timing_invariant",
        r#"
let n = 1000000
let x = vec(n, 1.5)
let y = vec(n, 2.0)
for i in 0..n {
    y[i] = 0.001 * x[i] + y[i]
}
let w = dot(x, y)

let t0 = clock()
let acc = 0.0
for r in 0..50 {
    for i in 0..n {
        y[i] = 0.001 * x[i] + y[i]
    }
    acc = acc + dot(x, y)
}
let t1 = clock()

let t2 = clock()
let base = "su"
let str_acc = 0.0
for i in 0..100000 {
    let s = base + "!"
    let eq = s == "su!"
    str_acc = str_acc + eq + len(s)
}
let t3 = clock()

print(acc + 0.0 * w)
print(str_acc)
print(t1 - t0)
print(t3 - t2)
"#,
    );
    assert_num_eq(&lines[1], 400000.0, 1e-9);
    let math_s: f64 = lines[2].trim().parse().unwrap();
    let str_s: f64 = lines[3].trim().parse().unwrap();
    assert!(
        str_s > math_s * 2.0 && str_s > 0.04,
        "expected 100k tiny string ops ({str_s:.6}s) >> 200M FLOPs math ({math_s:.6}s)"
    );
}

#[test]
fn fp32_vec32_and_matmul32_accuracy_and_tails() {
    let lines = run_ok_lines(
        "fp32_all",
        r#"
// Tail lengths covering 0..65 (8-wide & 32-wide AVX2 FP32 + scalar tails)
let lens = vec(8)
lens[0] = 0
lens[1] = 1
lens[2] = 7
lens[3] = 8
lens[4] = 15
lens[5] = 31
lens[6] = 33
lens[7] = 65

for idx in 0..8 {
    let n = lens[idx]
    let a = vec32(n, 2.0)
    let b = vec32(n, 3.0)
    let c = vec32(n)
    for i in 0..n {
        c[i] = 2.0 * a[i] + b[i]
    }
    let r = 0.0
    for i in 0..n {
        r = r + a[i] * c[i]
    }
    print(sum(c))
    print(dot(a, c))
    print(r)
    print(len(c))
}

// Large FP32 GPU trig + AXPY + host mutation coherency
let ln = 200000
let x = vec32(ln, 0.5)
let y = vec32(ln)
for i in 0..ln {
    y[i] = sin(x[i]) * sin(x[i]) + cos(x[i]) * cos(x[i])
}
print(sum(y))
y[0] = 50.0
let ones = vec32(ln, 1.0)
print(dot(y, ones))

// Non-multiple-of-16 rectangular matmul32 (CPU & GPU/WMMA)
let ra = vec32(15, 2.0)
let rb = vec32(20, 1.5)
let rc = matmul32(ra, rb, 3, 5, 4)
print(rc[0])
print(sum(rc))

// Large non-multiple-of-16 matmul32 (260 x 130 * 130 x 265)
let ga = vec32(260 * 130, 0.5)
let gb = vec32(130 * 265, 0.25)
let gc = matmul32(ga, gb, 260, 130, 265)
print(gc[0])
print(gc[260 * 265 - 1])
print(sum(gc))
"#,
    );
    let expected_lens = [0.0, 1.0, 7.0, 8.0, 15.0, 31.0, 33.0, 65.0];
    for (idx, &n) in expected_lens.iter().enumerate() {
        let base = idx * 4;
        assert_num_eq(&lines[base], n * 7.0, 1e-4);
        assert_num_eq(&lines[base + 1], n * 14.0, 1e-4);
        assert_num_eq(&lines[base + 2], n * 14.0, 1e-4);
        assert_num_eq(&lines[base + 3], n, 1e-9);
    }
    let off = 32;
    assert_num_eq(&lines[off], 200000.0, 1.0);
    assert_num_eq(&lines[off + 1], 200049.0, 1.0);
    assert_num_eq(&lines[off + 2], 15.0, 1e-4);
    assert_num_eq(&lines[off + 3], 180.0, 1e-3);
    assert_num_eq(&lines[off + 4], 16.25, 1e-4);
    assert_num_eq(&lines[off + 5], 16.25, 1e-4);
    assert_num_eq(&lines[off + 6], 260.0 * 265.0 * 16.25, 1.0);

    let bad_mm32 = compile_and_run(
        "mm32_bad",
        "let a = vec32(4, 1.0)\nlet b = vec32(5, 1.0)\nlet c = matmul32(a, b, 2)\n",
    );
    assert!(!bad_mm32.status.success());
}

#[test]
fn scope_rc_autofree_strings_and_gpu_vram_stress() {
    let lines = run_ok_lines(
        "rc_stress",
        r#"
fn make_str(a, b) {
    let tmp = a + "-"
    return tmp + b
}

fn make_vec(n, val) {
    let local_tmp = vec(n, 1.0)
    let out = vec(n, val + local_tmp[0] - 1.0)
    return out
}

// Self-reassignment & chained temp expressions (must never UAF)
let s = "a"
for i in 0..5 {
    s = s + "!"
}
print(s)
print(len((s + "x") + ("y" + "z")))
print(("ab" + "cd") == ("a" + "bcd"))

// Returned managed values outlive callee locals
let rs = make_str("su", "hak")
print(rs)
let rv = make_vec(16, 3.0)
let alias_v = rv
rv = vec(16, 9.0)
print(sum(alias_v))
print(sum(rv))

// Stress repeated GPU vec32 & matmul32 allocations inside loop scopes (verifies HeapFree + cuMemFree_v2)
let vram_acc = 0.0
for i in 0..24 {
    let big = vec32(524288, 1.0)
    vram_acc = vram_acc + sum(big)
}
let mm_acc = 0.0
for i in 0..10 {
    let a = vec32(256 * 256, 0.5)
    let b = vec32(256 * 256, 0.25)
    let c = matmul32(a, b, 256)
    mm_acc = mm_acc + c[0]
}
let str_acc = 0.0
let base = "mem"
for i in 0..50000 {
    let t = base + "_ok"
    str_acc = str_acc + len(t)
}
print(vram_acc)
print(mm_acc)
print(str_acc)
"#,
    );
    assert_eq!(lines[0], "a!!!!!");
    assert_num_eq(&lines[1], 9.0, 1e-9);
    assert_num_eq(&lines[2], 1.0, 1e-9);
    assert_eq!(lines[3], "su-hak");
    assert_num_eq(&lines[4], 48.0, 1e-9);
    assert_num_eq(&lines[5], 144.0, 1e-9);
    assert_num_eq(&lines[6], 24.0 * 524288.0, 1.0);
    assert_num_eq(&lines[7], 10.0 * 256.0 * 0.5 * 0.25, 1e-3);
    assert_num_eq(&lines[8], 50000.0 * 6.0, 1e-9);
}

#[test]
fn diagnostic_flags_dump_ir_dump_ptx_trace_tier() {
    let dir = TempDir::new("diag");
    let src = r#"
let a = vec32(256 * 256, 0.5)
let b = vec32(256 * 256, 0.25)
let c = matmul32(a, b, 256)
let x = vec32(1024, 2.0)
let y = vec32(1024, 1.0)
for i in 0..1024 {
    y[i] = 3.0 * x[i] + y[i]
}
print(c[0])
print(sum(y))
"#;
    let math_path = dir.write("diag.math", src);
    let exe_plain = dir.0.join("plain.exe");
    let exe_trace = dir.0.join("trace.exe");

    // 1. Plain build: no trace output on stderr
    let b_plain = Command::new(suhak_bin())
        .args(["build", math_path.to_str().unwrap(), "-o", exe_plain.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(b_plain.status.success());
    let run_plain = Command::new(&exe_plain).output().unwrap();
    assert!(run_plain.status.success());
    assert!(
        run_plain.stderr.is_empty(),
        "expected empty stderr without --trace-tier, got {}",
        String::from_utf8_lossy(&run_plain.stderr)
    );

    // 2. Build with --dump-ir --dump-ptx --trace-tier
    let b_diag = Command::new(suhak_bin())
        .args([
            "build",
            math_path.to_str().unwrap(),
            "-o",
            exe_trace.to_str().unwrap(),
            "--dump-ir",
            "--dump-ptx",
            "--trace-tier",
        ])
        .output()
        .unwrap();
    assert!(b_diag.status.success());
    let b_err = String::from_utf8_lossy(&b_diag.stderr);
    assert!(b_err.contains("VecPlan<f32>"), "missing VecPlan<f32> in IR dump:\n{b_err}");
    assert!(b_err.contains(".entry"), "missing .entry in PTX dump:\n{b_err}");
    assert!(b_err.contains("wmma"), "missing wmma in PTX dump:\n{b_err}");

    let run_trace = Command::new(&exe_trace).output().unwrap();
    assert!(run_trace.status.success());
    let t_err = String::from_utf8_lossy(&run_trace.stderr);
    assert!(
        t_err.contains("CPU-") || t_err.contains("GPU-PTX"),
        "expected tier trace on stderr, got:\n{t_err}"
    );
    let out_lines: Vec<_> = String::from_utf8(run_trace.stdout)
        .unwrap()
        .lines()
        .map(|s| s.trim().to_string())
        .collect();
    assert_num_eq(&out_lines[0], 32.0, 1e-4);
    assert_num_eq(&out_lines[1], 1024.0 * 7.0, 1e-2);

    // 3. `suhak run` with diagnostic flags forwards stderr & cleans up temp exe
    let run_cli = Command::new(suhak_bin())
        .env("TEMP", &dir.0)
        .env("TMP", &dir.0)
        .args(["run", math_path.to_str().unwrap(), "--dump-ir", "--trace-tier"])
        .output()
        .unwrap();
    assert!(run_cli.status.success());
    let r_err = String::from_utf8_lossy(&run_cli.stderr);
    assert!(r_err.contains("VecPlan<f32>"));
    assert!(r_err.contains("CPU-") || r_err.contains("GPU-PTX"));
    assert_eq!(0, count_suhak_temps_in(&dir.0), "temp exe leaked after diag run");
}

#[test]
fn v4_break_continue_rc_and_logical_ops() {
    let lines = run_ok_lines(
        "v4_ctrl_ops",
        r#"
fn inc(c) {
    c[0] = c[0] + 1.0
    return 1.0
}

// Precedence, %, !, short-circuit && and ||
let cnt = vec(1, 0.0)
print(!0)
print(!5)
print(!(0.0 / 0.0))
print(!!5)
print(7.5 % 2.0)
print(-7 % 3)
print(0 && inc(cnt))
print(1 || inc(cnt))
print((0.0 / 0.0) && inc(cnt))
print(cnt[0])
print(1 && inc(cnt))
print(0 || inc(cnt))
print(cnt[0])

// Short-circuit RHS conditional string temps must neither crash nor leak
let s_base = "hi"
let sc_ok = 0.0
for i in 0..20000 {
    let a = (i % 2 == 0) && ((s_base + "!") == "hi!")
    let b = (i % 2 == 0) || ((s_base + "?") == "hi?")
    sc_ok = sc_ok + a + b
}
print(sc_ok)

// break and continue in for/while + inner managed scope cleanup
let sum_for = 0.0
for i in 0..10 {
    let s = s_base + "_loop"
    if i % 2 == 0 {
        let inner = vec(8, 1.0)
        continue
    }
    if i > 6 {
        let exit_v = vec(8, 2.0)
        break
    }
    sum_for = sum_for + i + (len(s) - 7)
}
print(sum_for)

let wi = 0
let sum_w = 0.0
while wi < 10 {
    wi = wi + 1
    let tag = s_base + "_w"
    if wi == 2 { continue }
    if wi == 6 { break }
    sum_w = sum_w + wi + (len(tag) - 4)
}
print(sum_w)
"#,
    );
    assert_num_eq(&lines[0], 1.0, 1e-9);
    assert_num_eq(&lines[1], 0.0, 1e-9);
    assert_num_eq(&lines[2], 1.0, 1e-9);
    assert_num_eq(&lines[3], 1.0, 1e-9);
    assert_num_eq(&lines[4], 1.5, 1e-9);
    assert_num_eq(&lines[5], -1.0, 1e-9);
    assert_num_eq(&lines[6], 0.0, 1e-9);
    assert_num_eq(&lines[7], 1.0, 1e-9);
    assert_num_eq(&lines[8], 0.0, 1e-9);
    assert_num_eq(&lines[9], 0.0, 1e-9);
    assert_num_eq(&lines[10], 1.0, 1e-9);
    assert_num_eq(&lines[11], 1.0, 1e-9);
    assert_num_eq(&lines[12], 2.0, 1e-9);
    assert_num_eq(&lines[13], 30000.0, 1e-9);
    // sum_for: i = 1, 3, 5 => 1+3+5 = 9
    assert_num_eq(&lines[14], 9.0, 1e-9);
    // sum_w: wi = 1, 3, 4, 5 => 13
    assert_num_eq(&lines[15], 13.0, 1e-9);
}

#[test]
fn v4_pow_tanh_floor_and_mod_vectorized() {
    let lines = run_ok_lines(
        "v4_math",
        r#"
// Scalar edge cases and high accuracy
print(pow(2.0, 10.0))
print(pow(-2.0, 3.0))
print(pow(-2.0, 0.5))
print(pow(-5.0, 0.0))
print(pow(0.0, 0.0))
print(pow(0.0, 2.0))
print(pow(0.0, -2.0))
print(pow(2.5, -1.75))
print(tanh(1e-8))
print(tanh(0.75))
print(tanh(50.0))
print(tanh(-50.0))
print(floor(2.9))
print(floor(-2.1))
print(floor(-2.0))

// Vectorized FP64 (small + GPU size)
let a64 = vec(17, 1.5)
let b64 = vec(17)
for i in 0..17 {
    b64[i] = pow(a64[i], 2.5) + tanh(0.5) + floor(3.7) - (7.5 % 2.0)
}
print(sum(b64))

let g64 = vec(100000, 0.8)
let out64 = vec(100000)
for i in 0..100000 {
    out64[i] = pow(g64[i], 3.0) + tanh(g64[i]) + floor(g64[i] * 5.0) + (g64[i] % 0.3)
}
print(sum(out64))

// Vectorized FP32 (GPU size)
let g32 = vec32(100000, 0.8)
let out32 = vec32(100000)
for i in 0..100000 {
    out32[i] = pow(g32[i], 3.0) + tanh(g32[i]) + floor(g32[i] * 5.0) + (g32[i] % 0.3)
}
print(sum(out32))
"#,
    );
    assert_num_eq(&lines[0], 1024.0, 1e-9);
    assert_num_eq(&lines[1], -8.0, 1e-9);
    assert_eq!(lines[2], "NaN");
    assert_num_eq(&lines[3], 1.0, 1e-9);
    assert_num_eq(&lines[4], 1.0, 1e-9);
    assert_num_eq(&lines[5], 0.0, 1e-9);
    assert_eq!(lines[6], "Inf");
    assert_num_eq(&lines[7], 2.5_f64.powf(-1.75), 1e-12);
    assert_num_eq(&lines[8], 1e-8_f64.tanh(), 1e-16);
    assert_num_eq(&lines[9], 0.75_f64.tanh(), 1e-12);
    assert_num_eq(&lines[10], 1.0, 1e-12);
    assert_num_eq(&lines[11], -1.0, 1e-12);
    assert_num_eq(&lines[12], 2.0, 1e-9);
    assert_num_eq(&lines[13], -3.0, 1e-9);
    assert_num_eq(&lines[14], -2.0, 1e-9);

    let elem64 = 1.5_f64.powf(2.5) + 0.5_f64.tanh() + 3.0 - 1.5;
    assert_num_eq(&lines[15], 17.0 * elem64, 1e-10);
    let g_elem = 0.8_f64.powf(3.0) + 0.8_f64.tanh() + 4.0 + (0.8 % 0.3);
    assert_num_eq(&lines[16], 100000.0 * g_elem, 1e-6);
    assert_num_eq(&lines[17], 100000.0 * g_elem, 1.0);
}

#[test]
fn v4_kernel_fusion_and_strict_fp32_precision() {
    let dir = TempDir::new("v4_fusion");
    let fused_src = r#"
let n = 1025
let a = vec(n, 2.0)
let b = vec(n, 3.0)
let t = vec(n)
let out = vec(n)
for i in 0..n {
    t[i] = 1.5 * a[i] + b[i]
}
for i in 0..n {
    out[i] = t[i] * t[i] + 1.0
}
let acc = 0.0
for i in 0..n {
    acc = acc + out[i] * a[i]
}
print(t[0])
print(out[0])
print(acc)

// Non-fusible offset alias hazard must NOT mis-fuse
let h = vec(10, 1.0)
let u = vec(10)
for i in 0..8 {
    u[i] = h[i] + 1.0
}
for i in 0..8 {
    h[i + 1] = u[i] * 2.0
}
print(h[1])
print(h[8])
"#;
    let fused_path = dir.write("fused.math", fused_src);
    let fused_exe = dir.0.join("fused.exe");
    let b = Command::new(suhak_bin())
        .args([
            "build",
            fused_path.to_str().unwrap(),
            "-o",
            fused_exe.to_str().unwrap(),
            "--dump-ir",
        ])
        .output()
        .unwrap();
    assert!(b.status.success());
    let ir = String::from_utf8_lossy(&b.stderr);
    assert!(
        ir.contains("FusedReduce") || ir.contains("temps=[t0="),
        "expected fused VecPlan in IR dump, got:\n{ir}"
    );
    let out = Command::new(&fused_exe).output().unwrap();
    assert!(out.status.success());
    let lines: Vec<_> = String::from_utf8(out.stdout)
        .unwrap()
        .lines()
        .map(|s| s.trim().to_string())
        .collect();
    assert_num_eq(&lines[0], 6.0, 1e-9);
    assert_num_eq(&lines[1], 37.0, 1e-9);
    assert_num_eq(&lines[2], 1025.0 * 74.0, 1e-6);
    assert_num_eq(&lines[3], 4.0, 1e-9);
    assert_num_eq(&lines[4], 4.0, 1e-9);

    // `--strict-fp32` preserves 23-bit mantissa precision lost under 10-bit TF32 WMMA
    let prec_src = r#"
let n = 256
let a = vec32(n * n, 1.0 + 1.0 / 4096.0)
let b = vec32(n * n, 1.0)
let c = matmul32(a, b, n)
print(c[0])
print(c[n * n - 1])
"#;
    let prec_path = dir.write("strict32.math", prec_src);
    let exe_strict = dir.0.join("strict.exe");
    let bs = Command::new(suhak_bin())
        .args([
            "build",
            prec_path.to_str().unwrap(),
            "-o",
            exe_strict.to_str().unwrap(),
            "--strict-fp32",
            "--trace-tier",
            "--dump-ptx",
        ])
        .output()
        .unwrap();
    assert!(bs.status.success());
    let ptx_err = String::from_utf8_lossy(&bs.stderr);
    assert!(ptx_err.contains("k_matmul32_fp32"), "expected strict FP32 kernel in PTX:\n{ptx_err}");

    let rs = Command::new(&exe_strict).output().unwrap();
    assert!(rs.status.success());
    let trace = String::from_utf8_lossy(&rs.stderr);
    assert!(
        trace.contains("GPU-PTX-FP32-MM") || trace.contains("CPU-"),
        "expected FP32 matmul trace, got:\n{trace}"
    );
    let rlines: Vec<_> = String::from_utf8(rs.stdout)
        .unwrap()
        .lines()
        .map(|s| s.trim().to_string())
        .collect();
    assert_num_eq(&rlines[0], 256.0625, 1e-5);
    assert_num_eq(&rlines[1], 256.0625, 1e-5);
}

#[test]
fn v4_examples_demos_run_and_verify() {
    for (path, extra, expect_idx, expect_val, tol) in [
        ("examples/heat2d.math", None, 2usize, 300.0_f64, 299.0_f64),
        ("examples/nbody.math", None, 7usize, 0.0_f64, 1e-2_f64),
        ("examples/montecarlo.math", None, 3usize, std::f64::consts::PI, 0.01_f64),
        ("examples/montecarlo.math", None, 7usize, 8.0214_f64, 0.08_f64),
        ("examples/matmul.math", Some("--fp16-tc"), 11usize, 138.0_f64, 0.5_f64),
        ("examples/matmul.math", Some("--fp16-tc"), 12usize, 4.0_f64, 1e-3_f64),
    ] {
        let mut cmd = Command::new(suhak_bin());
        cmd.arg("run").arg(path);
        if let Some(flag) = extra {
            cmd.arg(flag);
        }
        let out = cmd.output().unwrap();
        assert!(
            out.status.success(),
            "{path} ({extra:?}) failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        let lines: Vec<_> = String::from_utf8(out.stdout)
            .unwrap()
            .lines()
            .map(|s| s.trim().to_string())
            .collect();
        assert_num_eq(&lines[expect_idx], expect_val, tol);
    }

    // Verify mlp.math backprop training converges across default, --fp16-tc, and --strict-fp32
    for flag in [None, Some("--fp16-tc"), Some("--strict-fp32")] {
        let mut cmd = Command::new(suhak_bin());
        cmd.arg("run").arg("examples/mlp.math");
        if let Some(f) = flag {
            cmd.arg(f);
        }
        let out = cmd.output().unwrap();
        assert!(out.status.success(), "mlp failed with {flag:?}");
        let lines: Vec<_> = String::from_utf8(out.stdout)
            .unwrap()
            .lines()
            .map(|s| s.trim().to_string())
            .collect();
        let init_loss: f64 = lines[3].parse().unwrap();
        let final_loss: f64 = lines[4].parse().unwrap();
        let init_acc: f64 = lines[6].parse().unwrap();
        let final_acc: f64 = lines[7].parse().unwrap();
        assert!(
            final_loss < init_loss * 0.25 && final_loss < 0.25,
            "{flag:?}: {init_loss} -> {final_loss}"
        );
        assert!(
            final_acc > init_acc && final_acc >= 0.90,
            "{flag:?}: {init_acc} -> {final_acc}"
        );
        assert_num_eq(&lines[9], 0.0, 1e-6);
    }

    // Ensure no stray .exe files exist in workspace root or examples/
    for dir in [".", "examples"] {
        for entry in fs::read_dir(dir).unwrap().flatten() {
            assert!(
                !entry.file_name().to_string_lossy().ends_with(".exe"),
                "stray exe found in {dir}: {:?}",
                entry.path()
            );
        }
    }
}

#[test]
fn v5_check_multi_errors_and_fp16_flag_validation() {
    let dir = TempDir::new("v5_check");
    let ok_path = dir.write(
        "ok.math",
        "let a = rand32(4, 1)\nlet t = transpose(a, 2, 2)\nprint(argmax(t))\n",
    );
    let ok = Command::new(suhak_bin())
        .args(["check", ok_path.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(ok.status.success());
    assert!(!ok_path.with_extension("exe").exists());

    // Syntax multi-error recovery
    let syn_bad = dir.write("syn_bad.math", "let a = 1 +\nlet b = @\nlet c = )\n");
    let sb = Command::new(suhak_bin())
        .args(["check", syn_bad.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(!sb.status.success());
    let sb_err = String::from_utf8_lossy(&sb.stderr);
    assert!(sb_err.lines().count() >= 3, "expected >=3 syntax errors:\n{sb_err}");

    // Semantic multi-error recovery with poison cascade suppression
    let sem_bad = dir.write(
        "sem_bad.math",
        "let x = \"a\" + 1\nlet y = x + 1\nprint(y)\nlet z = missing + 2\nbreak\n",
    );
    let smb = Command::new(suhak_bin())
        .args(["check", sem_bad.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(!smb.status.success());
    let smb_err = String::from_utf8_lossy(&smb.stderr);
    assert_eq!(smb_err.lines().count(), 3, "expected 3 non-cascading errors:\n{smb_err}");

    // --fp16-tc + --strict-fp32 rejected together
    let conflict = Command::new(suhak_bin())
        .args(["build", ok_path.to_str().unwrap(), "--fp16-tc", "--strict-fp32"])
        .output()
        .unwrap();
    assert!(!conflict.status.success());
}

#[test]
fn v5_prng_determinism_and_statistics() {
    let lines = run_ok_lines(
        "v5_prng",
        r#"
let s0 = rand()
let s1 = rand()
let g0 = randn()
print(s0 >= 0.0 && s0 < 1.0)
print(s0 != s1)
print(g0 == g0)

// Same explicit seed across small (CPU ST), medium (CPU MT), and large (GPU)
let a = rand(17, 777)
let b = rand(17, 777)
let c = rand(20000, 777)
let d = rand(100000, 777)
print(a[0] == b[0] && a[16] == b[16])
print(a[0] == c[0] && a[16] == c[16])
print(a[0] == d[0] && a[16] == d[16])

// Same for rand32 + randn32
let u1 = rand32(17, 999)
let u2 = rand32(100000, 999)
print(u1[0] == u2[0] && u1[16] == u2[16])

// Unseeded consecutive calls differ
let r1 = rand32(16)
let r2 = rand32(16)
print(r1[0] != r2[0])

// Statistical sanity on 100k samples
let u = rand(100000, 55)
let u_mean = sum(u) / 100000.0
let z = randn(100000, 66)
let z_mean = sum(z) / 100000.0
let z_var = dot(z, z) / 100000.0 - z_mean * z_mean
print(u_mean)
print(z_mean)
print(z_var)
"#,
    );
    for i in 0..8 {
        assert_num_eq(&lines[i], 1.0, 1e-9);
    }
    assert_num_eq(&lines[8], 0.5, 0.01);
    assert_num_eq(&lines[9], 0.0, 0.02);
    assert_num_eq(&lines[10], 1.0, 0.03);
}

#[test]
fn v5_linalg_transpose_argmax_matmul_into_and_fp16_tc() {
    let dir = TempDir::new("v5_linalg");
    let src = r#"
// Transpose FP64 & FP32
let a = vec(6)
for i in 0..6 { a[i] = i + 1.0 }
let at = transpose(a, 2, 3)
print(at[0]); print(at[1]); print(at[2]); print(at[3]); print(at[4]); print(at[5])

// Large GPU FP32 transpose
let big = vec32(515 * 257)
for r in 0..515 {
    for c in 0..257 {
        big[r * 257 + c] = r * 1000.0 + c
    }
}
let big_t = transpose(big, 515, 257)
print(big_t[12 * 515 + 34])

// Argmax with negative values & lowest-index tie-breaking (small + GPU)
let v = vec(5)
v[0] = -9.0; v[1] = 7.0; v[2] = 7.0; v[3] = -1.0; v[4] = 5.0
print(argmax(v))

let g32 = vec32(100000, -5.0)
g32[54321] = 42.0
g32[88888] = 42.0
print(argmax(g32))

// matmul_into (beta=0 and beta!=0) on non-16 dims
let ma = vec32(257 * 65, 0.5)
let mb = vec32(65 * 259, 0.25)
let mc = vec32(257 * 259, 10.0)
matmul_into(mc, ma, mb, 257, 65, 259, 2.0)
print(mc[0])
print(mc[257 * 259 - 1])
"#;
    let p = dir.write("linalg.math", src);
    let exe_fp16 = dir.0.join("linalg_fp16.exe");
    let build = Command::new(suhak_bin())
        .args([
            "build",
            p.to_str().unwrap(),
            "-o",
            exe_fp16.to_str().unwrap(),
            "--fp16-tc",
            "--dump-ptx",
            "--trace-tier",
        ])
        .output()
        .unwrap();
    assert!(build.status.success());
    let ptx_err = String::from_utf8_lossy(&build.stderr);
    assert!(
        ptx_err.contains("wmma.mma.sync.aligned.row.row.m16n16k16.f32.f32"),
        "expected FP16 m16n16k16 WMMA PTX:\n{ptx_err}"
    );
    let run_out = Command::new(&exe_fp16).output().unwrap();
    assert!(run_out.status.success());
    let trace_err = String::from_utf8_lossy(&run_out.stderr);
    assert!(
        trace_err.contains("GPU-PTX-WMMA-FP16") || trace_err.contains("CPU-"),
        "expected FP16 WMMA trace tag:\n{trace_err}"
    );
    let lines: Vec<_> = String::from_utf8(run_out.stdout)
        .unwrap()
        .lines()
        .map(|s| s.trim().to_string())
        .collect();
    assert_num_eq(&lines[0], 1.0, 1e-9);
    assert_num_eq(&lines[1], 4.0, 1e-9);
    assert_num_eq(&lines[2], 2.0, 1e-9);
    assert_num_eq(&lines[3], 5.0, 1e-9);
    assert_num_eq(&lines[4], 3.0, 1e-9);
    assert_num_eq(&lines[5], 6.0, 1e-9);
    assert_num_eq(&lines[6], 34012.0, 1e-3);
    assert_num_eq(&lines[7], 1.0, 1e-9);
    assert_num_eq(&lines[8], 54321.0, 1e-9);
    assert_num_eq(&lines[9], 28.125, 0.05);
    assert_num_eq(&lines[10], 28.125, 0.05);

    // Runtime abort checks: argmax(empty), transpose dim mismatch, matmul_into aliasing
    assert!(!compile_and_run("empty_am", "let v = vec(0)\nprint(argmax(v))\n").status.success());
    assert!(!compile_and_run("bad_tr", "let v = vec(6)\nlet t = transpose(v, 2, 4)\n").status.success());
    assert!(!compile_and_run("alias_mmi", "let a = vec32(16, 1.0)\nmatmul_into(a, a, a, 4)\n").status.success());
}
