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

fn count_suhak_temps() -> usize {
    fs::read_dir(env::temp_dir())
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
    let before = count_suhak_temps();

    let out = Command::new(suhak_bin())
        .arg("run")
        .arg(&ok_path)
        .output()
        .unwrap();
    assert!(out.status.success());
    let stdout = String::from_utf8(out.stdout).unwrap();
    assert_num_eq(stdout.trim(), 42.0, 1e-9);
    assert_eq!(before, count_suhak_temps(), "temp exe leaked in %TEMP%");

    let bad_path = dir.write("bad.math", "let x = \"a\" + 1\n");
    let bad = Command::new(suhak_bin())
        .arg("run")
        .arg(&bad_path)
        .output()
        .unwrap();
    assert!(!bad.status.success());
    let stderr = String::from_utf8_lossy(&bad.stderr);
    assert!(stderr.contains("1:"), "expected line:col error, got {stderr}");

    let rt_err_path = dir.write("rt_err.math", "let v = vec(2, 1.0)\nprint(v[9])\n");
    let rt_err = Command::new(suhak_bin())
        .arg("run")
        .arg(&rt_err_path)
        .output()
        .unwrap();
    assert!(!rt_err.status.success());
    assert_eq!(
        before,
        count_suhak_temps(),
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
