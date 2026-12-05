//! Direct PTX kernel emitter for CUDA (`nvcuda.dll`) backend.
//! Emits standalone FP64 kernels for `dot`, `sum`, tiled `matmul`, and `VecPlan` loops
//! with pure-PTX `< 1e-12` error `sin`, `cos`, `exp`, and `log`.

use std::fmt::Write;

use crate::ast::{BinOp, FmaOp, UnOp, VecBuiltin, VecExpr, VecLoopKind, VecPlan};

fn f64_hex(v: f64) -> String {
    format!("0d{:016X}", v.to_bits())
}

fn f32_hex(v: f32) -> String {
    format!("0f{:08X}", v.to_bits())
}

fn emit_dev_funcs(out: &mut String) {
    // Cody-Waite + Taylor FP64 exp(x)
    let _ = writeln!(
        out,
        r#"
.func (.reg .f64 %res) dev_exp(.reg .f64 %x) {{
    .reg .pred %p;
    .reg .f64 %t, %kf, %r, %p0, %s1, %s2;
    .reg .s64 %k, %kh, %kr, %e1, %e2;
    testp.notanumber.f64 %p, %x;
    @%p bra L_exp_nan;
    setp.gt.f64 %p, %x, {ovf};
    @%p bra L_exp_inf;
    setp.lt.f64 %p, %x, {udf};
    @%p bra L_exp_zero;
    mul.rn.f64 %t, %x, {inv_ln2};
    cvt.rni.f64.f64 %kf, %t;
    fma.rn.f64 %r, %kf, {n_ln2_hi}, %x;
    fma.rn.f64 %r, %kf, {n_ln2_lo}, %r;
    mov.f64 %p0, {c12};
    fma.rn.f64 %p0, %p0, %r, {c11};
    fma.rn.f64 %p0, %p0, %r, {c10};
    fma.rn.f64 %p0, %p0, %r, {c9};
    fma.rn.f64 %p0, %p0, %r, {c8};
    fma.rn.f64 %p0, %p0, %r, {c7};
    fma.rn.f64 %p0, %p0, %r, {c6};
    fma.rn.f64 %p0, %p0, %r, {c5};
    fma.rn.f64 %p0, %p0, %r, {c4};
    fma.rn.f64 %p0, %p0, %r, {c3};
    fma.rn.f64 %p0, %p0, %r, {c2};
    fma.rn.f64 %p0, %p0, %r, {one};
    fma.rn.f64 %p0, %p0, %r, {one};
    cvt.rzi.s64.f64 %k, %kf;
    shr.s64 %kh, %k, 1;
    sub.s64 %kr, %k, %kh;
    add.s64 %e1, %kh, 1023;
    shl.b64 %e1, %e1, 52;
    add.s64 %e2, %kr, 1023;
    shl.b64 %e2, %e2, 52;
    mov.b64 %s1, %e1;
    mov.b64 %s2, %e2;
    mul.rn.f64 %p0, %p0, %s1;
    mul.rn.f64 %res, %p0, %s2;
    ret;
L_exp_nan:
    mov.f64 %res, %x;
    ret;
L_exp_inf:
    mov.f64 %res, {pos_inf};
    ret;
L_exp_zero:
    mov.f64 %res, {zero};
    ret;
}}"#,
        ovf = f64_hex(709.782712893384),
        udf = f64_hex(-745.1332191019412),
        inv_ln2 = f64_hex(std::f64::consts::LOG2_E),
        n_ln2_hi = f64_hex(-f64::from_bits(0x3FE6_2E42_FEE0_0000)),
        n_ln2_lo = f64_hex(-1.90821492927058770002e-10),
        c12 = f64_hex(1.0 / 479001600.0),
        c11 = f64_hex(1.0 / 39916800.0),
        c10 = f64_hex(1.0 / 3628800.0),
        c9 = f64_hex(1.0 / 362880.0),
        c8 = f64_hex(1.0 / 40320.0),
        c7 = f64_hex(1.0 / 5040.0),
        c6 = f64_hex(1.0 / 720.0),
        c5 = f64_hex(1.0 / 120.0),
        c4 = f64_hex(1.0 / 24.0),
        c3 = f64_hex(1.0 / 6.0),
        c2 = f64_hex(0.5),
        one = f64_hex(1.0),
        pos_inf = f64_hex(f64::INFINITY),
        zero = f64_hex(0.0),
    );

    // FP64 log(x)
    let _ = writeln!(
        out,
        r#"
.func (.reg .f64 %res) dev_log(.reg .f64 %x) {{
    .reg .pred %p;
    .reg .f64 %m, %kf, %u, %w, %poly, %t, %num, %den;
    .reg .u64 %bits, %exp_u;
    .reg .s64 %k, %bias;
    testp.notanumber.f64 %p, %x;
    @%p bra L_log_nan;
    setp.lt.f64 %p, %x, {zero};
    @%p bra L_log_qnan;
    setp.eq.f64 %p, %x, {zero};
    @%p bra L_log_ninf;
    testp.infinite.f64 %p, %x;
    @%p bra L_log_pinf;
    mov.s64 %bias, 0;
    mov.f64 %t, %x;
    setp.lt.f64 %p, %t, {min_norm};
    @!%p bra L_log_norm;
    mul.rn.f64 %t, %t, {two54};
    mov.s64 %bias, -54;
L_log_norm:
    mov.b64 %bits, %t;
    shr.u64 %exp_u, %bits, 52;
    cvt.s64.u64 %k, %exp_u;
    sub.s64 %k, %k, 1023;
    add.s64 %k, %k, %bias;
    and.b64 %bits, %bits, 0x000FFFFFFFFFFFFF;
    or.b64 %bits, %bits, 0x3FF0000000000000;
    mov.b64 %m, %bits;
    setp.ge.f64 %p, %m, {sqrt2};
    @!%p bra L_log_m_ok;
    mul.rn.f64 %m, %m, {half};
    add.s64 %k, %k, 1;
L_log_m_ok:
    cvt.rn.f64.s64 %kf, %k;
    sub.rn.f64 %num, %m, {one};
    add.rn.f64 %den, %m, {one};
    div.rn.f64 %u, %num, %den;
    mul.rn.f64 %w, %u, %u;
    mov.f64 %poly, {l7};
    fma.rn.f64 %poly, %poly, %w, {l6};
    fma.rn.f64 %poly, %poly, %w, {l5};
    fma.rn.f64 %poly, %poly, %w, {l4};
    fma.rn.f64 %poly, %poly, %w, {l3};
    fma.rn.f64 %poly, %poly, %w, {l2};
    fma.rn.f64 %poly, %poly, %w, {l1};
    fma.rn.f64 %poly, %poly, %w, {one};
    mul.rn.f64 %t, %u, {two};
    mul.rn.f64 %t, %t, %poly;
    fma.rn.f64 %t, %kf, {ln2_lo}, %t;
    fma.rn.f64 %res, %kf, {ln2_hi}, %t;
    ret;
L_log_nan:
    mov.f64 %res, %x;
    ret;
L_log_qnan:
    mov.f64 %res, {qnan};
    ret;
L_log_ninf:
    mov.f64 %res, {neg_inf};
    ret;
L_log_pinf:
    mov.f64 %res, %x;
    ret;
}}"#,
        zero = f64_hex(0.0),
        min_norm = f64_hex(f64::MIN_POSITIVE),
        two54 = f64_hex((1u64 << 54) as f64),
        sqrt2 = f64_hex(std::f64::consts::SQRT_2),
        half = f64_hex(0.5),
        one = f64_hex(1.0),
        two = f64_hex(2.0),
        l7 = f64_hex(1.0 / 15.0),
        l6 = f64_hex(1.0 / 13.0),
        l5 = f64_hex(1.0 / 11.0),
        l4 = f64_hex(1.0 / 9.0),
        l3 = f64_hex(1.0 / 7.0),
        l2 = f64_hex(1.0 / 5.0),
        l1 = f64_hex(1.0 / 3.0),
        ln2_hi = f64_hex(f64::from_bits(0x3FE6_2E42_FEE0_0000)),
        ln2_lo = f64_hex(1.90821492927058770002e-10),
        qnan = f64_hex(f64::NAN),
        neg_inf = f64_hex(f64::NEG_INFINITY),
    );

    // FP64 sin/cos kernel helper: mode=0 -> sin, mode=1 -> cos
    let _ = writeln!(
        out,
        r#"
.func (.reg .f64 %res) dev_sincos(.reg .f64 %x, .reg .u32 %is_cos) {{
    .reg .pred %p, %p_odd, %p_neg;
    .reg .f64 %t, %qf, %r, %r2, %ps, %pc, %s, %c;
    .reg .s64 %q, %q1;
    .reg .u64 %q0, %q2;
    testp.notanumber.f64 %p, %x;
    @%p bra L_sc_nan;
    testp.infinite.f64 %p, %x;
    @%p bra L_sc_nan;
    mul.rn.f64 %t, %x, {inv_pio2};
    cvt.rni.f64.f64 %qf, %t;
    cvt.rzi.s64.f64 %q, %qf;
    fma.rn.f64 %r, %qf, {n_pio2_1}, %x;
    fma.rn.f64 %r, %qf, {n_pio2_2}, %r;
    fma.rn.f64 %r, %qf, {n_pio2_3}, %r;
    mul.rn.f64 %r2, %r, %r;
    // sin(r) = r + r * r2 * ps(r2)
    mov.f64 %ps, {s15};
    fma.rn.f64 %ps, %ps, %r2, {s13};
    fma.rn.f64 %ps, %ps, %r2, {s11};
    fma.rn.f64 %ps, %ps, %r2, {s9};
    fma.rn.f64 %ps, %ps, %r2, {s7};
    fma.rn.f64 %ps, %ps, %r2, {s5};
    fma.rn.f64 %ps, %ps, %r2, {s3};
    mul.rn.f64 %t, %r, %r2;
    fma.rn.f64 %s, %ps, %t, %r;
    // cos(r) = 1 - 0.5*r2 + r2*r2*pc(r2)
    mov.f64 %pc, {c16};
    fma.rn.f64 %pc, %pc, %r2, {c14};
    fma.rn.f64 %pc, %pc, %r2, {c12};
    fma.rn.f64 %pc, %pc, %r2, {c10};
    fma.rn.f64 %pc, %pc, %r2, {c8};
    fma.rn.f64 %pc, %pc, %r2, {c6};
    fma.rn.f64 %pc, %pc, %r2, {c4};
    mul.rn.f64 %t, %r2, %r2;
    fma.rn.f64 %c, %r2, {n_half}, {one};
    fma.rn.f64 %c, %pc, %t, %c;

    and.b64 %q0, %q, 1;
    setp.ne.u64 %p_odd, %q0, 0;
    setp.ne.u32 %p, %is_cos, 0;
    @%p bra L_sc_cos;
    selp.f64 %res, %c, %s, %p_odd;
    and.b64 %q2, %q, 2;
    setp.ne.u64 %p_neg, %q2, 0;
    @%p_neg neg.f64 %res, %res;
    ret;
L_sc_cos:
    selp.f64 %res, %s, %c, %p_odd;
    add.s64 %q1, %q, 1;
    and.b64 %q2, %q1, 2;
    setp.ne.u64 %p_neg, %q2, 0;
    @%p_neg neg.f64 %res, %res;
    ret;
L_sc_nan:
    mov.f64 %res, {qnan};
    ret;
}}"#,
        inv_pio2 = f64_hex(std::f64::consts::FRAC_2_PI),
        n_pio2_1 = f64_hex(-f64::from_bits(0x3FF9_21FB_5440_0000)),
        n_pio2_2 = f64_hex(-f64::from_bits(0x3DD0_B461_1A60_0000)),
        n_pio2_3 = f64_hex(-f64::from_bits(0x3B93_198A_2E03_7073)),
        s3 = f64_hex(-1.0 / 6.0),
        s5 = f64_hex(1.0 / 120.0),
        s7 = f64_hex(-1.0 / 5040.0),
        s9 = f64_hex(1.0 / 362880.0),
        s11 = f64_hex(-1.0 / 39916800.0),
        s13 = f64_hex(1.0 / 6227020800.0),
        s15 = f64_hex(-1.0 / 1307674368000.0),
        c4 = f64_hex(1.0 / 24.0),
        c6 = f64_hex(-1.0 / 720.0),
        c8 = f64_hex(1.0 / 40320.0),
        c10 = f64_hex(-1.0 / 3628800.0),
        c12 = f64_hex(1.0 / 479001600.0),
        c14 = f64_hex(-1.0 / 87178291200.0),
        c16 = f64_hex(1.0 / 20922789888000.0),
        n_half = f64_hex(-0.5),
        one = f64_hex(1.0),
        qnan = f64_hex(f64::NAN),
    );

    // FP32 exp(x)
    let _ = writeln!(
        out,
        r#"
.func (.reg .f32 %res) dev_exp_f32(.reg .f32 %x) {{
    .reg .pred %p;
    .reg .f32 %t, %kf, %r, %p0, %s1, %s2;
    .reg .s32 %k, %kh, %kr, %e1, %e2;
    testp.notanumber.f32 %p, %x;
    @%p bra L_e32_nan;
    setp.gt.f32 %p, %x, {ovf};
    @%p bra L_e32_inf;
    setp.lt.f32 %p, %x, {udf};
    @%p bra L_e32_zero;
    mul.rn.f32 %t, %x, {inv_ln2};
    cvt.rni.f32.f32 %kf, %t;
    fma.rn.f32 %r, %kf, {n_ln2_hi}, %x;
    fma.rn.f32 %r, %kf, {n_ln2_lo}, %r;
    mov.f32 %p0, {c6};
    fma.rn.f32 %p0, %p0, %r, {c5};
    fma.rn.f32 %p0, %p0, %r, {c4};
    fma.rn.f32 %p0, %p0, %r, {c3};
    fma.rn.f32 %p0, %p0, %r, {c2};
    fma.rn.f32 %p0, %p0, %r, {one};
    fma.rn.f32 %p0, %p0, %r, {one};
    cvt.rzi.s32.f32 %k, %kf;
    shr.s32 %kh, %k, 1;
    sub.s32 %kr, %k, %kh;
    add.s32 %e1, %kh, 127;
    shl.b32 %e1, %e1, 23;
    add.s32 %e2, %kr, 127;
    shl.b32 %e2, %e2, 23;
    mov.b32 %s1, %e1;
    mov.b32 %s2, %e2;
    mul.rn.f32 %p0, %p0, %s1;
    mul.rn.f32 %res, %p0, %s2;
    ret;
L_e32_nan:
    mov.f32 %res, %x;
    ret;
L_e32_inf:
    mov.f32 %res, {pos_inf};
    ret;
L_e32_zero:
    mov.f32 %res, {zero};
    ret;
}}"#,
        ovf = f32_hex(88.722839_f32),
        udf = f32_hex(-103.27893_f32),
        inv_ln2 = f32_hex(std::f32::consts::LOG2_E),
        n_ln2_hi = f32_hex(-0.693145751953125_f32),
        n_ln2_lo = f32_hex(-1.428606765330187e-6_f32),
        c6 = f32_hex(1.0 / 720.0),
        c5 = f32_hex(1.0 / 120.0),
        c4 = f32_hex(1.0 / 24.0),
        c3 = f32_hex(1.0 / 6.0),
        c2 = f32_hex(0.5),
        one = f32_hex(1.0),
        pos_inf = f32_hex(f32::INFINITY),
        zero = f32_hex(0.0),
    );

    // FP32 log(x)
    let _ = writeln!(
        out,
        r#"
.func (.reg .f32 %res) dev_log_f32(.reg .f32 %x) {{
    .reg .pred %p;
    .reg .f32 %m, %kf, %u, %w, %poly, %t, %num, %den;
    .reg .u32 %bits, %exp_u;
    .reg .s32 %k, %bias;
    testp.notanumber.f32 %p, %x;
    @%p bra L_l32_nan;
    setp.lt.f32 %p, %x, {zero};
    @%p bra L_l32_qnan;
    setp.eq.f32 %p, %x, {zero};
    @%p bra L_l32_ninf;
    testp.infinite.f32 %p, %x;
    @%p bra L_l32_pinf;
    mov.s32 %bias, 0;
    mov.f32 %t, %x;
    setp.lt.f32 %p, %t, {min_norm};
    @!%p bra L_l32_norm;
    mul.rn.f32 %t, %t, {two24};
    mov.s32 %bias, -24;
L_l32_norm:
    mov.b32 %bits, %t;
    shr.u32 %exp_u, %bits, 23;
    cvt.s32.u32 %k, %exp_u;
    sub.s32 %k, %k, 127;
    add.s32 %k, %k, %bias;
    and.b32 %bits, %bits, 0x007FFFFF;
    or.b32 %bits, %bits, 0x3F800000;
    mov.b32 %m, %bits;
    setp.ge.f32 %p, %m, {sqrt2};
    @!%p bra L_l32_m_ok;
    mul.rn.f32 %m, %m, {half};
    add.s32 %k, %k, 1;
L_l32_m_ok:
    cvt.rn.f32.s32 %kf, %k;
    sub.rn.f32 %num, %m, {one};
    add.rn.f32 %den, %m, {one};
    div.rn.f32 %u, %num, %den;
    mul.rn.f32 %w, %u, %u;
    mov.f32 %poly, {l4};
    fma.rn.f32 %poly, %poly, %w, {l3};
    fma.rn.f32 %poly, %poly, %w, {l2};
    fma.rn.f32 %poly, %poly, %w, {l1};
    fma.rn.f32 %poly, %poly, %w, {one};
    mul.rn.f32 %t, %u, {two};
    mul.rn.f32 %t, %t, %poly;
    fma.rn.f32 %t, %kf, {ln2_lo}, %t;
    fma.rn.f32 %res, %kf, {ln2_hi}, %t;
    ret;
L_l32_nan:
    mov.f32 %res, %x;
    ret;
L_l32_qnan:
    mov.f32 %res, {qnan};
    ret;
L_l32_ninf:
    mov.f32 %res, {neg_inf};
    ret;
L_l32_pinf:
    mov.f32 %res, %x;
    ret;
}}"#,
        zero = f32_hex(0.0),
        min_norm = f32_hex(f32::MIN_POSITIVE),
        two24 = f32_hex((1u32 << 24) as f32),
        sqrt2 = f32_hex(std::f32::consts::SQRT_2),
        half = f32_hex(0.5),
        one = f32_hex(1.0),
        two = f32_hex(2.0),
        l4 = f32_hex(1.0 / 9.0),
        l3 = f32_hex(1.0 / 7.0),
        l2 = f32_hex(1.0 / 5.0),
        l1 = f32_hex(1.0 / 3.0),
        ln2_hi = f32_hex(0.693145751953125_f32),
        ln2_lo = f32_hex(1.428606765330187e-6_f32),
        qnan = f32_hex(f32::NAN),
        neg_inf = f32_hex(f32::NEG_INFINITY),
    );

    // FP32 sin/cos(x)
    let _ = writeln!(
        out,
        r#"
.func (.reg .f32 %res) dev_sincos_f32(.reg .f32 %x, .reg .u32 %is_cos) {{
    .reg .pred %p, %p_swap, %p_neg;
    .reg .f32 %t, %kf, %r, %r2, %sp, %cp, %s, %c;
    .reg .s32 %q, %ic, %q1, %q2;
    testp.notanumber.f32 %p, %x;
    @%p bra L_sc32_nan;
    testp.infinite.f32 %p, %x;
    @%p bra L_sc32_nan;
    mul.rn.f32 %t, %x, {inv_pio2};
    cvt.rni.f32.f32 %kf, %t;
    cvt.rzi.s32.f32 %q, %kf;
    fma.rn.f32 %r, %kf, {n_pio2_1}, %x;
    fma.rn.f32 %r, %kf, {n_pio2_2}, %r;
    fma.rn.f32 %r, %kf, {n_pio2_3}, %r;
    mul.rn.f32 %r2, %r, %r;
    mov.f32 %sp, {s9};
    fma.rn.f32 %sp, %sp, %r2, {s7};
    fma.rn.f32 %sp, %sp, %r2, {s5};
    fma.rn.f32 %sp, %sp, %r2, {s3};
    mul.rn.f32 %t, %r, %r2;
    fma.rn.f32 %s, %t, %sp, %r;
    mov.f32 %cp, {c8};
    fma.rn.f32 %cp, %cp, %r2, {c6};
    fma.rn.f32 %cp, %cp, %r2, {c4};
    fma.rn.f32 %cp, %cp, %r2, {n_half};
    fma.rn.f32 %c, %r2, %cp, {one};
    cvt.s32.u32 %ic, %is_cos;
    add.s32 %q1, %q, %ic;
    and.b32 %q2, %q1, 1;
    setp.ne.s32 %p_swap, %q2, 0;
    selp.f32 %res, %c, %s, %p_swap;
    and.b32 %q2, %q1, 2;
    setp.ne.s32 %p_neg, %q2, 0;
    @%p_neg neg.f32 %res, %res;
    ret;
L_sc32_nan:
    mov.f32 %res, {qnan};
    ret;
}}"#,
        inv_pio2 = f32_hex(std::f32::consts::FRAC_2_PI),
        n_pio2_1 = f32_hex(-1.5703125_f32),
        n_pio2_2 = f32_hex(-4.837512969970703e-4_f32),
        n_pio2_3 = f32_hex(-7.549789948768648e-8_f32),
        s3 = f32_hex(-1.0 / 6.0),
        s5 = f32_hex(1.0 / 120.0),
        s7 = f32_hex(-1.0 / 5040.0),
        s9 = f32_hex(1.0 / 362880.0),
        c4 = f32_hex(1.0 / 24.0),
        c6 = f32_hex(-1.0 / 720.0),
        c8 = f32_hex(1.0 / 40320.0),
        n_half = f32_hex(-0.5),
        one = f32_hex(1.0),
        qnan = f32_hex(f32::NAN),
    );
}

fn fresh_reg(next_reg: &mut usize) -> String {
    let id = *next_reg;
    *next_reg += 1;
    format!("%f{id}")
}

fn emit_vec_expr_ptx(
    out: &mut String,
    expr: &VecExpr,
    next_reg: &mut usize,
    is_f32: bool,
) -> String {
    let ft = if is_f32 { "f32" } else { "f64" };
    match expr {
        VecExpr::Const(c) => {
            let r = fresh_reg(next_reg);
            let lit = if is_f32 {
                f32_hex(*c as f32)
            } else {
                f64_hex(*c)
            };
            let _ = writeln!(out, "    mov.{ft} {r}, {lit};");
            r
        }
        VecExpr::VecElem(idx) => {
            let r = fresh_reg(next_reg);
            let _ = writeln!(out, "    mov.{ft} {r}, %ve{idx};");
            r
        }
        VecExpr::Scalar(idx) => {
            let r = fresh_reg(next_reg);
            let _ = writeln!(out, "    mov.{ft} {r}, %sc{idx};");
            r
        }
        VecExpr::Unary { op: UnOp::Neg, expr } => {
            let x = emit_vec_expr_ptx(out, expr, next_reg, is_f32);
            let r = fresh_reg(next_reg);
            let _ = writeln!(out, "    neg.{ft} {r}, {x};");
            r
        }
        VecExpr::Binary { op, lhs, rhs } => {
            let a = emit_vec_expr_ptx(out, lhs, next_reg, is_f32);
            let b = emit_vec_expr_ptx(out, rhs, next_reg, is_f32);
            let r = fresh_reg(next_reg);
            let op_name = match op {
                BinOp::Add => "add.rn",
                BinOp::Sub => "sub.rn",
                BinOp::Mul => "mul.rn",
                BinOp::Div => "div.rn",
                _ => unreachable!(),
            };
            let _ = writeln!(out, "    {op_name}.{ft} {r}, {a}, {b};");
            r
        }
        VecExpr::Builtin { op, args } => match op {
            VecBuiltin::Sqrt => {
                let a = emit_vec_expr_ptx(out, &args[0], next_reg, is_f32);
                let r = fresh_reg(next_reg);
                let _ = writeln!(out, "    sqrt.rn.{ft} {r}, {a};");
                r
            }
            VecBuiltin::Abs => {
                let a = emit_vec_expr_ptx(out, &args[0], next_reg, is_f32);
                let r = fresh_reg(next_reg);
                let _ = writeln!(out, "    abs.{ft} {r}, {a};");
                r
            }
            VecBuiltin::Min | VecBuiltin::Max => {
                let a = emit_vec_expr_ptx(out, &args[0], next_reg, is_f32);
                let b = emit_vec_expr_ptx(out, &args[1], next_reg, is_f32);
                let r = fresh_reg(next_reg);
                let inst = if *op == VecBuiltin::Min { "min" } else { "max" };
                let _ = writeln!(out, "    {inst}.{ft} {r}, {a}, {b};");
                r
            }
            VecBuiltin::Exp | VecBuiltin::Log | VecBuiltin::Sin | VecBuiltin::Cos => {
                let a = emit_vec_expr_ptx(out, &args[0], next_reg, is_f32);
                let r = fresh_reg(next_reg);
                let suf = if is_f32 { "_f32" } else { "" };
                match op {
                    VecBuiltin::Exp => {
                        let _ = writeln!(out, "    {{ .reg .{ft} %pa; mov.{ft} %pa, {a}; call.uni ({r}), dev_exp{suf}, (%pa); }}");
                    }
                    VecBuiltin::Log => {
                        let _ = writeln!(out, "    {{ .reg .{ft} %pa; mov.{ft} %pa, {a}; call.uni ({r}), dev_log{suf}, (%pa); }}");
                    }
                    VecBuiltin::Sin => {
                        let _ = writeln!(out, "    {{ .reg .{ft} %pa; .reg .u32 %pm; mov.{ft} %pa, {a}; mov.u32 %pm, 0; call.uni ({r}), dev_sincos{suf}, (%pa, %pm); }}");
                    }
                    VecBuiltin::Cos => {
                        let _ = writeln!(out, "    {{ .reg .{ft} %pa; .reg .u32 %pm; mov.{ft} %pa, {a}; mov.u32 %pm, 1; call.uni ({r}), dev_sincos{suf}, (%pa, %pm); }}");
                    }
                    _ => unreachable!(),
                }
                r
            }
        },
        VecExpr::Fma { op, a, b, c } => {
            let ra = emit_vec_expr_ptx(out, a, next_reg, is_f32);
            let rb = emit_vec_expr_ptx(out, b, next_reg, is_f32);
            let mut rc = emit_vec_expr_ptx(out, c, next_reg, is_f32);
            if *op == FmaOp::Fmsub {
                let nc = fresh_reg(next_reg);
                let _ = writeln!(out, "    neg.{ft} {nc}, {rc};");
                rc = nc;
            }
            let r = fresh_reg(next_reg);
            let _ = writeln!(out, "    fma.rn.{ft} {r}, {ra}, {rb}, {rc};");
            r
        }
    }
}

fn collect_vec_elems(e: &VecExpr, used: &mut Vec<bool>) {
    match e {
        VecExpr::VecElem(i) => {
            if *i < used.len() {
                used[*i] = true;
            }
        }
        VecExpr::Unary { expr, .. } => collect_vec_elems(expr, used),
        VecExpr::Binary { lhs, rhs, .. } => {
            collect_vec_elems(lhs, used);
            collect_vec_elems(rhs, used);
        }
        VecExpr::Builtin { args, .. } => {
            for a in args {
                collect_vec_elems(a, used);
            }
        }
        VecExpr::Fma { a, b, c, .. } => {
            collect_vec_elems(a, used);
            collect_vec_elems(b, used);
            collect_vec_elems(c, used);
        }
        _ => {}
    }
}

fn emit_block_reduce_ptx(out: &mut String, block_size: usize) {
    let _ = writeln!(
        out,
        r#"    st.shared.f64 [%sm_addr], %acc;
    bar.sync 0;
    .reg .u32 %step, %half_tid;
    mov.u32 %step, {half};
L_red_loop:
    setp.ge.u32 %p, %tid_x, %step;
    @%p bra L_red_sync;
    add.u32 %half_tid, %tid_x, %step;
    .reg .u64 %off2, %addr2;
    .reg .f64 %v2;
    mul.wide.u32 %off2, %half_tid, 8;
    add.u64 %addr2, %sm_base, %off2;
    ld.shared.f64 %v2, [%addr2];
    add.rn.f64 %acc, %acc, %v2;
    st.shared.f64 [%sm_addr], %acc;
L_red_sync:
    bar.sync 0;
    shr.u32 %step, %step, 1;
    setp.ne.u32 %p, %step, 0;
    @%p bra L_red_loop;
    setp.ne.u32 %p, %tid_x, 0;
    @%p bra L_red_done;
    .reg .u64 %boff, %baddr;
    mul.wide.u32 %boff, %bid_x, 8;
    add.u64 %baddr, %p_out, %boff;
    st.global.f64 [%baddr], %acc;
L_red_done:"#,
        half = block_size / 2,
    );
}

fn emit_vec_plan_kernel(out: &mut String, idx: usize, plan: &VecPlan) {
    let n_vecs = plan.accesses.len();
    let n_scalars = plan.scalars.len();
    let is_reduce = matches!(plan.kind, VecLoopKind::ReduceSum { .. });
    let is_f32 = plan.is_f32;
    let ft = if is_f32 { "f32" } else { "f64" };
    let shift = if is_f32 { 2 } else { 3 };

    let mut params = vec![".param .u64 p_len".to_string()];
    for i in 0..n_vecs {
        params.push(format!(".param .u64 p_v{i}"));
    }
    for i in 0..n_scalars {
        params.push(format!(".param .f64 p_s{i}"));
    }
    if is_reduce {
        params.push(".param .u64 p_out".to_string());
    }

    let _ = writeln!(out, ".visible .entry k_vp_{idx}({}) {{", params.join(", "));
    let _ = writeln!(
        out,
        "    .reg .pred %p;\n    .reg .u32 %tid_x, %ntid_x, %bid_x, %ncta_x;\n    .reg .u64 %idx, %stride, %len, %off;"
    );
    for i in 0..n_vecs {
        let _ = writeln!(out, "    .reg .u64 %ptr{i}, %a{i};\n    .reg .{ft} %ve{i};");
    }
    if is_f32 && n_scalars > 0 {
        let _ = writeln!(out, "    .reg .f64 %sc64;");
    }
    for i in 0..n_scalars {
        let _ = writeln!(out, "    .reg .{ft} %sc{i};");
    }

    let acc_reg = if is_f32 { "%acc32" } else { "%acc" };
    let mut expr_body = String::new();
    let mut next_reg = 0usize;
    let res_reg = match &plan.kind {
        VecLoopKind::Elementwise { expr } => {
            emit_vec_expr_ptx(&mut expr_body, expr, &mut next_reg, is_f32)
        }
        VecLoopKind::ReduceSum { term, .. } => {
            if let VecExpr::Binary {
                op: BinOp::Mul,
                lhs,
                rhs,
            } = term
            {
                let a = emit_vec_expr_ptx(&mut expr_body, lhs, &mut next_reg, is_f32);
                let b = emit_vec_expr_ptx(&mut expr_body, rhs, &mut next_reg, is_f32);
                let _ = writeln!(expr_body, "    fma.rn.{ft} {acc_reg}, {a}, {b}, {acc_reg};");
                acc_reg.to_string()
            } else {
                let t = emit_vec_expr_ptx(&mut expr_body, term, &mut next_reg, is_f32);
                let _ = writeln!(expr_body, "    add.rn.{ft} {acc_reg}, {acc_reg}, {t};");
                acc_reg.to_string()
            }
        }
    };
    if next_reg > 0 {
        let _ = writeln!(out, "    .reg .{ft} %f<{next_reg}>;");
    }
    if is_reduce {
        if is_f32 {
            let _ = writeln!(
                out,
                "    .shared .align 8 .f64 sm[256];\n    .reg .f32 %acc32;\n    .reg .f64 %acc;\n    .reg .u64 %p_out, %sm_base, %sm_addr, %sm_off;\n    ld.param.u64 %p_out, [p_out];\n    mov.f32 %acc32, 0f00000000;"
            );
        } else {
            let _ = writeln!(
                out,
                "    .shared .align 8 .f64 sm[256];\n    .reg .f64 %acc;\n    .reg .u64 %p_out, %sm_base, %sm_addr, %sm_off;\n    ld.param.u64 %p_out, [p_out];\n    mov.f64 %acc, 0d0000000000000000;"
            );
        }
    }

    let _ = writeln!(
        out,
        "    ld.param.u64 %len, [p_len];\n    mov.u32 %tid_x, %tid.x;\n    mov.u32 %ntid_x, %ntid.x;\n    mov.u32 %bid_x, %ctaid.x;\n    mov.u32 %ncta_x, %nctaid.x;\n    cvt.u64.u32 %idx, %tid_x;\n    mad.wide.u32 %idx, %bid_x, %ntid_x, %idx;\n    mul.wide.u32 %stride, %ncta_x, %ntid_x;"
    );
    for i in 0..n_vecs {
        let _ = writeln!(out, "    ld.param.u64 %ptr{i}, [p_v{i}];");
    }
    for i in 0..n_scalars {
        if is_f32 {
            let _ = writeln!(
                out,
                "    ld.param.f64 %sc64, [p_s{i}];\n    cvt.rn.f32.f64 %sc{i}, %sc64;"
            );
        } else {
            let _ = writeln!(out, "    ld.param.f64 %sc{i}, [p_s{i}];");
        }
    }

    let mut used_elems = vec![false; n_vecs];
    match &plan.kind {
        VecLoopKind::Elementwise { expr } => collect_vec_elems(expr, &mut used_elems),
        VecLoopKind::ReduceSum { term, .. } => collect_vec_elems(term, &mut used_elems),
    }

    let _ = writeln!(out, "L_vp_{idx}_loop:\n    setp.ge.u64 %p, %idx, %len;\n    @%p bra L_vp_{idx}_after;\n    shl.b64 %off, %idx, {shift};");
    for i in 0..n_vecs {
        if used_elems[i] {
            let _ = writeln!(
                out,
                "    add.u64 %a{i}, %ptr{i}, %off;\n    ld.global.{ft} %ve{i}, [%a{i}];"
            );
        }
    }
    out.push_str(&expr_body);
    if !is_reduce {
        let _ = writeln!(
            out,
            "    add.u64 %a0, %ptr0, %off;\n    st.global.{ft} [%a0], {res_reg};"
        );
    }
    let _ = writeln!(
        out,
        "    add.u64 %idx, %idx, %stride;\n    bra L_vp_{idx}_loop;\nL_vp_{idx}_after:"
    );
    if is_reduce {
        if is_f32 {
            let _ = writeln!(out, "    cvt.f64.f32 %acc, %acc32;");
        }
        let _ = writeln!(
            out,
            "    mov.u64 %sm_base, sm;\n    mul.wide.u32 %sm_off, %tid_x, 8;\n    add.u64 %sm_addr, %sm_base, %sm_off;"
        );
        emit_block_reduce_ptx(out, 256);
    }
    let _ = writeln!(out, "    ret;\n}}");
}

pub fn emit_ptx_module(plans: &[&VecPlan]) -> String {
    let mut out = String::with_capacity(16384);
    out.push_str(".version 7.8\n.target sm_80\n.address_size 64\n");
    emit_dev_funcs(&mut out);

    // k_dot(n, a, b, out)
    let _ = writeln!(
        out,
        r#"
.visible .entry k_dot(.param .u64 p_n, .param .u64 p_a, .param .u64 p_b, .param .u64 p_out) {{
    .shared .align 8 .f64 sm[256];
    .reg .pred %p;
    .reg .u32 %tid_x, %ntid_x, %bid_x, %ncta_x;
    .reg .u64 %idx, %stride, %n, %pa, %pb, %p_out, %off, %aa, %ab, %sm_base, %sm_addr, %sm_off;
    .reg .f64 %acc, %va, %vb;
    ld.param.u64 %n, [p_n];
    ld.param.u64 %pa, [p_a];
    ld.param.u64 %pb, [p_b];
    ld.param.u64 %p_out, [p_out];
    mov.f64 %acc, 0d0000000000000000;
    mov.u32 %tid_x, %tid.x;
    mov.u32 %ntid_x, %ntid.x;
    mov.u32 %bid_x, %ctaid.x;
    mov.u32 %ncta_x, %nctaid.x;
    cvt.u64.u32 %idx, %tid_x;
    mad.wide.u32 %idx, %bid_x, %ntid_x, %idx;
    mul.wide.u32 %stride, %ncta_x, %ntid_x;
L_dot_loop:
    setp.ge.u64 %p, %idx, %n;
    @%p bra L_dot_after;
    shl.b64 %off, %idx, 3;
    add.u64 %aa, %pa, %off;
    add.u64 %ab, %pb, %off;
    ld.global.f64 %va, [%aa];
    ld.global.f64 %vb, [%ab];
    fma.rn.f64 %acc, %va, %vb, %acc;
    add.u64 %idx, %idx, %stride;
    bra L_dot_loop;
L_dot_after:
    mov.u64 %sm_base, sm;
    mul.wide.u32 %sm_off, %tid_x, 8;
    add.u64 %sm_addr, %sm_base, %sm_off;
"#
    );
    emit_block_reduce_ptx(&mut out, 256);
    out.push_str("    ret;\n}\n");

    // k_sum(n, a, out)
    let _ = writeln!(
        out,
        r#"
.visible .entry k_sum(.param .u64 p_n, .param .u64 p_a, .param .u64 p_out) {{
    .shared .align 8 .f64 sm[256];
    .reg .pred %p;
    .reg .u32 %tid_x, %ntid_x, %bid_x, %ncta_x;
    .reg .u64 %idx, %stride, %n, %pa, %p_out, %off, %aa, %sm_base, %sm_addr, %sm_off;
    .reg .f64 %acc, %va;
    ld.param.u64 %n, [p_n];
    ld.param.u64 %pa, [p_a];
    ld.param.u64 %p_out, [p_out];
    mov.f64 %acc, 0d0000000000000000;
    mov.u32 %tid_x, %tid.x;
    mov.u32 %ntid_x, %ntid.x;
    mov.u32 %bid_x, %ctaid.x;
    mov.u32 %ncta_x, %nctaid.x;
    cvt.u64.u32 %idx, %tid_x;
    mad.wide.u32 %idx, %bid_x, %ntid_x, %idx;
    mul.wide.u32 %stride, %ncta_x, %ntid_x;
L_sum_loop:
    setp.ge.u64 %p, %idx, %n;
    @%p bra L_sum_after;
    shl.b64 %off, %idx, 3;
    add.u64 %aa, %pa, %off;
    ld.global.f64 %va, [%aa];
    add.rn.f64 %acc, %acc, %va;
    add.u64 %idx, %idx, %stride;
    bra L_sum_loop;
L_sum_after:
    mov.u64 %sm_base, sm;
    mul.wide.u32 %sm_off, %tid_x, 8;
    add.u64 %sm_addr, %sm_base, %sm_off;
"#
    );
    emit_block_reduce_ptx(&mut out, 256);
    out.push_str("    ret;\n}\n");

    // k_matmul(a, b, c, m, k, n) - 16x16 shared-memory tiled FP64 GEMM
    let _ = writeln!(
        out,
        r#"
.visible .entry k_matmul(.param .u64 p_a, .param .u64 p_b, .param .u64 p_c, .param .u64 p_m, .param .u64 p_k, .param .u64 p_n) {{
    .shared .align 8 .f64 sA[256];
    .shared .align 8 .f64 sB[256];
    .reg .pred %p, %p_aok, %p_bok;
    .reg .u32 %tx, %ty, %bx, %by, %kk, %sidx;
    .reg .u64 %pa, %pb, %pc, %m, %k, %n, %row, %col, %t, %ac, %br, %off, %addr, %sbA, %sbB;
    .reg .f64 %acc, %va, %vb, %ta, %tb;
    ld.param.u64 %pa, [p_a];
    ld.param.u64 %pb, [p_b];
    ld.param.u64 %pc, [p_c];
    ld.param.u64 %m, [p_m];
    ld.param.u64 %k, [p_k];
    ld.param.u64 %n, [p_n];
    mov.u32 %tx, %tid.x;
    mov.u32 %ty, %tid.y;
    mov.u32 %bx, %ctaid.x;
    mov.u32 %by, %ctaid.y;
    cvt.u64.u32 %row, %ty;
    mad.wide.u32 %row, %by, 16, %row;
    cvt.u64.u32 %col, %tx;
    mad.wide.u32 %col, %bx, 16, %col;
    mov.u64 %sbA, sA;
    mov.u64 %sbB, sB;
    mad.lo.u32 %sidx, %ty, 16, %tx;
    mov.f64 %acc, 0d0000000000000000;
    mov.u64 %t, 0;
L_mm_tile:
    setp.ge.u64 %p, %t, %k;
    @%p bra L_mm_done;
    cvt.u64.u32 %ac, %tx;
    add.u64 %ac, %t, %ac;
    setp.lt.u64 %p_aok, %row, %m;
    setp.lt.and.u64 %p_aok, %ac, %k, %p_aok;
    mov.f64 %ta, 0d0000000000000000;
    @!%p_aok bra L_mm_sa;
    mad.lo.u64 %off, %row, %k, %ac;
    shl.b64 %off, %off, 3;
    add.u64 %addr, %pa, %off;
    ld.global.f64 %ta, [%addr];
L_mm_sa:
    mul.wide.u32 %off, %sidx, 8;
    add.u64 %addr, %sbA, %off;
    st.shared.f64 [%addr], %ta;
    cvt.u64.u32 %br, %ty;
    add.u64 %br, %t, %br;
    setp.lt.u64 %p_bok, %br, %k;
    setp.lt.and.u64 %p_bok, %col, %n, %p_bok;
    mov.f64 %tb, 0d0000000000000000;
    @!%p_bok bra L_mm_sb;
    mad.lo.u64 %off, %br, %n, %col;
    shl.b64 %off, %off, 3;
    add.u64 %addr, %pb, %off;
    ld.global.f64 %tb, [%addr];
L_mm_sb:
    mul.wide.u32 %off, %sidx, 8;
    add.u64 %addr, %sbB, %off;
    st.shared.f64 [%addr], %tb;
    bar.sync 0;
    mov.u32 %kk, 0;
L_mm_k:
    .reg .u32 %ia, %ib;
    mad.lo.u32 %ia, %ty, 16, %kk;
    mad.lo.u32 %ib, %kk, 16, %tx;
    mul.wide.u32 %off, %ia, 8;
    add.u64 %addr, %sbA, %off;
    ld.shared.f64 %va, [%addr];
    mul.wide.u32 %off, %ib, 8;
    add.u64 %addr, %sbB, %off;
    ld.shared.f64 %vb, [%addr];
    fma.rn.f64 %acc, %va, %vb, %acc;
    add.u32 %kk, %kk, 1;
    setp.lt.u32 %p, %kk, 16;
    @%p bra L_mm_k;
    bar.sync 0;
    add.u64 %t, %t, 16;
    bra L_mm_tile;
L_mm_done:
    setp.lt.u64 %p, %row, %m;
    setp.lt.and.u64 %p, %col, %n, %p;
    @!%p bra L_mm_ret;
    mad.lo.u64 %off, %row, %n, %col;
    shl.b64 %off, %off, 3;
    add.u64 %addr, %pc, %off;
    st.global.f64 [%addr], %acc;
L_mm_ret:
    ret;
}}"#
    );

    // k_dot32(n, a, b, out) - FP32 inputs, FP64 block reduction output
    let _ = writeln!(
        out,
        r#"
.visible .entry k_dot32(.param .u64 p_n, .param .u64 p_a, .param .u64 p_b, .param .u64 p_out) {{
    .shared .align 8 .f64 sm[256];
    .reg .pred %p;
    .reg .u32 %tid_x, %ntid_x, %bid_x, %ncta_x;
    .reg .u64 %idx, %stride, %n, %pa, %pb, %p_out, %off, %aa, %ab, %sm_base, %sm_addr, %sm_off;
    .reg .f32 %acc32, %va, %vb;
    .reg .f64 %acc;
    ld.param.u64 %n, [p_n];
    ld.param.u64 %pa, [p_a];
    ld.param.u64 %pb, [p_b];
    ld.param.u64 %p_out, [p_out];
    mov.f32 %acc32, 0f00000000;
    mov.u32 %tid_x, %tid.x;
    mov.u32 %ntid_x, %ntid.x;
    mov.u32 %bid_x, %ctaid.x;
    mov.u32 %ncta_x, %nctaid.x;
    cvt.u64.u32 %idx, %tid_x;
    mad.wide.u32 %idx, %bid_x, %ntid_x, %idx;
    mul.wide.u32 %stride, %ncta_x, %ntid_x;
L_d32_loop:
    setp.ge.u64 %p, %idx, %n;
    @%p bra L_d32_after;
    shl.b64 %off, %idx, 2;
    add.u64 %aa, %pa, %off;
    add.u64 %ab, %pb, %off;
    ld.global.f32 %va, [%aa];
    ld.global.f32 %vb, [%ab];
    fma.rn.f32 %acc32, %va, %vb, %acc32;
    add.u64 %idx, %idx, %stride;
    bra L_d32_loop;
L_d32_after:
    cvt.f64.f32 %acc, %acc32;
    mov.u64 %sm_base, sm;
    mul.wide.u32 %sm_off, %tid_x, 8;
    add.u64 %sm_addr, %sm_base, %sm_off;
"#
    );
    emit_block_reduce_ptx(&mut out, 256);
    out.push_str("    ret;\n}\n");

    // k_sum32(n, a, out) - FP32 input, FP64 block reduction output
    let _ = writeln!(
        out,
        r#"
.visible .entry k_sum32(.param .u64 p_n, .param .u64 p_a, .param .u64 p_out) {{
    .shared .align 8 .f64 sm[256];
    .reg .pred %p;
    .reg .u32 %tid_x, %ntid_x, %bid_x, %ncta_x;
    .reg .u64 %idx, %stride, %n, %pa, %p_out, %off, %aa, %sm_base, %sm_addr, %sm_off;
    .reg .f32 %acc32, %va;
    .reg .f64 %acc;
    ld.param.u64 %n, [p_n];
    ld.param.u64 %pa, [p_a];
    ld.param.u64 %p_out, [p_out];
    mov.f32 %acc32, 0f00000000;
    mov.u32 %tid_x, %tid.x;
    mov.u32 %ntid_x, %ntid.x;
    mov.u32 %bid_x, %ctaid.x;
    mov.u32 %ncta_x, %nctaid.x;
    cvt.u64.u32 %idx, %tid_x;
    mad.wide.u32 %idx, %bid_x, %ntid_x, %idx;
    mul.wide.u32 %stride, %ncta_x, %ntid_x;
L_s32_loop:
    setp.ge.u64 %p, %idx, %n;
    @%p bra L_s32_after;
    shl.b64 %off, %idx, 2;
    add.u64 %aa, %pa, %off;
    ld.global.f32 %va, [%aa];
    add.rn.f32 %acc32, %acc32, %va;
    add.u64 %idx, %idx, %stride;
    bra L_s32_loop;
L_s32_after:
    cvt.f64.f32 %acc, %acc32;
    mov.u64 %sm_base, sm;
    mul.wide.u32 %sm_off, %tid_x, 8;
    add.u64 %sm_addr, %sm_base, %sm_off;
"#
    );
    emit_block_reduce_ptx(&mut out, 256);
    out.push_str("    ret;\n}\n");

    // k_matmul32(a, b, c, m, k, n) - 64x64 CTA tile, 4 warps (128 threads), TF32 Tensor Core WMMA (m16n16k8)
    // Shares a single 16KB smem buffer between sA[0..1280]+sB[1280..2368] and epilogue sC[0..4096] for high SM occupancy.
    let _ = writeln!(
        out,
        r#"
.visible .entry k_matmul32(
    .param .u64 p_a, .param .u64 p_b, .param .u64 p_c,
    .param .u64 p_m, .param .u64 p_k, .param .u64 p_n
) {{
    .shared .align 16 .b32 smem[4096];
    .reg .pred %p, %p2, %p_mfull, %p_nfull, %p_ka4, %p_na4;
    .reg .u32 %tid_x, %wid, %wr, %wc, %bx, %by, %i, %r, %c, %ks;
    .reg .u64 %pa, %pb, %pc, %m, %k, %n, %bm, %bn, %tk, %gr, %gc, %off, %addr, %sbA, %sbB, %sbC, %tmp;
    .reg .f32 %vf, %v0, %v1, %v2, %v3;
    .reg .b32 %vt, %t0, %t1, %t2, %t3;
    .reg .f32 %d0_<8>, %d1_<8>, %d2_<8>, %d3_<8>;
    .reg .b32 %a0_<4>, %a1_<4>, %b0_<4>, %b1_<4>;
    ld.param.u64 %pa, [p_a];
    ld.param.u64 %pb, [p_b];
    ld.param.u64 %pc, [p_c];
    ld.param.u64 %m, [p_m];
    ld.param.u64 %k, [p_k];
    ld.param.u64 %n, [p_n];
    mov.u32 %tid_x, %tid.x;
    shr.u32 %wid, %tid_x, 5;
    shr.u32 %wr, %wid, 1;
    and.b32 %wc, %wid, 1;
    mov.u32 %bx, %ctaid.x;
    mov.u32 %by, %ctaid.y;
    mul.wide.u32 %bm, %by, 64;
    mul.wide.u32 %bn, %bx, 64;
    mov.u64 %sbA, smem;
    add.u64 %sbB, %sbA, 5120;
    mov.u64 %sbC, %sbA;
    add.u64 %tmp, %bm, 64;
    setp.le.u64 %p_mfull, %tmp, %m;
    add.u64 %tmp, %bn, 64;
    setp.le.u64 %p_nfull, %tmp, %n;
    and.b64 %tmp, %k, 3;
    setp.eq.u64 %p_ka4, %tmp, 0;
    and.b64 %tmp, %n, 3;
    setp.eq.u64 %p_na4, %tmp, 0;
    mov.f32 %d0_0, 0f00000000; mov.f32 %d0_1, 0f00000000; mov.f32 %d0_2, 0f00000000; mov.f32 %d0_3, 0f00000000;
    mov.f32 %d0_4, 0f00000000; mov.f32 %d0_5, 0f00000000; mov.f32 %d0_6, 0f00000000; mov.f32 %d0_7, 0f00000000;
    mov.f32 %d1_0, 0f00000000; mov.f32 %d1_1, 0f00000000; mov.f32 %d1_2, 0f00000000; mov.f32 %d1_3, 0f00000000;
    mov.f32 %d1_4, 0f00000000; mov.f32 %d1_5, 0f00000000; mov.f32 %d1_6, 0f00000000; mov.f32 %d1_7, 0f00000000;
    mov.f32 %d2_0, 0f00000000; mov.f32 %d2_1, 0f00000000; mov.f32 %d2_2, 0f00000000; mov.f32 %d2_3, 0f00000000;
    mov.f32 %d2_4, 0f00000000; mov.f32 %d2_5, 0f00000000; mov.f32 %d2_6, 0f00000000; mov.f32 %d2_7, 0f00000000;
    mov.f32 %d3_0, 0f00000000; mov.f32 %d3_1, 0f00000000; mov.f32 %d3_2, 0f00000000; mov.f32 %d3_3, 0f00000000;
    mov.f32 %d3_4, 0f00000000; mov.f32 %d3_5, 0f00000000; mov.f32 %d3_6, 0f00000000; mov.f32 %d3_7, 0f00000000;
    mov.u64 %tk, 0;
L_w_tile:
    setp.ge.u64 %p, %tk, %k;
    @%p bra L_w_done;
    add.u64 %tmp, %tk, 16;
    setp.le.and.u64 %p, %tmp, %k, %p_mfull;
    and.pred %p, %p, %p_ka4;
    @!%p bra L_w_la_slow;
    // Fast v4.f32 load of 64x16 A tile (256 vec4s / 128 threads = 2 iters)
    mov.u32 %i, %tid_x;
L_w_la_fast:
    setp.ge.u32 %p, %i, 256;
    @%p bra L_w_la_d;
    shr.u32 %r, %i, 2;
    and.b32 %c, %i, 3;
    shl.b32 %c, %c, 2;
    cvt.u64.u32 %gr, %r; add.u64 %gr, %bm, %gr;
    cvt.u64.u32 %gc, %c; add.u64 %gc, %tk, %gc;
    mad.lo.u64 %off, %gr, %k, %gc;
    shl.b64 %off, %off, 2;
    add.u64 %addr, %pa, %off;
    ld.global.v4.f32 {{%v0, %v1, %v2, %v3}}, [%addr];
    cvt.rna.tf32.f32 %t0, %v0;
    cvt.rna.tf32.f32 %t1, %v1;
    cvt.rna.tf32.f32 %t2, %v2;
    cvt.rna.tf32.f32 %t3, %v3;
    mad.lo.u32 %r, %r, 20, %c;
    mul.wide.u32 %off, %r, 4;
    add.u64 %addr, %sbA, %off;
    st.shared.v4.b32 [%addr], {{%t0, %t1, %t2, %t3}};
    add.u32 %i, %i, 128;
    bra L_w_la_fast;
L_w_la_slow:
    mov.u32 %i, %tid_x;
L_w_la:
    setp.ge.u32 %p, %i, 1024;
    @%p bra L_w_la_d;
    shr.u32 %r, %i, 4;
    and.b32 %c, %i, 15;
    cvt.u64.u32 %gr, %r; add.u64 %gr, %bm, %gr;
    cvt.u64.u32 %gc, %c; add.u64 %gc, %tk, %gc;
    setp.lt.u64 %p2, %gr, %m;
    setp.lt.and.u64 %p2, %gc, %k, %p2;
    mov.f32 %vf, 0f00000000;
    @!%p2 bra L_w_sta;
    mad.lo.u64 %off, %gr, %k, %gc;
    shl.b64 %off, %off, 2;
    add.u64 %addr, %pa, %off;
    ld.global.f32 %vf, [%addr];
L_w_sta:
    cvt.rna.tf32.f32 %vt, %vf;
    mad.lo.u32 %r, %r, 20, %c;
    mul.wide.u32 %off, %r, 4;
    add.u64 %addr, %sbA, %off;
    st.shared.b32 [%addr], %vt;
    add.u32 %i, %i, 128;
    bra L_w_la;
L_w_la_d:
    add.u64 %tmp, %tk, 16;
    setp.le.and.u64 %p, %tmp, %k, %p_nfull;
    and.pred %p, %p, %p_na4;
    @!%p bra L_w_lb_slow;
    // Fast v4.f32 load of 16x64 B tile (256 vec4s / 128 threads = 2 iters)
    mov.u32 %i, %tid_x;
L_w_lb_fast:
    setp.ge.u32 %p, %i, 256;
    @%p bra L_w_lb_d;
    shr.u32 %r, %i, 4;
    and.b32 %c, %i, 15;
    shl.b32 %c, %c, 2;
    cvt.u64.u32 %gr, %r; add.u64 %gr, %tk, %gr;
    cvt.u64.u32 %gc, %c; add.u64 %gc, %bn, %gc;
    mad.lo.u64 %off, %gr, %n, %gc;
    shl.b64 %off, %off, 2;
    add.u64 %addr, %pb, %off;
    ld.global.v4.f32 {{%v0, %v1, %v2, %v3}}, [%addr];
    cvt.rna.tf32.f32 %t0, %v0;
    cvt.rna.tf32.f32 %t1, %v1;
    cvt.rna.tf32.f32 %t2, %v2;
    cvt.rna.tf32.f32 %t3, %v3;
    mad.lo.u32 %r, %r, 68, %c;
    mul.wide.u32 %off, %r, 4;
    add.u64 %addr, %sbB, %off;
    st.shared.v4.b32 [%addr], {{%t0, %t1, %t2, %t3}};
    add.u32 %i, %i, 128;
    bra L_w_lb_fast;
L_w_lb_slow:
    mov.u32 %i, %tid_x;
L_w_lb:
    setp.ge.u32 %p, %i, 1024;
    @%p bra L_w_lb_d;
    shr.u32 %r, %i, 6;
    and.b32 %c, %i, 63;
    cvt.u64.u32 %gr, %r; add.u64 %gr, %tk, %gr;
    cvt.u64.u32 %gc, %c; add.u64 %gc, %bn, %gc;
    setp.lt.u64 %p2, %gr, %k;
    setp.lt.and.u64 %p2, %gc, %n, %p2;
    mov.f32 %vf, 0f00000000;
    @!%p2 bra L_w_stb;
    mad.lo.u64 %off, %gr, %n, %gc;
    shl.b64 %off, %off, 2;
    add.u64 %addr, %pb, %off;
    ld.global.f32 %vf, [%addr];
L_w_stb:
    cvt.rna.tf32.f32 %vt, %vf;
    mad.lo.u32 %r, %r, 68, %c;
    mul.wide.u32 %off, %r, 4;
    add.u64 %addr, %sbB, %off;
    st.shared.b32 [%addr], %vt;
    add.u32 %i, %i, 128;
    bra L_w_lb;
L_w_lb_d:
    bar.sync 0;
    mov.u32 %ks, 0;
L_w_ks:
    setp.ge.u32 %p, %ks, 16;
    @%p bra L_w_ks_d;
    shl.b32 %r, %wr, 5;
    mad.lo.u32 %r, %r, 20, %ks;
    mul.wide.u32 %off, %r, 4;
    add.u64 %addr, %sbA, %off;
    wmma.load.a.sync.aligned.row.m16n16k8.shared.tf32 {{%a0_0, %a0_1, %a0_2, %a0_3}}, [%addr], 20;
    add.u64 %addr, %addr, 1280;
    wmma.load.a.sync.aligned.row.m16n16k8.shared.tf32 {{%a1_0, %a1_1, %a1_2, %a1_3}}, [%addr], 20;
    shl.b32 %c, %wc, 5;
    mad.lo.u32 %r, %ks, 68, %c;
    mul.wide.u32 %off, %r, 4;
    add.u64 %addr, %sbB, %off;
    wmma.load.b.sync.aligned.row.m16n16k8.shared.tf32 {{%b0_0, %b0_1, %b0_2, %b0_3}}, [%addr], 68;
    add.u64 %addr, %addr, 64;
    wmma.load.b.sync.aligned.row.m16n16k8.shared.tf32 {{%b1_0, %b1_1, %b1_2, %b1_3}}, [%addr], 68;
    wmma.mma.sync.aligned.row.row.m16n16k8.f32.tf32.tf32.f32
        {{%d0_0, %d0_1, %d0_2, %d0_3, %d0_4, %d0_5, %d0_6, %d0_7}},
        {{%a0_0, %a0_1, %a0_2, %a0_3}}, {{%b0_0, %b0_1, %b0_2, %b0_3}},
        {{%d0_0, %d0_1, %d0_2, %d0_3, %d0_4, %d0_5, %d0_6, %d0_7}};
    wmma.mma.sync.aligned.row.row.m16n16k8.f32.tf32.tf32.f32
        {{%d1_0, %d1_1, %d1_2, %d1_3, %d1_4, %d1_5, %d1_6, %d1_7}},
        {{%a0_0, %a0_1, %a0_2, %a0_3}}, {{%b1_0, %b1_1, %b1_2, %b1_3}},
        {{%d1_0, %d1_1, %d1_2, %d1_3, %d1_4, %d1_5, %d1_6, %d1_7}};
    wmma.mma.sync.aligned.row.row.m16n16k8.f32.tf32.tf32.f32
        {{%d2_0, %d2_1, %d2_2, %d2_3, %d2_4, %d2_5, %d2_6, %d2_7}},
        {{%a1_0, %a1_1, %a1_2, %a1_3}}, {{%b0_0, %b0_1, %b0_2, %b0_3}},
        {{%d2_0, %d2_1, %d2_2, %d2_3, %d2_4, %d2_5, %d2_6, %d2_7}};
    wmma.mma.sync.aligned.row.row.m16n16k8.f32.tf32.tf32.f32
        {{%d3_0, %d3_1, %d3_2, %d3_3, %d3_4, %d3_5, %d3_6, %d3_7}},
        {{%a1_0, %a1_1, %a1_2, %a1_3}}, {{%b1_0, %b1_1, %b1_2, %b1_3}},
        {{%d3_0, %d3_1, %d3_2, %d3_3, %d3_4, %d3_5, %d3_6, %d3_7}};
    add.u32 %ks, %ks, 8;
    bra L_w_ks;
L_w_ks_d:
    bar.sync 0;
    add.u64 %tk, %tk, 16;
    bra L_w_tile;
L_w_done:
    shl.b32 %r, %wr, 5;
    shl.b32 %c, %wc, 5;
    mad.lo.u32 %r, %r, 64, %c;
    mul.wide.u32 %off, %r, 4;
    add.u64 %addr, %sbC, %off;
    wmma.store.d.sync.aligned.row.m16n16k8.shared.f32 [%addr], {{%d0_0, %d0_1, %d0_2, %d0_3, %d0_4, %d0_5, %d0_6, %d0_7}}, 64;
    add.u64 %addr, %addr, 64;
    wmma.store.d.sync.aligned.row.m16n16k8.shared.f32 [%addr], {{%d1_0, %d1_1, %d1_2, %d1_3, %d1_4, %d1_5, %d1_6, %d1_7}}, 64;
    add.u64 %addr, %addr, 4032;
    wmma.store.d.sync.aligned.row.m16n16k8.shared.f32 [%addr], {{%d2_0, %d2_1, %d2_2, %d2_3, %d2_4, %d2_5, %d2_6, %d2_7}}, 64;
    add.u64 %addr, %addr, 64;
    wmma.store.d.sync.aligned.row.m16n16k8.shared.f32 [%addr], {{%d3_0, %d3_1, %d3_2, %d3_3, %d3_4, %d3_5, %d3_6, %d3_7}}, 64;
    bar.sync 0;
    and.pred %p, %p_mfull, %p_nfull;
    and.pred %p, %p, %p_na4;
    @!%p bra L_w_stc_slow;
    mov.u32 %i, %tid_x;
L_w_stc_fast:
    setp.ge.u32 %p, %i, 1024;
    @%p bra L_w_ret;
    shr.u32 %r, %i, 4;
    and.b32 %c, %i, 15;
    shl.b32 %c, %c, 2;
    mul.wide.u32 %off, %i, 16;
    add.u64 %addr, %sbC, %off;
    ld.shared.v4.f32 {{%v0, %v1, %v2, %v3}}, [%addr];
    cvt.u64.u32 %gr, %r; add.u64 %gr, %bm, %gr;
    cvt.u64.u32 %gc, %c; add.u64 %gc, %bn, %gc;
    mad.lo.u64 %off, %gr, %n, %gc;
    shl.b64 %off, %off, 2;
    add.u64 %addr, %pc, %off;
    st.global.v4.f32 [%addr], {{%v0, %v1, %v2, %v3}};
    add.u32 %i, %i, 128;
    bra L_w_stc_fast;
L_w_stc_slow:
    mov.u32 %i, %tid_x;
L_w_stc:
    setp.ge.u32 %p, %i, 4096;
    @%p bra L_w_ret;
    shr.u32 %r, %i, 6;
    and.b32 %c, %i, 63;
    cvt.u64.u32 %gr, %r; add.u64 %gr, %bm, %gr;
    cvt.u64.u32 %gc, %c; add.u64 %gc, %bn, %gc;
    setp.lt.u64 %p2, %gr, %m;
    setp.lt.and.u64 %p2, %gc, %n, %p2;
    @!%p2 bra L_w_stcn;
    mul.wide.u32 %off, %i, 4;
    add.u64 %addr, %sbC, %off;
    ld.shared.f32 %vf, [%addr];
    mad.lo.u64 %off, %gr, %n, %gc;
    shl.b64 %off, %off, 2;
    add.u64 %addr, %pc, %off;
    st.global.f32 [%addr], %vf;
L_w_stcn:
    add.u32 %i, %i, 128;
    bra L_w_stc;
L_w_ret:
    ret;
}}"#
    );

    for (idx, plan) in plans.iter().enumerate() {
        emit_vec_plan_kernel(&mut out, idx, plan);
    }
    out.push('\0');
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ast::{TypedExpr, TypedExprKind, Type, VarId, VecAccess};

    #[test]
    fn emits_valid_ptx_with_trig_and_vec_plan() {
        let plan = VecPlan {
            start: TypedExpr {
                kind: TypedExprKind::Num(0.0),
                ty: Type::Num,
            },
            end: TypedExpr {
                kind: TypedExprKind::Num(1024.0),
                ty: Type::Num,
            },
            accesses: vec![
                VecAccess {
                    vec: VarId(0),
                    base: None,
                },
                VecAccess {
                    vec: VarId(1),
                    base: None,
                },
            ],
            scalars: vec![],
            kind: VecLoopKind::Elementwise {
                expr: VecExpr::Builtin {
                    op: VecBuiltin::Sin,
                    args: vec![VecExpr::VecElem(1)],
                },
            },
            is_f32: false,
        };
        let mut plan32 = plan.clone();
        plan32.is_f32 = true;
        let ptx = emit_ptx_module(&[&plan, &plan32]);
        assert!(ptx.contains(".version 7.8"));
        assert!(ptx.contains(".target sm_80"));
        assert!(ptx.contains(".visible .entry k_dot"));
        assert!(ptx.contains(".visible .entry k_sum"));
        assert!(ptx.contains(".visible .entry k_matmul"));
        assert!(ptx.contains(".visible .entry k_dot32"));
        assert!(ptx.contains(".visible .entry k_sum32"));
        assert!(ptx.contains(".visible .entry k_matmul32"));
        assert!(ptx.contains("wmma.mma.sync.aligned.row.row.m16n16k8.f32.tf32.tf32.f32"));
        assert!(ptx.contains(".visible .entry k_vp_0"));
        assert!(ptx.contains(".visible .entry k_vp_1"));
        assert!(ptx.contains("dev_sincos"));
        assert!(ptx.contains("dev_sincos_f32"));
        assert!(ptx.ends_with('\0'));
    }
}
