//! Direct PTX kernel emitter for CUDA (`nvcuda.dll`) backend.
//! Emits standalone FP64/FP32/WMMA kernels for `dot`, `sum`, `matmul`/`matmul32`, and fused `VecPlan`
//! loops with pure-PTX `sin`, `cos`, `exp`, `log`, `pow`, `tanh`, and `floor`.

use std::fmt::Write;

use crate::ast::{
    BinOp, FmaOp, Matmul32Mode, UnOp, VecBuiltin, VecExpr, VecLoopKind, VecPlan, VecStore,
};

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
    mov.f64 %poly, {l8};
    fma.rn.f64 %poly, %poly, %w, {l7};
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
        l8 = f64_hex(1.0 / 17.0),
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

    // FP64 tanh(x): Taylor poly for |x|<0.125, exp(2|x|) for [0.125, 20), +-1 for >=20
    let _ = writeln!(
        out,
        r#"
.func (.reg .f64 %res) dev_tanh(.reg .f64 %x) {{
    .reg .pred %p, %p_neg;
    .reg .f64 %ax, %x2, %poly, %t, %e, %num, %den;
    testp.notanumber.f64 %p, %x;
    @%p bra L_th_nan;
    abs.f64 %ax, %x;
    setp.lt.f64 %p, %ax, {small};
    @%p bra L_th_small;
    setp.ge.f64 %p, %ax, {sat};
    @%p bra L_th_sat;
    mul.rn.f64 %t, %ax, {two};
    {{ .reg .f64 %pa; mov.f64 %pa, %t; call.uni (%e), dev_exp, (%pa); }}
    sub.rn.f64 %num, %e, {one};
    add.rn.f64 %den, %e, {one};
    div.rn.f64 %res, %num, %den;
    setp.lt.f64 %p_neg, %x, {zero};
    @%p_neg neg.f64 %res, %res;
    ret;
L_th_small:
    mul.rn.f64 %x2, %x, %x;
    mov.f64 %poly, {c13};
    fma.rn.f64 %poly, %poly, %x2, {c11};
    fma.rn.f64 %poly, %poly, %x2, {c9};
    fma.rn.f64 %poly, %poly, %x2, {c7};
    fma.rn.f64 %poly, %poly, %x2, {c5};
    fma.rn.f64 %poly, %poly, %x2, {c3};
    mul.rn.f64 %t, %x, %x2;
    fma.rn.f64 %res, %poly, %t, %x;
    ret;
L_th_sat:
    mov.f64 %res, {one};
    setp.lt.f64 %p_neg, %x, {zero};
    @%p_neg neg.f64 %res, %res;
    ret;
L_th_nan:
    mov.f64 %res, %x;
    ret;
}}"#,
        small = f64_hex(0.125),
        sat = f64_hex(20.0),
        two = f64_hex(2.0),
        one = f64_hex(1.0),
        zero = f64_hex(0.0),
        c3 = f64_hex(-1.0 / 3.0),
        c5 = f64_hex(2.0 / 15.0),
        c7 = f64_hex(-17.0 / 315.0),
        c9 = f64_hex(62.0 / 2835.0),
        c11 = f64_hex(-1382.0 / 155925.0),
        c13 = f64_hex(21844.0 / 6081075.0),
    );

    // FP32 tanh(x)
    let _ = writeln!(
        out,
        r#"
.func (.reg .f32 %res) dev_tanh_f32(.reg .f32 %x) {{
    .reg .pred %p, %p_neg;
    .reg .f32 %ax, %x2, %poly, %t, %e, %num, %den;
    testp.notanumber.f32 %p, %x;
    @%p bra L_th32_nan;
    abs.f32 %ax, %x;
    setp.lt.f32 %p, %ax, {small};
    @%p bra L_th32_small;
    setp.ge.f32 %p, %ax, {sat};
    @%p bra L_th32_sat;
    mul.rn.f32 %t, %ax, {two};
    {{ .reg .f32 %pa; mov.f32 %pa, %t; call.uni (%e), dev_exp_f32, (%pa); }}
    sub.rn.f32 %num, %e, {one};
    add.rn.f32 %den, %e, {one};
    div.rn.f32 %res, %num, %den;
    setp.lt.f32 %p_neg, %x, {zero};
    @%p_neg neg.f32 %res, %res;
    ret;
L_th32_small:
    mul.rn.f32 %x2, %x, %x;
    mov.f32 %poly, {c9};
    fma.rn.f32 %poly, %poly, %x2, {c7};
    fma.rn.f32 %poly, %poly, %x2, {c5};
    fma.rn.f32 %poly, %poly, %x2, {c3};
    mul.rn.f32 %t, %x, %x2;
    fma.rn.f32 %res, %poly, %t, %x;
    ret;
L_th32_sat:
    mov.f32 %res, {one};
    setp.lt.f32 %p_neg, %x, {zero};
    @%p_neg neg.f32 %res, %res;
    ret;
L_th32_nan:
    mov.f32 %res, %x;
    ret;
}}"#,
        small = f32_hex(0.25),
        sat = f32_hex(10.0),
        two = f32_hex(2.0),
        one = f32_hex(1.0),
        zero = f32_hex(0.0),
        c3 = f32_hex(-1.0 / 3.0),
        c5 = f32_hex(2.0 / 15.0),
        c7 = f32_hex(-17.0 / 315.0),
        c9 = f32_hex(62.0 / 2835.0),
    );

    // FP64 pow(x, y)
    let _ = writeln!(
        out,
        r#"
.func (.reg .f64 %res) dev_pow(.reg .f64 %x, .reg .f64 %y) {{
    .reg .pred %p, %p_negx, %p_yint, %p_yodd, %p_infx, %p_infy, %p_gt1, %p_ylt0;
    .reg .f64 %ax, %yt, %yh, %yf, %lnx, %arg;
    .reg .u64 %xbits;
    setp.eq.f64 %p, %y, {zero};
    @%p bra L_pow_one;
    setp.eq.f64 %p, %x, {one};
    @%p bra L_pow_one;
    testp.notanumber.f64 %p, %x;
    @%p bra L_pow_nan;
    testp.notanumber.f64 %p, %y;
    @%p bra L_pow_nan;
    mov.b64 %xbits, %x;
    and.b64 %xbits, %xbits, 0x8000000000000000;
    setp.ne.u64 %p_negx, %xbits, 0;
    abs.f64 %ax, %x;
    testp.infinite.f64 %p_infy, %y;
    setp.eq.f64 %p_yint, {zero}, {one};
    setp.eq.f64 %p_yodd, {zero}, {one};
    @%p_infy bra L_pow_y_done;
    cvt.rzi.f64.f64 %yt, %y;
    setp.eq.f64 %p_yint, %y, %yt;
    @!%p_yint bra L_pow_y_done;
    mul.rn.f64 %yh, %y, {half};
    cvt.rmi.f64.f64 %yf, %yh;
    setp.ne.f64 %p_yodd, %yh, %yf;
L_pow_y_done:
    setp.lt.f64 %p_ylt0, %y, {zero};
    setp.eq.f64 %p, %ax, {zero};
    @%p bra L_pow_xz;
    @%p_infy bra L_pow_yi;
    testp.infinite.f64 %p_infx, %x;
    @%p_infx bra L_pow_xi;
    @!%p_negx bra L_pow_fin;
    @!%p_yint bra L_pow_nan;
L_pow_fin:
    {{ .reg .f64 %pa; mov.f64 %pa, %ax; call.uni (%lnx), dev_log, (%pa); }}
    mul.rn.f64 %arg, %y, %lnx;
    {{ .reg .f64 %pa; mov.f64 %pa, %arg; call.uni (%res), dev_exp, (%pa); }}
    @!%p_negx bra L_pow_ret;
    @%p_yodd neg.f64 %res, %res;
    ret;
L_pow_xz:
    selp.f64 %res, {pinf}, {zero}, %p_ylt0;
    @!%p_negx bra L_pow_ret;
    @%p_yodd neg.f64 %res, %res;
    ret;
L_pow_xi:
    selp.f64 %res, {zero}, {pinf}, %p_ylt0;
    @!%p_negx bra L_pow_ret;
    @%p_yodd neg.f64 %res, %res;
    ret;
L_pow_yi:
    setp.eq.f64 %p, %ax, {one};
    @%p bra L_pow_one;
    setp.gt.f64 %p_gt1, %ax, {one};
    xor.pred %p, %p_gt1, %p_ylt0;
    selp.f64 %res, {pinf}, {zero}, %p;
    ret;
L_pow_one:
    mov.f64 %res, {one};
    ret;
L_pow_nan:
    mov.f64 %res, {qnan};
L_pow_ret:
    ret;
}}"#,
        zero = f64_hex(0.0),
        half = f64_hex(0.5),
        one = f64_hex(1.0),
        pinf = f64_hex(f64::INFINITY),
        qnan = f64_hex(f64::NAN),
    );

    // FP32 pow(x, y)
    let _ = writeln!(
        out,
        r#"
.func (.reg .f32 %res) dev_pow_f32(.reg .f32 %x, .reg .f32 %y) {{
    .reg .pred %p, %p_negx, %p_yint, %p_yodd, %p_infx, %p_infy, %p_gt1, %p_ylt0;
    .reg .f32 %ax, %yt, %yh, %yf, %lnx, %arg;
    .reg .u32 %xbits;
    setp.eq.f32 %p, %y, {zero};
    @%p bra L_p32_one;
    setp.eq.f32 %p, %x, {one};
    @%p bra L_p32_one;
    testp.notanumber.f32 %p, %x;
    @%p bra L_p32_nan;
    testp.notanumber.f32 %p, %y;
    @%p bra L_p32_nan;
    mov.b32 %xbits, %x;
    and.b32 %xbits, %xbits, 0x80000000;
    setp.ne.u32 %p_negx, %xbits, 0;
    abs.f32 %ax, %x;
    testp.infinite.f32 %p_infy, %y;
    setp.eq.f32 %p_yint, {zero}, {one};
    setp.eq.f32 %p_yodd, {zero}, {one};
    @%p_infy bra L_p32_y_done;
    cvt.rzi.f32.f32 %yt, %y;
    setp.eq.f32 %p_yint, %y, %yt;
    @!%p_yint bra L_p32_y_done;
    mul.rn.f32 %yh, %y, {half};
    cvt.rmi.f32.f32 %yf, %yh;
    setp.ne.f32 %p_yodd, %yh, %yf;
L_p32_y_done:
    setp.lt.f32 %p_ylt0, %y, {zero};
    setp.eq.f32 %p, %ax, {zero};
    @%p bra L_p32_xz;
    @%p_infy bra L_p32_yi;
    testp.infinite.f32 %p_infx, %x;
    @%p_infx bra L_p32_xi;
    @!%p_negx bra L_p32_fin;
    @!%p_yint bra L_p32_nan;
L_p32_fin:
    {{ .reg .f32 %pa; mov.f32 %pa, %ax; call.uni (%lnx), dev_log_f32, (%pa); }}
    mul.rn.f32 %arg, %y, %lnx;
    {{ .reg .f32 %pa; mov.f32 %pa, %arg; call.uni (%res), dev_exp_f32, (%pa); }}
    @!%p_negx bra L_p32_ret;
    @%p_yodd neg.f32 %res, %res;
    ret;
L_p32_xz:
    selp.f32 %res, {pinf}, {zero}, %p_ylt0;
    @!%p_negx bra L_p32_ret;
    @%p_yodd neg.f32 %res, %res;
    ret;
L_p32_xi:
    selp.f32 %res, {zero}, {pinf}, %p_ylt0;
    @!%p_negx bra L_p32_ret;
    @%p_yodd neg.f32 %res, %res;
    ret;
L_p32_yi:
    setp.eq.f32 %p, %ax, {one};
    @%p bra L_p32_one;
    setp.gt.f32 %p_gt1, %ax, {one};
    xor.pred %p, %p_gt1, %p_ylt0;
    selp.f32 %res, {pinf}, {zero}, %p;
    ret;
L_p32_one:
    mov.f32 %res, {one};
    ret;
L_p32_nan:
    mov.f32 %res, {qnan};
L_p32_ret:
    ret;
}}"#,
        zero = f32_hex(0.0),
        half = f32_hex(0.5),
        one = f32_hex(1.0),
        pinf = f32_hex(f32::INFINITY),
        qnan = f32_hex(f32::NAN),
    );

    // FP64 mod(x, y): fast FMA path + bit-exact clz binary remainder fallback
    let _ = writeln!(
        out,
        r#"
.func (.reg .f64 %res) dev_mod(.reg .f64 %x, .reg .f64 %y) {{
    .reg .pred %p, %px, %py, %p2, %p3;
    .reg .f64 %q, %aq, %qi, %ay, %ar;
    .reg .u64 %ux, %uy, %sx, %ax, %ayu, %ex, %ey, %mx, %my, %tmp;
    .reg .u32 %lz, %ush, %ex32, %ey32;
    .reg .s32 %iex, %iey, %sh;
    testp.finite.f64 %px, %x;
    testp.finite.f64 %py, %y;
    and.pred %p, %px, %py;
    abs.f64 %ay, %y;
    setp.ne.f64 %p2, %ay, {zero};
    and.pred %p, %p, %p2;
    @!%p bra L_m64_slow;
    div.rn.f64 %q, %x, %y;
    abs.f64 %aq, %q;
    setp.lt.f64 %p, %aq, {two51};
    @!%p bra L_m64_slow;
    cvt.rzi.f64.f64 %qi, %q;
    neg.f64 %qi, %qi;
    fma.rn.f64 %res, %qi, %y, %x;
    mov.b64 %ux, %x;
    and.b64 %sx, %ux, 0x8000000000000000;
    setp.eq.f64 %p, %res, {zero};
    @%p bra L_m64_z;
    mov.b64 %tmp, %res;
    xor.b64 %tmp, %tmp, %sx;
    and.b64 %tmp, %tmp, 0x8000000000000000;
    setp.ne.u64 %p2, %tmp, 0;
    @!%p2 bra L_m64_chk;
    setp.ne.u64 %p2, %sx, 0;
    @%p2 sub.rn.f64 %res, %res, %ay;
    @!%p2 add.rn.f64 %res, %res, %ay;
L_m64_chk:
    abs.f64 %ar, %res;
    setp.ge.f64 %p3, %ar, %ay;
    @%p3 bra L_m64_slow;
    setp.eq.f64 %p, %res, {zero};
    @%p bra L_m64_z;
    ret;
L_m64_slow:
    mov.b64 %ux, %x;
    mov.b64 %uy, %y;
    and.b64 %sx, %ux, 0x8000000000000000;
    and.b64 %ax, %ux, 0x7FFFFFFFFFFFFFFF;
    and.b64 %ayu, %uy, 0x7FFFFFFFFFFFFFFF;
    shr.u64 %ex, %ax, 52;
    shr.u64 %ey, %ayu, 52;
    setp.eq.u64 %p, %ayu, 0;
    setp.eq.u64 %p2, %ex, 0x7FF;
    or.pred %p, %p, %p2;
    setp.gt.u64 %p3, %ayu, 0x7FF0000000000000;
    or.pred %p, %p, %p3;
    @%p bra L_m64_nan;
    setp.gt.u64 %p, %ax, %ayu;
    @%p bra L_m64_work;
    setp.eq.u64 %p, %ax, %ayu;
    @%p bra L_m64_z;
    mov.f64 %res, %x;
    ret;
L_m64_work:
    cvt.u32.u64 %ex32, %ex;
    cvt.s32.u32 %iex, %ex32;
    setp.ne.u64 %p, %ex, 0;
    @%p bra L_m64_xn;
    mov.s32 %iex, 1;
    mov.u64 %mx, %ax;
    clz.b64 %lz, %mx;
    sub.u32 %ush, %lz, 11;
    shl.b64 %mx, %mx, %ush;
    cvt.s32.u32 %sh, %ush;
    sub.s32 %iex, %iex, %sh;
    bra L_m64_yn;
L_m64_xn:
    and.b64 %mx, %ax, 0x000FFFFFFFFFFFFF;
    or.b64 %mx, %mx, 0x0010000000000000;
L_m64_yn:
    cvt.u32.u64 %ey32, %ey;
    cvt.s32.u32 %iey, %ey32;
    setp.ne.u64 %p, %ey, 0;
    @%p bra L_m64_yn_norm;
    mov.s32 %iey, 1;
    mov.u64 %my, %ayu;
    clz.b64 %lz, %my;
    sub.u32 %ush, %lz, 11;
    shl.b64 %my, %my, %ush;
    cvt.s32.u32 %sh, %ush;
    sub.s32 %iey, %iey, %sh;
    bra L_m64_red;
L_m64_yn_norm:
    and.b64 %my, %ayu, 0x000FFFFFFFFFFFFF;
    or.b64 %my, %my, 0x0010000000000000;
L_m64_red:
    setp.le.s32 %p, %iex, %iey;
    @%p bra L_m64_red_end;
    setp.ge.u64 %p2, %mx, %my;
    @%p2 sub.u64 %mx, %mx, %my;
    shl.b64 %mx, %mx, 1;
    sub.s32 %iex, %iex, 1;
    bra L_m64_red;
L_m64_red_end:
    setp.ge.u64 %p2, %mx, %my;
    @%p2 sub.u64 %mx, %mx, %my;
    setp.eq.u64 %p, %mx, 0;
    @%p bra L_m64_z;
    clz.b64 %lz, %mx;
    sub.u32 %ush, %lz, 11;
    shl.b64 %mx, %mx, %ush;
    cvt.s32.u32 %sh, %ush;
    sub.s32 %iex, %iex, %sh;
    setp.gt.s32 %p, %iex, 0;
    @!%p bra L_m64_sub;
    cvt.u64.s32 %ex, %iex;
    shl.b64 %ex, %ex, 52;
    and.b64 %mx, %mx, 0x000FFFFFFFFFFFFF;
    or.b64 %ux, %sx, %ex;
    or.b64 %ux, %ux, %mx;
    mov.b64 %res, %ux;
    ret;
L_m64_sub:
    mov.s32 %sh, 1;
    sub.s32 %sh, %sh, %iex;
    setp.ge.s32 %p, %sh, 54;
    @%p bra L_m64_z;
    cvt.u32.s32 %ush, %sh;
    shr.u64 %mx, %mx, %ush;
    or.b64 %ux, %sx, %mx;
    mov.b64 %res, %ux;
    ret;
L_m64_z:
    mov.b64 %res, %sx;
    ret;
L_m64_nan:
    mov.f64 %res, {qnan};
    ret;
}}"#,
        zero = f64_hex(0.0),
        two51 = f64_hex((1u64 << 51) as f64),
        qnan = f64_hex(f64::NAN),
    );

    // FP32 mod(x, y): fast FMA path + bit-exact clz binary remainder fallback
    let _ = writeln!(
        out,
        r#"
.func (.reg .f32 %res) dev_mod_f32(.reg .f32 %x, .reg .f32 %y) {{
    .reg .pred %p, %px, %py, %p2, %p3;
    .reg .f32 %q, %aq, %qi, %ay, %ar;
    .reg .u32 %ux, %uy, %sx, %ax, %ayu, %ex, %ey, %mx, %my, %tmp, %lz, %ush;
    .reg .s32 %iex, %iey, %sh;
    testp.finite.f32 %px, %x;
    testp.finite.f32 %py, %y;
    and.pred %p, %px, %py;
    abs.f32 %ay, %y;
    setp.ne.f32 %p2, %ay, {zero};
    and.pred %p, %p, %p2;
    @!%p bra L_m32_slow;
    div.rn.f32 %q, %x, %y;
    abs.f32 %aq, %q;
    setp.lt.f32 %p, %aq, {two22};
    @!%p bra L_m32_slow;
    cvt.rzi.f32.f32 %qi, %q;
    neg.f32 %qi, %qi;
    fma.rn.f32 %res, %qi, %y, %x;
    mov.b32 %ux, %x;
    and.b32 %sx, %ux, 0x80000000;
    setp.eq.f32 %p, %res, {zero};
    @%p bra L_m32_z;
    mov.b32 %tmp, %res;
    xor.b32 %tmp, %tmp, %sx;
    and.b32 %tmp, %tmp, 0x80000000;
    setp.ne.u32 %p2, %tmp, 0;
    @!%p2 bra L_m32_chk;
    setp.ne.u32 %p2, %sx, 0;
    @%p2 sub.rn.f32 %res, %res, %ay;
    @!%p2 add.rn.f32 %res, %res, %ay;
L_m32_chk:
    abs.f32 %ar, %res;
    setp.ge.f32 %p3, %ar, %ay;
    @%p3 bra L_m32_slow;
    setp.eq.f32 %p, %res, {zero};
    @%p bra L_m32_z;
    ret;
L_m32_slow:
    mov.b32 %ux, %x;
    mov.b32 %uy, %y;
    and.b32 %sx, %ux, 0x80000000;
    and.b32 %ax, %ux, 0x7FFFFFFF;
    and.b32 %ayu, %uy, 0x7FFFFFFF;
    shr.u32 %ex, %ax, 23;
    shr.u32 %ey, %ayu, 23;
    setp.eq.u32 %p, %ayu, 0;
    setp.eq.u32 %p2, %ex, 0xFF;
    or.pred %p, %p, %p2;
    setp.gt.u32 %p3, %ayu, 0x7F800000;
    or.pred %p, %p, %p3;
    @%p bra L_m32_nan;
    setp.gt.u32 %p, %ax, %ayu;
    @%p bra L_m32_work;
    setp.eq.u32 %p, %ax, %ayu;
    @%p bra L_m32_z;
    mov.f32 %res, %x;
    ret;
L_m32_work:
    cvt.s32.u32 %iex, %ex;
    setp.ne.u32 %p, %ex, 0;
    @%p bra L_m32_xn;
    mov.s32 %iex, 1;
    mov.u32 %mx, %ax;
    clz.b32 %lz, %mx;
    sub.u32 %ush, %lz, 8;
    shl.b32 %mx, %mx, %ush;
    cvt.s32.u32 %sh, %ush;
    sub.s32 %iex, %iex, %sh;
    bra L_m32_yn;
L_m32_xn:
    and.b32 %mx, %ax, 0x007FFFFF;
    or.b32 %mx, %mx, 0x00800000;
L_m32_yn:
    cvt.s32.u32 %iey, %ey;
    setp.ne.u32 %p, %ey, 0;
    @%p bra L_m32_yn_norm;
    mov.s32 %iey, 1;
    mov.u32 %my, %ayu;
    clz.b32 %lz, %my;
    sub.u32 %ush, %lz, 8;
    shl.b32 %my, %my, %ush;
    cvt.s32.u32 %sh, %ush;
    sub.s32 %iey, %iey, %sh;
    bra L_m32_red;
L_m32_yn_norm:
    and.b32 %my, %ayu, 0x007FFFFF;
    or.b32 %my, %my, 0x00800000;
L_m32_red:
    setp.le.s32 %p, %iex, %iey;
    @%p bra L_m32_red_end;
    setp.ge.u32 %p2, %mx, %my;
    @%p2 sub.u32 %mx, %mx, %my;
    shl.b32 %mx, %mx, 1;
    sub.s32 %iex, %iex, 1;
    bra L_m32_red;
L_m32_red_end:
    setp.ge.u32 %p2, %mx, %my;
    @%p2 sub.u32 %mx, %mx, %my;
    setp.eq.u32 %p, %mx, 0;
    @%p bra L_m32_z;
    clz.b32 %lz, %mx;
    sub.u32 %ush, %lz, 8;
    shl.b32 %mx, %mx, %ush;
    cvt.s32.u32 %sh, %ush;
    sub.s32 %iex, %iex, %sh;
    setp.gt.s32 %p, %iex, 0;
    @!%p bra L_m32_sub;
    cvt.u32.s32 %ex, %iex;
    shl.b32 %ex, %ex, 23;
    and.b32 %mx, %mx, 0x007FFFFF;
    or.b32 %ux, %sx, %ex;
    or.b32 %ux, %ux, %mx;
    mov.b32 %res, %ux;
    ret;
L_m32_sub:
    mov.s32 %sh, 1;
    sub.s32 %sh, %sh, %iex;
    setp.ge.s32 %p, %sh, 25;
    @%p bra L_m32_z;
    cvt.u32.s32 %ush, %sh;
    shr.u32 %mx, %mx, %ush;
    or.b32 %ux, %sx, %mx;
    mov.b32 %res, %ux;
    ret;
L_m32_z:
    mov.b32 %res, %sx;
    ret;
L_m32_nan:
    mov.f32 %res, {qnan};
    ret;
}}"#,
        zero = f32_hex(0.0),
        two22 = f32_hex((1u32 << 22) as f32),
        qnan = f32_hex(f32::NAN),
    );
    let _ = writeln!(
        out,
        r#"
.func (.reg .u64 %res) dev_splitmix64(.reg .u64 %x) {{
    .reg .u64 %t;
    add.u64 %x, %x, 0x9E3779B97F4A7C15;
    shr.u64 %t, %x, 30;
    xor.b64 %x, %x, %t;
    mul.lo.u64 %x, %x, 0xBF58476D1CE4E5B9;
    shr.u64 %t, %x, 27;
    xor.b64 %x, %x, %t;
    mul.lo.u64 %x, %x, 0x94D049BB133111EB;
    shr.u64 %t, %x, 31;
    xor.b64 %res, %x, %t;
    ret;
}}"#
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
    temp_regs: &[String],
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
        VecExpr::Temp(idx) => temp_regs[*idx].clone(),
        VecExpr::Unary { op: UnOp::Neg, expr } => {
            let x = emit_vec_expr_ptx(out, expr, temp_regs, next_reg, is_f32);
            let r = fresh_reg(next_reg);
            let _ = writeln!(out, "    neg.{ft} {r}, {x};");
            r
        }
        VecExpr::Unary { op: UnOp::Not, .. } => unreachable!("! not allowed in VecExpr"),
        VecExpr::Binary {
            op: BinOp::Mod,
            lhs,
            rhs,
        } => {
            let a = emit_vec_expr_ptx(out, lhs, temp_regs, next_reg, is_f32);
            let b = emit_vec_expr_ptx(out, rhs, temp_regs, next_reg, is_f32);
            let r = fresh_reg(next_reg);
            let suf = if is_f32 { "_f32" } else { "" };
            let _ = writeln!(
                out,
                "    {{ .reg .{ft} %pa, %pb; mov.{ft} %pa, {a}; mov.{ft} %pb, {b}; call.uni ({r}), dev_mod{suf}, (%pa, %pb); }}"
            );
            r
        }
        VecExpr::Binary { op, lhs, rhs } => {
            let a = emit_vec_expr_ptx(out, lhs, temp_regs, next_reg, is_f32);
            let b = emit_vec_expr_ptx(out, rhs, temp_regs, next_reg, is_f32);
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
                let a = emit_vec_expr_ptx(out, &args[0], temp_regs, next_reg, is_f32);
                let r = fresh_reg(next_reg);
                let _ = writeln!(out, "    sqrt.rn.{ft} {r}, {a};");
                r
            }
            VecBuiltin::Abs => {
                let a = emit_vec_expr_ptx(out, &args[0], temp_regs, next_reg, is_f32);
                let r = fresh_reg(next_reg);
                let _ = writeln!(out, "    abs.{ft} {r}, {a};");
                r
            }
            VecBuiltin::Floor => {
                let a = emit_vec_expr_ptx(out, &args[0], temp_regs, next_reg, is_f32);
                let r = fresh_reg(next_reg);
                let _ = writeln!(out, "    cvt.rmi.{ft}.{ft} {r}, {a};");
                r
            }
            VecBuiltin::Min | VecBuiltin::Max => {
                let a = emit_vec_expr_ptx(out, &args[0], temp_regs, next_reg, is_f32);
                let b = emit_vec_expr_ptx(out, &args[1], temp_regs, next_reg, is_f32);
                let r = fresh_reg(next_reg);
                let inst = if *op == VecBuiltin::Min { "min" } else { "max" };
                let _ = writeln!(out, "    {inst}.{ft} {r}, {a}, {b};");
                r
            }
            VecBuiltin::Pow => {
                let a = emit_vec_expr_ptx(out, &args[0], temp_regs, next_reg, is_f32);
                let b = emit_vec_expr_ptx(out, &args[1], temp_regs, next_reg, is_f32);
                let r = fresh_reg(next_reg);
                let suf = if is_f32 { "_f32" } else { "" };
                let _ = writeln!(
                    out,
                    "    {{ .reg .{ft} %pa, %pb; mov.{ft} %pa, {a}; mov.{ft} %pb, {b}; call.uni ({r}), dev_pow{suf}, (%pa, %pb); }}"
                );
                r
            }
            VecBuiltin::Exp | VecBuiltin::Log | VecBuiltin::Sin | VecBuiltin::Cos | VecBuiltin::Tanh => {
                let a = emit_vec_expr_ptx(out, &args[0], temp_regs, next_reg, is_f32);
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
                    VecBuiltin::Tanh => {
                        let _ = writeln!(out, "    {{ .reg .{ft} %pa; mov.{ft} %pa, {a}; call.uni ({r}), dev_tanh{suf}, (%pa); }}");
                    }
                    _ => unreachable!(),
                }
                r
            }
        },
        VecExpr::Fma { op, a, b, c } => {
            let ra = emit_vec_expr_ptx(out, a, temp_regs, next_reg, is_f32);
            let rb = emit_vec_expr_ptx(out, b, temp_regs, next_reg, is_f32);
            let mut rc = emit_vec_expr_ptx(out, c, temp_regs, next_reg, is_f32);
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
    let mut temp_regs = Vec::with_capacity(plan.temps.len());
    for texpr in &plan.temps {
        let r = emit_vec_expr_ptx(&mut expr_body, texpr, &temp_regs, &mut next_reg, is_f32);
        temp_regs.push(r);
    }
    let stores: &[VecStore] = match &plan.kind {
        VecLoopKind::Elementwise { stores } | VecLoopKind::ReduceSum { stores, .. } => stores,
    };
    let mut store_regs = Vec::with_capacity(stores.len());
    for st in stores {
        store_regs.push((
            st.access,
            emit_vec_expr_ptx(&mut expr_body, &st.expr, &temp_regs, &mut next_reg, is_f32),
        ));
    }
    if let VecLoopKind::ReduceSum { term, .. } = &plan.kind {
        if let VecExpr::Binary {
            op: BinOp::Mul,
            lhs,
            rhs,
        } = term
        {
            let a = emit_vec_expr_ptx(&mut expr_body, lhs, &temp_regs, &mut next_reg, is_f32);
            let b = emit_vec_expr_ptx(&mut expr_body, rhs, &temp_regs, &mut next_reg, is_f32);
            let _ = writeln!(expr_body, "    fma.rn.{ft} {acc_reg}, {a}, {b}, {acc_reg};");
        } else {
            let t = emit_vec_expr_ptx(&mut expr_body, term, &temp_regs, &mut next_reg, is_f32);
            let _ = writeln!(expr_body, "    add.rn.{ft} {acc_reg}, {acc_reg}, {t};");
        }
    }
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
    for texpr in &plan.temps {
        collect_vec_elems(texpr, &mut used_elems);
    }
    for st in stores {
        collect_vec_elems(&st.expr, &mut used_elems);
    }
    if let VecLoopKind::ReduceSum { term, .. } = &plan.kind {
        collect_vec_elems(term, &mut used_elems);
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
    for (sa, sreg) in store_regs {
        if !used_elems[sa] {
            let _ = writeln!(out, "    add.u64 %a{sa}, %ptr{sa}, %off;");
        }
        let _ = writeln!(out, "    st.global.{ft} [%a{sa}], {sreg};");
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

fn emit_prng_kernels(out: &mut String) {
    for is_f32 in [false, true] {
        for is_normal in [false, true] {
            let name = match (is_f32, is_normal) {
                (false, false) => "k_rand",
                (false, true) => "k_randn",
                (true, false) => "k_rand32",
                (true, true) => "k_randn32",
            };
            let _ = writeln!(
                out,
                r#"
.visible .entry {name}(.param .u64 p_n, .param .u64 p_out, .param .u64 p_seed) {{
    .reg .pred %p;
    .reg .u32 %tid_x, %ntid_x, %bid_x, %ncta_x;
    .reg .u64 %idx, %stride, %n, %pout, %seed, %base, %s1, %h1, %h2, %off, %addr, %bits;
    ld.param.u64 %n, [p_n];
    ld.param.u64 %pout, [p_out];
    ld.param.u64 %seed, [p_seed];
    call (%base), dev_splitmix64, (%seed);
    mov.u32 %tid_x, %tid.x;
    mov.u32 %ntid_x, %ntid.x;
    mov.u32 %bid_x, %ctaid.x;
    mov.u32 %ncta_x, %nctaid.x;
    cvt.u64.u32 %idx, %tid_x;
    mad.wide.u32 %idx, %bid_x, %ntid_x, %idx;
    mul.wide.u32 %stride, %ncta_x, %ntid_x;
L_{name}_loop:
    setp.ge.u64 %p, %idx, %n;
    @%p bra L_{name}_done;"#
            );
            if !is_normal {
                let _ = writeln!(
                    out,
                    r#"    mad.lo.u64 %s1, %idx, 0x9E3779B97F4A7C15, %base;
    call (%h1), dev_splitmix64, (%s1);"#
                );
                if is_f32 {
                    let _ = writeln!(
                        out,
                        r#"    .reg .u32 %b32;
    .reg .f32 %uf;
    shr.u64 %bits, %h1, 41;
    cvt.u32.u64 %b32, %bits;
    or.b32 %b32, %b32, 0x3F800000;
    mov.b32 %uf, %b32;
    sub.rn.f32 %uf, %uf, 0f3F800000;
    shl.b64 %off, %idx, 2;
    add.u64 %addr, %pout, %off;
    st.global.f32 [%addr], %uf;"#
                    );
                } else {
                    let _ = writeln!(
                        out,
                        r#"    .reg .f64 %ud;
    shr.u64 %bits, %h1, 12;
    or.b64 %bits, %bits, 0x3FF0000000000000;
    mov.b64 %ud, %bits;
    sub.rn.f64 %ud, %ud, 0d3FF0000000000000;
    shl.b64 %off, %idx, 3;
    add.u64 %addr, %pout, %off;
    st.global.f64 [%addr], %ud;"#
                    );
                }
            } else {
                let _ = writeln!(
                    out,
                    r#"    shl.b64 %s1, %idx, 1;
    mad.lo.u64 %s1, %s1, 0x9E3779B97F4A7C15, %base;
    call (%h1), dev_splitmix64, (%s1);
    add.u64 %s1, %s1, 0x9E3779B97F4A7C15;
    call (%h2), dev_splitmix64, (%s1);"#
                );
                if is_f32 {
                    let two_pi = f32_hex(2.0 * std::f32::consts::PI);
                    let _ = writeln!(
                        out,
                        r#"    .reg .u32 %b32;
    .reg .f32 %u1, %u2, %rad, %cs, %lnv;
    shr.u64 %bits, %h1, 41;
    cvt.u32.u64 %b32, %bits;
    or.b32 %b32, %b32, 0x3F800000;
    mov.b32 %u1, %b32;
    sub.rn.f32 %u1, 0f40000000, %u1;
    shr.u64 %bits, %h2, 41;
    cvt.u32.u64 %b32, %bits;
    or.b32 %b32, %b32, 0x3F800000;
    mov.b32 %u2, %b32;
    sub.rn.f32 %u2, %u2, 0f3F800000;
    call (%lnv), dev_log_f32, (%u1);
    mul.rn.f32 %lnv, %lnv, 0fC0000000;
    sqrt.rn.f32 %rad, %lnv;
    mul.rn.f32 %u2, %u2, {two_pi};
    call (%cs), dev_sincos_f32, (%u2, 1);
    mul.rn.f32 %rad, %rad, %cs;
    shl.b64 %off, %idx, 2;
    add.u64 %addr, %pout, %off;
    st.global.f32 [%addr], %rad;"#
                    );
                } else {
                    let two_pi = f64_hex(2.0 * std::f64::consts::PI);
                    let _ = writeln!(
                        out,
                        r#"    .reg .f64 %u1, %u2, %rad, %cs, %lnv;
    shr.u64 %bits, %h1, 12;
    or.b64 %bits, %bits, 0x3FF0000000000000;
    mov.b64 %u1, %bits;
    sub.rn.f64 %u1, 0d4000000000000000, %u1;
    shr.u64 %bits, %h2, 12;
    or.b64 %bits, %bits, 0x3FF0000000000000;
    mov.b64 %u2, %bits;
    sub.rn.f64 %u2, %u2, 0d3FF0000000000000;
    call (%lnv), dev_log, (%u1);
    mul.rn.f64 %lnv, %lnv, 0dC000000000000000;
    sqrt.rn.f64 %rad, %lnv;
    mul.rn.f64 %u2, %u2, {two_pi};
    call (%cs), dev_sincos, (%u2, 1);
    mul.rn.f64 %rad, %rad, %cs;
    shl.b64 %off, %idx, 3;
    add.u64 %addr, %pout, %off;
    st.global.f64 [%addr], %rad;"#
                    );
                }
            }
            let _ = writeln!(
                out,
                r#"    add.u64 %idx, %idx, %stride;
    bra L_{name}_loop;
L_{name}_done:
    ret;
}}"#
            );
        }
    }
}

fn emit_linalg_util_kernels(out: &mut String) {
    // k_transpose / k_transpose32: 32x32 CTA tile, block=(32,8,1), padded tile[32][33]
    for is_f32 in [false, true] {
        let name = if is_f32 { "k_transpose32" } else { "k_transpose" };
        let ty = if is_f32 { "f32" } else { "f64" };
        let sh = if is_f32 { 2 } else { 3 };
        let eb = if is_f32 { 4 } else { 8 };
        let _ = writeln!(
            out,
            r#"
.visible .entry {name}(.param .u64 p_in, .param .u64 p_out, .param .u64 p_rows, .param .u64 p_cols) {{
    .shared .align 8 .{ty} tile[1056];
    .reg .pred %p;
    .reg .u32 %tx, %ty, %bx, %by, %k_i, %sidx, %y32;
    .reg .u64 %pin, %pout, %rows, %cols, %r, %c, %off, %addr, %sb;
    .reg .{ty} %val;
    ld.param.u64 %pin, [p_in];
    ld.param.u64 %pout, [p_out];
    ld.param.u64 %rows, [p_rows];
    ld.param.u64 %cols, [p_cols];
    mov.u32 %tx, %tid.x;
    mov.u32 %ty, %tid.y;
    mov.u32 %bx, %ctaid.x;
    mov.u32 %by, %ctaid.y;
    mov.u64 %sb, tile;
    mov.u32 %k_i, 0;
L_{name}_ld:
    setp.ge.u32 %p, %k_i, 32;
    @%p bra L_{name}_ld_d;
    add.u32 %y32, %ty, %k_i;
    cvt.u64.u32 %r, %y32;
    mad.wide.u32 %r, %by, 32, %r;
    cvt.u64.u32 %c, %tx;
    mad.wide.u32 %c, %bx, 32, %c;
    setp.lt.u64 %p, %r, %rows;
    setp.lt.and.u64 %p, %c, %cols, %p;
    @!%p bra L_{name}_ld_n;
    mad.lo.u64 %off, %r, %cols, %c;
    shl.b64 %off, %off, {sh};
    add.u64 %addr, %pin, %off;
    ld.global.{ty} %val, [%addr];
    mad.lo.u32 %sidx, %y32, 33, %tx;
    mul.wide.u32 %off, %sidx, {eb};
    add.u64 %addr, %sb, %off;
    st.shared.{ty} [%addr], %val;
L_{name}_ld_n:
    add.u32 %k_i, %k_i, 8;
    bra L_{name}_ld;
L_{name}_ld_d:
    bar.sync 0;
    mov.u32 %k_i, 0;
L_{name}_st:
    setp.ge.u32 %p, %k_i, 32;
    @%p bra L_{name}_done;
    add.u32 %y32, %ty, %k_i;
    cvt.u64.u32 %r, %y32;
    mad.wide.u32 %r, %bx, 32, %r;
    cvt.u64.u32 %c, %tx;
    mad.wide.u32 %c, %by, 32, %c;
    setp.lt.u64 %p, %r, %cols;
    setp.lt.and.u64 %p, %c, %rows, %p;
    @!%p bra L_{name}_st_n;
    mad.lo.u32 %sidx, %tx, 33, %y32;
    mul.wide.u32 %off, %sidx, {eb};
    add.u64 %addr, %sb, %off;
    ld.shared.{ty} %val, [%addr];
    mad.lo.u64 %off, %r, %rows, %c;
    shl.b64 %off, %off, {sh};
    add.u64 %addr, %pout, %off;
    st.global.{ty} [%addr], %val;
L_{name}_st_n:
    add.u32 %k_i, %k_i, 8;
    bra L_{name}_st;
L_{name}_done:
    ret;
}}"#
        );
    }

    // k_argmax / k_argmax32(n, a, out_pairs): deterministic lowest-index tie-break, outputs 16B {f64 val, u64 idx} per CTA.
    for is_f32 in [false, true] {
        let name = if is_f32 { "k_argmax32" } else { "k_argmax" };
        let ty = if is_f32 { "f32" } else { "f64" };
        let sh = if is_f32 { 2 } else { 3 };
        let eb = if is_f32 { 4 } else { 8 };
        let _ = writeln!(
            out,
            r#"
.visible .entry {name}(.param .u64 p_n, .param .u64 p_a, .param .u64 p_out) {{
    .shared .align 8 .{ty} sv[256];
    .shared .align 8 .u64 si[256];
    .reg .pred %p, %peq;
    .reg .u32 %tid_x, %ntid_x, %bid_x, %ncta_x;
    .reg .u64 %n, %pa, %pout, %idx, %stride, %bi, %oi, %off, %addr, %sbv, %sbi, %soff;
    .reg .{ty} %bv, %v, %ov;
    ld.param.u64 %n, [p_n];
    ld.param.u64 %pa, [p_a];
    ld.param.u64 %pout, [p_out];
    ld.global.{ty} %bv, [%pa];
    mov.u64 %bi, 0;
    mov.u32 %tid_x, %tid.x;
    mov.u32 %ntid_x, %ntid.x;
    mov.u32 %bid_x, %ctaid.x;
    mov.u32 %ncta_x, %nctaid.x;
    cvt.u64.u32 %idx, %tid_x;
    mad.wide.u32 %idx, %bid_x, %ntid_x, %idx;
    mul.wide.u32 %stride, %ncta_x, %ntid_x;
L_{name}_loop:
    setp.ge.u64 %p, %idx, %n;
    @%p bra L_{name}_red;
    shl.b64 %off, %idx, {sh};
    add.u64 %addr, %pa, %off;
    ld.global.{ty} %v, [%addr];
    setp.gt.{ty} %p, %v, %bv;
    setp.eq.{ty} %peq, %v, %bv;
    setp.lt.and.u64 %peq, %idx, %bi, %peq;
    or.pred %p, %p, %peq;
    selp.{ty} %bv, %v, %bv, %p;
    selp.u64 %bi, %idx, %bi, %p;
    add.u64 %idx, %idx, %stride;
    bra L_{name}_loop;
L_{name}_red:
    mov.u64 %sbv, sv;
    mov.u64 %sbi, si;
    mul.wide.u32 %soff, %tid_x, {eb};
    add.u64 %addr, %sbv, %soff;
    st.shared.{ty} [%addr], %bv;
    mul.wide.u32 %off, %tid_x, 8;
    add.u64 %addr, %sbi, %off;
    st.shared.u64 [%addr], %bi;
    bar.sync 0;"#
        );
        for s in [128u32, 64, 32, 16, 8, 4, 2, 1] {
            let v_off = s * eb;
            let i_off = s * 8;
            let _ = writeln!(
                out,
                r#"    setp.lt.u32 %p, %tid_x, {s};
    @!%p bra L_{name}_s{s};
    add.u64 %addr, %sbv, %soff;
    ld.shared.{ty} %bv, [%addr];
    ld.shared.{ty} %ov, [%addr+{v_off}];
    mul.wide.u32 %off, %tid_x, 8;
    add.u64 %addr, %sbi, %off;
    ld.shared.u64 %bi, [%addr];
    ld.shared.u64 %oi, [%addr+{i_off}];
    setp.gt.{ty} %p, %ov, %bv;
    setp.eq.{ty} %peq, %ov, %bv;
    setp.lt.and.u64 %peq, %oi, %bi, %peq;
    or.pred %p, %p, %peq;
    selp.{ty} %bv, %ov, %bv, %p;
    selp.u64 %bi, %oi, %bi, %p;
    add.u64 %addr, %sbv, %soff;
    st.shared.{ty} [%addr], %bv;
    add.u64 %addr, %sbi, %off;
    st.shared.u64 [%addr], %bi;
L_{name}_s{s}:
    bar.sync 0;"#
            );
        }
        let _ = writeln!(
            out,
            r#"    setp.eq.u32 %p, %tid_x, 0;
    @!%p bra L_{name}_ret;
    ld.shared.{ty} %bv, [sv];
    ld.shared.u64 %bi, [si];
    mul.wide.u32 %off, %bid_x, 16;
    add.u64 %addr, %pout, %off;"#
        );
        if is_f32 {
            let _ = writeln!(
                out,
                r#"    .reg .f64 %bv64;
    cvt.f64.f32 %bv64, %bv;
    st.global.f64 [%addr], %bv64;"#
            );
        } else {
            let _ = writeln!(out, "    st.global.f64 [%addr], %bv;");
        }
        let _ = writeln!(
            out,
            r#"    st.global.u64 [%addr+8], %bi;
L_{name}_ret:
    ret;
}}"#
        );
    }
}

pub fn emit_ptx_module(plans: &[&VecPlan], mode: Matmul32Mode) -> String {
    let mut out = String::with_capacity(24576);
    out.push_str(".version 7.8\n.target sm_80\n.address_size 64\n");
    emit_dev_funcs(&mut out);
    emit_prng_kernels(&mut out);
    emit_linalg_util_kernels(&mut out);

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

    // k_matmul(a, b, c, m, k, n, beta) - 16x16 shared-memory tiled FP64 GEMM
    let _ = writeln!(
        out,
        r#"
.visible .entry k_matmul(.param .u64 p_a, .param .u64 p_b, .param .u64 p_c, .param .u64 p_m, .param .u64 p_k, .param .u64 p_n, .param .f64 p_beta) {{
    .shared .align 8 .f64 sA[256];
    .shared .align 8 .f64 sB[256];
    .reg .pred %p, %p_aok, %p_bok, %p_b0;
    .reg .u32 %tx, %ty, %bx, %by, %kk, %sidx;
    .reg .u64 %pa, %pb, %pc, %m, %k, %n, %row, %col, %t, %ac, %br, %off, %addr, %sbA, %sbB;
    .reg .f64 %acc, %va, %vb, %ta, %tb, %beta;
    ld.param.u64 %pa, [p_a];
    ld.param.u64 %pb, [p_b];
    ld.param.u64 %pc, [p_c];
    ld.param.u64 %m, [p_m];
    ld.param.u64 %k, [p_k];
    ld.param.u64 %n, [p_n];
    ld.param.f64 %beta, [p_beta];
    setp.eq.f64 %p_b0, %beta, 0d0000000000000000;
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
    @%p_b0 bra L_mm_st;
    ld.global.f64 %va, [%addr];
    fma.rn.f64 %acc, %beta, %va, %acc;
L_mm_st:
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

    match mode {
        Matmul32Mode::StrictFp32 => emit_k_matmul32_fp32(&mut out),
        Matmul32Mode::Tf32Wmma => emit_k_matmul32_tf32(&mut out),
        Matmul32Mode::Fp16Wmma => emit_k_matmul32_fp16(&mut out),
    }

    for (idx, plan) in plans.iter().enumerate() {
        emit_vec_plan_kernel(&mut out, idx, plan);
    }
    out.push('\0');
    out
}

fn emit_k_matmul32_fp32(out: &mut String) {
    // k_matmul32_fp32(a, b, c, m, k, n, beta) - 32x32 CTA tile, 16x16 threads (2x2 register blocking), pure IEEE-754 .f32 fma.rn.f32
    let _ = writeln!(
        out,
        r#"
.visible .entry k_matmul32_fp32(
    .param .u64 p_a, .param .u64 p_b, .param .u64 p_c,
    .param .u64 p_m, .param .u64 p_k, .param .u64 p_n, .param .f32 p_beta
) {{
    .shared .align 16 .f32 sA[544];
    .shared .align 16 .f32 sB[528];
    .reg .pred %p, %p2, %p_b0;
    .reg .u32 %tx, %ty, %bx, %by, %kk, %r, %c, %sidx;
    .reg .u64 %pa, %pb, %pc, %m, %k, %n, %bm, %bn, %tk, %gr, %gc, %off, %addr, %sbA, %sbB;
    .reg .f32 %a0, %a1, %b0, %b1, %c00, %c01, %c10, %c11, %v, %beta;
    ld.param.u64 %pa, [p_a];
    ld.param.u64 %pb, [p_b];
    ld.param.u64 %pc, [p_c];
    ld.param.u64 %m, [p_m];
    ld.param.u64 %k, [p_k];
    ld.param.u64 %n, [p_n];
    ld.param.f32 %beta, [p_beta];
    setp.eq.f32 %p_b0, %beta, 0f00000000;
    mov.u32 %tx, %tid.x;
    mov.u32 %ty, %tid.y;
    mov.u32 %bx, %ctaid.x;
    mov.u32 %by, %ctaid.y;
    mul.wide.u32 %bm, %by, 32;
    mul.wide.u32 %bn, %bx, 32;
    mov.u64 %sbA, sA;
    mov.u64 %sbB, sB;
    mov.f32 %c00, 0f00000000; mov.f32 %c01, 0f00000000;
    mov.f32 %c10, 0f00000000; mov.f32 %c11, 0f00000000;
    mov.u64 %tk, 0;
L_s_tile:
    setp.ge.u64 %p, %tk, %k;
    @%p bra L_s_done;
    cvt.u64.u32 %gc, %tx; add.u64 %gc, %tk, %gc;
    cvt.u64.u32 %gr, %ty; add.u64 %gr, %bm, %gr;
    setp.lt.u64 %p2, %gr, %m;
    setp.lt.and.u64 %p2, %gc, %k, %p2;
    mov.f32 %v, 0f00000000;
    @!%p2 bra L_s_a0;
    mad.lo.u64 %off, %gr, %k, %gc; shl.b64 %off, %off, 2; add.u64 %addr, %pa, %off;
    ld.global.f32 %v, [%addr];
L_s_a0:
    mad.lo.u32 %sidx, %ty, 17, %tx; mul.wide.u32 %off, %sidx, 4; add.u64 %addr, %sbA, %off;
    st.shared.f32 [%addr], %v;
    add.u64 %gr, %gr, 16;
    setp.lt.u64 %p2, %gr, %m;
    setp.lt.and.u64 %p2, %gc, %k, %p2;
    mov.f32 %v, 0f00000000;
    @!%p2 bra L_s_a1;
    mad.lo.u64 %off, %gr, %k, %gc; shl.b64 %off, %off, 2; add.u64 %addr, %pa, %off;
    ld.global.f32 %v, [%addr];
L_s_a1:
    add.u32 %sidx, %sidx, 272; mul.wide.u32 %off, %sidx, 4; add.u64 %addr, %sbA, %off;
    st.shared.f32 [%addr], %v;
    cvt.u64.u32 %gr, %ty; add.u64 %gr, %tk, %gr;
    cvt.u64.u32 %gc, %tx; add.u64 %gc, %bn, %gc;
    setp.lt.u64 %p2, %gr, %k;
    setp.lt.and.u64 %p2, %gc, %n, %p2;
    mov.f32 %v, 0f00000000;
    @!%p2 bra L_s_b0;
    mad.lo.u64 %off, %gr, %n, %gc; shl.b64 %off, %off, 2; add.u64 %addr, %pb, %off;
    ld.global.f32 %v, [%addr];
L_s_b0:
    mad.lo.u32 %sidx, %ty, 33, %tx; mul.wide.u32 %off, %sidx, 4; add.u64 %addr, %sbB, %off;
    st.shared.f32 [%addr], %v;
    add.u64 %gc, %gc, 16;
    setp.lt.u64 %p2, %gr, %k;
    setp.lt.and.u64 %p2, %gc, %n, %p2;
    mov.f32 %v, 0f00000000;
    @!%p2 bra L_s_b1;
    mad.lo.u64 %off, %gr, %n, %gc; shl.b64 %off, %off, 2; add.u64 %addr, %pb, %off;
    ld.global.f32 %v, [%addr];
L_s_b1:
    add.u32 %sidx, %sidx, 16; mul.wide.u32 %off, %sidx, 4; add.u64 %addr, %sbB, %off;
    st.shared.f32 [%addr], %v;
    bar.sync 0;
    mov.u32 %kk, 0;
L_s_k:
    mad.lo.u32 %r, %ty, 17, %kk; mul.wide.u32 %off, %r, 4; add.u64 %addr, %sbA, %off;
    ld.shared.f32 %a0, [%addr];
    ld.shared.f32 %a1, [%addr+1088];
    mad.lo.u32 %c, %kk, 33, %tx; mul.wide.u32 %off, %c, 4; add.u64 %addr, %sbB, %off;
    ld.shared.f32 %b0, [%addr];
    ld.shared.f32 %b1, [%addr+64];
    fma.rn.f32 %c00, %a0, %b0, %c00;
    fma.rn.f32 %c01, %a0, %b1, %c01;
    fma.rn.f32 %c10, %a1, %b0, %c10;
    fma.rn.f32 %c11, %a1, %b1, %c11;
    add.u32 %kk, %kk, 1;
    setp.lt.u32 %p, %kk, 16;
    @%p bra L_s_k;
    bar.sync 0;
    add.u64 %tk, %tk, 16;
    bra L_s_tile;
L_s_done:
    cvt.u64.u32 %gr, %ty; add.u64 %gr, %bm, %gr;
    cvt.u64.u32 %gc, %tx; add.u64 %gc, %bn, %gc;
    setp.ge.u64 %p, %gr, %m;
    @%p bra L_s_row1;
    setp.ge.u64 %p, %gc, %n;
    @%p bra L_s_r0c1;
    mad.lo.u64 %off, %gr, %n, %gc; shl.b64 %off, %off, 2; add.u64 %addr, %pc, %off;
    @%p_b0 bra L_s_w00;
    ld.global.f32 %v, [%addr]; fma.rn.f32 %c00, %beta, %v, %c00;
L_s_w00:
    st.global.f32 [%addr], %c00;
L_s_r0c1:
    add.u64 %gc, %gc, 16;
    setp.ge.u64 %p, %gc, %n;
    @%p bra L_s_row1_reset;
    mad.lo.u64 %off, %gr, %n, %gc; shl.b64 %off, %off, 2; add.u64 %addr, %pc, %off;
    @%p_b0 bra L_s_w01;
    ld.global.f32 %v, [%addr]; fma.rn.f32 %c01, %beta, %v, %c01;
L_s_w01:
    st.global.f32 [%addr], %c01;
L_s_row1_reset:
    cvt.u64.u32 %gc, %tx; add.u64 %gc, %bn, %gc;
L_s_row1:
    add.u64 %gr, %gr, 16;
    setp.ge.u64 %p, %gr, %m;
    @%p bra L_s_ret;
    setp.ge.u64 %p, %gc, %n;
    @%p bra L_s_r1c1;
    mad.lo.u64 %off, %gr, %n, %gc; shl.b64 %off, %off, 2; add.u64 %addr, %pc, %off;
    @%p_b0 bra L_s_w10;
    ld.global.f32 %v, [%addr]; fma.rn.f32 %c10, %beta, %v, %c10;
L_s_w10:
    st.global.f32 [%addr], %c10;
L_s_r1c1:
    add.u64 %gc, %gc, 16;
    setp.ge.u64 %p, %gc, %n;
    @%p bra L_s_ret;
    mad.lo.u64 %off, %gr, %n, %gc; shl.b64 %off, %off, 2; add.u64 %addr, %pc, %off;
    @%p_b0 bra L_s_w11;
    ld.global.f32 %v, [%addr]; fma.rn.f32 %c11, %beta, %v, %c11;
L_s_w11:
    st.global.f32 [%addr], %c11;
L_s_ret:
    ret;
}}"#
    );
}

fn emit_k_matmul32_tf32(out: &mut String) {
    // k_matmul32(a, b, c, m, k, n, beta) - 64x64x16 2-stage ping-pong SMEM, 4 warps (128 threads), TF32 WMMA (m16n16k8)
    let _ = writeln!(
        out,
        r#"
.visible .entry k_matmul32(
    .param .u64 p_a, .param .u64 p_b, .param .u64 p_c,
    .param .u64 p_m, .param .u64 p_k, .param .u64 p_n, .param .f32 p_beta
) {{
    .shared .align 16 .b32 smem[4736];
    .reg .pred %p, %p2, %p_mfull, %p_nfull, %p_ka4, %p_na4, %p_b0, %p_has_next, %p_fast_next;
    .reg .u32 %tid_x, %wid, %wr, %wc, %bx, %by, %i, %r, %c, %stage, %n32;
    .reg .u64 %pa, %pb, %pc, %m, %k, %n, %bm, %bn, %tk, %next_tk, %gr, %gc, %off, %addr, %sbA, %sbB, %sbC, %sa_cur, %sb_cur, %sa_nxt, %sb_nxt, %tmp;
    .reg .f32 %vf, %beta, %v0, %v1, %v2, %v3, %pa0, %pa1, %pa2, %pa3, %pa4, %pa5, %pa6, %pa7, %pb0, %pb1, %pb2, %pb3, %pb4, %pb5, %pb6, %pb7;
    .reg .b32 %vt, %t0, %t1, %t2, %t3;
    .reg .f32 %d0_<8>, %d1_<8>, %d2_<8>, %d3_<8>;
    .reg .b32 %a0_<4>, %b0_<4>, %b1_<4>;
    ld.param.u64 %pa, [p_a];
    ld.param.u64 %pb, [p_b];
    ld.param.u64 %pc, [p_c];
    ld.param.u64 %m, [p_m];
    ld.param.u64 %k, [p_k];
    ld.param.u64 %n, [p_n];
    ld.param.f32 %beta, [p_beta];
    setp.eq.f32 %p_b0, %beta, 0f00000000;
    mov.u32 %tid_x, %tid.x;
    shr.u32 %wid, %tid_x, 5;
    shr.u32 %wr, %wid, 1;
    and.b32 %wc, %wid, 1;
    mov.u32 %bx, %ctaid.x;
    mov.u32 %by, %ctaid.y;
    mul.wide.u32 %bm, %by, 64;
    mul.wide.u32 %bn, %bx, 64;
    mov.u64 %sbA, smem;
    add.u64 %sbB, %sbA, 10240;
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
    setp.eq.u64 %p, %k, 0;
    @%p bra L_w_done;
    mov.u64 %next_tk, 0;
    mov.u64 %sa_nxt, %sbA;
    mov.u64 %sb_nxt, %sbB;
    add.u64 %tmp, %next_tk, 16;
    setp.le.and.u64 %p_fast_next, %tmp, %k, %p_mfull;
    and.pred %p_fast_next, %p_fast_next, %p_nfull;
    and.pred %p_fast_next, %p_fast_next, %p_ka4;
    and.pred %p_fast_next, %p_fast_next, %p_na4;
    @!%p_fast_next bra L_w_pro_slow;
    // Prologue fast stage-0 load
    shr.u32 %r, %tid_x, 2; and.b32 %c, %tid_x, 3; shl.b32 %c, %c, 2;
    cvt.u64.u32 %gr, %r; add.u64 %gr, %bm, %gr;
    cvt.u64.u32 %gc, %c; add.u64 %gc, %next_tk, %gc;
    mad.lo.u64 %off, %gr, %k, %gc; shl.b64 %off, %off, 2; add.u64 %addr, %pa, %off;
    ld.global.v4.f32 {{%v0, %v1, %v2, %v3}}, [%addr];
    cvt.rna.tf32.f32 %t0, %v0; cvt.rna.tf32.f32 %t1, %v1; cvt.rna.tf32.f32 %t2, %v2; cvt.rna.tf32.f32 %t3, %v3;
    mad.lo.u32 %i, %r, 20, %c; mul.wide.u32 %off, %i, 4; add.u64 %addr, %sa_nxt, %off;
    st.shared.v4.b32 [%addr], {{%t0, %t1, %t2, %t3}};
    add.u64 %gr, %gr, 32;
    mad.lo.u64 %off, %gr, %k, %gc; shl.b64 %off, %off, 2; add.u64 %addr, %pa, %off;
    ld.global.v4.f32 {{%v0, %v1, %v2, %v3}}, [%addr];
    cvt.rna.tf32.f32 %t0, %v0; cvt.rna.tf32.f32 %t1, %v1; cvt.rna.tf32.f32 %t2, %v2; cvt.rna.tf32.f32 %t3, %v3;
    add.u32 %i, %i, 640; mul.wide.u32 %off, %i, 4; add.u64 %addr, %sa_nxt, %off;
    st.shared.v4.b32 [%addr], {{%t0, %t1, %t2, %t3}};
    shr.u32 %r, %tid_x, 4; and.b32 %c, %tid_x, 15; shl.b32 %c, %c, 2;
    cvt.u64.u32 %gr, %r; add.u64 %gr, %next_tk, %gr;
    cvt.u64.u32 %gc, %c; add.u64 %gc, %bn, %gc;
    mad.lo.u64 %off, %gr, %n, %gc; shl.b64 %off, %off, 2; add.u64 %addr, %pb, %off;
    ld.global.v4.f32 {{%v0, %v1, %v2, %v3}}, [%addr];
    cvt.rna.tf32.f32 %t0, %v0; cvt.rna.tf32.f32 %t1, %v1; cvt.rna.tf32.f32 %t2, %v2; cvt.rna.tf32.f32 %t3, %v3;
    mad.lo.u32 %i, %r, 68, %c; mul.wide.u32 %off, %i, 4; add.u64 %addr, %sb_nxt, %off;
    st.shared.v4.b32 [%addr], {{%t0, %t1, %t2, %t3}};
    add.u64 %gr, %gr, 8;
    mad.lo.u64 %off, %gr, %n, %gc; shl.b64 %off, %off, 2; add.u64 %addr, %pb, %off;
    ld.global.v4.f32 {{%v0, %v1, %v2, %v3}}, [%addr];
    cvt.rna.tf32.f32 %t0, %v0; cvt.rna.tf32.f32 %t1, %v1; cvt.rna.tf32.f32 %t2, %v2; cvt.rna.tf32.f32 %t3, %v3;
    add.u32 %i, %i, 544; mul.wide.u32 %off, %i, 4; add.u64 %addr, %sb_nxt, %off;
    st.shared.v4.b32 [%addr], {{%t0, %t1, %t2, %t3}};
    bra L_w_pro_sync;
L_w_pro_slow:
    mov.u32 %i, %tid_x;
L_w_ps_a:
    setp.ge.u32 %p, %i, 1024; @%p bra L_w_ps_b_init;
    shr.u32 %r, %i, 4; and.b32 %c, %i, 15;
    cvt.u64.u32 %gr, %r; add.u64 %gr, %bm, %gr;
    cvt.u64.u32 %gc, %c; add.u64 %gc, %next_tk, %gc;
    setp.lt.u64 %p2, %gr, %m; setp.lt.and.u64 %p2, %gc, %k, %p2;
    mov.f32 %vf, 0f00000000; @!%p2 bra L_w_ps_ast;
    mad.lo.u64 %off, %gr, %k, %gc; shl.b64 %off, %off, 2; add.u64 %addr, %pa, %off; ld.global.f32 %vf, [%addr];
L_w_ps_ast:
    cvt.rna.tf32.f32 %vt, %vf; mad.lo.u32 %r, %r, 20, %c; mul.wide.u32 %off, %r, 4; add.u64 %addr, %sa_nxt, %off;
    st.shared.b32 [%addr], %vt; add.u32 %i, %i, 128; bra L_w_ps_a;
L_w_ps_b_init:
    mov.u32 %i, %tid_x;
L_w_ps_b:
    setp.ge.u32 %p, %i, 1024; @%p bra L_w_pro_sync;
    shr.u32 %r, %i, 6; and.b32 %c, %i, 63;
    cvt.u64.u32 %gr, %r; add.u64 %gr, %next_tk, %gr;
    cvt.u64.u32 %gc, %c; add.u64 %gc, %bn, %gc;
    setp.lt.u64 %p2, %gr, %k; setp.lt.and.u64 %p2, %gc, %n, %p2;
    mov.f32 %vf, 0f00000000; @!%p2 bra L_w_ps_bst;
    mad.lo.u64 %off, %gr, %n, %gc; shl.b64 %off, %off, 2; add.u64 %addr, %pb, %off; ld.global.f32 %vf, [%addr];
L_w_ps_bst:
    cvt.rna.tf32.f32 %vt, %vf; mad.lo.u32 %r, %r, 68, %c; mul.wide.u32 %off, %r, 4; add.u64 %addr, %sb_nxt, %off;
    st.shared.b32 [%addr], %vt; add.u32 %i, %i, 128; bra L_w_ps_b;
L_w_pro_sync:
    bar.sync 0;
    mov.u32 %stage, 0;
    mov.u64 %tk, 0;
L_w_tile:
    setp.eq.u32 %p, %stage, 0;
    selp.u64 %sa_cur, %sbA, 0, %p; selp.u64 %sa_nxt, 0, %sbA, %p;
    add.u64 %tmp, %sbA, 5120;
    selp.u64 %sa_cur, %sa_cur, %tmp, %p; selp.u64 %sa_nxt, %tmp, %sa_nxt, %p;
    selp.u64 %sb_cur, %sbB, 0, %p; selp.u64 %sb_nxt, 0, %sbB, %p;
    add.u64 %tmp, %sbB, 4352;
    selp.u64 %sb_cur, %sb_cur, %tmp, %p; selp.u64 %sb_nxt, %tmp, %sb_nxt, %p;

    add.u64 %next_tk, %tk, 16;
    setp.lt.u64 %p_has_next, %next_tk, %k;
    add.u64 %tmp, %next_tk, 16;
    setp.le.and.u64 %p_fast_next, %tmp, %k, %p_has_next;
    and.pred %p_fast_next, %p_fast_next, %p_mfull;
    and.pred %p_fast_next, %p_fast_next, %p_nfull;
    and.pred %p_fast_next, %p_fast_next, %p_ka4;
    and.pred %p_fast_next, %p_fast_next, %p_na4;
    @!%p_fast_next bra L_w_compute;
    // Software-pipelined global prefetch for next_tk into regs
    shr.u32 %r, %tid_x, 2; and.b32 %c, %tid_x, 3; shl.b32 %c, %c, 2;
    cvt.u64.u32 %gr, %r; add.u64 %gr, %bm, %gr;
    cvt.u64.u32 %gc, %c; add.u64 %gc, %next_tk, %gc;
    mad.lo.u64 %off, %gr, %k, %gc; shl.b64 %off, %off, 2; add.u64 %addr, %pa, %off;
    ld.global.v4.f32 {{%pa0, %pa1, %pa2, %pa3}}, [%addr];
    add.u64 %gr, %gr, 32;
    mad.lo.u64 %off, %gr, %k, %gc; shl.b64 %off, %off, 2; add.u64 %addr, %pa, %off;
    ld.global.v4.f32 {{%pa4, %pa5, %pa6, %pa7}}, [%addr];
    shr.u32 %r, %tid_x, 4; and.b32 %c, %tid_x, 15; shl.b32 %c, %c, 2;
    cvt.u64.u32 %gr, %r; add.u64 %gr, %next_tk, %gr;
    cvt.u64.u32 %gc, %c; add.u64 %gc, %bn, %gc;
    mad.lo.u64 %off, %gr, %n, %gc; shl.b64 %off, %off, 2; add.u64 %addr, %pb, %off;
    ld.global.v4.f32 {{%pb0, %pb1, %pb2, %pb3}}, [%addr];
    add.u64 %gr, %gr, 8;
    mad.lo.u64 %off, %gr, %n, %gc; shl.b64 %off, %off, 2; add.u64 %addr, %pb, %off;
    ld.global.v4.f32 {{%pb4, %pb5, %pb6, %pb7}}, [%addr];

L_w_compute:"#
    );
    for ks in [0u32, 8] {
        let off_a = ks * 4;
        let off_b = ks * 68 * 4;
        let _ = writeln!(
            out,
            r#"    shl.b32 %r, %wr, 5; mad.lo.u32 %r, %r, 20, {ks}; mul.wide.u32 %off, %r, 4; add.u64 %addr, %sa_cur, %off;
    wmma.load.a.sync.aligned.row.m16n16k8.shared.tf32 {{%a0_0, %a0_1, %a0_2, %a0_3}}, [%addr], 20;
    shl.b32 %c, %wc, 5; mad.lo.u32 %r, {ks}, 68, %c; mul.wide.u32 %off, %r, 4; add.u64 %addr, %sb_cur, %off;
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
    shl.b32 %r, %wr, 5; mad.lo.u32 %r, %r, 20, {ks}; mul.wide.u32 %off, %r, 4; add.u64 %addr, %sa_cur, %off;
    add.u64 %addr, %addr, 1280;
    wmma.load.a.sync.aligned.row.m16n16k8.shared.tf32 {{%a0_0, %a0_1, %a0_2, %a0_3}}, [%addr], 20;
    wmma.mma.sync.aligned.row.row.m16n16k8.f32.tf32.tf32.f32
        {{%d2_0, %d2_1, %d2_2, %d2_3, %d2_4, %d2_5, %d2_6, %d2_7}},
        {{%a0_0, %a0_1, %a0_2, %a0_3}}, {{%b0_0, %b0_1, %b0_2, %b0_3}},
        {{%d2_0, %d2_1, %d2_2, %d2_3, %d2_4, %d2_5, %d2_6, %d2_7}};
    wmma.mma.sync.aligned.row.row.m16n16k8.f32.tf32.tf32.f32
        {{%d3_0, %d3_1, %d3_2, %d3_3, %d3_4, %d3_5, %d3_6, %d3_7}},
        {{%a0_0, %a0_1, %a0_2, %a0_3}}, {{%b1_0, %b1_1, %b1_2, %b1_3}},
        {{%d3_0, %d3_1, %d3_2, %d3_3, %d3_4, %d3_5, %d3_6, %d3_7}};"#
        );
        let _ = (off_a, off_b);
    }
    let _ = writeln!(
        out,
        r#"    @!%p_has_next bra L_w_done;
    @!%p_fast_next bra L_w_nx_slow;
    shr.u32 %r, %tid_x, 2; and.b32 %c, %tid_x, 3; shl.b32 %c, %c, 2;
    cvt.rna.tf32.f32 %t0, %pa0; cvt.rna.tf32.f32 %t1, %pa1; cvt.rna.tf32.f32 %t2, %pa2; cvt.rna.tf32.f32 %t3, %pa3;
    mad.lo.u32 %i, %r, 20, %c; mul.wide.u32 %off, %i, 4; add.u64 %addr, %sa_nxt, %off;
    st.shared.v4.b32 [%addr], {{%t0, %t1, %t2, %t3}};
    cvt.rna.tf32.f32 %t0, %pa4; cvt.rna.tf32.f32 %t1, %pa5; cvt.rna.tf32.f32 %t2, %pa6; cvt.rna.tf32.f32 %t3, %pa7;
    add.u32 %i, %i, 640; mul.wide.u32 %off, %i, 4; add.u64 %addr, %sa_nxt, %off;
    st.shared.v4.b32 [%addr], {{%t0, %t1, %t2, %t3}};
    shr.u32 %r, %tid_x, 4; and.b32 %c, %tid_x, 15; shl.b32 %c, %c, 2;
    cvt.rna.tf32.f32 %t0, %pb0; cvt.rna.tf32.f32 %t1, %pb1; cvt.rna.tf32.f32 %t2, %pb2; cvt.rna.tf32.f32 %t3, %pb3;
    mad.lo.u32 %i, %r, 68, %c; mul.wide.u32 %off, %i, 4; add.u64 %addr, %sb_nxt, %off;
    st.shared.v4.b32 [%addr], {{%t0, %t1, %t2, %t3}};
    cvt.rna.tf32.f32 %t0, %pb4; cvt.rna.tf32.f32 %t1, %pb5; cvt.rna.tf32.f32 %t2, %pb6; cvt.rna.tf32.f32 %t3, %pb7;
    add.u32 %i, %i, 544; mul.wide.u32 %off, %i, 4; add.u64 %addr, %sb_nxt, %off;
    st.shared.v4.b32 [%addr], {{%t0, %t1, %t2, %t3}};
    bra L_w_nx_sync;
L_w_nx_slow:
    mov.u32 %i, %tid_x;
L_w_ns_a:
    setp.ge.u32 %p, %i, 1024; @%p bra L_w_ns_b_init;
    shr.u32 %r, %i, 4; and.b32 %c, %i, 15;
    cvt.u64.u32 %gr, %r; add.u64 %gr, %bm, %gr;
    cvt.u64.u32 %gc, %c; add.u64 %gc, %next_tk, %gc;
    setp.lt.u64 %p2, %gr, %m; setp.lt.and.u64 %p2, %gc, %k, %p2;
    mov.f32 %vf, 0f00000000; @!%p2 bra L_w_ns_ast;
    mad.lo.u64 %off, %gr, %k, %gc; shl.b64 %off, %off, 2; add.u64 %addr, %pa, %off; ld.global.f32 %vf, [%addr];
L_w_ns_ast:
    cvt.rna.tf32.f32 %vt, %vf; mad.lo.u32 %r, %r, 20, %c; mul.wide.u32 %off, %r, 4; add.u64 %addr, %sa_nxt, %off;
    st.shared.b32 [%addr], %vt; add.u32 %i, %i, 128; bra L_w_ns_a;
L_w_ns_b_init:
    mov.u32 %i, %tid_x;
L_w_ns_b:
    setp.ge.u32 %p, %i, 1024; @%p bra L_w_nx_sync;
    shr.u32 %r, %i, 6; and.b32 %c, %i, 63;
    cvt.u64.u32 %gr, %r; add.u64 %gr, %next_tk, %gr;
    cvt.u64.u32 %gc, %c; add.u64 %gc, %bn, %gc;
    setp.lt.u64 %p2, %gr, %k; setp.lt.and.u64 %p2, %gc, %n, %p2;
    mov.f32 %vf, 0f00000000; @!%p2 bra L_w_ns_bst;
    mad.lo.u64 %off, %gr, %n, %gc; shl.b64 %off, %off, 2; add.u64 %addr, %pb, %off; ld.global.f32 %vf, [%addr];
L_w_ns_bst:
    cvt.rna.tf32.f32 %vt, %vf; mad.lo.u32 %r, %r, 68, %c; mul.wide.u32 %off, %r, 4; add.u64 %addr, %sb_nxt, %off;
    st.shared.b32 [%addr], %vt; add.u32 %i, %i, 128; bra L_w_ns_b;
L_w_nx_sync:
    bar.sync 0;
    xor.b32 %stage, %stage, 1;
    mov.u64 %tk, %next_tk;
    bra L_w_tile;
L_w_done:
    and.pred %p, %p_mfull, %p_nfull;
    and.pred %p, %p, %p_na4;
    and.pred %p, %p, %p_b0;
    @!%p bra L_w_ep_smem;
    cvt.u32.u64 %n32, %n;
    shl.b32 %r, %wr, 5; cvt.u64.u32 %gr, %r; add.u64 %gr, %bm, %gr;
    shl.b32 %c, %wc, 5; cvt.u64.u32 %gc, %c; add.u64 %gc, %bn, %gc;
    mad.lo.u64 %off, %gr, %n, %gc; shl.b64 %off, %off, 2; add.u64 %addr, %pc, %off;
    wmma.store.d.sync.aligned.row.m16n16k8.global.f32 [%addr], {{%d0_0, %d0_1, %d0_2, %d0_3, %d0_4, %d0_5, %d0_6, %d0_7}}, %n32;
    add.u64 %addr, %addr, 64;
    wmma.store.d.sync.aligned.row.m16n16k8.global.f32 [%addr], {{%d1_0, %d1_1, %d1_2, %d1_3, %d1_4, %d1_5, %d1_6, %d1_7}}, %n32;
    add.u64 %gr, %gr, 16;
    mad.lo.u64 %off, %gr, %n, %gc; shl.b64 %off, %off, 2; add.u64 %addr, %pc, %off;
    wmma.store.d.sync.aligned.row.m16n16k8.global.f32 [%addr], {{%d2_0, %d2_1, %d2_2, %d2_3, %d2_4, %d2_5, %d2_6, %d2_7}}, %n32;
    add.u64 %addr, %addr, 64;
    wmma.store.d.sync.aligned.row.m16n16k8.global.f32 [%addr], {{%d3_0, %d3_1, %d3_2, %d3_3, %d3_4, %d3_5, %d3_6, %d3_7}}, %n32;
    bra L_w_ret;
L_w_ep_smem:
    bar.sync 0;
    shl.b32 %r, %wr, 5; shl.b32 %c, %wc, 5;
    mad.lo.u32 %r, %r, 64, %c; mul.wide.u32 %off, %r, 4; add.u64 %addr, %sbC, %off;
    wmma.store.d.sync.aligned.row.m16n16k8.shared.f32 [%addr], {{%d0_0, %d0_1, %d0_2, %d0_3, %d0_4, %d0_5, %d0_6, %d0_7}}, 64;
    add.u64 %addr, %addr, 64;
    wmma.store.d.sync.aligned.row.m16n16k8.shared.f32 [%addr], {{%d1_0, %d1_1, %d1_2, %d1_3, %d1_4, %d1_5, %d1_6, %d1_7}}, 64;
    add.u64 %addr, %addr, 4032;
    wmma.store.d.sync.aligned.row.m16n16k8.shared.f32 [%addr], {{%d2_0, %d2_1, %d2_2, %d2_3, %d2_4, %d2_5, %d2_6, %d2_7}}, 64;
    add.u64 %addr, %addr, 64;
    wmma.store.d.sync.aligned.row.m16n16k8.shared.f32 [%addr], {{%d3_0, %d3_1, %d3_2, %d3_3, %d3_4, %d3_5, %d3_6, %d3_7}}, 64;
    bar.sync 0;
    mov.u32 %i, %tid_x;
L_w_stc:
    setp.ge.u32 %p, %i, 4096; @%p bra L_w_ret;
    shr.u32 %r, %i, 6; and.b32 %c, %i, 63;
    cvt.u64.u32 %gr, %r; add.u64 %gr, %bm, %gr;
    cvt.u64.u32 %gc, %c; add.u64 %gc, %bn, %gc;
    setp.lt.u64 %p2, %gr, %m; setp.lt.and.u64 %p2, %gc, %n, %p2;
    @!%p2 bra L_w_stcn;
    mul.wide.u32 %off, %i, 4; add.u64 %addr, %sbC, %off; ld.shared.f32 %vf, [%addr];
    mad.lo.u64 %off, %gr, %n, %gc; shl.b64 %off, %off, 2; add.u64 %addr, %pc, %off;
    @%p_b0 bra L_w_stcw;
    ld.global.f32 %v0, [%addr]; fma.rn.f32 %vf, %beta, %v0, %vf;
L_w_stcw:
    st.global.f32 [%addr], %vf;
L_w_stcn:
    add.u32 %i, %i, 128;
    bra L_w_stc;
L_w_ret:
    ret;
}}"#
    );
}

fn emit_k_matmul32_fp16(out: &mut String) {
    // k_matmul32_fp16(a, b, c, m, k, n, beta) - 128x64x32 2-stage ping-pong SMEM, 8 warps (256 threads), FP16 WMMA (m16n16k16)
    let _ = writeln!(
        out,
        r#"
.visible .entry k_matmul32_fp16(
    .param .u64 p_a, .param .u64 p_b, .param .u64 p_c,
    .param .u64 p_m, .param .u64 p_k, .param .u64 p_n, .param .f32 p_beta
) {{
    .shared .align 16 .b32 smem[8192];
    .reg .pred %p, %p2, %p_mfull, %p_nfull, %p_ka4, %p_na4, %p_b0, %p_has_next, %p_fast_next;
    .reg .u32 %tid_x, %wid, %wr, %wc, %bx, %by, %i, %r, %c, %stage, %n32;
    .reg .u64 %pa, %pb, %pc, %m, %k, %n, %bm, %bn, %tk, %next_tk, %gr, %gc, %off, %addr, %sbA, %sbB, %sbC, %sa_cur, %sb_cur, %sa_nxt, %sb_nxt, %tmp;
    .reg .f32 %vf, %v1f, %beta, %a00, %a01, %a02, %a03, %a04, %a05, %a06, %a07, %a10, %a11, %a12, %a13, %a14, %a15, %a16, %a17, %b00, %b01, %b02, %b03, %b04, %b05, %b06, %b07;
    .reg .b32 %vt, %h0, %h1, %h2, %h3;
    .reg .f32 %d0_<8>, %d1_<8>, %d2_<8>, %d3_<8>;
    .reg .b32 %fa0_<8>, %fb0_<8>, %fb1_<8>;
    ld.param.u64 %pa, [p_a];
    ld.param.u64 %pb, [p_b];
    ld.param.u64 %pc, [p_c];
    ld.param.u64 %m, [p_m];
    ld.param.u64 %k, [p_k];
    ld.param.u64 %n, [p_n];
    ld.param.f32 %beta, [p_beta];
    setp.eq.f32 %p_b0, %beta, 0f00000000;
    mov.u32 %tid_x, %tid.x;
    shr.u32 %wid, %tid_x, 5;
    shr.u32 %wr, %wid, 1;
    and.b32 %wc, %wid, 1;
    mov.u32 %bx, %ctaid.x;
    mov.u32 %by, %ctaid.y;
    mul.wide.u32 %bm, %by, 128;
    mul.wide.u32 %bn, %bx, 64;
    mov.u64 %sbA, smem;
    add.u64 %sbB, %sbA, 20480;
    mov.u64 %sbC, %sbA;
    add.u64 %tmp, %bm, 128;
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
    setp.eq.u64 %p, %k, 0;
    @%p bra L_h_done;
    mov.u64 %next_tk, 0;
    mov.u64 %sa_nxt, %sbA;
    mov.u64 %sb_nxt, %sbB;
    add.u64 %tmp, %next_tk, 32;
    setp.le.and.u64 %p_fast_next, %tmp, %k, %p_mfull;
    and.pred %p_fast_next, %p_fast_next, %p_nfull;
    and.pred %p_fast_next, %p_fast_next, %p_ka4;
    and.pred %p_fast_next, %p_fast_next, %p_na4;
    @!%p_fast_next bra L_h_pro_slow;
    // Prologue fast stage-0 load
    shr.u32 %r, %tid_x, 2; and.b32 %c, %tid_x, 3; shl.b32 %c, %c, 3;
    cvt.u64.u32 %gr, %r; add.u64 %gr, %bm, %gr;
    cvt.u64.u32 %gc, %c; add.u64 %gc, %next_tk, %gc;
    mad.lo.u64 %off, %gr, %k, %gc; shl.b64 %off, %off, 2; add.u64 %addr, %pa, %off;
    ld.global.v4.f32 {{%a00, %a01, %a02, %a03}}, [%addr];
    ld.global.v4.f32 {{%a04, %a05, %a06, %a07}}, [%addr+16];
    cvt.rn.f16x2.f32 %h0, %a01, %a00; cvt.rn.f16x2.f32 %h1, %a03, %a02;
    cvt.rn.f16x2.f32 %h2, %a05, %a04; cvt.rn.f16x2.f32 %h3, %a07, %a06;
    mad.lo.u32 %i, %r, 40, %c; mul.wide.u32 %off, %i, 2; add.u64 %addr, %sa_nxt, %off;
    st.shared.v4.b32 [%addr], {{%h0, %h1, %h2, %h3}};
    add.u64 %gr, %gr, 64;
    mad.lo.u64 %off, %gr, %k, %gc; shl.b64 %off, %off, 2; add.u64 %addr, %pa, %off;
    ld.global.v4.f32 {{%a10, %a11, %a12, %a13}}, [%addr];
    ld.global.v4.f32 {{%a14, %a15, %a16, %a17}}, [%addr+16];
    cvt.rn.f16x2.f32 %h0, %a11, %a10; cvt.rn.f16x2.f32 %h1, %a13, %a12;
    cvt.rn.f16x2.f32 %h2, %a15, %a14; cvt.rn.f16x2.f32 %h3, %a17, %a16;
    add.u32 %i, %i, 2560; mul.wide.u32 %off, %i, 2; add.u64 %addr, %sa_nxt, %off;
    st.shared.v4.b32 [%addr], {{%h0, %h1, %h2, %h3}};
    shr.u32 %r, %tid_x, 3; and.b32 %c, %tid_x, 7; shl.b32 %c, %c, 3;
    cvt.u64.u32 %gr, %r; add.u64 %gr, %next_tk, %gr;
    cvt.u64.u32 %gc, %c; add.u64 %gc, %bn, %gc;
    mad.lo.u64 %off, %gr, %n, %gc; shl.b64 %off, %off, 2; add.u64 %addr, %pb, %off;
    ld.global.v4.f32 {{%b00, %b01, %b02, %b03}}, [%addr];
    ld.global.v4.f32 {{%b04, %b05, %b06, %b07}}, [%addr+16];
    cvt.rn.f16x2.f32 %h0, %b01, %b00; cvt.rn.f16x2.f32 %h1, %b03, %b02;
    cvt.rn.f16x2.f32 %h2, %b05, %b04; cvt.rn.f16x2.f32 %h3, %b07, %b06;
    mad.lo.u32 %i, %r, 72, %c; mul.wide.u32 %off, %i, 2; add.u64 %addr, %sb_nxt, %off;
    st.shared.v4.b32 [%addr], {{%h0, %h1, %h2, %h3}};
    bra L_h_pro_sync;
L_h_pro_slow:
    mov.u32 %i, %tid_x;
L_h_ps_a:
    setp.ge.u32 %p, %i, 2048; @%p bra L_h_ps_b_init;
    shr.u32 %r, %i, 4; and.b32 %c, %i, 15; shl.b32 %c, %c, 1;
    cvt.u64.u32 %gr, %r; add.u64 %gr, %bm, %gr;
    cvt.u64.u32 %gc, %c; add.u64 %gc, %next_tk, %gc;
    setp.lt.u64 %p2, %gr, %m; setp.lt.and.u64 %p2, %gc, %k, %p2;
    mov.f32 %vf, 0f00000000; @!%p2 bra L_h_psa1;
    mad.lo.u64 %off, %gr, %k, %gc; shl.b64 %off, %off, 2; add.u64 %addr, %pa, %off; ld.global.f32 %vf, [%addr];
L_h_psa1:
    add.u64 %gc, %gc, 1;
    setp.lt.u64 %p2, %gr, %m; setp.lt.and.u64 %p2, %gc, %k, %p2;
    mov.f32 %v1f, 0f00000000; @!%p2 bra L_h_psast;
    mad.lo.u64 %off, %gr, %k, %gc; shl.b64 %off, %off, 2; add.u64 %addr, %pa, %off; ld.global.f32 %v1f, [%addr];
L_h_psast:
    cvt.rn.f16x2.f32 %vt, %v1f, %vf; mad.lo.u32 %r, %r, 40, %c; mul.wide.u32 %off, %r, 2; add.u64 %addr, %sa_nxt, %off;
    st.shared.b32 [%addr], %vt; add.u32 %i, %i, 256; bra L_h_ps_a;
L_h_ps_b_init:
    mov.u32 %i, %tid_x;
L_h_ps_b:
    setp.ge.u32 %p, %i, 1024; @%p bra L_h_pro_sync;
    shr.u32 %r, %i, 5; and.b32 %c, %i, 31; shl.b32 %c, %c, 1;
    cvt.u64.u32 %gr, %r; add.u64 %gr, %next_tk, %gr;
    cvt.u64.u32 %gc, %c; add.u64 %gc, %bn, %gc;
    setp.lt.u64 %p2, %gr, %k; setp.lt.and.u64 %p2, %gc, %n, %p2;
    mov.f32 %vf, 0f00000000; @!%p2 bra L_h_psb1;
    mad.lo.u64 %off, %gr, %n, %gc; shl.b64 %off, %off, 2; add.u64 %addr, %pb, %off; ld.global.f32 %vf, [%addr];
L_h_psb1:
    add.u64 %gc, %gc, 1;
    setp.lt.u64 %p2, %gr, %k; setp.lt.and.u64 %p2, %gc, %n, %p2;
    mov.f32 %v1f, 0f00000000; @!%p2 bra L_h_psbst;
    mad.lo.u64 %off, %gr, %n, %gc; shl.b64 %off, %off, 2; add.u64 %addr, %pb, %off; ld.global.f32 %v1f, [%addr];
L_h_psbst:
    cvt.rn.f16x2.f32 %vt, %v1f, %vf; mad.lo.u32 %r, %r, 72, %c; mul.wide.u32 %off, %r, 2; add.u64 %addr, %sb_nxt, %off;
    st.shared.b32 [%addr], %vt; add.u32 %i, %i, 256; bra L_h_ps_b;
L_h_pro_sync:
    bar.sync 0;
    mov.u32 %stage, 0;
    mov.u64 %tk, 0;
L_h_tile:
    setp.eq.u32 %p, %stage, 0;
    selp.u64 %sa_cur, %sbA, 0, %p; selp.u64 %sa_nxt, 0, %sbA, %p;
    add.u64 %tmp, %sbA, 10240;
    selp.u64 %sa_cur, %sa_cur, %tmp, %p; selp.u64 %sa_nxt, %tmp, %sa_nxt, %p;
    selp.u64 %sb_cur, %sbB, 0, %p; selp.u64 %sb_nxt, 0, %sbB, %p;
    add.u64 %tmp, %sbB, 4608;
    selp.u64 %sb_cur, %sb_cur, %tmp, %p; selp.u64 %sb_nxt, %tmp, %sb_nxt, %p;

    add.u64 %next_tk, %tk, 32;
    setp.lt.u64 %p_has_next, %next_tk, %k;
    add.u64 %tmp, %next_tk, 32;
    setp.le.and.u64 %p_fast_next, %tmp, %k, %p_has_next;
    and.pred %p_fast_next, %p_fast_next, %p_mfull;
    and.pred %p_fast_next, %p_fast_next, %p_nfull;
    and.pred %p_fast_next, %p_fast_next, %p_ka4;
    and.pred %p_fast_next, %p_fast_next, %p_na4;
    @!%p_fast_next bra L_h_compute;
    // Software-pipelined global prefetch for next_tk into regs
    shr.u32 %r, %tid_x, 2; and.b32 %c, %tid_x, 3; shl.b32 %c, %c, 3;
    cvt.u64.u32 %gr, %r; add.u64 %gr, %bm, %gr;
    cvt.u64.u32 %gc, %c; add.u64 %gc, %next_tk, %gc;
    mad.lo.u64 %off, %gr, %k, %gc; shl.b64 %off, %off, 2; add.u64 %addr, %pa, %off;
    ld.global.v4.f32 {{%a00, %a01, %a02, %a03}}, [%addr];
    ld.global.v4.f32 {{%a04, %a05, %a06, %a07}}, [%addr+16];
    add.u64 %gr, %gr, 64;
    mad.lo.u64 %off, %gr, %k, %gc; shl.b64 %off, %off, 2; add.u64 %addr, %pa, %off;
    ld.global.v4.f32 {{%a10, %a11, %a12, %a13}}, [%addr];
    ld.global.v4.f32 {{%a14, %a15, %a16, %a17}}, [%addr+16];
    shr.u32 %r, %tid_x, 3; and.b32 %c, %tid_x, 7; shl.b32 %c, %c, 3;
    cvt.u64.u32 %gr, %r; add.u64 %gr, %next_tk, %gr;
    cvt.u64.u32 %gc, %c; add.u64 %gc, %bn, %gc;
    mad.lo.u64 %off, %gr, %n, %gc; shl.b64 %off, %off, 2; add.u64 %addr, %pb, %off;
    ld.global.v4.f32 {{%b00, %b01, %b02, %b03}}, [%addr];
    ld.global.v4.f32 {{%b04, %b05, %b06, %b07}}, [%addr+16];

L_h_compute:"#
    );
    for ks in [0u32, 16] {
        let _ = writeln!(
            out,
            r#"    shl.b32 %r, %wr, 5; mad.lo.u32 %r, %r, 40, {ks}; mul.wide.u32 %off, %r, 2; add.u64 %addr, %sa_cur, %off;
    wmma.load.a.sync.aligned.row.m16n16k16.shared.f16 {{%fa0_0, %fa0_1, %fa0_2, %fa0_3, %fa0_4, %fa0_5, %fa0_6, %fa0_7}}, [%addr], 40;
    shl.b32 %c, %wc, 5; mad.lo.u32 %r, {ks}, 72, %c; mul.wide.u32 %off, %r, 2; add.u64 %addr, %sb_cur, %off;
    wmma.load.b.sync.aligned.row.m16n16k16.shared.f16 {{%fb0_0, %fb0_1, %fb0_2, %fb0_3, %fb0_4, %fb0_5, %fb0_6, %fb0_7}}, [%addr], 72;
    add.u64 %addr, %addr, 32;
    wmma.load.b.sync.aligned.row.m16n16k16.shared.f16 {{%fb1_0, %fb1_1, %fb1_2, %fb1_3, %fb1_4, %fb1_5, %fb1_6, %fb1_7}}, [%addr], 72;
    wmma.mma.sync.aligned.row.row.m16n16k16.f32.f32
        {{%d0_0, %d0_1, %d0_2, %d0_3, %d0_4, %d0_5, %d0_6, %d0_7}},
        {{%fa0_0, %fa0_1, %fa0_2, %fa0_3, %fa0_4, %fa0_5, %fa0_6, %fa0_7}},
        {{%fb0_0, %fb0_1, %fb0_2, %fb0_3, %fb0_4, %fb0_5, %fb0_6, %fb0_7}},
        {{%d0_0, %d0_1, %d0_2, %d0_3, %d0_4, %d0_5, %d0_6, %d0_7}};
    wmma.mma.sync.aligned.row.row.m16n16k16.f32.f32
        {{%d1_0, %d1_1, %d1_2, %d1_3, %d1_4, %d1_5, %d1_6, %d1_7}},
        {{%fa0_0, %fa0_1, %fa0_2, %fa0_3, %fa0_4, %fa0_5, %fa0_6, %fa0_7}},
        {{%fb1_0, %fb1_1, %fb1_2, %fb1_3, %fb1_4, %fb1_5, %fb1_6, %fb1_7}},
        {{%d1_0, %d1_1, %d1_2, %d1_3, %d1_4, %d1_5, %d1_6, %d1_7}};
    shl.b32 %r, %wr, 5; mad.lo.u32 %r, %r, 40, {ks}; mul.wide.u32 %off, %r, 2; add.u64 %addr, %sa_cur, %off;
    add.u64 %addr, %addr, 1280;
    wmma.load.a.sync.aligned.row.m16n16k16.shared.f16 {{%fa0_0, %fa0_1, %fa0_2, %fa0_3, %fa0_4, %fa0_5, %fa0_6, %fa0_7}}, [%addr], 40;
    wmma.mma.sync.aligned.row.row.m16n16k16.f32.f32
        {{%d2_0, %d2_1, %d2_2, %d2_3, %d2_4, %d2_5, %d2_6, %d2_7}},
        {{%fa0_0, %fa0_1, %fa0_2, %fa0_3, %fa0_4, %fa0_5, %fa0_6, %fa0_7}},
        {{%fb0_0, %fb0_1, %fb0_2, %fb0_3, %fb0_4, %fb0_5, %fb0_6, %fb0_7}},
        {{%d2_0, %d2_1, %d2_2, %d2_3, %d2_4, %d2_5, %d2_6, %d2_7}};
    wmma.mma.sync.aligned.row.row.m16n16k16.f32.f32
        {{%d3_0, %d3_1, %d3_2, %d3_3, %d3_4, %d3_5, %d3_6, %d3_7}},
        {{%fa0_0, %fa0_1, %fa0_2, %fa0_3, %fa0_4, %fa0_5, %fa0_6, %fa0_7}},
        {{%fb1_0, %fb1_1, %fb1_2, %fb1_3, %fb1_4, %fb1_5, %fb1_6, %fb1_7}},
        {{%d3_0, %d3_1, %d3_2, %d3_3, %d3_4, %d3_5, %d3_6, %d3_7}};"#
        );
    }
    let _ = writeln!(
        out,
        r#"    @!%p_has_next bra L_h_done;
    @!%p_fast_next bra L_h_nx_slow;
    shr.u32 %r, %tid_x, 2; and.b32 %c, %tid_x, 3; shl.b32 %c, %c, 3;
    cvt.rn.f16x2.f32 %h0, %a01, %a00; cvt.rn.f16x2.f32 %h1, %a03, %a02;
    cvt.rn.f16x2.f32 %h2, %a05, %a04; cvt.rn.f16x2.f32 %h3, %a07, %a06;
    mad.lo.u32 %i, %r, 40, %c; mul.wide.u32 %off, %i, 2; add.u64 %addr, %sa_nxt, %off;
    st.shared.v4.b32 [%addr], {{%h0, %h1, %h2, %h3}};
    cvt.rn.f16x2.f32 %h0, %a11, %a10; cvt.rn.f16x2.f32 %h1, %a13, %a12;
    cvt.rn.f16x2.f32 %h2, %a15, %a14; cvt.rn.f16x2.f32 %h3, %a17, %a16;
    add.u32 %i, %i, 2560; mul.wide.u32 %off, %i, 2; add.u64 %addr, %sa_nxt, %off;
    st.shared.v4.b32 [%addr], {{%h0, %h1, %h2, %h3}};
    shr.u32 %r, %tid_x, 3; and.b32 %c, %tid_x, 7; shl.b32 %c, %c, 3;
    cvt.rn.f16x2.f32 %h0, %b01, %b00; cvt.rn.f16x2.f32 %h1, %b03, %b02;
    cvt.rn.f16x2.f32 %h2, %b05, %b04; cvt.rn.f16x2.f32 %h3, %b07, %b06;
    mad.lo.u32 %i, %r, 72, %c; mul.wide.u32 %off, %i, 2; add.u64 %addr, %sb_nxt, %off;
    st.shared.v4.b32 [%addr], {{%h0, %h1, %h2, %h3}};
    bra L_h_nx_sync;
L_h_nx_slow:
    mov.u32 %i, %tid_x;
L_h_ns_a:
    setp.ge.u32 %p, %i, 2048; @%p bra L_h_ns_b_init;
    shr.u32 %r, %i, 4; and.b32 %c, %i, 15; shl.b32 %c, %c, 1;
    cvt.u64.u32 %gr, %r; add.u64 %gr, %bm, %gr;
    cvt.u64.u32 %gc, %c; add.u64 %gc, %next_tk, %gc;
    setp.lt.u64 %p2, %gr, %m; setp.lt.and.u64 %p2, %gc, %k, %p2;
    mov.f32 %vf, 0f00000000; @!%p2 bra L_h_nsa1;
    mad.lo.u64 %off, %gr, %k, %gc; shl.b64 %off, %off, 2; add.u64 %addr, %pa, %off; ld.global.f32 %vf, [%addr];
L_h_nsa1:
    add.u64 %gc, %gc, 1;
    setp.lt.u64 %p2, %gr, %m; setp.lt.and.u64 %p2, %gc, %k, %p2;
    mov.f32 %v1f, 0f00000000; @!%p2 bra L_h_nsast;
    mad.lo.u64 %off, %gr, %k, %gc; shl.b64 %off, %off, 2; add.u64 %addr, %pa, %off; ld.global.f32 %v1f, [%addr];
L_h_nsast:
    cvt.rn.f16x2.f32 %vt, %v1f, %vf; mad.lo.u32 %r, %r, 40, %c; mul.wide.u32 %off, %r, 2; add.u64 %addr, %sa_nxt, %off;
    st.shared.b32 [%addr], %vt; add.u32 %i, %i, 256; bra L_h_ns_a;
L_h_ns_b_init:
    mov.u32 %i, %tid_x;
L_h_ns_b:
    setp.ge.u32 %p, %i, 1024; @%p bra L_h_nx_sync;
    shr.u32 %r, %i, 5; and.b32 %c, %i, 31; shl.b32 %c, %c, 1;
    cvt.u64.u32 %gr, %r; add.u64 %gr, %next_tk, %gr;
    cvt.u64.u32 %gc, %c; add.u64 %gc, %bn, %gc;
    setp.lt.u64 %p2, %gr, %k; setp.lt.and.u64 %p2, %gc, %n, %p2;
    mov.f32 %vf, 0f00000000; @!%p2 bra L_h_nsb1;
    mad.lo.u64 %off, %gr, %n, %gc; shl.b64 %off, %off, 2; add.u64 %addr, %pb, %off; ld.global.f32 %vf, [%addr];
L_h_nsb1:
    add.u64 %gc, %gc, 1;
    setp.lt.u64 %p2, %gr, %k; setp.lt.and.u64 %p2, %gc, %n, %p2;
    mov.f32 %v1f, 0f00000000; @!%p2 bra L_h_nsbst;
    mad.lo.u64 %off, %gr, %n, %gc; shl.b64 %off, %off, 2; add.u64 %addr, %pb, %off; ld.global.f32 %v1f, [%addr];
L_h_nsbst:
    cvt.rn.f16x2.f32 %vt, %v1f, %vf; mad.lo.u32 %r, %r, 72, %c; mul.wide.u32 %off, %r, 2; add.u64 %addr, %sb_nxt, %off;
    st.shared.b32 [%addr], %vt; add.u32 %i, %i, 256; bra L_h_ns_b;
L_h_nx_sync:
    bar.sync 0;
    xor.b32 %stage, %stage, 1;
    mov.u64 %tk, %next_tk;
    bra L_h_tile;
L_h_done:
    and.pred %p, %p_mfull, %p_nfull;
    and.pred %p, %p, %p_na4;
    and.pred %p, %p, %p_b0;
    @!%p bra L_h_ep_smem;
    cvt.u32.u64 %n32, %n;
    shl.b32 %r, %wr, 5; cvt.u64.u32 %gr, %r; add.u64 %gr, %bm, %gr;
    shl.b32 %c, %wc, 5; cvt.u64.u32 %gc, %c; add.u64 %gc, %bn, %gc;
    mad.lo.u64 %off, %gr, %n, %gc; shl.b64 %off, %off, 2; add.u64 %addr, %pc, %off;
    wmma.store.d.sync.aligned.row.m16n16k16.global.f32 [%addr], {{%d0_0, %d0_1, %d0_2, %d0_3, %d0_4, %d0_5, %d0_6, %d0_7}}, %n32;
    add.u64 %addr, %addr, 64;
    wmma.store.d.sync.aligned.row.m16n16k16.global.f32 [%addr], {{%d1_0, %d1_1, %d1_2, %d1_3, %d1_4, %d1_5, %d1_6, %d1_7}}, %n32;
    add.u64 %gr, %gr, 16;
    mad.lo.u64 %off, %gr, %n, %gc; shl.b64 %off, %off, 2; add.u64 %addr, %pc, %off;
    wmma.store.d.sync.aligned.row.m16n16k16.global.f32 [%addr], {{%d2_0, %d2_1, %d2_2, %d2_3, %d2_4, %d2_5, %d2_6, %d2_7}}, %n32;
    add.u64 %addr, %addr, 64;
    wmma.store.d.sync.aligned.row.m16n16k16.global.f32 [%addr], {{%d3_0, %d3_1, %d3_2, %d3_3, %d3_4, %d3_5, %d3_6, %d3_7}}, %n32;
    bra L_h_ret;
L_h_ep_smem:
    bar.sync 0;
    shl.b32 %r, %wr, 5; shl.b32 %c, %wc, 5;
    mad.lo.u32 %r, %r, 64, %c; mul.wide.u32 %off, %r, 4; add.u64 %addr, %sbC, %off;
    wmma.store.d.sync.aligned.row.m16n16k16.shared.f32 [%addr], {{%d0_0, %d0_1, %d0_2, %d0_3, %d0_4, %d0_5, %d0_6, %d0_7}}, 64;
    add.u64 %addr, %addr, 64;
    wmma.store.d.sync.aligned.row.m16n16k16.shared.f32 [%addr], {{%d1_0, %d1_1, %d1_2, %d1_3, %d1_4, %d1_5, %d1_6, %d1_7}}, 64;
    add.u64 %addr, %addr, 4032;
    wmma.store.d.sync.aligned.row.m16n16k16.shared.f32 [%addr], {{%d2_0, %d2_1, %d2_2, %d2_3, %d2_4, %d2_5, %d2_6, %d2_7}}, 64;
    add.u64 %addr, %addr, 64;
    wmma.store.d.sync.aligned.row.m16n16k16.shared.f32 [%addr], {{%d3_0, %d3_1, %d3_2, %d3_3, %d3_4, %d3_5, %d3_6, %d3_7}}, 64;
    bar.sync 0;
    mov.u32 %i, %tid_x;
L_h_stc:
    setp.ge.u32 %p, %i, 8192; @%p bra L_h_ret;
    shr.u32 %r, %i, 6; and.b32 %c, %i, 63;
    cvt.u64.u32 %gr, %r; add.u64 %gr, %bm, %gr;
    cvt.u64.u32 %gc, %c; add.u64 %gc, %bn, %gc;
    setp.lt.u64 %p2, %gr, %m; setp.lt.and.u64 %p2, %gc, %n, %p2;
    @!%p2 bra L_h_stcn;
    mul.wide.u32 %off, %i, 4; add.u64 %addr, %sbC, %off; ld.shared.f32 %vf, [%addr];
    mad.lo.u64 %off, %gr, %n, %gc; shl.b64 %off, %off, 2; add.u64 %addr, %pc, %off;
    @%p_b0 bra L_h_stcw;
    ld.global.f32 %v1f, [%addr]; fma.rn.f32 %vf, %beta, %v1f, %vf;
L_h_stcw:
    st.global.f32 [%addr], %vf;
L_h_stcn:
    add.u32 %i, %i, 256;
    bra L_h_stc;
L_h_ret:
    ret;
}}"#
    );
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
            temps: vec![VecExpr::Builtin {
                op: VecBuiltin::Tanh,
                args: vec![VecExpr::VecElem(1)],
            }],
            kind: VecLoopKind::Elementwise {
                stores: vec![VecStore {
                    access: 0,
                    expr: VecExpr::Builtin {
                        op: VecBuiltin::Pow,
                        args: vec![VecExpr::Temp(0), VecExpr::Const(2.0)],
                    },
                }],
            },
            is_f32: false,
        };
        let mut plan32 = plan.clone();
        plan32.is_f32 = true;
        let ptx = emit_ptx_module(&[&plan, &plan32], Matmul32Mode::Tf32Wmma);
        assert!(ptx.contains(".version 7.8"));
        assert!(ptx.contains(".target sm_80"));
        assert!(ptx.contains(".visible .entry k_dot"));
        assert!(ptx.contains(".visible .entry k_sum"));
        assert!(ptx.contains(".visible .entry k_matmul("));
        assert!(ptx.contains(".visible .entry k_dot32"));
        assert!(ptx.contains(".visible .entry k_sum32"));
        assert!(ptx.contains(".visible .entry k_matmul32("));
        assert!(ptx.contains("wmma.mma.sync.aligned.row.row.m16n16k8.f32.tf32.tf32.f32"));
        assert!(ptx.contains(".visible .entry k_rand("));
        assert!(ptx.contains(".visible .entry k_randn("));
        assert!(ptx.contains(".visible .entry k_rand32("));
        assert!(ptx.contains(".visible .entry k_randn32("));
        assert!(ptx.contains(".visible .entry k_transpose("));
        assert!(ptx.contains(".visible .entry k_transpose32("));
        assert!(ptx.contains(".visible .entry k_argmax("));
        assert!(ptx.contains(".visible .entry k_argmax32("));
        assert!(ptx.contains(".visible .entry k_vp_0"));
        assert!(ptx.contains(".visible .entry k_vp_1"));
        assert!(ptx.contains("dev_tanh") && ptx.contains("dev_pow_f32"));
        assert!(ptx.contains("dev_mod") && ptx.contains("dev_mod_f32"));
        assert!(ptx.ends_with('\0'));

        let fp16_ptx = emit_ptx_module(&[&plan32], Matmul32Mode::Fp16Wmma);
        assert!(fp16_ptx.contains(".visible .entry k_matmul32_fp16("));
        assert!(fp16_ptx.contains("wmma.mma.sync.aligned.row.row.m16n16k16.f32.f32"));
        assert!(fp16_ptx.contains("cvt.rn.f16x2.f32"));

        let strict_ptx = emit_ptx_module(&[&plan32], Matmul32Mode::StrictFp32);
        assert!(strict_ptx.contains(".visible .entry k_matmul32_fp32("));
        assert!(!strict_ptx.contains("wmma.mma"));
    }
}
