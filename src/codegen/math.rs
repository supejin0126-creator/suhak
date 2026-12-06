use super::*;

impl<'a> Compiler<'a> {
    pub(super) fn emit_trig_f32_helpers(&mut self) {
        // 1. __rt_exp_ymm_f32(ymm0) -> ymm0 (8x f32, preserves all GPRs and ymm6..15)
        self.a.bind(self.rt.exp_ymm_f32);
        self.a.push(RBP);
        self.a.mov_rr(RBP, RSP);
        self.a.and_ri(RSP, -32);
        self.a.sub_ri(RSP, 128);
        self.a.vmovups_store(MemBase::Reg(RSP), 0, 0);
        self.a.vbroadcastss_rip(1, Target::Rdata(self.rt.f32_inv_ln2));
        self.a.vbinps_rr(0x59, 1, 0, 1, true);
        self.a.vroundps(1, 1, 0);
        self.a.vmovups_store(MemBase::Reg(RSP), 32, 1);

        self.a.vbroadcastss_rip(2, Target::Rdata(self.rt.f32_ln2_hi));
        self.a.vmovups_load(3, MemBase::Reg(RSP), 0);
        self.a.vfnmadd213ps_rr(2, 1, 3, true);
        self.a.vbroadcastss_rip(3, Target::Rdata(self.rt.f32_ln2_lo));
        self.a.vfnmadd231ps_rr(2, 1, 3, true); // r

        let exp_coeffs: [f32; 7] = [
            1.0 / 720.0,
            1.0 / 120.0,
            1.0 / 24.0,
            1.0 / 6.0,
            0.5,
            1.0,
            1.0,
        ];
        let c0 = self.a.intern_f32(exp_coeffs[0]);
        self.a.vbroadcastss_rip(0, Target::Rdata(c0));
        for &c in &exp_coeffs[1..] {
            let off = self.a.intern_f32(c);
            self.a.vbroadcastss_rip(3, Target::Rdata(off));
            self.a.vfma213ps_rr(FmaOp::Fmadd, 0, 2, 3, true);
        }

        // Scale by 2^k = 2^kh * 2^kr
        self.a.vmovups_load(1, MemBase::Reg(RSP), 32);
        self.a.vcvttps2dq(1, 1);
        self.a.vpsrad(2, 1, 1);
        self.a.vpsubd(3, 1, 2);
        self.a.vbroadcastss_rip(4, Target::Rdata(self.rt.f32_i127));
        self.a.vpaddd(2, 2, 4);
        self.a.vpslld(2, 2, 23);
        self.a.vpaddd(3, 3, 4);
        self.a.vpslld(3, 3, 23);
        self.a.vbinps_rr(0x59, 0, 0, 2, true);
        self.a.vbinps_rr(0x59, 0, 0, 3, true);

        // Overflow / underflow / NaN
        self.a.vmovups_load(1, MemBase::Reg(RSP), 0);
        self.a.vbroadcastss_rip(2, Target::Rdata(self.rt.f32_exp_ovf));
        self.a.vcmpps(3, 1, 2, 14);
        self.a.vbroadcastss_rip(4, Target::Rdata(self.rt.f32_pinf));
        self.a.vblendvps(0, 0, 4, 3);
        self.a.vbroadcastss_rip(2, Target::Rdata(self.rt.f32_exp_udf));
        self.a.vcmpps(3, 1, 2, 1);
        self.a.vxorps_rr(4, 4, 4, true);
        self.a.vblendvps(0, 0, 4, 3);
        self.a.vcmpps(3, 1, 1, 3);
        self.a.vblendvps(0, 0, 1, 3);

        self.a.mov_rr(RSP, RBP);
        self.a.pop(RBP);
        self.a.ret();

        // 2. __rt_log_ymm_f32(ymm0) -> ymm0 (8x f32, preserves all GPRs and ymm6..15)
        self.a.bind(self.rt.log_ymm_f32);
        self.a.push(RBP);
        self.a.mov_rr(RBP, RSP);
        self.a.and_ri(RSP, -32);
        self.a.sub_ri(RSP, 128);
        self.a.vmovups_store(MemBase::Reg(RSP), 0, 0);

        self.a.vbroadcastss_rip(2, Target::Rdata(self.rt.f32_min_pos));
        self.a.vcmpps(3, 0, 2, 1); // x < min_pos
        self.a.vbroadcastss_rip(4, Target::Rdata(self.rt.f32_two24));
        self.a.vbinps_rr(0x59, 4, 0, 4, true);
        self.a.vblendvps(0, 0, 4, 3);
        self.a.vxorps_rr(4, 4, 4, true);
        self.a.vbroadcastss_rip(5, Target::Rdata(self.rt.f32_n24));
        self.a.vblendvps(4, 4, 5, 3);
        self.a.vmovups_store(MemBase::Reg(RSP), 64, 4); // bias_f

        self.a.vpsrld(1, 0, 23);
        self.a.vbroadcastss_rip(2, Target::Rdata(self.rt.f32_i127));
        self.a.vpsubd(1, 1, 2);
        self.a.vcvtdq2ps(1, 1);
        self.a.vbinps_rm(0x58, 1, 1, MemBase::Reg(RSP), 64, true);

        self.a.vbroadcastss_rip(2, Target::Rdata(self.rt.f32_mant_mask));
        self.a.vpand(0, 0, 2, true);
        self.a.vbroadcastss_rip(2, Target::Rdata(self.rt.f32_one));
        self.a.vpor(0, 0, 2, true); // m in [1, 2)

        self.a.vbroadcastss_rip(2, Target::Rdata(self.rt.f32_sqrt2));
        self.a.vcmpps(3, 0, 2, 13); // m >= sqrt2
        self.a.vbroadcastss_rip(4, Target::Rdata(self.rt.f32_half));
        self.a.vbinps_rr(0x59, 4, 0, 4, true);
        self.a.vblendvps(0, 0, 4, 3);
        self.a.vbroadcastss_rip(4, Target::Rdata(self.rt.f32_one));
        self.a.vbinps_rr(0x58, 4, 1, 4, true);
        self.a.vblendvps(1, 1, 4, 3);
        self.a.vmovups_store(MemBase::Reg(RSP), 32, 1); // kf

        self.a.vbroadcastss_rip(2, Target::Rdata(self.rt.f32_one));
        self.a.vbinps_rr(0x5C, 3, 0, 2, true); // m - 1
        self.a.vbinps_rr(0x58, 4, 0, 2, true); // m + 1
        self.a.vbinps_rr(0x5E, 1, 3, 4, true); // u
        self.a.vbinps_rr(0x59, 2, 1, 1, true); // w = u^2

        let log_coeffs: [f32; 5] = [1.0 / 9.0, 1.0 / 7.0, 1.0 / 5.0, 1.0 / 3.0, 1.0];
        let lc0 = self.a.intern_f32(log_coeffs[0]);
        self.a.vbroadcastss_rip(0, Target::Rdata(lc0));
        for &c in &log_coeffs[1..] {
            let off = self.a.intern_f32(c);
            self.a.vbroadcastss_rip(3, Target::Rdata(off));
            self.a.vfma213ps_rr(FmaOp::Fmadd, 0, 2, 3, true);
        }
        self.a.vbroadcastss_rip(3, Target::Rdata(self.rt.f32_two));
        self.a.vbinps_rr(0x59, 1, 1, 3, true); // 2*u
        self.a.vbinps_rr(0x59, 0, 0, 1, true); // t = 2*u*poly
        self.a.vmovups_load(1, MemBase::Reg(RSP), 32); // kf
        self.a.vbroadcastss_rip(2, Target::Rdata(self.rt.f32_ln2_lo));
        self.a.vfma231ps_rr(0, 1, 2, true);
        self.a.vbroadcastss_rip(2, Target::Rdata(self.rt.f32_ln2_hi));
        self.a.vfma231ps_rr(0, 1, 2, true);

        // Edge cases
        self.a.vmovups_load(1, MemBase::Reg(RSP), 0);
        self.a.vxorps_rr(2, 2, 2, true);
        self.a.vcmpps(3, 1, 2, 0); // x == 0 -> -Inf
        self.a.vbroadcastss_rip(4, Target::Rdata(self.rt.f32_ninf));
        self.a.vblendvps(0, 0, 4, 3);
        self.a.vcmpps(3, 1, 2, 1); // x < 0 -> qNaN
        self.a.vbroadcastss_rip(4, Target::Rdata(self.rt.f32_qnan));
        self.a.vblendvps(0, 0, 4, 3);
        self.a.vbroadcastss_rip(2, Target::Rdata(self.rt.f32_pinf));
        self.a.vcmpps(3, 1, 2, 0); // x == +Inf -> +Inf
        self.a.vblendvps(0, 0, 2, 3);
        self.a.vcmpps(3, 1, 1, 3); // NaN -> x
        self.a.vblendvps(0, 0, 1, 3);

        self.a.mov_rr(RSP, RBP);
        self.a.pop(RBP);
        self.a.ret();

        // 3. __rt_sin_ymm_f32 / __rt_cos_ymm_f32 / __rt_sincos_ymm_f32 (mode in ymm5: 0 or 1)
        self.a.bind(self.rt.sin_ymm_f32);
        self.a.vxorps_rr(5, 5, 5, true);
        self.a.jmp(self.rt.sincos_ymm_f32);

        self.a.bind(self.rt.cos_ymm_f32);
        self.a.vbroadcastss_rip(5, Target::Rdata(self.rt.f32_i1));
        self.a.bind(self.rt.sincos_ymm_f32);
        self.a.push(RBP);
        self.a.mov_rr(RBP, RSP);
        self.a.and_ri(RSP, -32);
        self.a.sub_ri(RSP, 128);
        self.a.vmovups_store(MemBase::Reg(RSP), 0, 0);

        self.a.vbroadcastss_rip(1, Target::Rdata(self.rt.f32_inv_pio2));
        self.a.vbinps_rr(0x59, 1, 0, 1, true);
        self.a.vroundps(1, 1, 0); // kf
        self.a.vcvttps2dq(2, 1); // q
        self.a.vpaddd(2, 2, 5); // q1 = q + is_cos
        self.a.vmovups_store(MemBase::Reg(RSP), 32, 2);

        self.a.vbroadcastss_rip(2, Target::Rdata(self.rt.f32_pio2_1));
        self.a.vfnmadd213ps_rr(2, 1, 0, true);
        self.a.vbroadcastss_rip(3, Target::Rdata(self.rt.f32_pio2_2));
        self.a.vfnmadd231ps_rr(2, 1, 3, true);
        self.a.vbroadcastss_rip(3, Target::Rdata(self.rt.f32_pio2_3));
        self.a.vfnmadd231ps_rr(2, 1, 3, true); // r
        self.a.vbinps_rr(0x59, 3, 2, 2, true); // r2

        // s = r + r*r2*(s3 + r2*(s5 + r2*(s7 + r2*s9)))
        let sin_c: [f32; 4] = [1.0 / 362880.0, -1.0 / 5040.0, 1.0 / 120.0, -1.0 / 6.0];
        let sc0 = self.a.intern_f32(sin_c[0]);
        self.a.vbroadcastss_rip(0, Target::Rdata(sc0));
        for &c in &sin_c[1..] {
            let off = self.a.intern_f32(c);
            self.a.vbroadcastss_rip(4, Target::Rdata(off));
            self.a.vfma213ps_rr(FmaOp::Fmadd, 0, 3, 4, true);
        }
        self.a.vbinps_rr(0x59, 4, 2, 3, true); // r*r2
        self.a.vfma213ps_rr(FmaOp::Fmadd, 0, 4, 2, true); // ymm0 = s

        // c = 1 + r2*(-0.5 + r2*(c4 + r2*(c6 + r2*c8)))
        let cos_c: [f32; 4] = [1.0 / 40320.0, -1.0 / 720.0, 1.0 / 24.0, -0.5];
        let cc0 = self.a.intern_f32(cos_c[0]);
        self.a.vbroadcastss_rip(1, Target::Rdata(cc0));
        for &c in &cos_c[1..] {
            let off = self.a.intern_f32(c);
            self.a.vbroadcastss_rip(4, Target::Rdata(off));
            self.a.vfma213ps_rr(FmaOp::Fmadd, 1, 3, 4, true);
        }
        self.a.vbroadcastss_rip(4, Target::Rdata(self.rt.f32_one));
        self.a.vfma213ps_rr(FmaOp::Fmadd, 1, 3, 4, true); // ymm1 = c

        // Select s vs c by bit 0 of q1, negate by bit 1 of q1
        self.a.vmovups_load(2, MemBase::Reg(RSP), 32);
        self.a.vpslld(3, 2, 31);
        self.a.vblendvps(0, 0, 1, 3);
        self.a.vpslld(3, 2, 30);
        self.a.vbroadcastss_rip(4, Target::Rdata(self.rt.neg_mask_f32));
        self.a.vpand(3, 3, 4, true);
        self.a.vxorps_rr(0, 0, 3, true);

        // NaN / Inf -> NaN (x - x is NaN iff x is NaN or +-Inf)
        self.a.vmovups_load(1, MemBase::Reg(RSP), 0);
        self.a.vbinps_rr(0x5C, 2, 1, 1, true);
        self.a.vcmpps(3, 2, 2, 3);
        self.a.vblendvps(0, 0, 2, 3);

        self.a.mov_rr(RSP, RBP);
        self.a.pop(RBP);
        self.a.ret();
    }

    pub(super) fn emit_trig_helpers(&mut self) {
        // 1. __rt_exp_ymm(ymm0) -> ymm0 (preserves all GPRs and xmm6..xmm15)
        self.a.bind(self.rt.exp_ymm);
        self.a.push(RBP);
        self.a.mov_rr(RBP, RSP);
        self.a.and_ri(RSP, -32);
        self.a.sub_ri(RSP, 128);
        self.a.vmovupd_store(MemBase::Reg(RSP), 0, 0); // x
        self.a.vbroadcastsd_rip(1, Target::Rdata(self.rt.c_inv_ln2));
        self.a.vbin_rr(0x59, 1, 0, 1, true);
        self.a.vroundpd(1, 1, 0); // kf
        self.a.vmovupd_store(MemBase::Reg(RSP), 32, 1);

        self.a.vbroadcastsd_rip(2, Target::Rdata(self.rt.c_ln2_hi));
        self.a.vmovupd_load(3, MemBase::Reg(RSP), 0);
        self.a.vfnmadd213_rr(2, 1, 3, true); // x - kf * LN2_HI
        self.a.vbroadcastsd_rip(3, Target::Rdata(self.rt.c_ln2_lo));
        self.a.vfnmadd231_rr(2, 1, 3, true); // r

        let exp_coeffs = [
            1.0 / 479001600.0,
            1.0 / 39916800.0,
            1.0 / 3628800.0,
            1.0 / 362880.0,
            1.0 / 40320.0,
            1.0 / 5040.0,
            1.0 / 720.0,
            1.0 / 120.0,
            1.0 / 24.0,
            1.0 / 6.0,
            0.5,
            1.0,
            1.0,
        ];
        let c0 = self.a.intern_f64(exp_coeffs[0]);
        self.a.vbroadcastsd_rip(3, Target::Rdata(c0));
        for &c in &exp_coeffs[1..] {
            let off = self.a.intern_f64(c);
            self.a.vbroadcastsd_rip(4, Target::Rdata(off));
            self.a.vfma213_rr(FmaOp::Fmadd, 3, 2, 4, true);
        }

        // Split k = k_half + k_rem so 2^k_half * 2^k_rem covers normal + subnormals
        self.a.vmovupd_load(1, MemBase::Reg(RSP), 32); // kf
        self.a.vbroadcastsd_rip(4, Target::Rdata(self.rt.c_half));
        self.a.vbin_rr(0x59, 4, 1, 4, true);
        self.a.vroundpd(4, 4, 0); // k_half
        self.a.vbin_rr(0x5C, 5, 1, 4, true); // k_rem
        self.a
            .vbroadcastsd_rip(2, Target::Rdata(self.rt.c_magic_bias52));
        self.a.vbin_rr(0x58, 4, 4, 2, true);
        self.a.vbin_rr(0x58, 5, 5, 2, true);
        self.a.vpsllq(4, 4, 52, true);
        self.a.vpsllq(5, 5, 52, true);
        self.a.vbin_rr(0x59, 3, 3, 4, true);
        self.a.vbin_rr(0x59, 3, 3, 5, true);

        // Edge cases on orig x
        self.a.vmovupd_load(0, MemBase::Reg(RSP), 0);
        self.a.vbroadcastsd_rip(2, Target::Rdata(self.rt.c_exp_ovf));
        self.a.vcmppd(1, 0, 2, 14); // GT_OQ
        self.a.vbroadcastsd_rip(4, Target::Rdata(self.rt.c_pinf));
        self.a.vblendvpd(3, 3, 4, 1);

        self.a.vbroadcastsd_rip(2, Target::Rdata(self.rt.c_exp_udf));
        self.a.vcmppd(1, 0, 2, 1); // LT_OS
        self.a.vxorpd_rr(4, 4, 4, true);
        self.a.vblendvpd(3, 3, 4, 1);

        self.a.vcmppd(1, 0, 0, 3); // UNORD_Q
        self.a.vblendvpd(0, 3, 0, 1);

        self.a.mov_rr(RSP, RBP);
        self.a.pop(RBP);
        self.a.ret();

        // 2. __rt_log_ymm(ymm0) -> ymm0
        self.a.bind(self.rt.log_ymm);
        self.a.push(RBP);
        self.a.mov_rr(RBP, RSP);
        self.a.and_ri(RSP, -32);
        self.a.sub_ri(RSP, 128);
        self.a.vmovupd_store(MemBase::Reg(RSP), 0, 0);

        // Normalize subnormals: if x < MIN_POSITIVE, x *= 2^54, bias = -54
        self.a.vbroadcastsd_rip(1, Target::Rdata(self.rt.c_min_pos));
        self.a.vcmppd(1, 0, 1, 1); // LT_OS
        self.a.vbroadcastsd_rip(2, Target::Rdata(self.rt.c_two54));
        self.a.vbin_rr(0x59, 2, 0, 2, true);
        self.a.vblendvpd(0, 0, 2, 1); // x_norm
        self.a.vxorpd_rr(3, 3, 3, true);
        self.a.vbroadcastsd_rip(4, Target::Rdata(self.rt.c_n54));
        self.a.vblendvpd(3, 3, 4, 1); // bias

        // Extract integer exponent k
        self.a.vpsrlq(1, 0, 52, true);
        self.a
            .vbroadcastsd_rip(4, Target::Rdata(self.rt.c_magic_e52));
        self.a.vpor(1, 1, 4, true);
        self.a
            .vbroadcastsd_rip(4, Target::Rdata(self.rt.c_magic_e1023));
        self.a.vbin_rr(0x5C, 1, 1, 4, true);
        self.a.vbin_rr(0x58, 1, 1, 3, true); // k

        // Extract mantissa m in [1, 2) -> fold [sqrt(2), 2) to [sqrt(0.5), 1)
        self.a
            .vbroadcastsd_rip(4, Target::Rdata(self.rt.c_mant_mask));
        self.a.vpand(2, 0, 4, true);
        self.a.vbroadcastsd_rip(4, Target::Rdata(self.rt.one));
        self.a.vpor(2, 2, 4, true); // m
        self.a.vbroadcastsd_rip(5, Target::Rdata(self.rt.c_sqrt2));
        self.a.vcmppd(4, 2, 5, 13); // GE_OQ
        self.a.vbroadcastsd_rip(5, Target::Rdata(self.rt.c_half));
        self.a.vbin_rr(0x59, 5, 2, 5, true);
        self.a.vblendvpd(2, 2, 5, 4); // m
        self.a.vbroadcastsd_rip(5, Target::Rdata(self.rt.one));
        self.a.vbin_rr(0x58, 5, 1, 5, true);
        self.a.vblendvpd(1, 1, 5, 4); // k
        self.a.vmovupd_store(MemBase::Reg(RSP), 32, 1);

        // u = (m - 1) / (m + 1), w = u * u
        self.a.vbroadcastsd_rip(5, Target::Rdata(self.rt.one));
        self.a.vbin_rr(0x5C, 3, 2, 5, true);
        self.a.vbin_rr(0x58, 4, 2, 5, true);
        self.a.vbin_rr(0x5E, 3, 3, 4, true); // u
        self.a.vbin_rr(0x59, 2, 3, 3, true); // w

        let log_coeffs = [
            1.0 / 17.0,
            1.0 / 15.0,
            1.0 / 13.0,
            1.0 / 11.0,
            1.0 / 9.0,
            1.0 / 7.0,
            1.0 / 5.0,
            1.0 / 3.0,
            1.0,
        ];
        let l0 = self.a.intern_f64(log_coeffs[0]);
        self.a.vbroadcastsd_rip(4, Target::Rdata(l0));
        for &c in &log_coeffs[1..] {
            let off = self.a.intern_f64(c);
            self.a.vbroadcastsd_rip(5, Target::Rdata(off));
            self.a.vfma213_rr(FmaOp::Fmadd, 4, 2, 5, true);
        }
        self.a.vbin_rr(0x58, 3, 3, 3, true); // 2*u
        self.a.vbin_rr(0x59, 3, 3, 4, true); // ln_m

        self.a.vmovupd_load(1, MemBase::Reg(RSP), 32); // k
        self.a.vbroadcastsd_rip(4, Target::Rdata(self.rt.c_ln2_lo));
        self.a.vfma231_rr(3, 1, 4, true);
        self.a.vbroadcastsd_rip(4, Target::Rdata(self.rt.c_ln2_hi));
        self.a.vfma231_rr(3, 1, 4, true);

        // Edge cases on orig_x
        self.a.vmovupd_load(0, MemBase::Reg(RSP), 0);
        self.a.vxorpd_rr(2, 2, 2, true);
        self.a.vcmppd(1, 0, 2, 1); // < 0 -> qNaN
        self.a.vbroadcastsd_rip(4, Target::Rdata(self.rt.c_qnan));
        self.a.vblendvpd(3, 3, 4, 1);

        self.a.vcmppd(1, 0, 2, 0); // == 0 -> -Inf
        self.a.vbroadcastsd_rip(4, Target::Rdata(self.rt.c_ninf));
        self.a.vblendvpd(3, 3, 4, 1);

        self.a.vbroadcastsd_rip(2, Target::Rdata(self.rt.c_pinf));
        self.a.vcmppd(1, 0, 2, 0); // == +Inf -> +Inf
        self.a.vblendvpd(3, 3, 2, 1);

        self.a.vcmppd(1, 0, 0, 3); // NaN -> NaN
        self.a.vblendvpd(0, 3, 0, 1);

        self.a.mov_rr(RSP, RBP);
        self.a.pop(RBP);
        self.a.ret();

        // 3. __rt_sin_ymm / __rt_cos_ymm / __rt_sincos_ymm(ymm0, al=is_cos) -> ymm0
        self.a.bind(self.rt.sin_ymm);
        self.a.xor_r32(RAX);
        self.a.jmp(self.rt.sincos_ymm);

        self.a.bind(self.rt.cos_ymm);
        self.a.mov_ri32(RAX, 1);

        self.a.bind(self.rt.sincos_ymm);
        self.a.push(RBP);
        self.a.mov_rr(RBP, RSP);
        self.a.and_ri(RSP, -32);
        self.a.sub_ri(RSP, 128);
        self.a.vmovupd_store(MemBase::Reg(RSP), 0, 0);

        self.a.vbroadcastsd_rip(1, Target::Rdata(self.rt.c_inv_pio2));
        self.a.vbin_rr(0x59, 1, 0, 1, true);
        self.a.vroundpd(1, 1, 0); // qf
        self.a.vmovupd_store(MemBase::Reg(RSP), 32, 1);

        // 3-step Cody-Waite reduction
        self.a.vbroadcastsd_rip(2, Target::Rdata(self.rt.c_pio2_1));
        self.a.vfnmadd213_rr(2, 1, 0, true); // x - qf * pio2_1
        self.a.vbroadcastsd_rip(3, Target::Rdata(self.rt.c_pio2_2));
        self.a.vfnmadd231_rr(2, 1, 3, true);
        self.a.vbroadcastsd_rip(3, Target::Rdata(self.rt.c_pio2_3));
        self.a.vfnmadd231_rr(2, 1, 3, true); // r
        self.a.vmovupd_store(MemBase::Reg(RSP), 64, 2);

        self.a.vbin_rr(0x59, 3, 2, 2, true); // r2

        // sin(r) in ymm4 -> save to [rsp+96]
        let sin_coeffs = [
            -1.0 / 1307674368000.0,
            1.0 / 6227020800.0,
            -1.0 / 39916800.0,
            1.0 / 362880.0,
            -1.0 / 5040.0,
            1.0 / 120.0,
            -1.0 / 6.0,
        ];
        let sc0 = self.a.intern_f64(sin_coeffs[0]);
        self.a.vbroadcastsd_rip(4, Target::Rdata(sc0));
        for &c in &sin_coeffs[1..] {
            let off = self.a.intern_f64(c);
            self.a.vbroadcastsd_rip(5, Target::Rdata(off));
            self.a.vfma213_rr(FmaOp::Fmadd, 4, 3, 5, true);
        }
        self.a.vbin_rr(0x59, 5, 2, 3, true); // r * r2
        self.a.vfma213_rr(FmaOp::Fmadd, 4, 5, 2, true); // sin_r
        self.a.vmovupd_store(MemBase::Reg(RSP), 96, 4);

        // cos(r) in ymm5
        let cos_coeffs = [
            1.0 / 20922789888000.0,
            -1.0 / 87178291200.0,
            1.0 / 479001600.0,
            -1.0 / 3628800.0,
            1.0 / 40320.0,
            -1.0 / 720.0,
            1.0 / 24.0,
        ];
        let cc0 = self.a.intern_f64(cos_coeffs[0]);
        self.a.vbroadcastsd_rip(5, Target::Rdata(cc0));
        for &c in &cos_coeffs[1..] {
            let off = self.a.intern_f64(c);
            self.a.vbroadcastsd_rip(4, Target::Rdata(off));
            self.a.vfma213_rr(FmaOp::Fmadd, 5, 3, 4, true);
        }
        self.a.vbin_rr(0x59, 2, 3, 3, true); // r2 * r2
        self.a.vbroadcastsd_rip(4, Target::Rdata(self.rt.c_n_half));
        self.a.vbroadcastsd_rip(1, Target::Rdata(self.rt.one));
        self.a.vfma213_rr(FmaOp::Fmadd, 3, 4, 1, true); // 1 - 0.5*r2
        self.a.vfma213_rr(FmaOp::Fmadd, 5, 2, 3, true); // cos_r in ymm5

        self.a.vmovupd_load(4, MemBase::Reg(RSP), 96); // sin_r in ymm4
        self.a.vmovupd_load(1, MemBase::Reg(RSP), 32); // qf
        self.a.vbroadcastsd_rip(3, Target::Rdata(self.rt.c_magic_i52));
        self.a.vbin_rr(0x58, 2, 1, 3, true); // q_bits
        self.a.vpsllq(0, 2, 63, true); // q_odd_mask

        let lbl_is_cos = self.a.new_label();
        let lbl_sign_done = self.a.new_label();
        self.a.test_r32(RAX, RAX);
        self.a.jcc(Cc::Ne, lbl_is_cos);

        // sin: blend(sin_r, cos_r, q_odd), negate if q & 2
        self.a.vblendvpd(4, 4, 5, 0);
        self.a.vpsllq(2, 2, 62, true);
        self.a.vbroadcastsd_rip(3, Target::Rdata(self.rt.neg_mask));
        self.a.vpand(2, 2, 3, true);
        self.a.vxorpd_rr(3, 4, 2, true);
        self.a.jmp(lbl_sign_done);

        // cos: blend(cos_r, sin_r, q_odd), negate if (q + 1) & 2
        self.a.bind(lbl_is_cos);
        self.a.vblendvpd(4, 5, 4, 0);
        self.a.vbroadcastsd_rip(2, Target::Rdata(self.rt.one));
        self.a.vbin_rr(0x58, 1, 1, 2, true); // qf + 1.0
        self.a.vbin_rr(0x58, 2, 1, 3, true); // (q + 1)_bits
        self.a.vpsllq(2, 2, 62, true);
        self.a.vbroadcastsd_rip(3, Target::Rdata(self.rt.neg_mask));
        self.a.vpand(2, 2, 3, true);
        self.a.vxorpd_rr(3, 4, 2, true);

        self.a.bind(lbl_sign_done);
        // NaN / +-Inf -> qNaN
        self.a.vmovupd_load(0, MemBase::Reg(RSP), 0);
        self.a.vbroadcastsd_rip(1, Target::Rdata(self.rt.abs_mask));
        self.a.vandpd_rr(1, 0, 1, true);
        self.a.vbroadcastsd_rip(2, Target::Rdata(self.rt.c_pinf));
        self.a.vcmppd(1, 1, 2, 21); // NLT_UQ: true if >= +Inf or NaN
        self.a.vbroadcastsd_rip(2, Target::Rdata(self.rt.c_qnan));
        self.a.vblendvpd(0, 3, 2, 1);

        self.a.mov_rr(RSP, RBP);
        self.a.pop(RBP);
        self.a.ret();
    }

    pub(super) fn emit_v4_math_helpers(&mut self) {
        // 1. __rt_tanh_ymm(ymm0) -> ymm0 (4x f64, < 1e-14 error, preserves GPRs & xmm6..15)
        self.a.bind(self.rt.tanh_ymm);
        self.a.push(RBP);
        self.a.mov_rr(RBP, RSP);
        self.a.and_ri(RSP, -32);
        self.a.sub_ri(RSP, 128);
        self.a.vmovupd_store(MemBase::Reg(RSP), 0, 0);
        self.a.vbroadcastsd_rip(1, Target::Rdata(self.rt.abs_mask));
        self.a.vandpd_rr(1, 0, 1, true);
        self.a.vmovupd_store(MemBase::Reg(RSP), 32, 1);

        // Medium regime: (1 - exp(-2*|x|)) / (1 + exp(-2*|x|)) * sign(x)
        self.a.vbroadcastsd_rip(2, Target::Rdata(self.rt.c_n2));
        self.a.vbin_rr(0x59, 0, 1, 2, true);
        self.a.call_lbl(self.rt.exp_ymm);
        self.a.vbroadcastsd_rip(1, Target::Rdata(self.rt.one));
        self.a.vbin_rr(0x5C, 2, 1, 0, true);
        self.a.vbin_rr(0x58, 3, 1, 0, true);
        self.a.vbin_rr(0x5E, 0, 2, 3, true);
        self.a.vmovupd_load(1, MemBase::Reg(RSP), 0);
        self.a.vbroadcastsd_rip(2, Target::Rdata(self.rt.neg_mask));
        self.a.vpand(1, 1, 2, true);
        self.a.vxorpd_rr(0, 0, 1, true);

        // Large regime: |x| >= 20.0 -> copysign(1.0, x)
        self.a.vbroadcastsd_rip(2, Target::Rdata(self.rt.one));
        self.a.vpor(2, 2, 1, true);
        self.a.vmovupd_load(3, MemBase::Reg(RSP), 32);
        self.a.vbroadcastsd_rip(4, Target::Rdata(self.rt.c_20));
        self.a.vcmppd(4, 3, 4, 13); // GE_OQ
        self.a.vblendvpd(0, 0, 2, 4);
        self.a.vmovupd_store(MemBase::Reg(RSP), 64, 0);

        // Small regime: |x| < 0.125 -> Taylor poly with zero cancellation
        self.a.vmovupd_load(0, MemBase::Reg(RSP), 0);
        self.a.vbin_rr(0x59, 1, 0, 0, true); // r2
        let tanh_c64 = [
            -929569.0 / 638512875.0,
            21844.0 / 6081075.0,
            -1382.0 / 155925.0,
            62.0 / 2835.0,
            -17.0 / 315.0,
            2.0 / 15.0,
            -1.0 / 3.0,
        ];
        let tc0 = self.a.intern_f64(tanh_c64[0]);
        self.a.vbroadcastsd_rip(2, Target::Rdata(tc0));
        for &c in &tanh_c64[1..] {
            let off = self.a.intern_f64(c);
            self.a.vbroadcastsd_rip(3, Target::Rdata(off));
            self.a.vfma213_rr(FmaOp::Fmadd, 2, 1, 3, true);
        }
        self.a.vbin_rr(0x59, 3, 1, 0, true); // r2 * x
        self.a.vfma213_rr(FmaOp::Fmadd, 2, 3, 0, true);
        self.a.vmovupd_load(3, MemBase::Reg(RSP), 32);
        self.a.vbroadcastsd_rip(4, Target::Rdata(self.rt.c_0125));
        self.a.vcmppd(4, 3, 4, 1); // LT_OS
        self.a.vmovupd_load(0, MemBase::Reg(RSP), 64);
        self.a.vblendvpd(0, 0, 2, 4);

        // NaN pass-through
        self.a.vmovupd_load(1, MemBase::Reg(RSP), 0);
        self.a.vcmppd(2, 1, 1, 3);
        self.a.vblendvpd(0, 0, 1, 2);
        self.a.mov_rr(RSP, RBP);
        self.a.pop(RBP);
        self.a.ret();

        // 2. __rt_tanh_ymm_f32(ymm0) -> ymm0 (8x f32, preserves GPRs & xmm6..15)
        self.a.bind(self.rt.tanh_ymm_f32);
        self.a.push(RBP);
        self.a.mov_rr(RBP, RSP);
        self.a.and_ri(RSP, -32);
        self.a.sub_ri(RSP, 128);
        self.a.vmovups_store(MemBase::Reg(RSP), 0, 0);
        self.a
            .vbroadcastss_rip(1, Target::Rdata(self.rt.abs_mask_f32));
        self.a.vandps_rr(1, 0, 1, true);
        self.a.vmovups_store(MemBase::Reg(RSP), 32, 1);

        self.a.vbroadcastss_rip(2, Target::Rdata(self.rt.f32_n2));
        self.a.vbinps_rr(0x59, 0, 1, 2, true);
        self.a.call_lbl(self.rt.exp_ymm_f32);
        self.a.vbroadcastss_rip(1, Target::Rdata(self.rt.f32_one));
        self.a.vbinps_rr(0x5C, 2, 1, 0, true);
        self.a.vbinps_rr(0x58, 3, 1, 0, true);
        self.a.vbinps_rr(0x5E, 0, 2, 3, true);
        self.a.vmovups_load(1, MemBase::Reg(RSP), 0);
        self.a
            .vbroadcastss_rip(2, Target::Rdata(self.rt.neg_mask_f32));
        self.a.vpand(1, 1, 2, true);
        self.a.vxorps_rr(0, 0, 1, true);

        self.a.vbroadcastss_rip(2, Target::Rdata(self.rt.f32_one));
        self.a.vpor(2, 2, 1, true);
        self.a.vmovups_load(3, MemBase::Reg(RSP), 32);
        self.a.vbroadcastss_rip(4, Target::Rdata(self.rt.f32_10));
        self.a.vcmpps(4, 3, 4, 13);
        self.a.vblendvps(0, 0, 2, 4);
        self.a.vmovups_store(MemBase::Reg(RSP), 64, 0);

        self.a.vmovups_load(0, MemBase::Reg(RSP), 0);
        self.a.vbinps_rr(0x59, 1, 0, 0, true);
        let tanh_c32: [f32; 4] = [62.0 / 2835.0, -17.0 / 315.0, 2.0 / 15.0, -1.0 / 3.0];
        let tc32_0 = self.a.intern_f32(tanh_c32[0]);
        self.a.vbroadcastss_rip(2, Target::Rdata(tc32_0));
        for &c in &tanh_c32[1..] {
            let off = self.a.intern_f32(c);
            self.a.vbroadcastss_rip(3, Target::Rdata(off));
            self.a.vfma213ps_rr(FmaOp::Fmadd, 2, 1, 3, true);
        }
        self.a.vbinps_rr(0x59, 3, 1, 0, true);
        self.a.vfma213ps_rr(FmaOp::Fmadd, 2, 3, 0, true);
        self.a.vmovups_load(3, MemBase::Reg(RSP), 32);
        self.a.vbroadcastss_rip(4, Target::Rdata(self.rt.f32_0125));
        self.a.vcmpps(4, 3, 4, 1);
        self.a.vmovups_load(0, MemBase::Reg(RSP), 64);
        self.a.vblendvps(0, 0, 2, 4);

        self.a.vmovups_load(1, MemBase::Reg(RSP), 0);
        self.a.vcmpps(2, 1, 1, 3);
        self.a.vblendvps(0, 0, 1, 2);
        self.a.mov_rr(RSP, RBP);
        self.a.pop(RBP);
        self.a.ret();

        // 3. __rt_pow_ymm(ymm0=a, ymm1=b) -> ymm0 (4x f64, preserves GPRs & xmm6..15)
        self.a.bind(self.rt.pow_ymm);
        self.a.push(RBP);
        self.a.mov_rr(RBP, RSP);
        self.a.and_ri(RSP, -32);
        self.a.sub_ri(RSP, 128);
        self.a.vmovupd_store(MemBase::Reg(RSP), 0, 0);
        self.a.vmovupd_store(MemBase::Reg(RSP), 32, 1);

        self.a.vbroadcastsd_rip(2, Target::Rdata(self.rt.abs_mask));
        self.a.vandpd_rr(0, 0, 2, true);
        self.a.call_lbl(self.rt.log_ymm);
        self.a.vmovupd_load(1, MemBase::Reg(RSP), 32);
        self.a.vbin_rr(0x59, 0, 0, 1, true);
        self.a.call_lbl(self.rt.exp_ymm);
        self.a.vmovupd_store(MemBase::Reg(RSP), 64, 0);

        // If a < 0: integer exponent flips sign when odd; finite a < 0 & non-int -> qNaN.
        self.a.vmovupd_load(1, MemBase::Reg(RSP), 32); // b
        self.a.vroundpd(2, 1, 0x0B); // trunc(b)
        self.a.vcmppd(4, 1, 2, 0); // is_int = (b == trunc(b))
        self.a.vbroadcastsd_rip(2, Target::Rdata(self.rt.c_half));
        self.a.vbin_rr(0x59, 2, 1, 2, true);
        self.a.vroundpd(2, 2, 0x0B);
        self.a.vbroadcastsd_rip(3, Target::Rdata(self.rt.c_2));
        self.a.vbin_rr(0x59, 2, 2, 3, true);
        self.a.vcmppd(2, 1, 2, 12); // is_odd = (b != 2*trunc(b/2))

        self.a.vandpd_rr(2, 2, 4, true); // is_odd_int = is_odd & is_int
        self.a.vmovupd_store(MemBase::Reg(RSP), 96, 2);
        self.a.vmovupd_load(1, MemBase::Reg(RSP), 0); // a
        self.a.vxorpd_rr(3, 3, 3, true);
        self.a.vcmppd(3, 1, 3, 1); // a < 0
        self.a.vandpd_rr(2, 2, 3, true); // (a < 0) & is_odd_int
        self.a.vbroadcastsd_rip(0, Target::Rdata(self.rt.neg_mask));
        self.a.vandpd_rr(0, 0, 2, true);
        self.a.vmovupd_load(5, MemBase::Reg(RSP), 64); // mag
        self.a.vxorpd_rr(5, 5, 0, true);

        // finite(a) && (a < 0) && !is_int -> qNaN
        self.a.vbroadcastsd_rip(0, Target::Rdata(self.rt.c_ninf));
        self.a.vcmppd(0, 1, 0, 14); // a > -Inf
        self.a.vandpd_rr(3, 3, 0, true); // finite a < 0
        self.a.vmovupd_load(2, MemBase::Reg(RSP), 32); // b
        self.a.vroundpd(0, 2, 0x0B);
        self.a.vcmppd(4, 2, 0, 4); // b != trunc(b) (NEQ_UQ)
        self.a.vandpd_rr(4, 4, 3, true);
        self.a.vbroadcastsd_rip(0, Target::Rdata(self.rt.c_qnan));
        self.a.vblendvpd(5, 5, 0, 4);

        // a == 0: b > 0 -> +-0.0, b < 0 -> +-Inf (negative if signbit(a) && is_odd_int)
        self.a.vxorpd_rr(0, 0, 0, true);
        self.a.vcmppd(3, 1, 0, 0); // a == 0
        self.a.vcmppd(4, 2, 0, 14); // b > 0
        self.a.vandpd_rr(4, 4, 3, true);
        self.a.vblendvpd(5, 5, 0, 4);
        self.a.vcmppd(4, 2, 0, 1); // b < 0
        self.a.vandpd_rr(4, 4, 3, true);
        self.a.vbroadcastsd_rip(0, Target::Rdata(self.rt.c_pinf));
        self.a.vblendvpd(5, 5, 0, 4);
        self.a.vbroadcastsd_rip(0, Target::Rdata(self.rt.neg_mask));
        self.a.vandpd_rr(0, 1, 0, true); // signbit(a)
        self.a.vmovupd_load(4, MemBase::Reg(RSP), 96); // is_odd_int
        self.a.vandpd_rr(0, 0, 4, true);
        self.a.vandpd_rr(0, 0, 3, true); // (a == 0) & signbit(a) & is_odd_int
        self.a.vxorpd_rr(5, 5, 0, true);

        // NaN propagation, then |a| == 1.0 && |b| == +Inf -> 1.0, a == +1.0 -> 1.0, b == 0.0 -> 1.0
        self.a.vcmppd(3, 1, 1, 3);
        self.a.vcmppd(4, 2, 2, 3);
        self.a.vpor(3, 3, 4, true);
        self.a.vbroadcastsd_rip(0, Target::Rdata(self.rt.c_qnan));
        self.a.vblendvpd(5, 5, 0, 3);

        self.a.vbroadcastsd_rip(0, Target::Rdata(self.rt.abs_mask));
        self.a.vandpd_rr(3, 1, 0, true); // |a|
        self.a.vandpd_rr(4, 2, 0, true); // |b|
        self.a.vbroadcastsd_rip(0, Target::Rdata(self.rt.one));
        self.a.vcmppd(3, 3, 0, 0); // |a| == 1.0
        self.a.vbroadcastsd_rip(0, Target::Rdata(self.rt.c_pinf));
        self.a.vcmppd(4, 4, 0, 0); // |b| == +Inf
        self.a.vandpd_rr(3, 3, 4, true);
        self.a.vbroadcastsd_rip(0, Target::Rdata(self.rt.one));
        self.a.vblendvpd(5, 5, 0, 3);

        self.a.vcmppd(3, 1, 0, 0); // a == 1.0
        self.a.vblendvpd(5, 5, 0, 3);
        self.a.vxorpd_rr(4, 4, 4, true);
        self.a.vcmppd(3, 2, 4, 0); // b == 0.0
        self.a.vblendvpd(0, 5, 0, 3);
        self.a.mov_rr(RSP, RBP);
        self.a.pop(RBP);
        self.a.ret();

        // 4. __rt_pow_ymm_f32(ymm0=a, ymm1=b) -> ymm0 (8x f32)
        self.a.bind(self.rt.pow_ymm_f32);
        self.a.push(RBP);
        self.a.mov_rr(RBP, RSP);
        self.a.and_ri(RSP, -32);
        self.a.sub_ri(RSP, 128);
        self.a.vmovups_store(MemBase::Reg(RSP), 0, 0);
        self.a.vmovups_store(MemBase::Reg(RSP), 32, 1);

        self.a
            .vbroadcastss_rip(2, Target::Rdata(self.rt.abs_mask_f32));
        self.a.vandps_rr(0, 0, 2, true);
        self.a.call_lbl(self.rt.log_ymm_f32);
        self.a.vmovups_load(1, MemBase::Reg(RSP), 32);
        self.a.vbinps_rr(0x59, 0, 0, 1, true);
        self.a.call_lbl(self.rt.exp_ymm_f32);
        self.a.vmovups_store(MemBase::Reg(RSP), 64, 0);

        self.a.vmovups_load(1, MemBase::Reg(RSP), 32);
        self.a.vroundps(2, 1, 0x0B);
        self.a.vcmpps(4, 1, 2, 0);
        self.a.vbroadcastss_rip(2, Target::Rdata(self.rt.f32_half));
        self.a.vbinps_rr(0x59, 2, 1, 2, true);
        self.a.vroundps(2, 2, 0x0B);
        self.a.vbroadcastss_rip(3, Target::Rdata(self.rt.f32_two));
        self.a.vbinps_rr(0x59, 2, 2, 3, true);
        self.a.vcmpps(2, 1, 2, 12);

        self.a.vandps_rr(2, 2, 4, true);
        self.a.vmovups_store(MemBase::Reg(RSP), 96, 2);
        self.a.vmovups_load(1, MemBase::Reg(RSP), 0);
        self.a.vxorps_rr(3, 3, 3, true);
        self.a.vcmpps(3, 1, 3, 1);
        self.a.vandps_rr(2, 2, 3, true);
        self.a
            .vbroadcastss_rip(0, Target::Rdata(self.rt.neg_mask_f32));
        self.a.vandps_rr(0, 0, 2, true);
        self.a.vmovups_load(5, MemBase::Reg(RSP), 64);
        self.a.vxorps_rr(5, 5, 0, true);

        self.a.vbroadcastss_rip(0, Target::Rdata(self.rt.f32_ninf));
        self.a.vcmpps(0, 1, 0, 14);
        self.a.vandps_rr(3, 3, 0, true);
        self.a.vmovups_load(2, MemBase::Reg(RSP), 32);
        self.a.vroundps(0, 2, 0x0B);
        self.a.vcmpps(4, 2, 0, 4);
        self.a.vandps_rr(4, 4, 3, true);
        self.a.vbroadcastss_rip(0, Target::Rdata(self.rt.f32_qnan));
        self.a.vblendvps(5, 5, 0, 4);

        self.a.vxorps_rr(0, 0, 0, true);
        self.a.vcmpps(3, 1, 0, 0);
        self.a.vcmpps(4, 2, 0, 14);
        self.a.vandps_rr(4, 4, 3, true);
        self.a.vblendvps(5, 5, 0, 4);
        self.a.vcmpps(4, 2, 0, 1);
        self.a.vandps_rr(4, 4, 3, true);
        self.a.vbroadcastss_rip(0, Target::Rdata(self.rt.f32_pinf));
        self.a.vblendvps(5, 5, 0, 4);
        self.a
            .vbroadcastss_rip(0, Target::Rdata(self.rt.neg_mask_f32));
        self.a.vandps_rr(0, 1, 0, true);
        self.a.vmovups_load(4, MemBase::Reg(RSP), 96);
        self.a.vandps_rr(0, 0, 4, true);
        self.a.vandps_rr(0, 0, 3, true);
        self.a.vxorps_rr(5, 5, 0, true);

        self.a.vcmpps(3, 1, 1, 3);
        self.a.vcmpps(4, 2, 2, 3);
        self.a.vpor(3, 3, 4, true);
        self.a.vbroadcastss_rip(0, Target::Rdata(self.rt.f32_qnan));
        self.a.vblendvps(5, 5, 0, 3);

        self.a
            .vbroadcastss_rip(0, Target::Rdata(self.rt.abs_mask_f32));
        self.a.vandps_rr(3, 1, 0, true);
        self.a.vandps_rr(4, 2, 0, true);
        self.a.vbroadcastss_rip(0, Target::Rdata(self.rt.f32_one));
        self.a.vcmpps(3, 3, 0, 0);
        self.a.vbroadcastss_rip(0, Target::Rdata(self.rt.f32_pinf));
        self.a.vcmpps(4, 4, 0, 0);
        self.a.vandps_rr(3, 3, 4, true);
        self.a.vbroadcastss_rip(0, Target::Rdata(self.rt.f32_one));
        self.a.vblendvps(5, 5, 0, 3);

        self.a.vcmpps(3, 1, 0, 0);
        self.a.vblendvps(5, 5, 0, 3);
        self.a.vxorps_rr(4, 4, 4, true);
        self.a.vcmpps(3, 2, 4, 0);
        self.a.vblendvps(0, 5, 0, 3);
        self.a.mov_rr(RSP, RBP);
        self.a.pop(RBP);
        self.a.ret();

        // 5. Exact bit-level IEEE fmod helpers (preserves all GPRs & xmm2..15)
        self.a.bind(self.rt.fmod_sd);
        self.emit_fmod_scalar_body(false);
        self.a.bind(self.rt.fmod_ss);
        self.emit_fmod_scalar_body(true);
        self.a.bind(self.rt.fmod_ymm);
        self.emit_fmod_ymm_wrapper(false);
        self.a.bind(self.rt.fmod_ymm_f32);
        self.emit_fmod_ymm_wrapper(true);
    }

    fn emit_fmod_scalar_body(&mut self, is_f32: bool) {
        for &r in &[RAX, RCX, RDX, R8, R9, R10, R11] {
            self.a.push(r);
        }
        if is_f32 {
            self.a.vmovd_r_x(RAX, 0);
            self.a.vmovd_r_x(RDX, 1);
        } else {
            self.a.vmovq_r_x(RAX, 0);
            self.a.vmovq_r_x(RDX, 1);
        }
        let exp_bits: u8 = if is_f32 { 23 } else { 52 };
        let exp_inf: i32 = if is_f32 { 0xFF } else { 0x7FF };
        let sign_bit: u64 = if is_f32 {
            0x8000_0000
        } else {
            0x8000_0000_0000_0000
        };
        let abs_m: u64 = sign_bit - 1;
        let inf_bits: u64 = if is_f32 {
            0x7F80_0000
        } else {
            0x7FF0_0000_0000_0000
        };
        let bit_m: u64 = 1u64 << exp_bits;
        let mant_m: u64 = bit_m - 1;
        let max_sub_shift: i32 = if is_f32 { 25 } else { 54 };

        self.a.mov_ri64(R10, sign_bit);
        self.a.mov_rr(R8, RAX);
        self.a.and_rr(R8, R10); // sx
        self.a.mov_ri64(R10, abs_m);
        self.a.and_rr(RAX, R10); // ax
        self.a.and_rr(RDX, R10); // ay

        self.a.mov_rr(RCX, RAX);
        self.a.shr_ri(RCX, exp_bits); // ex
        self.a.mov_rr(R9, RDX);
        self.a.shr_ri(R9, exp_bits); // ey

        let lbl_nan = self.a.new_label();
        let lbl_ret_x = self.a.new_label();
        let lbl_ret_zero = self.a.new_label();
        let lbl_write = self.a.new_label();
        let lbl_ret = self.a.new_label();

        self.a.test_rr(RDX, RDX);
        self.a.jcc(Cc::E, lbl_nan);
        self.a.cmp_ri(RCX, exp_inf);
        self.a.jcc(Cc::E, lbl_nan);
        self.a.mov_ri64(R10, inf_bits);
        self.a.cmp_rr(RDX, R10);
        self.a.jcc(Cc::A, lbl_nan);

        self.a.cmp_rr(RAX, RDX);
        self.a.jcc(Cc::B, lbl_ret_x);
        self.a.jcc(Cc::E, lbl_ret_zero);

        self.a.mov_ri64(R10, mant_m);
        self.a.mov_ri64(R11, bit_m);

        let lbl_x_norm = self.a.new_label();
        let lbl_x_sub = self.a.new_label();
        let lbl_x_ok = self.a.new_label();
        self.a.test_rr(RCX, RCX);
        self.a.jcc(Cc::Ne, lbl_x_norm);
        self.a.mov_ri32(RCX, 1);
        self.a.bind(lbl_x_sub);
        self.a.test_rr(RAX, R11);
        self.a.jcc(Cc::Ne, lbl_x_ok);
        self.a.shl_ri(RAX, 1);
        self.a.dec_r(RCX);
        self.a.jmp(lbl_x_sub);
        self.a.bind(lbl_x_norm);
        self.a.and_rr(RAX, R10);
        self.a.or_rr(RAX, R11);
        self.a.bind(lbl_x_ok);

        let lbl_y_norm = self.a.new_label();
        let lbl_y_sub = self.a.new_label();
        let lbl_y_ok = self.a.new_label();
        self.a.test_rr(R9, R9);
        self.a.jcc(Cc::Ne, lbl_y_norm);
        self.a.mov_ri32(R9, 1);
        self.a.bind(lbl_y_sub);
        self.a.test_rr(RDX, R11);
        self.a.jcc(Cc::Ne, lbl_y_ok);
        self.a.shl_ri(RDX, 1);
        self.a.dec_r(R9);
        self.a.jmp(lbl_y_sub);
        self.a.bind(lbl_y_norm);
        self.a.and_rr(RDX, R10);
        self.a.or_rr(RDX, R11);
        self.a.bind(lbl_y_ok);

        let lbl_loop = self.a.new_label();
        let lbl_loop_done = self.a.new_label();
        let lbl_no_sub = self.a.new_label();
        let lbl_after_final = self.a.new_label();
        self.a.bind(lbl_loop);
        self.a.cmp_rr(RCX, R9);
        self.a.jcc(Cc::Le, lbl_loop_done);
        self.a.cmp_rr(RAX, RDX);
        self.a.jcc(Cc::B, lbl_no_sub);
        self.a.sub_rr(RAX, RDX);
        self.a.bind(lbl_no_sub);
        self.a.shl_ri(RAX, 1);
        self.a.dec_r(RCX);
        self.a.jmp(lbl_loop);
        self.a.bind(lbl_loop_done);
        self.a.cmp_rr(RAX, RDX);
        self.a.jcc(Cc::B, lbl_after_final);
        self.a.sub_rr(RAX, RDX);
        self.a.bind(lbl_after_final);
        self.a.test_rr(RAX, RAX);
        self.a.jcc(Cc::E, lbl_ret_zero);

        let lbl_renorm = self.a.new_label();
        let lbl_renorm_done = self.a.new_label();
        let lbl_sub_out = self.a.new_label();
        self.a.bind(lbl_renorm);
        self.a.test_rr(RAX, R11);
        self.a.jcc(Cc::Ne, lbl_renorm_done);
        self.a.shl_ri(RAX, 1);
        self.a.dec_r(RCX);
        self.a.jmp(lbl_renorm);
        self.a.bind(lbl_renorm_done);
        self.a.test_rr(RCX, RCX);
        self.a.jcc(Cc::Le, lbl_sub_out);
        self.a.and_rr(RAX, R10);
        self.a.shl_ri(RCX, exp_bits);
        self.a.or_rr(RAX, RCX);
        self.a.or_rr(RAX, R8);
        self.a.jmp(lbl_write);

        self.a.bind(lbl_sub_out);
        self.a.mov_ri32(R9, 1);
        self.a.sub_rr(R9, RCX);
        self.a.cmp_ri(R9, max_sub_shift);
        self.a.jcc(Cc::Ae, lbl_ret_zero);
        self.a.mov_rr(RCX, R9);
        self.a.shr_r_cl(RAX);
        self.a.or_rr(RAX, R8);

        self.a.bind(lbl_write);
        if is_f32 {
            self.a.vmovd_x_r(0, RAX);
        } else {
            self.a.vmovq_x_r(0, RAX);
        }
        self.a.jmp(lbl_ret);

        self.a.bind(lbl_ret_zero);
        if is_f32 {
            self.a.vmovd_x_r(0, R8);
        } else {
            self.a.vmovq_x_r(0, R8);
        }
        self.a.jmp(lbl_ret);

        self.a.bind(lbl_nan);
        if is_f32 {
            self.a.vmovss_rip(0, Target::Rdata(self.rt.f32_qnan));
        } else {
            self.a.vmovsd_rip(0, Target::Rdata(self.rt.c_qnan));
        }
        self.a.bind(lbl_ret_x);
        self.a.bind(lbl_ret);
        for &r in &[R11, R10, R9, R8, RDX, RCX, RAX] {
            self.a.pop(r);
        }
        self.a.ret();
    }

    fn emit_fmod_ymm_wrapper(&mut self, is_f32: bool) {
        self.a.push(RBP);
        self.a.mov_rr(RBP, RSP);
        self.a.and_ri(RSP, -32);
        self.a.sub_ri(RSP, 64);
        let (lanes, step) = if is_f32 { (8, 4) } else { (4, 8) };
        if is_f32 {
            self.a.vmovups_store(MemBase::Reg(RSP), 0, 0);
            self.a.vmovups_store(MemBase::Reg(RSP), 32, 1);
        } else {
            self.a.vmovupd_store(MemBase::Reg(RSP), 0, 0);
            self.a.vmovupd_store(MemBase::Reg(RSP), 32, 1);
        }
        for i in 0..lanes {
            let off = (i * step) as i32;
            if is_f32 {
                self.a.vmovss_load(0, MemBase::Reg(RSP), off);
                self.a.vmovss_load(1, MemBase::Reg(RSP), 32 + off);
                self.a.call_lbl(self.rt.fmod_ss);
                self.a.vmovss_store(MemBase::Reg(RSP), off, 0);
            } else {
                self.a.vmovsd_load(0, MemBase::Reg(RSP), off);
                self.a.vmovsd_load(1, MemBase::Reg(RSP), 32 + off);
                self.a.call_lbl(self.rt.fmod_sd);
                self.a.vmovsd_store(MemBase::Reg(RSP), off, 0);
            }
        }
        if is_f32 {
            self.a.vmovups_load(0, MemBase::Reg(RSP), 0);
        } else {
            self.a.vmovupd_load(0, MemBase::Reg(RSP), 0);
        }
        self.a.mov_rr(RSP, RBP);
        self.a.pop(RBP);
        self.a.ret();
    }
}
