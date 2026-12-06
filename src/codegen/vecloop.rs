use super::*;

impl<'a> Compiler<'a> {
    // --- Offset VecPlan Dispatch (CPU ST / CPU MT / RTX 4060 CUDA) ---
    pub(super) fn emit_vec_plan(&mut self, plan: &VecPlan) {
        self.flush_xmm_map();

        // Register plan for PTX module + worker codegen.
        let vp_idx = self.vp_kernel_names.len();
        let kname_off = self.a.intern_raw(format!("k_vp_{vp_idx}\0").as_bytes());
        self.vp_kernel_names.push(kname_off);
        let worker_lbl = self.a.new_label();

        let has_trig = plan_has_trig(plan);
        let depth = plan_max_depth(plan);
        let is_reduce = matches!(plan.kind, VecLoopKind::ReduceSum { .. });
        let base_reg: u8 = if is_reduce { 4 } else { 0 };
        let cached_scalars =
            if !has_trig && plan.scalars.len() <= 4 && (base_reg as usize + depth + 2) <= 10 {
                plan.scalars.len()
            } else {
                0
            };

        self.deferred_vp.push(DeferredVecWorker {
            lbl: worker_lbl,
            plan: plan.clone(),
            cached_scalars,
            has_trig,
        });

        let stores = plan_stores(plan);
        let n_acc = plan.accesses.len();
        let n_sc = plan.scalars.len();
        // Stack layout inside current frame below vec_plan_base:
        // ctx: [0]=len, [8..8+n_acc*8]=ptrs, [scalars...], [partial[16] if ReduceSum]
        let ctx_base = self.vec_plan_base;
        let off_base = ctx_base - ((1 + n_acc + n_sc + 16) as i32) * 8;
        let kp_vals_base = off_base - ((n_acc + 1) as i32) * 8;
        let max_params = 2 + n_acc + n_sc;
        // kp_ptrs[0..n_params] grow upward for CUDA kernelParams.
        let kp_ptrs_base = kp_vals_base - ((max_params * 2 - 1) as i32) * 8;

        // 1. len = end - start; if len <= 0 -> done.
        self.eval_i64(&plan.start, 0, 0);
        self.a.mov_mr(RBP, off_base - (n_acc as i32) * 8, RAX); // temp start
        self.eval_i64(&plan.end, 0, 0);
        self.a.mov_rm(RBX, RBP, off_base - (n_acc as i32) * 8); // RBX = start
        self.a.sub_rr(RAX, RBX); // RAX = len
        let lbl_done = self.a.new_label();
        self.a.test_rr(RAX, RAX);
        self.a.jcc(Cc::Le, lbl_done);
        self.a.mov_mr(RBP, ctx_base, RAX); // ctx[0] = len
        self.a.mov_rr(RBX, RAX); // RBX = len

        // 2. Compute eff_off = start + base for each access & hoisted bounds check.
        for (i, acc) in plan.accesses.iter().enumerate() {
            if let Some(b) = &acc.base {
                self.eval_i64(b, 0, 0); // RAX = base
                self.a.add_rm_safe(RAX, RBP, off_base - (n_acc as i32) * 8);
            } else {
                self.a.mov_rm(RAX, RBP, off_base - (n_acc as i32) * 8);
            }
            // RAX = eff_off; check 0 <= eff_off <= vec.len and len <= vec.len - eff_off
            self.a.test_rr(RAX, RAX);
            self.a.jcc(Cc::S, self.rt.abort);
            self.a.mov_rm(RCX, RBP, self.slot_off(acc.vec));
            self.a.mov_rm(RDX, RCX, VEC_LEN); // vec.len
            self.a.cmp_rr(RAX, RDX);
            self.a.jcc(Cc::A, self.rt.abort);
            self.a.sub_rr(RDX, RAX);
            self.a.cmp_rr(RBX, RDX);
            self.a.jcc(Cc::A, self.rt.abort);
            self.a.mov_mr(RBP, off_base - (i as i32) * 8, RAX);
        }

        // 3. Evaluate loop-invariant scalars into ctx[1 + n_acc ..].
        for (i, sc) in plan.scalars.iter().enumerate() {
            self.eval_num(sc, 0, 0);
            self.a
                .vmovsd_store(MemBase::Reg(RBP), ctx_base - ((1 + n_acc + i) as i32) * 8, 0);
        }

        // 4. Tier decision: GPU vs CPU MT vs CPU ST.
        let gpu_thresh = if has_trig { GPU_TRIG_THRESH } else { GPU_VEC_THRESH };
        let mt_thresh = if has_trig { MT_TRIG_THRESH } else { MT_VEC_THRESH };
        let pure_write: Vec<bool> = plan
            .accesses
            .iter()
            .enumerate()
            .map(|(i, acc)| stores.iter().any(|st| st.access == i) && !plan_reads_vec(plan, acc.vec))
            .collect();

        let lbl_try_gpu = self.a.new_label();
        let lbl_cpu_path = self.a.new_label();

        self.a.cmp_ri(RBX, gpu_thresh);
        self.a.jcc(Cc::Ge, lbl_try_gpu);
        // Also run on GPU if >= GPU_RESIDENT_MIN_LEN and any vector is already DEV_DIRTY / SYNCED.
        self.a.cmp_ri(RBX, GPU_RESIDENT_MIN_LEN);
        self.a.jcc(Cc::L, lbl_cpu_path);
        for acc in &plan.accesses {
            self.a.mov_rm(RCX, RBP, self.slot_off(acc.vec));
            self.a.mov_rm32(RAX, RCX, VEC_STATE);
            self.a.cmp_ri(RAX, STATE_DEV_DIRTY);
            self.a.jcc(Cc::E, lbl_try_gpu);
            self.a.cmp_ri(RAX, STATE_SYNCED);
            self.a.jcc(Cc::E, lbl_try_gpu);
        }
        self.a.jmp(lbl_cpu_path);

        // --- GPU CUDA Path ---
        self.a.bind(lbl_try_gpu);
        self.a.call_lbl(self.rt.cuda_init);
        self.a.test_rr(RAX, RAX);
        self.a.jcc(Cc::E, lbl_cpu_path);
        let elem_shift: u8 = if plan.is_f32 { 2 } else { 3 };
        self.emit_trace_1d(
            if plan.is_f32 {
                self.rt.t_gpu_fp32
            } else {
                self.rt.t_gpu_fp64
            },
            RBX,
        );

        // Ensure device buffers for all accesses (skip HtoD only for pure full-overwrite stores).
        for (i, acc) in plan.accesses.iter().enumerate() {
            self.a.mov_rm(RCX, RBP, self.slot_off(acc.vec));
            if pure_write[i] {
                let lbl_need_htod = self.a.new_label();
                let lbl_call_ensure = self.a.new_label();
                self.a.mov_rm(RAX, RBP, off_base - (i as i32) * 8);
                self.a.test_rr(RAX, RAX);
                self.a.jcc(Cc::Ne, lbl_need_htod);
                self.a.cmp_rm(RBX, RCX, VEC_LEN);
                self.a.jcc(Cc::Ne, lbl_need_htod);
                self.a.xor_r32(RDX);
                self.a.jmp(lbl_call_ensure);
                self.a.bind(lbl_need_htod);
                self.a.mov_ri32(RDX, 1);
                self.a.bind(lbl_call_ensure);
            } else {
                self.a.mov_ri32(RDX, 1);
            }
            self.a.call_lbl(self.rt.vec_ensure_dev);
            // Adjust dev_ptr + eff_off * elem_bytes into kp_vals[1 + i]
            self.a.mov_rm(RCX, RBP, self.slot_off(acc.vec));
            self.a.mov_rm(RAX, RCX, VEC_DEV_PTR);
            self.a.mov_rm(RDX, RBP, off_base - (i as i32) * 8);
            self.a.shl_ri(RDX, elem_shift);
            self.a.add_rr(RAX, RDX);
            self.a
                .mov_mr(RBP, kp_vals_base - ((1 + i) as i32) * 8, RAX);
        }
        // kp_vals[0] = len
        self.a.mov_mr(RBP, kp_vals_base, RBX);
        // kp_vals[1 + n_acc ..] = scalars
        for i in 0..n_sc {
            self.a.mov_rm(RAX, RBP, ctx_base - ((1 + n_acc + i) as i32) * 8);
            self.a
                .mov_mr(RBP, kp_vals_base - ((1 + n_acc + i) as i32) * 8, RAX);
        }
        let n_params = match &plan.kind {
            VecLoopKind::Elementwise { .. } => 1 + n_acc + n_sc,
            VecLoopKind::ReduceSum { .. } => {
                self.a.mov_r_rip(RAX, Target::Data(DATA_CUDA_SCRATCH));
                self.a
                    .mov_mr(RBP, kp_vals_base - ((1 + n_acc + n_sc) as i32) * 8, RAX);
                2 + n_acc + n_sc
            }
        };
        for p in 0..n_params {
            self.a.lea_rm(RAX, RBP, kp_vals_base - (p as i32) * 8);
            self.a.mov_mr(RBP, kp_ptrs_base + (p as i32) * 8, RAX);
        }

        // Launch grid = min(256, (len + 255) / 256), block = 256
        self.a.mov_rr(RDX, RBX);
        self.a.add_ri(RDX, 255);
        self.a.mov_ri32(RCX, 256);
        self.a.mov_rr(RAX, RDX);
        self.a.xor_r32(RDX);
        self.a.div_r(RCX); // RAX = blocks
        self.a.cmp_ri(RAX, CUDA_SCRATCH_BLOCKS as i32);
        let lbl_blk_ok = self.a.new_label();
        self.a.jcc(Cc::Be, lbl_blk_ok);
        self.a.mov_ri32(RAX, CUDA_SCRATCH_BLOCKS as u32);
        self.a.bind(lbl_blk_ok);
        self.a.mov_rr(RSI, RAX); // save grid_x in RSI

        self.a
            .mov_r_rip(RCX, Target::Data(DATA_CUDA_VP_BASE + (vp_idx as u32) * 8));
        self.a.mov_rr(RDX, RSI); // gridDimX
        self.a.mov_ri32(R8, 1); // gridDimY
        self.a.mov_ri32(R9, 256); // blockDimX
        self.a.mov_mi32(RSP, 32, 1); // blockDimY
        self.a.lea_rm(RAX, RBP, kp_ptrs_base);
        self.a.mov_mr(RSP, 40, RAX);
        self.a.call_lbl(self.rt.cuda_launch);

        for st in stores {
            self.a
                .mov_rm(RCX, RBP, self.slot_off(plan.accesses[st.access].vec));
            self.a.mov_mi32(RCX, VEC_STATE, STATE_DEV_DIRTY);
        }
        if let VecLoopKind::ReduceSum { acc, .. } = &plan.kind {
            let partial_base = ctx_base - ((1 + n_acc + n_sc) as i32) * 8;
            let _ = partial_base;
            self.a.mov_r_rip(RCX, Target::Data(DATA_CUDA_HBUF));
            self.a.mov_r_rip(RDX, Target::Data(DATA_CUDA_SCRATCH));
            self.a.mov_rr(R8, RSI);
            self.a.shl_ri(R8, 3);
            self.a.mov_r_rip(RAX, Target::Data(DATA_CUDA_API + CU_DTOH * 8));
            self.a.vzeroupper();
            self.a.call_r(RAX);
            self.a.test_r32(RAX, RAX);
            self.a.jcc(Cc::Ne, self.rt.abort);
            self.a.vmovsd_load(0, MemBase::Reg(RBP), self.slot_off(*acc));
            self.a.mov_r_rip(RDX, Target::Data(DATA_CUDA_HBUF));
            let lbl_gsum = self.a.new_label();
            self.a.bind(lbl_gsum);
            self.a.vbin_rm(0x58, 0, 0, MemBase::Reg(RDX), 0, false);
            self.a.add_ri(RDX, 8);
            self.a.dec_r(RSI);
            self.a.jcc(Cc::Ne, lbl_gsum);
            self.a.vmovsd_store(MemBase::Reg(RBP), self.slot_off(*acc), 0);
        }
        self.a.jmp(lbl_done);

        // --- CPU Path (ST / MT) ---
        self.a.bind(lbl_cpu_path);
        for (i, acc) in plan.accesses.iter().enumerate() {
            self.a.mov_rm(RCX, RBP, self.slot_off(acc.vec));
            let lbl_sync_ok = self.a.new_label();
            self.a.cmp_mi32(RCX, VEC_STATE, STATE_DEV_DIRTY);
            self.a.jcc(Cc::Ne, lbl_sync_ok);
            if pure_write[i] {
                self.a.mov_rm(RAX, RBP, off_base - (i as i32) * 8);
                self.a.test_rr(RAX, RAX);
                let lbl_do_sync = self.a.new_label();
                self.a.jcc(Cc::Ne, lbl_do_sync);
                self.a.cmp_rm(RBX, RCX, VEC_LEN);
                self.a.jcc(Cc::E, lbl_sync_ok);
                self.a.bind(lbl_do_sync);
            }
            self.a.call_lbl(self.rt.vec_sync_host);
            self.a.bind(lbl_sync_ok);

            self.a.mov_rm(RAX, RCX, VEC_HOST_PTR);
            self.a.mov_rm(RDX, RBP, off_base - (i as i32) * 8);
            self.a.shl_ri(RDX, elem_shift);
            self.a.add_rr(RAX, RDX);
            self.a.mov_mr(RBP, ctx_base - ((1 + i) as i32) * 8, RAX);
        }

        // Dispatch CPU ST vs CPU MT
        let lbl_mt = self.a.new_label();
        let lbl_after_cpu = self.a.new_label();
        self.a.cmp_ri(RBX, mt_thresh);
        self.a.jcc(Cc::Ge, lbl_mt);

        // ST: call worker(0, 1, &ctx)
        self.emit_trace_1d(
            if plan.is_f32 {
                self.rt.t_st_fp32
            } else {
                self.rt.t_st_fp64
            },
            RBX,
        );
        self.a.xor_r32(RCX);
        self.a.mov_ri32(RDX, 1);
        self.a.lea_rm(R8, RBP, ctx_base);
        self.a.call_lbl(worker_lbl);
        if let VecLoopKind::ReduceSum { acc, .. } = &plan.kind {
            let p_off = ctx_base - ((1 + n_acc + n_sc) as i32) * 8;
            self.a.vmovsd_load(0, MemBase::Reg(RBP), self.slot_off(*acc));
            self.a.vbin_rm(0x58, 0, 0, MemBase::Reg(RBP), p_off, false);
            self.a.vmovsd_store(MemBase::Reg(RBP), self.slot_off(*acc), 0);
        }
        self.a.jmp(lbl_after_cpu);

        // MT: pool_run(worker_lbl, &ctx)
        self.a.bind(lbl_mt);
        self.emit_trace_1d(
            if plan.is_f32 {
                self.rt.t_mt_fp32
            } else {
                self.rt.t_mt_fp64
            },
            RBX,
        );
        self.a.lea_lbl(RCX, worker_lbl);
        self.a.lea_rm(RDX, RBP, ctx_base);
        self.a.call_lbl(self.rt.pool_run);
        if let VecLoopKind::ReduceSum { acc, .. } = &plan.kind {
            let p_off = ctx_base - ((1 + n_acc + n_sc) as i32) * 8;
            self.a.vmovsd_load(0, MemBase::Reg(RBP), self.slot_off(*acc));
            self.a.mov_r_rip(RCX, Target::Data(DATA_POOL_N));
            self.a.lea_rm(RDX, RBP, p_off);
            let lbl_sum_p = self.a.new_label();
            self.a.bind(lbl_sum_p);
            self.a.vbin_rm(0x58, 0, 0, MemBase::Reg(RDX), 0, false);
            self.a.sub_ri(RDX, 8);
            self.a.dec_r(RCX);
            self.a.jcc(Cc::Ne, lbl_sum_p);
            self.a.vmovsd_store(MemBase::Reg(RBP), self.slot_off(*acc), 0);
        }

        self.a.bind(lbl_after_cpu);
        for st in stores {
            // If stored vec was SYNCED or DEV_DIRTY, mark HOST_DIRTY (3).
            self.a
                .mov_rm(RCX, RBP, self.slot_off(plan.accesses[st.access].vec));
            let lbl_keep = self.a.new_label();
            self.a.mov_rm32(RAX, RCX, VEC_STATE);
            self.a.test_rr(RAX, RAX);
            self.a.jcc(Cc::E, lbl_keep);
            self.a.mov_mi32(RCX, VEC_STATE, STATE_HOST_DIRTY);
            self.a.bind(lbl_keep);
        }

        self.a.bind(lbl_done);
        self.reload_xmm_map();
    }

    pub(super) fn emit_vec_worker(&mut self, w: DeferredVecWorker) {
        self.a.bind(w.lbl);
        // Win64 entry: rcx = worker_id, rdx = n_threads, r8 = ctx_ptr (grows downward!)
        self.a.push(RBX);
        self.a.push(RSI);
        self.a.push(RDI);
        self.a.push(R12);
        self.a.push(R13);
        self.a.push(R14);
        self.a.push(R15);

        let n_acc = w.plan.accesses.len();
        let n_sc = w.plan.scalars.len();
        let n_temps = w.plan.temps.len();
        let depth = plan_max_depth(&w.plan);
        let extra_vec_slots = n_acc.saturating_sub(6);
        let spill_slots = depth * 2 + 28 + n_temps;
        let sub_bytes = (((extra_vec_slots + n_sc + 4) * 8 + spill_slots * 32 + 128 + 15) & !15) + 8;
        self.a.push(RBP);
        self.a.mov_rr(RBP, RSP);
        self.a.sub_ri(RSP, sub_bytes as i32);

        self.a.mov_rr(R14, RCX); // worker_id
        self.a.mov_rr(R15, RDX); // n_threads
        self.a.mov_rr(R12, R8); // ctx_ptr
        self.a.mov_rm(R13, R12, 0); // total_len

        self.a.mov_rr(RAX, R14);
        self.a.mul_r(R13);
        self.a.div_r(R15);
        self.a.mov_rr(RBX, RAX); // start_i

        self.a.lea_rm(RAX, R14, 1);
        self.a.mul_r(R13);
        self.a.div_r(R15);
        self.a.sub_rr(RAX, RBX); // my_len
        self.a.mov_rr(RCX, RAX);

        let lbl_empty = self.a.new_label();
        self.a.test_rr(RCX, RCX);
        self.a.jcc(Cc::Le, lbl_empty);

        let is_f32 = w.plan.is_f32;
        let elem_shift: u8 = if is_f32 { 2 } else { 3 };
        let elem_bytes: i32 = if is_f32 { 4 } else { 8 };
        let lane_w: i32 = if is_f32 { 8 } else { 4 };
        let unroll_w: i32 = lane_w * 4;

        let scalar_base = -(64 + 8);
        let extra_vec_base = scalar_base - (n_sc as i32) * 8;
        let temp_base = extra_vec_base - (extra_vec_slots as i32) * 8 - 32;
        let spill_ymm_base = temp_base - (n_temps as i32) * 32;

        for i in 0..n_sc {
            self.a
                .vmovsd_load(0, MemBase::Reg(R12), -((1 + n_acc + i) as i32) * 8);
            if is_f32 {
                self.a.vcvtsd2ss(0, 0);
                self.a
                    .vmovss_store(MemBase::Reg(RBP), scalar_base - (i as i32) * 8, 0);
            } else {
                self.a
                    .vmovsd_store(MemBase::Reg(RBP), scalar_base - (i as i32) * 8, 0);
            }
        }
        if w.cached_scalars > 0 {
            for i in 0..w.cached_scalars {
                if is_f32 {
                    self.a
                        .vbroadcastss_m(12 + i as u8, RBP, scalar_base - (i as i32) * 8);
                } else {
                    self.a
                        .vbroadcastsd_m(12 + i as u8, RBP, scalar_base - (i as i32) * 8);
                }
            }
        }
        let reg_limit: u8 = if w.cached_scalars > 0 { 12 } else { 16 };

        self.a.shl_ri(RBX, elem_shift);
        for i in 0..n_acc {
            self.a.mov_rm(RAX, R12, -((1 + i) as i32) * 8);
            self.a.add_rr(RAX, RBX);
            if i < VEC_PTR_REGS.len() {
                self.a.mov_rr(VEC_PTR_REGS[i], RAX);
            } else {
                self.a
                    .mov_mr(RBP, extra_vec_base - ((i - 6) as i32) * 8, RAX);
            }
        }

        let lbl_tail4 = self.a.new_label();
        let lbl_tail1 = self.a.new_label();
        let lbl_done = self.a.new_label();
        let is_reduce = matches!(w.plan.kind, VecLoopKind::ReduceSum { .. });
        let base_reg: u8 = if is_reduce { 4 } else { 0 };

        if is_reduce {
            self.a.vxorpd_rr(0, 0, 0, true);
            self.a.vxorpd_rr(1, 1, 1, true);
            self.a.vxorpd_rr(2, 2, 2, true);
            self.a.vxorpd_rr(3, 3, 3, true);
        }

        self.a.cmp_ri(RCX, unroll_w);
        self.a.jcc(Cc::B, lbl_tail4);
        let lbl_l16 = self.a.new_label();
        self.a.bind(lbl_l16);
        for k in 0..4u8 {
            self.emit_vec_body_step(
                &w,
                is_f32,
                true,
                (k as i32) * 32,
                if is_reduce { k } else { 0 },
                base_reg,
                reg_limit,
                scalar_base,
                extra_vec_base,
                temp_base,
                spill_ymm_base,
            );
        }
        self.step_vec_ptrs(n_acc, 128, extra_vec_base);
        self.a.sub_ri(RCX, unroll_w);
        self.a.cmp_ri(RCX, unroll_w);
        self.a.jcc(Cc::Ae, lbl_l16);

        self.a.bind(lbl_tail4);
        let lbl_mid = if is_reduce {
            self.a.new_label()
        } else {
            lbl_tail1
        };
        self.a.cmp_ri(RCX, lane_w);
        self.a.jcc(Cc::B, lbl_mid);
        let lbl_l4 = self.a.new_label();
        self.a.bind(lbl_l4);
        self.emit_vec_body_step(
            &w,
            is_f32,
            true,
            0,
            0,
            base_reg,
            reg_limit,
            scalar_base,
            extra_vec_base,
            temp_base,
            spill_ymm_base,
        );
        self.step_vec_ptrs(n_acc, 32, extra_vec_base);
        self.a.sub_ri(RCX, lane_w);
        self.a.cmp_ri(RCX, lane_w);
        self.a.jcc(Cc::Ae, lbl_l4);

        if is_reduce {
            self.a.bind(lbl_mid);
            if is_f32 {
                self.a.hsum_ymm0_to_3_f32();
            } else {
                self.a.hsum_ymm0_to_3();
            }
        }

        self.a.bind(lbl_tail1);
        self.a.test_rr(RCX, RCX);
        let lbl_end_loop = if is_reduce {
            self.a.new_label()
        } else {
            lbl_done
        };
        self.a.jcc(Cc::E, lbl_end_loop);
        let lbl_l1 = self.a.new_label();
        self.a.bind(lbl_l1);
        self.emit_vec_body_step(
            &w,
            is_f32,
            false,
            0,
            0,
            base_reg,
            reg_limit,
            scalar_base,
            extra_vec_base,
            temp_base,
            spill_ymm_base,
        );
        self.step_vec_ptrs(n_acc, elem_bytes, extra_vec_base);
        self.a.dec_r(RCX);
        self.a.jcc(Cc::Ne, lbl_l1);

        if is_reduce {
            self.a.bind(lbl_end_loop);
            let p_off = -((1 + n_acc + n_sc) as i32) * 8;
            self.a.mov_rr(RAX, R14);
            self.a.shl_ri(RAX, 3);
            self.a.mov_rr(RDX, R12);
            self.a.sub_rr(RDX, RAX);
            self.a.vmovsd_store(MemBase::Reg(RDX), p_off, 0);
            self.a.jmp(lbl_done);

            self.a.bind(lbl_empty);
            self.a.mov_rr(RAX, R14);
            self.a.shl_ri(RAX, 3);
            self.a.mov_rr(RDX, R12);
            self.a.sub_rr(RDX, RAX);
            self.a.mov_mi32(RDX, p_off, 0);
        } else {
            self.a.bind(lbl_empty);
        }

        self.a.bind(lbl_done);
        self.a.vzeroupper();
        self.a.add_ri(RSP, sub_bytes as i32);
        self.a.pop(RBP);
        for &r in &[R15, R14, R13, R12, RDI, RSI, RBX] {
            self.a.pop(r);
        }
        self.a.ret();
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn emit_vec_body_step(
        &mut self,
        w: &DeferredVecWorker,
        is_f32: bool,
        l: bool,
        disp: i32,
        acc_reg: u8,
        base_reg: u8,
        reg_limit: u8,
        scalar_base: i32,
        extra_vec_base: i32,
        temp_base: i32,
        spill_ymm_base: i32,
    ) {
        for (tid, texpr) in w.plan.temps.iter().enumerate() {
            self.eval_vec_expr(
                texpr,
                is_f32,
                l,
                disp,
                base_reg,
                reg_limit,
                w.cached_scalars,
                scalar_base,
                extra_vec_base,
                temp_base,
                spill_ymm_base,
                0,
            );
            self.save_ymm(base_reg, temp_base - (tid as i32) * 32, l);
        }
        if let VecLoopKind::ReduceSum { term, .. } = &w.plan.kind {
            self.accum_vec_term(
                term,
                is_f32,
                l,
                disp,
                acc_reg,
                base_reg,
                reg_limit,
                w.cached_scalars,
                scalar_base,
                extra_vec_base,
                temp_base,
                spill_ymm_base,
                w.has_trig,
            );
        }
        for st in plan_stores(&w.plan) {
            if let VecExpr::Temp(tid) = st.expr {
                self.restore_ymm(base_reg, temp_base - (tid as i32) * 32, l);
            } else {
                self.eval_vec_expr(
                    &st.expr,
                    is_f32,
                    l,
                    disp,
                    base_reg,
                    reg_limit,
                    w.cached_scalars,
                    scalar_base,
                    extra_vec_base,
                    temp_base,
                    spill_ymm_base,
                    0,
                );
            }
            self.store_vec_elem(st.access, is_f32, l, disp, base_reg, extra_vec_base);
        }
    }

    pub(super) fn load_vec_elem(
        &mut self,
        vec_idx: usize,
        is_f32: bool,
        l: bool,
        disp: i32,
        dst_reg: u8,
        extra_vec_base: i32,
    ) {
        let base = if vec_idx < VEC_PTR_REGS.len() {
            VEC_PTR_REGS[vec_idx]
        } else {
            self.a
                .mov_rm(RAX, RBP, extra_vec_base - ((vec_idx - 6) as i32) * 8);
            RAX
        };
        if is_f32 {
            if l {
                self.a.vmovups_load(dst_reg, MemBase::Reg(base), disp);
            } else {
                self.a.vmovss_load(dst_reg, MemBase::Reg(base), disp);
            }
        } else if l {
            self.a.vmovupd_load(dst_reg, MemBase::Reg(base), disp);
        } else {
            self.a.vmovsd_load(dst_reg, MemBase::Reg(base), disp);
        }
    }

    pub(super) fn store_vec_elem(
        &mut self,
        vec_idx: usize,
        is_f32: bool,
        l: bool,
        disp: i32,
        src_reg: u8,
        extra_vec_base: i32,
    ) {
        let base = if vec_idx < VEC_PTR_REGS.len() {
            VEC_PTR_REGS[vec_idx]
        } else {
            self.a
                .mov_rm(RAX, RBP, extra_vec_base - ((vec_idx - 6) as i32) * 8);
            RAX
        };
        if is_f32 {
            if l {
                self.a.vmovups_store(MemBase::Reg(base), disp, src_reg);
            } else {
                self.a.vmovss_store(MemBase::Reg(base), disp, src_reg);
            }
        } else if l {
            self.a.vmovupd_store(MemBase::Reg(base), disp, src_reg);
        } else {
            self.a.vmovsd_store(MemBase::Reg(base), disp, src_reg);
        }
    }

    pub(super) fn step_vec_ptrs(&mut self, n_vecs: usize, step: i32, extra_vec_base: i32) {
        for i in 0..n_vecs {
            if i < VEC_PTR_REGS.len() {
                self.a.add_ri(VEC_PTR_REGS[i], step);
            } else {
                self.a
                    .add_mi(RBP, extra_vec_base - ((i - 6) as i32) * 8, step);
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn accum_vec_term(
        &mut self,
        term: &VecExpr,
        is_f32: bool,
        l: bool,
        disp: i32,
        acc_reg: u8,
        base_reg: u8,
        reg_limit: u8,
        cached_scalars: usize,
        scalar_base: i32,
        extra_vec_base: i32,
        temp_base: i32,
        spill_ymm_base: i32,
        has_trig: bool,
    ) {
        let _ = has_trig;
        // For f32 scalar tail, acc_reg (xmm0) is already f64 after hsum_ymm0_to_3_f32!
        if is_f32 && !l {
            self.eval_vec_expr(
                term,
                true,
                false,
                disp,
                base_reg,
                reg_limit,
                cached_scalars,
                scalar_base,
                extra_vec_base,
                temp_base,
                spill_ymm_base,
                0,
            );
            self.a.vcvtss2sd(base_reg, base_reg);
            self.a.vbin_rr(0x58, acc_reg, acc_reg, base_reg, false);
            return;
        }
        match term {
            VecExpr::Binary {
                op: BinOp::Mul,
                lhs,
                rhs,
            } => {
                self.eval_vec_expr(
                    lhs,
                    is_f32,
                    l,
                    disp,
                    base_reg,
                    reg_limit,
                    cached_scalars,
                    scalar_base,
                    extra_vec_base,
                    temp_base,
                    spill_ymm_base,
                    0,
                );
                if let VecExpr::VecElem(vidx) = **rhs {
                    if vidx < VEC_PTR_REGS.len() {
                        if is_f32 {
                            self.a.vfma231ps_rm(
                                acc_reg,
                                base_reg,
                                MemBase::Reg(VEC_PTR_REGS[vidx]),
                                disp,
                                l,
                            );
                        } else {
                            self.a.vfma231_rm(
                                acc_reg,
                                base_reg,
                                MemBase::Reg(VEC_PTR_REGS[vidx]),
                                disp,
                                l,
                            );
                        }
                        return;
                    }
                }
                self.eval_vec_expr(
                    rhs,
                    is_f32,
                    l,
                    disp,
                    base_reg + 1,
                    reg_limit,
                    cached_scalars,
                    scalar_base,
                    extra_vec_base,
                    temp_base,
                    spill_ymm_base,
                    0,
                );
                if is_f32 {
                    self.a.vfma231ps_rr(acc_reg, base_reg, base_reg + 1, l);
                } else {
                    self.a.vfma231_rr(acc_reg, base_reg, base_reg + 1, l);
                }
            }
            VecExpr::VecElem(vidx) if *vidx < VEC_PTR_REGS.len() => {
                if is_f32 {
                    self.a.vbinps_rm(
                        0x58,
                        acc_reg,
                        acc_reg,
                        MemBase::Reg(VEC_PTR_REGS[*vidx]),
                        disp,
                        l,
                    );
                } else {
                    self.a.vbin_rm(
                        0x58,
                        acc_reg,
                        acc_reg,
                        MemBase::Reg(VEC_PTR_REGS[*vidx]),
                        disp,
                        l,
                    );
                }
            }
            _ => {
                self.eval_vec_expr(
                    term,
                    is_f32,
                    l,
                    disp,
                    base_reg,
                    reg_limit,
                    cached_scalars,
                    scalar_base,
                    extra_vec_base,
                    temp_base,
                    spill_ymm_base,
                    0,
                );
                if is_f32 {
                    self.a.vbinps_rr(0x58, acc_reg, acc_reg, base_reg, l);
                } else {
                    self.a.vbin_rr(0x58, acc_reg, acc_reg, base_reg, l);
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn eval_vec_expr(
        &mut self,
        expr: &VecExpr,
        is_f32: bool,
        l: bool,
        disp: i32,
        dst: u8,
        reg_limit: u8,
        cached_scalars: usize,
        scalar_base: i32,
        extra_vec_base: i32,
        temp_base: i32,
        spill_ymm_base: i32,
        spill_depth: usize,
    ) {
        let avail_limit = reg_limit - 2;
        match expr {
            VecExpr::Const(c) => {
                if is_f32 {
                    let f = *c as f32;
                    if f.to_bits() == 0 {
                        self.a.vxorps_rr(dst, dst, dst, l);
                    } else {
                        let off = self.a.intern_f32(f);
                        if l {
                            self.a.vbroadcastss_rip(dst, Target::Rdata(off));
                        } else {
                            self.a.vmovss_rip(dst, Target::Rdata(off));
                        }
                    }
                } else if c.to_bits() == 0 {
                    self.a.vxorpd_rr(dst, dst, dst, l);
                } else {
                    let off = self.a.intern_f64(*c);
                    if l {
                        self.a.vbroadcastsd_rip(dst, Target::Rdata(off));
                    } else {
                        self.a.vmovsd_rip(dst, Target::Rdata(off));
                    }
                }
            }
            VecExpr::VecElem(idx) => {
                self.load_vec_elem(*idx, is_f32, l, disp, dst, extra_vec_base);
            }
            VecExpr::Scalar(idx) => {
                if *idx < cached_scalars {
                    let src = 12 + *idx as u8;
                    self.a.vmovapd_rr(dst, src, l);
                } else {
                    let off = scalar_base - (*idx as i32) * 8;
                    if is_f32 {
                        if l {
                            self.a.vbroadcastss_m(dst, RBP, off);
                        } else {
                            self.a.vmovss_load(dst, MemBase::Reg(RBP), off);
                        }
                    } else if l {
                        self.a.vbroadcastsd_m(dst, RBP, off);
                    } else {
                        self.a.vmovsd_load(dst, MemBase::Reg(RBP), off);
                    }
                }
            }
            VecExpr::Temp(tid) => {
                self.restore_ymm(dst, temp_base - (*tid as i32) * 32, l);
            }
            VecExpr::Unary { op: UnOp::Neg, expr } => {
                self.eval_vec_expr(
                    expr,
                    is_f32,
                    l,
                    disp,
                    dst,
                    reg_limit,
                    cached_scalars,
                    scalar_base,
                    extra_vec_base,
                    temp_base,
                    spill_ymm_base,
                    spill_depth,
                );
                let tmp = reg_limit - 1;
                if is_f32 {
                    if l {
                        self.a
                            .vbroadcastss_rip(tmp, Target::Rdata(self.rt.neg_mask_f32));
                    } else {
                        self.a
                            .vmovss_rip(tmp, Target::Rdata(self.rt.neg_mask_f32));
                    }
                    self.a.vxorps_rr(dst, dst, tmp, l);
                } else {
                    if l {
                        self.a
                            .vbroadcastsd_rip(tmp, Target::Rdata(self.rt.neg_mask));
                    } else {
                        self.a.vmovsd_rip(tmp, Target::Rdata(self.rt.neg_mask));
                    }
                    self.a.vxorpd_rr(dst, dst, tmp, l);
                }
            }
            VecExpr::Unary { op: UnOp::Not, .. } => unreachable!("! disallowed in VecExpr"),
            VecExpr::Builtin { op, args } => match op {
                VecBuiltin::Sqrt => {
                    self.eval_vec_expr(
                        &args[0],
                        is_f32,
                        l,
                        disp,
                        dst,
                        reg_limit,
                        cached_scalars,
                        scalar_base,
                        extra_vec_base,
                        temp_base,
                        spill_ymm_base,
                        spill_depth,
                    );
                    if is_f32 {
                        self.a.vsqrtps(dst, dst, l);
                    } else {
                        self.a.vsqrt(dst, dst, l);
                    }
                }
                VecBuiltin::Floor => {
                    self.eval_vec_expr(
                        &args[0],
                        is_f32,
                        l,
                        disp,
                        dst,
                        reg_limit,
                        cached_scalars,
                        scalar_base,
                        extra_vec_base,
                        temp_base,
                        spill_ymm_base,
                        spill_depth,
                    );
                    if is_f32 {
                        self.a.vroundps(dst, dst, 0x09);
                    } else {
                        self.a.vroundpd(dst, dst, 0x09);
                    }
                }
                VecBuiltin::Abs => {
                    self.eval_vec_expr(
                        &args[0],
                        is_f32,
                        l,
                        disp,
                        dst,
                        reg_limit,
                        cached_scalars,
                        scalar_base,
                        extra_vec_base,
                        temp_base,
                        spill_ymm_base,
                        spill_depth,
                    );
                    let tmp = reg_limit - 1;
                    if is_f32 {
                        if l {
                            self.a
                                .vbroadcastss_rip(tmp, Target::Rdata(self.rt.abs_mask_f32));
                        } else {
                            self.a
                                .vmovss_rip(tmp, Target::Rdata(self.rt.abs_mask_f32));
                        }
                        self.a.vandps_rr(dst, dst, tmp, l);
                    } else {
                        if l {
                            self.a
                                .vbroadcastsd_rip(tmp, Target::Rdata(self.rt.abs_mask));
                        } else {
                            self.a.vmovsd_rip(tmp, Target::Rdata(self.rt.abs_mask));
                        }
                        self.a.vandpd_rr(dst, dst, tmp, l);
                    }
                }
                VecBuiltin::Min | VecBuiltin::Max => {
                    let opcode = if *op == VecBuiltin::Min { 0x5D } else { 0x5F };
                    self.eval_vec_bin(
                        opcode,
                        &args[0],
                        &args[1],
                        is_f32,
                        l,
                        disp,
                        dst,
                        reg_limit,
                        avail_limit,
                        cached_scalars,
                        scalar_base,
                        extra_vec_base,
                        temp_base,
                        spill_ymm_base,
                        spill_depth,
                    );
                }
                VecBuiltin::Pow => {
                    let s = spill_ymm_base - (spill_depth as i32) * 32;
                    self.eval_vec_expr(
                        &args[0],
                        is_f32,
                        l,
                        disp,
                        dst,
                        reg_limit,
                        cached_scalars,
                        scalar_base,
                        extra_vec_base,
                        temp_base,
                        spill_ymm_base,
                        spill_depth,
                    );
                    self.save_ymm(dst, s, l);
                    self.eval_vec_expr(
                        &args[1],
                        is_f32,
                        l,
                        disp,
                        dst,
                        reg_limit,
                        cached_scalars,
                        scalar_base,
                        extra_vec_base,
                        temp_base,
                        spill_ymm_base,
                        spill_depth + 1,
                    );
                    let live_save_base = spill_ymm_base - ((spill_depth + 5) as i32) * 32;
                    for r in 0..dst {
                        self.a
                            .vmovupd_store(MemBase::Reg(RBP), live_save_base - (r as i32) * 32, r);
                    }
                    if is_f32 && !l {
                        self.a.vbroadcastss_x(1, dst);
                        self.a.vmovss_load(0, MemBase::Reg(RBP), s);
                        self.a.vbroadcastss_x(0, 0);
                    } else {
                        if dst != 1 {
                            self.a.vmovapd_rr(1, dst, true);
                        }
                        self.a.vmovupd_load(0, MemBase::Reg(RBP), s);
                    }
                    let rcx_off = live_save_base - 16 * 32;
                    self.a.mov_mr(RBP, rcx_off, RCX);
                    self.a.call_lbl(if is_f32 {
                        self.rt.pow_ymm_f32
                    } else {
                        self.rt.pow_ymm
                    });
                    self.a.mov_rm(RCX, RBP, rcx_off);
                    if dst != 0 {
                        self.a.vmovapd_rr(dst, 0, true);
                    }
                    for r in 0..dst {
                        self.a
                            .vmovupd_load(r, MemBase::Reg(RBP), live_save_base - (r as i32) * 32);
                    }
                }
                VecBuiltin::Sin
                | VecBuiltin::Cos
                | VecBuiltin::Exp
                | VecBuiltin::Log
                | VecBuiltin::Tanh => {
                    self.eval_vec_expr(
                        &args[0],
                        is_f32,
                        l,
                        disp,
                        dst,
                        reg_limit,
                        cached_scalars,
                        scalar_base,
                        extra_vec_base,
                        temp_base,
                        spill_ymm_base,
                        spill_depth,
                    );
                    let live_save_base = spill_ymm_base - ((spill_depth + 4) as i32) * 32;
                    for r in 0..dst {
                        self.a
                            .vmovupd_store(MemBase::Reg(RBP), live_save_base - (r as i32) * 32, r);
                    }
                    if is_f32 && !l {
                        self.a.vbroadcastss_x(0, dst);
                    } else if dst != 0 {
                        self.a.vmovapd_rr(0, dst, true);
                    }
                    let rcx_off = live_save_base - 16 * 32;
                    self.a.mov_mr(RBP, rcx_off, RCX);
                    let helper = match (op, is_f32) {
                        (VecBuiltin::Sin, false) => self.rt.sin_ymm,
                        (VecBuiltin::Cos, false) => self.rt.cos_ymm,
                        (VecBuiltin::Exp, false) => self.rt.exp_ymm,
                        (VecBuiltin::Log, false) => self.rt.log_ymm,
                        (VecBuiltin::Tanh, false) => self.rt.tanh_ymm,
                        (VecBuiltin::Sin, true) => self.rt.sin_ymm_f32,
                        (VecBuiltin::Cos, true) => self.rt.cos_ymm_f32,
                        (VecBuiltin::Exp, true) => self.rt.exp_ymm_f32,
                        (VecBuiltin::Log, true) => self.rt.log_ymm_f32,
                        (VecBuiltin::Tanh, true) => self.rt.tanh_ymm_f32,
                        _ => unreachable!(),
                    };
                    self.a.call_lbl(helper);
                    self.a.mov_rm(RCX, RBP, rcx_off);
                    if dst != 0 {
                        self.a.vmovapd_rr(dst, 0, true);
                    }
                    for r in 0..dst {
                        self.a
                            .vmovupd_load(r, MemBase::Reg(RBP), live_save_base - (r as i32) * 32);
                    }
                }
            },
            VecExpr::Binary {
                op: BinOp::Mod,
                lhs,
                rhs,
            } => {
                let s1 = spill_ymm_base - (spill_depth as i32) * 32;
                let s2 = s1 - 32;
                let s3 = s1 - 64;
                let s4 = s1 - 96;
                self.eval_vec_expr(
                    lhs,
                    is_f32,
                    l,
                    disp,
                    dst,
                    reg_limit,
                    cached_scalars,
                    scalar_base,
                    extra_vec_base,
                    temp_base,
                    spill_ymm_base,
                    spill_depth,
                );
                self.save_ymm(dst, s1, l);
                self.eval_vec_expr(
                    rhs,
                    is_f32,
                    l,
                    disp,
                    dst,
                    reg_limit,
                    cached_scalars,
                    scalar_base,
                    extra_vec_base,
                    temp_base,
                    spill_ymm_base,
                    spill_depth + 1,
                );
                self.save_ymm(dst, s2, l);
                let t1 = reg_limit - 2;
                let t2 = reg_limit - 1;
                self.restore_ymm(t1, s1, l); // t1 = a; dst = b
                let lbl_slow = self.a.new_label();
                let lbl_done = self.a.new_label();
                if is_f32 {
                    self.a.vbinps_rr(0x5E, t2, t1, dst, l); // q = a / b
                    self.a.vroundps(t2, t2, 0x0B);          // qi = trunc(q)
                    self.a.vfnmadd231ps_rr(t1, t2, dst, l); // r = a - qi * b
                    self.a
                        .vbroadcastss_rip(dst, Target::Rdata(self.rt.abs_mask_f32));
                    self.a.vandps_rr(t2, t2, dst, true); // |qi|
                    self.a
                        .vbroadcastss_rip(dst, Target::Rdata(self.rt.f32_two22));
                    self.a.vcmpps(t2, t2, dst, 21); // q_bad = |qi| >= 2^22 or NaN
                    self.save_ymm(t2, s3, true);

                    // Preserve -0.0 when r == 0 && a < 0
                    self.a.vxorps_rr(t2, t2, t2, true);
                    self.a.vcmpps(t2, t1, t2, 0);
                    self.a
                        .vbroadcastss_rip(dst, Target::Rdata(self.rt.neg_mask_f32));
                    self.a.vandps_rr(t2, t2, dst, true);
                    self.restore_ymm(dst, s1, l); // dst = a
                    self.a.vandps_rr(t2, t2, dst, true);
                    self.a.vpor(t1, t1, t2, true);

                    // sign_bad = (r != 0) & ((a ^ r) < 0)
                    self.a.vxorps_rr(dst, dst, t1, true);
                    self.a.vxorps_rr(t2, t2, t2, true);
                    self.a.vcmpps(t2, t1, t2, 12);
                    self.a.vandps_rr(dst, dst, t2, true);
                    self.restore_ymm(t2, s3, true);
                    self.a.vpor(dst, dst, t2, true);
                    self.save_ymm(dst, s3, true);
                    self.save_ymm(t1, s4, l);

                    // r_bad = |r| >= |b| or NaN
                    self.restore_ymm(dst, s2, l);
                    self.a
                        .vbroadcastss_rip(t2, Target::Rdata(self.rt.abs_mask_f32));
                    self.a.vandps_rr(t1, t1, t2, true);
                    self.a.vandps_rr(dst, dst, t2, true);
                    self.a.vcmpps(t1, t1, dst, 21);
                    self.restore_ymm(t2, s3, true);
                    self.a.vpor(t1, t1, t2, true);
                    self.a.vmovmskps(RAX, t1);
                } else {
                    self.a.vbin_rr(0x5E, t2, t1, dst, l); // q = a / b
                    self.a.vroundpd(t2, t2, 0x0B);          // qi = trunc(q)
                    self.a.vfnmadd231_rr(t1, t2, dst, l); // r = a - qi * b
                    self.a
                        .vbroadcastsd_rip(dst, Target::Rdata(self.rt.abs_mask));
                    self.a.vandpd_rr(t2, t2, dst, true); // |qi|
                    self.a
                        .vbroadcastsd_rip(dst, Target::Rdata(self.rt.c_two51));
                    self.a.vcmppd(t2, t2, dst, 21); // q_bad = |qi| >= 2^51 or NaN
                    self.save_ymm(t2, s3, true);

                    self.a.vxorpd_rr(t2, t2, t2, true);
                    self.a.vcmppd(t2, t1, t2, 0);
                    self.a
                        .vbroadcastsd_rip(dst, Target::Rdata(self.rt.neg_mask));
                    self.a.vandpd_rr(t2, t2, dst, true);
                    self.restore_ymm(dst, s1, l);
                    self.a.vandpd_rr(t2, t2, dst, true);
                    self.a.vpor(t1, t1, t2, true);

                    self.a.vxorpd_rr(dst, dst, t1, true);
                    self.a.vxorpd_rr(t2, t2, t2, true);
                    self.a.vcmppd(t2, t1, t2, 12);
                    self.a.vandpd_rr(dst, dst, t2, true);
                    self.restore_ymm(t2, s3, true);
                    self.a.vpor(dst, dst, t2, true);
                    self.save_ymm(dst, s3, true);
                    self.save_ymm(t1, s4, l);

                    self.restore_ymm(dst, s2, l);
                    self.a
                        .vbroadcastsd_rip(t2, Target::Rdata(self.rt.abs_mask));
                    self.a.vandpd_rr(t1, t1, t2, true);
                    self.a.vandpd_rr(dst, dst, t2, true);
                    self.a.vcmppd(t1, t1, dst, 21);
                    self.restore_ymm(t2, s3, true);
                    self.a.vpor(t1, t1, t2, true);
                    self.a.vmovmskpd(RAX, t1);
                }
                if !l {
                    self.a.and_ri(RAX, 1);
                }
                self.a.test_rr(RAX, RAX);
                self.a.jcc(Cc::Ne, lbl_slow);
                self.restore_ymm(dst, s4, l);
                self.a.jmp(lbl_done);

                self.a.bind(lbl_slow);
                let live_save_base = spill_ymm_base - ((spill_depth + 5) as i32) * 32;
                for r in 0..dst {
                    self.a
                        .vmovupd_store(MemBase::Reg(RBP), live_save_base - (r as i32) * 32, r);
                }
                let rcx_off = live_save_base - 16 * 32;
                self.a.mov_mr(RBP, rcx_off, RCX);
                self.restore_ymm(0, s1, l);
                self.restore_ymm(1, s2, l);
                let helper = match (l, is_f32) {
                    (false, false) => self.rt.fmod_sd,
                    (false, true) => self.rt.fmod_ss,
                    (true, false) => self.rt.fmod_ymm,
                    (true, true) => self.rt.fmod_ymm_f32,
                };
                self.a.call_lbl(helper);
                self.a.mov_rm(RCX, RBP, rcx_off);
                if dst != 0 {
                    self.a.vmovapd_rr(dst, 0, true);
                }
                for r in 0..dst {
                    self.a
                        .vmovupd_load(r, MemBase::Reg(RBP), live_save_base - (r as i32) * 32);
                }
                self.a.bind(lbl_done);
            }
            VecExpr::Binary { op, lhs, rhs } => {
                let opcode = match op {
                    BinOp::Add => 0x58,
                    BinOp::Sub => 0x5C,
                    BinOp::Mul => 0x59,
                    BinOp::Div => 0x5E,
                    _ => unreachable!(),
                };
                self.eval_vec_bin(
                    opcode,
                    lhs,
                    rhs,
                    is_f32,
                    l,
                    disp,
                    dst,
                    reg_limit,
                    avail_limit,
                    cached_scalars,
                    scalar_base,
                    extra_vec_base,
                    temp_base,
                    spill_ymm_base,
                    spill_depth,
                );
            }
            VecExpr::Fma { op, a, b, c } => {
                self.eval_vec_expr(
                    a,
                    is_f32,
                    l,
                    disp,
                    dst,
                    reg_limit,
                    cached_scalars,
                    scalar_base,
                    extra_vec_base,
                    temp_base,
                    spill_ymm_base,
                    spill_depth,
                );
                if dst + 2 < avail_limit {
                    self.eval_vec_expr(
                        b,
                        is_f32,
                        l,
                        disp,
                        dst + 1,
                        reg_limit,
                        cached_scalars,
                        scalar_base,
                        extra_vec_base,
                        temp_base,
                        spill_ymm_base,
                        spill_depth,
                    );
                    self.eval_vec_expr(
                        c,
                        is_f32,
                        l,
                        disp,
                        dst + 2,
                        reg_limit,
                        cached_scalars,
                        scalar_base,
                        extra_vec_base,
                        temp_base,
                        spill_ymm_base,
                        spill_depth,
                    );
                    if is_f32 {
                        self.a.vfma213ps_rr(*op, dst, dst + 1, dst + 2, l);
                    } else {
                        self.a.vfma213_rr(*op, dst, dst + 1, dst + 2, l);
                    }
                } else {
                    let s1 = spill_ymm_base - (spill_depth as i32) * 32;
                    let s2 = s1 - 32;
                    self.save_ymm(dst, s1, l);
                    self.eval_vec_expr(
                        b,
                        is_f32,
                        l,
                        disp,
                        dst,
                        reg_limit,
                        cached_scalars,
                        scalar_base,
                        extra_vec_base,
                        temp_base,
                        spill_ymm_base,
                        spill_depth + 1,
                    );
                    self.save_ymm(dst, s2, l);
                    self.eval_vec_expr(
                        c,
                        is_f32,
                        l,
                        disp,
                        dst,
                        reg_limit,
                        cached_scalars,
                        scalar_base,
                        extra_vec_base,
                        temp_base,
                        spill_ymm_base,
                        spill_depth + 2,
                    );
                    let t1 = reg_limit - 2;
                    let t2 = reg_limit - 1;
                    self.restore_ymm(t1, s1, l);
                    self.restore_ymm(t2, s2, l);
                    if is_f32 {
                        self.a.vfma213ps_rr(*op, t1, t2, dst, l);
                    } else {
                        self.a.vfma213_rr(*op, t1, t2, dst, l);
                    }
                    self.a.vmovapd_rr(dst, t1, l);
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn eval_vec_bin(
        &mut self,
        opcode: u8,
        lhs: &VecExpr,
        rhs: &VecExpr,
        is_f32: bool,
        l: bool,
        disp: i32,
        dst: u8,
        reg_limit: u8,
        avail_limit: u8,
        cached_scalars: usize,
        scalar_base: i32,
        extra_vec_base: i32,
        temp_base: i32,
        spill_ymm_base: i32,
        spill_depth: usize,
    ) {
        self.eval_vec_expr(
            lhs,
            is_f32,
            l,
            disp,
            dst,
            reg_limit,
            cached_scalars,
            scalar_base,
            extra_vec_base,
            temp_base,
            spill_ymm_base,
            spill_depth,
        );
        if let VecExpr::VecElem(vidx) = *rhs {
            if vidx < VEC_PTR_REGS.len() {
                if is_f32 {
                    self.a.vbinps_rm(
                        opcode,
                        dst,
                        dst,
                        MemBase::Reg(VEC_PTR_REGS[vidx]),
                        disp,
                        l,
                    );
                } else {
                    self.a.vbin_rm(
                        opcode,
                        dst,
                        dst,
                        MemBase::Reg(VEC_PTR_REGS[vidx]),
                        disp,
                        l,
                    );
                }
                return;
            }
        }
        if dst + 1 < avail_limit {
            self.eval_vec_expr(
                rhs,
                is_f32,
                l,
                disp,
                dst + 1,
                reg_limit,
                cached_scalars,
                scalar_base,
                extra_vec_base,
                temp_base,
                spill_ymm_base,
                spill_depth,
            );
            if is_f32 {
                self.a.vbinps_rr(opcode, dst, dst, dst + 1, l);
            } else {
                self.a.vbin_rr(opcode, dst, dst, dst + 1, l);
            }
        } else {
            let s = spill_ymm_base - (spill_depth as i32) * 32;
            self.save_ymm(dst, s, l);
            self.eval_vec_expr(
                rhs,
                is_f32,
                l,
                disp,
                dst,
                reg_limit,
                cached_scalars,
                scalar_base,
                extra_vec_base,
                temp_base,
                spill_ymm_base,
                spill_depth + 1,
            );
            let tmp = reg_limit - 1;
            self.restore_ymm(tmp, s, l);
            if is_f32 {
                self.a.vbinps_rr(opcode, dst, tmp, dst, l);
            } else {
                self.a.vbin_rr(opcode, dst, tmp, dst, l);
            }
        }
    }

    pub(super) fn save_ymm(&mut self, reg: u8, off: i32, l: bool) {
        if l {
            self.a.vmovupd_store(MemBase::Reg(RBP), off, reg);
        } else {
            self.a.vmovsd_store(MemBase::Reg(RBP), off, reg);
        }
    }

    pub(super) fn restore_ymm(&mut self, reg: u8, off: i32, l: bool) {
        if l {
            self.a.vmovupd_load(reg, MemBase::Reg(RBP), off);
        } else {
            self.a.vmovsd_load(reg, MemBase::Reg(RBP), off);
        }
    }

}
