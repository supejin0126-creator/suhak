use super::*;

impl<'a> Compiler<'a> {
    pub(super) fn emit_runtime_helpers(&mut self) {
        self.emit_trig_helpers();
        self.emit_trig_f32_helpers();
        self.emit_v4_math_helpers();
        self.emit_rc_and_trace_helpers();
        self.emit_pool_and_cuda_helpers();
        self.emit_vec_and_math_helpers();
        self.emit_nonmath_helpers();
    }

    pub(super) fn emit_rc_and_trace_helpers(&mut self) {
        // __rt_retain_str(rcx = hdr): preserves RCX; no-op if null or rc < 0
        self.a.bind(self.rt.retain_str);
        let lbl_rs_ret = self.a.new_label();
        self.a.test_rr(RCX, RCX);
        self.a.jcc(Cc::E, lbl_rs_ret);
        self.a.mov_rm(RAX, RCX, STR_RC);
        self.a.test_rr(RAX, RAX);
        self.a.jcc(Cc::S, lbl_rs_ret);
        self.a.inc_m(RCX, STR_RC);
        self.a.bind(lbl_rs_ret);
        self.a.ret();

        // __rt_release_str(rcx = hdr): no-op if null or rc <= 0; frees hdr on rc == 0
        self.a.bind(self.rt.release_str);
        let lbl_rls_ret = self.a.new_label();
        self.a.test_rr(RCX, RCX);
        self.a.jcc(Cc::E, lbl_rls_ret);
        self.a.mov_rm(RAX, RCX, STR_RC);
        self.a.test_rr(RAX, RAX);
        self.a.jcc(Cc::Le, lbl_rls_ret);
        self.a.dec_m(RCX, STR_RC);
        self.a.jcc(Cc::Ne, lbl_rls_ret);
        self.a.push(RBX);
        self.a.sub_ri(RSP, 32); // (1 + 1)*8 + 32 = 48 (% 16 == 0)
        self.a.mov_rr(RBX, RCX);
        self.a.call_iat(Import::GetProcessHeap);
        self.a.mov_rr(RCX, RAX);
        self.a.xor_r32(RDX);
        self.a.mov_rr(R8, RBX);
        self.a.call_iat(Import::HeapFree);
        self.a.add_ri(RSP, 32);
        self.a.pop(RBX);
        self.a.bind(lbl_rls_ret);
        self.a.ret();

        // __rt_retain_vec(rcx = hdr): preserves RCX; no-op if null or rc < 0
        self.a.bind(self.rt.retain_vec);
        let lbl_rv_ret = self.a.new_label();
        self.a.test_rr(RCX, RCX);
        self.a.jcc(Cc::E, lbl_rv_ret);
        self.a.mov_rm(RAX, RCX, VEC_RC);
        self.a.test_rr(RAX, RAX);
        self.a.jcc(Cc::S, lbl_rv_ret);
        self.a.inc_m(RCX, VEC_RC);
        self.a.bind(lbl_rv_ret);
        self.a.ret();

        // __rt_release_vec(rcx = hdr): frees cuMemFree_v2(dev_ptr) if non-zero, then HeapFree(raw_ptr)
        self.a.bind(self.rt.release_vec);
        let lbl_rlv_ret = self.a.new_label();
        self.a.test_rr(RCX, RCX);
        self.a.jcc(Cc::E, lbl_rlv_ret);
        self.a.mov_rm(RAX, RCX, VEC_RC);
        self.a.test_rr(RAX, RAX);
        self.a.jcc(Cc::Le, lbl_rlv_ret);
        self.a.dec_m(RCX, VEC_RC);
        self.a.jcc(Cc::Ne, lbl_rlv_ret);
        self.a.push(RBX);
        self.a.sub_ri(RSP, 32); // (1 + 1)*8 + 32 = 48 (% 16 == 0)
        self.a.mov_rr(RBX, RCX);
        let lbl_no_dev = self.a.new_label();
        self.a.mov_rm(RCX, RBX, VEC_DEV_PTR);
        self.a.test_rr(RCX, RCX);
        self.a.jcc(Cc::E, lbl_no_dev);
        self.a
            .mov_r_rip(RAX, Target::Data(DATA_CUDA_API + CU_MEM_FREE * 8));
        self.a.vzeroupper();
        self.a.call_r(RAX);
        self.a.bind(lbl_no_dev);
        let lbl_no_raw = self.a.new_label();
        self.a.mov_rm(RAX, RBX, VEC_RAW_PTR);
        self.a.test_rr(RAX, RAX);
        self.a.jcc(Cc::E, lbl_no_raw);
        self.a.call_iat(Import::GetProcessHeap);
        self.a.mov_rr(RCX, RAX);
        self.a.xor_r32(RDX);
        self.a.mov_rm(R8, RBX, VEC_RAW_PTR);
        self.a.call_iat(Import::HeapFree);
        self.a.bind(lbl_no_raw);
        self.a.add_ri(RSP, 32);
        self.a.pop(RBX);
        self.a.bind(lbl_rlv_ret);
        self.a.ret();

        // __rt_trace_tier(rcx = tag_cstr, rdx = d0, r8 = d1, r9 = d2): emits zero bytes if !trace_tier
        if self.opts.trace_tier {
            self.a.bind(self.rt.trace_tier);
            self.a.push(RBX);
            self.a.push(RSI);
            self.a.push(RDI);
            self.a.push(R12);
            self.a.push(R13);
            self.a.push(R14);
            self.a.push(R15);
            self.a.sub_ri(RSP, 224); // (1 + 7)*8 + 224 = 288 (% 16 == 0); [rsp+48..192] buf, [rsp+40] written
            self.a.mov_rr(R12, RCX); // tag
            self.a.mov_rr(R13, RDX); // d0
            self.a.mov_rr(R14, R8); // d1
            self.a.mov_rr(R15, R9); // d2
            self.a.lea_rm(RDI, RSP, 64);
            self.a.mov_rr(RSI, RDI); // write cursor

            // Copy "[trace] "
            for &b in b"[trace] " {
                self.a.mov_mb_i8(RSI, 0, b);
                self.a.inc_r(RSI);
            }
            // Copy NUL-terminated tag
            let lbl_cp = self.a.new_label();
            let lbl_cp_done = self.a.new_label();
            self.a.bind(lbl_cp);
            self.a.movzx_r64_mb(RAX, MemBase::Reg(R12), 0);
            self.a.test_rr(RAX, RAX);
            self.a.jcc(Cc::E, lbl_cp_done);
            self.a.mov_mb_reg8(RSI, 0, RAX);
            self.a.inc_r(RSI);
            self.a.inc_r(R12);
            self.a.jmp(lbl_cp);
            self.a.bind(lbl_cp_done);
            self.a.mov_mb_i8(RSI, 0, b' ');
            self.a.inc_r(RSI);

            let lbl_mm_fmt = self.a.new_label();
            let lbl_fmt_done = self.a.new_label();
            self.a.test_rr(R14, R14);
            self.a.jcc(Cc::Ns, lbl_mm_fmt);
            // 1D: "n=<d0>"
            self.a.mov_mb_i8(RSI, 0, b'n');
            self.a.mov_mb_i8(RSI, 1, b'=');
            self.a.add_ri(RSI, 2);
            self.emit_u64_decimal(R13);
            self.a.jmp(lbl_fmt_done);

            self.a.bind(lbl_mm_fmt);
            // 3D: "<d0>x<d1>x<d2>"
            self.emit_u64_decimal(R13);
            self.a.mov_mb_i8(RSI, 0, b'x');
            self.a.inc_r(RSI);
            self.emit_u64_decimal(R14);
            self.a.mov_mb_i8(RSI, 0, b'x');
            self.a.inc_r(RSI);
            self.emit_u64_decimal(R15);

            self.a.bind(lbl_fmt_done);
            self.a.mov_mb_i8(RSI, 0, b'\n');
            self.a.inc_r(RSI);

            self.a.mov_rr(R8, RSI);
            self.a.sub_rr(R8, RDI);
            self.a.mov_r_rip(RCX, Target::Data(DATA_STDERR));
            self.a.mov_rr(RDX, RDI);
            self.a.lea_rm(R9, RSP, 40);
            self.a.mov_mi32(RSP, 32, 0);
            self.a.vzeroupper();
            self.a.call_iat(Import::WriteFile);

            self.a.add_ri(RSP, 224);
            self.a.pop(R15);
            self.a.pop(R14);
            self.a.pop(R13);
            self.a.pop(R12);
            self.a.pop(RDI);
            self.a.pop(RSI);
            self.a.pop(RBX);
            self.a.ret();
        }
    }

    pub(super) fn emit_pool_and_cuda_helpers(&mut self) {
        // __rt_worker_proc(rcx = worker_id: u64)
        self.a.bind(self.rt.worker_proc);
        self.a.push(RBX);
        self.a.push(RDI);
        self.a.push(RSI);
        self.a.sub_ri(RSP, 48); // (1 + 3)*8 + 48 = 80 (% 16 == 0)
        self.a.mov_rr(RBX, RCX); // worker_id (1..n-1)
        self.a
            .lea_rip(RDI, Target::Data(DATA_POOL_START_EV));
        self.a.shl_ri(RCX, 3);
        self.a.add_rr(RDI, RCX); // &start_ev[worker_id]
        self.a
            .lea_rip(RSI, Target::Data(DATA_POOL_DONE_EV));
        self.a.add_rr(RSI, RCX); // &done_ev[worker_id]

        let lbl_wloop = self.a.new_label();
        self.a.bind(lbl_wloop);
        self.a.mov_ri32(RCX, 1);
        self.a.mov_rr(RDX, RDI);
        self.a.mov_ri32(R8, 1);
        self.a.mov_ri32(R9, 0xFFFF_FFFF);
        self.a.call_iat(Import::WaitForMultipleObjects);

        self.a.mov_rr(RCX, RBX);
        self.a.mov_r_rip(RDX, Target::Data(DATA_POOL_N));
        self.a.mov_r_rip(R8, Target::Data(DATA_POOL_CTX));
        self.a.mov_r_rip(RAX, Target::Data(DATA_POOL_FN));
        self.a.call_r(RAX);

        self.a.mov_rm(RCX, RSI, 0);
        self.a.call_iat(Import::SetEvent);
        self.a.jmp(lbl_wloop);

        // __rt_pool_init()
        self.a.bind(self.rt.pool_init);
        self.a.push(RBX);
        self.a.push(RSI);
        self.a.push(RDI);
        self.a.push(R12);
        self.a.sub_ri(RSP, 120); // (1 + 4)*8 + 120 = 160 (% 16 == 0)
        self.a.lea_rm(RCX, RSP, 64); // SYSTEM_INFO (48+ bytes)
        self.a.call_iat(Import::GetSystemInfo);
        self.a.mov_rm32(RAX, RSP, 64 + 32); // dwNumberOfProcessors
        let lbl_ok_min = self.a.new_label();
        self.a.cmp_ri(RAX, 1);
        self.a.jcc(Cc::Ge, lbl_ok_min);
        self.a.mov_ri32(RAX, 1);
        self.a.bind(lbl_ok_min);
        let lbl_ok_max = self.a.new_label();
        self.a.cmp_ri(RAX, 16);
        self.a.jcc(Cc::Le, lbl_ok_max);
        self.a.mov_ri32(RAX, 16);
        self.a.bind(lbl_ok_max);
        self.a.mov_rr(R12, RAX); // n_threads
        self.a.lea_rip(RCX, Target::Data(DATA_POOL_N));
        self.a.mov_mr(RCX, 0, R12);

        let lbl_init_done = self.a.new_label();
        self.a.cmp_ri(R12, 1);
        self.a.jcc(Cc::Le, lbl_init_done);
        self.a.mov_ri32(RBX, 1); // worker = 1
        self.a.lea_rip(RSI, Target::Data(DATA_POOL_START_EV));
        self.a.lea_rip(RDI, Target::Data(DATA_POOL_DONE_EV));
        let lbl_spawn = self.a.new_label();
        self.a.bind(lbl_spawn);
        // start_ev[w]
        self.a.xor_r32(RCX);
        self.a.xor_r32(RDX);
        self.a.xor_r32(R8);
        self.a.xor_r32(R9);
        self.a.call_iat(Import::CreateEventA);
        self.a.mov_sib_mr(RSI, RBX, 3, 0, RAX);
        // done_ev[w]
        self.a.xor_r32(RCX);
        self.a.xor_r32(RDX);
        self.a.xor_r32(R8);
        self.a.xor_r32(R9);
        self.a.call_iat(Import::CreateEventA);
        self.a.mov_sib_mr(RDI, RBX, 3, 0, RAX);
        // CreateThread(0, 0, worker_proc, w, 0, 0)
        self.a.xor_r32(RCX);
        self.a.xor_r32(RDX);
        self.a.lea_lbl(R8, self.rt.worker_proc);
        self.a.mov_rr(R9, RBX);
        self.a.mov_mi32(RSP, 32, 0);
        self.a.mov_mi32(RSP, 40, 0);
        self.a.call_iat(Import::CreateThread);
        self.a.test_rr(RAX, RAX);
        let lbl_no_close = self.a.new_label();
        self.a.jcc(Cc::E, lbl_no_close);
        self.a.mov_rr(RCX, RAX);
        self.a.call_iat(Import::CloseHandle);
        self.a.bind(lbl_no_close);

        self.a.inc_r(RBX);
        self.a.cmp_rr(RBX, R12);
        self.a.jcc(Cc::L, lbl_spawn);

        self.a.bind(lbl_init_done);
        self.a.lea_rip(RCX, Target::Data(DATA_POOL_INIT));
        self.a.mov_mi32(RCX, 0, 1);
        self.a.add_ri(RSP, 120);
        self.a.pop(R12);
        self.a.pop(RDI);
        self.a.pop(RSI);
        self.a.pop(RBX);
        self.a.ret();

        // __rt_pool_run(rcx = fn_ptr, rdx = ctx_ptr)
        self.a.bind(self.rt.pool_run);
        self.a.push(RBX);
        self.a.push(RSI);
        self.a.push(RDI);
        self.a.sub_ri(RSP, 48); // (1 + 3)*8 + 48 = 80 (% 16 == 0)
        self.a.mov_rr(RSI, RCX);
        self.a.mov_rr(RDI, RDX);

        self.a.mov_r_rip(RAX, Target::Data(DATA_POOL_INIT));
        let lbl_ready = self.a.new_label();
        self.a.test_rr(RAX, RAX);
        self.a.jcc(Cc::Ne, lbl_ready);
        self.a.call_lbl(self.rt.pool_init);
        self.a.bind(lbl_ready);

        self.a.lea_rip(RAX, Target::Data(DATA_POOL_FN));
        self.a.mov_mr(RAX, 0, RSI);
        self.a.lea_rip(RAX, Target::Data(DATA_POOL_CTX));
        self.a.mov_mr(RAX, 0, RDI);

        self.a.mov_r_rip(RBX, Target::Data(DATA_POOL_N));
        let lbl_single = self.a.new_label();
        self.a.cmp_ri(RBX, 1);
        self.a.jcc(Cc::Le, lbl_single);

        // Wake workers 1..n-1 using [rsp + 32] scratch
        self.a.mov_mi32(RSP, 32, 1); // idx = 1
        let lbl_wake = self.a.new_label();
        self.a.bind(lbl_wake);
        self.a.mov_rm(RAX, RSP, 32);
        self.a.lea_rip(RDX, Target::Data(DATA_POOL_START_EV));
        self.a.mov_sib_rm(RCX, RDX, RAX, 3, 0);
        self.a.call_iat(Import::SetEvent);
        self.a.add_mi(RSP, 32, 1);
        self.a.mov_rm(RAX, RSP, 32);
        self.a.cmp_rr(RAX, RBX);
        self.a.jcc(Cc::L, lbl_wake);

        // Main thread executes worker 0
        self.a.xor_r32(RCX);
        self.a.mov_rr(RDX, RBX);
        self.a.mov_rr(R8, RDI);
        self.a.call_r(RSI);

        // WaitForMultipleObjects(n - 1, &done_ev[1], TRUE, INFINITE)
        self.a.lea_rm(RCX, RBX, -1);
        self.a.lea_rip(RDX, Target::Data(DATA_POOL_DONE_EV + 8));
        self.a.mov_ri32(R8, 1);
        self.a.mov_ri32(R9, 0xFFFF_FFFF);
        self.a.call_iat(Import::WaitForMultipleObjects);
        let lbl_run_ret = self.a.new_label();
        self.a.jmp(lbl_run_ret);

        self.a.bind(lbl_single);
        self.a.xor_r32(RCX);
        self.a.mov_ri32(RDX, 1);
        self.a.mov_rr(R8, RDI);
        self.a.call_r(RSI);

        self.a.bind(lbl_run_ret);
        self.a.add_ri(RSP, 48);
        self.a.pop(RDI);
        self.a.pop(RSI);
        self.a.pop(RBX);
        self.a.ret();

        // __rt_cuda_init() -> rax (1 = ready, 0 = unavailable)
        self.a.bind(self.rt.cuda_init);
        self.a.mov_r_rip(RAX, Target::Data(DATA_CUDA_STATE));
        let lbl_cu_uninit = self.a.new_label();
        self.a.test_rr(RAX, RAX);
        self.a.jcc(Cc::E, lbl_cu_uninit);
        let lbl_cu_is_one = self.a.new_label();
        self.a.cmp_ri(RAX, 1);
        self.a.jcc(Cc::E, lbl_cu_is_one);
        self.a.xor_r32(RAX);
        self.a.ret();
        self.a.bind(lbl_cu_is_one);
        self.a.mov_ri32(RAX, 1);
        self.a.ret();

        self.a.bind(lbl_cu_uninit);
        self.a.push(RBX);
        self.a.push(RSI);
        self.a.push(RDI);
        self.a.push(R12);
        self.a.push(R13);
        self.a.sub_ri(RSP, 64); // (1 + 5)*8 + 64 = 112 (% 16 == 0)

        let lbl_cu_fail = self.a.new_label();
        self.a.lea_rip(RCX, Target::Rdata(self.rt.s_nvcuda));
        self.a.call_iat(Import::LoadLibraryA);
        self.a.test_rr(RAX, RAX);
        self.a.jcc(Cc::E, lbl_cu_fail);
        self.a.mov_rr(RBX, RAX); // hModule

        self.a.lea_rip(R12, Target::Data(DATA_CUDA_API));
        for (i, &name_off) in self.rt.s_cu_names.iter().enumerate() {
            self.a.mov_rr(RCX, RBX);
            self.a.lea_rip(RDX, Target::Rdata(name_off));
            self.a.call_iat(Import::GetProcAddress);
            self.a.test_rr(RAX, RAX);
            self.a.jcc(Cc::E, lbl_cu_fail);
            self.a.mov_mr(R12, (i as i32) * 8, RAX);
        }

        // cuInit(0)
        self.a.xor_r32(RCX);
        self.a.mov_rm(RAX, R12, (CU_INIT * 8) as i32);
        self.a.call_r(RAX);
        self.a.test_r32(RAX, RAX);
        self.a.jcc(Cc::Ne, lbl_cu_fail);

        // cuDeviceGetCount(&cnt)
        self.a.lea_rm(RCX, RSP, 32);
        self.a.mov_rm(RAX, R12, (CU_DEV_CNT * 8) as i32);
        self.a.call_r(RAX);
        self.a.test_r32(RAX, RAX);
        self.a.jcc(Cc::Ne, lbl_cu_fail);
        self.a.mov_rm32(RAX, RSP, 32);
        self.a.cmp_ri(RAX, 1);
        self.a.jcc(Cc::L, lbl_cu_fail);

        // cuDeviceGet(&dev, 0)
        self.a.lea_rm(RCX, RSP, 32);
        self.a.xor_r32(RDX);
        self.a.mov_rm(RAX, R12, (CU_DEV_GET * 8) as i32);
        self.a.call_r(RAX);
        self.a.test_r32(RAX, RAX);
        self.a.jcc(Cc::Ne, lbl_cu_fail);

        // cuDevicePrimaryCtxRetain(&ctx, dev)
        self.a.lea_rip(RCX, Target::Data(DATA_CUDA_CTX));
        self.a.mov_rm32(RDX, RSP, 32);
        self.a.mov_rm(RAX, R12, (CU_CTX_RETAIN * 8) as i32);
        self.a.call_r(RAX);
        self.a.test_r32(RAX, RAX);
        self.a.jcc(Cc::Ne, lbl_cu_fail);

        // cuCtxSetCurrent(ctx)
        self.a.mov_r_rip(RCX, Target::Data(DATA_CUDA_CTX));
        self.a.mov_rm(RAX, R12, (CU_CTX_SET * 8) as i32);
        self.a.call_r(RAX);
        self.a.test_r32(RAX, RAX);
        self.a.jcc(Cc::Ne, lbl_cu_fail);

        // cuModuleLoadData(&mod, ptx)
        self.a.lea_rip(RCX, Target::Data(DATA_CUDA_MOD));
        self.a.lea_rip(RDX, Target::Rdata(self.rt.s_ptx_src));
        self.a.mov_rm(RAX, R12, (CU_MOD_LOAD * 8) as i32);
        self.a.call_r(RAX);
        self.a.test_r32(RAX, RAX);
        self.a.jcc(Cc::Ne, lbl_cu_fail);

        // Load k_dot, k_sum, k_matmul, k_dot32, k_sum32, k_matmul32, and k_vp_0..
        self.a.mov_r_rip(R13, Target::Data(DATA_CUDA_MOD));
        let fixed_kernels = [
            (DATA_CUDA_K_DOT, self.rt.s_k_dot),
            (DATA_CUDA_K_SUM, self.rt.s_k_sum),
            (DATA_CUDA_K_MATMUL, self.rt.s_k_matmul),
            (DATA_CUDA_K_DOT32, self.rt.s_k_dot32),
            (DATA_CUDA_K_SUM32, self.rt.s_k_sum32),
            (
                DATA_CUDA_K_MATMUL32,
                if self.opts.strict_fp32 {
                    self.rt.s_k_matmul32_fp32
                } else {
                    self.rt.s_k_matmul32
                },
            ),
        ];
        for (dst_off, name_off) in fixed_kernels {
            self.a.lea_rip(RCX, Target::Data(dst_off));
            self.a.mov_rr(RDX, R13);
            self.a.lea_rip(R8, Target::Rdata(name_off));
            self.a.mov_rm(RAX, R12, (CU_MOD_GETFN * 8) as i32);
            self.a.call_r(RAX);
            self.a.test_r32(RAX, RAX);
            self.a.jcc(Cc::Ne, lbl_cu_fail);
        }
        let vp_names = self.vp_kernel_names.clone();
        for (i, name_off) in vp_names.into_iter().enumerate() {
            self.a
                .lea_rip(RCX, Target::Data(DATA_CUDA_VP_BASE + (i as u32) * 8));
            self.a.mov_rr(RDX, R13);
            self.a.lea_rip(R8, Target::Rdata(name_off));
            self.a.mov_rm(RAX, R12, (CU_MOD_GETFN * 8) as i32);
            self.a.call_r(RAX);
            self.a.test_r32(RAX, RAX);
            self.a.jcc(Cc::Ne, lbl_cu_fail);
        }

        // Allocate device scratch (DATA_CUDA_SCRATCH) + host staging (DATA_CUDA_HBUF)
        self.a.lea_rip(RCX, Target::Data(DATA_CUDA_SCRATCH));
        self.a.mov_ri32(RDX, (CUDA_SCRATCH_BLOCKS * 8) as u32);
        self.a.mov_rm(RAX, R12, (CU_MEM_ALLOC * 8) as i32);
        self.a.call_r(RAX);
        self.a.test_r32(RAX, RAX);
        self.a.jcc(Cc::Ne, lbl_cu_fail);

        self.a.call_iat(Import::GetProcessHeap);
        self.a.mov_rr(RCX, RAX);
        self.a.xor_r32(RDX);
        self.a.mov_ri32(R8, (CUDA_SCRATCH_BLOCKS * 8) as u32);
        self.a.call_iat(Import::HeapAlloc);
        self.a.test_rr(RAX, RAX);
        self.a.jcc(Cc::E, lbl_cu_fail);
        self.a.lea_rip(RCX, Target::Data(DATA_CUDA_HBUF));
        self.a.mov_mr(RCX, 0, RAX);

        self.a.lea_rip(RCX, Target::Data(DATA_CUDA_STATE));
        self.a.mov_mi32(RCX, 0, 1);
        self.a.mov_ri32(RAX, 1);
        let lbl_cu_ret = self.a.new_label();
        self.a.jmp(lbl_cu_ret);

        self.a.bind(lbl_cu_fail);
        self.a.lea_rip(RCX, Target::Data(DATA_CUDA_STATE));
        self.a.mov_mi32(RCX, 0, 2);
        self.a.xor_r32(RAX);
        self.a.bind(lbl_cu_ret);
        self.a.add_ri(RSP, 64);
        self.a.pop(R13);
        self.a.pop(R12);
        self.a.pop(RDI);
        self.a.pop(RSI);
        self.a.pop(RBX);
        self.a.ret();

        // __rt_vec_ensure_dev(rcx = hdr, rdx = need_htod)
        self.a.bind(self.rt.vec_ensure_dev);
        self.a.push(RBX);
        self.a.push(RSI);
        self.a.push(RDI);
        self.a.sub_ri(RSP, 48); // (1 + 3)*8 + 48 = 80 (% 16 == 0)
        self.a.mov_rr(RBX, RCX);
        self.a.mov_rr(RSI, RDX);
        self.a.mov_rm(RAX, RBX, VEC_DEV_PTR);
        let lbl_has_dev = self.a.new_label();
        self.a.test_rr(RAX, RAX);
        self.a.jcc(Cc::Ne, lbl_has_dev);

        // Allocate dev_ptr = cuMemAlloc(max(len << elem_shift, 8))
        self.a.mov_rm(RDX, RBX, VEC_LEN);
        self.a.mov_rm32(RCX, RBX, VEC_ELEM_SHIFT);
        self.a.shl_r_cl(RDX);
        let lbl_sz_ok = self.a.new_label();
        self.a.test_rr(RDX, RDX);
        self.a.jcc(Cc::Ne, lbl_sz_ok);
        self.a.mov_ri32(RDX, 8);
        self.a.bind(lbl_sz_ok);
        self.a.lea_rm(RCX, RBX, VEC_DEV_PTR);
        self.a
            .mov_r_rip(RAX, Target::Data(DATA_CUDA_API + CU_MEM_ALLOC * 8));
        self.a.vzeroupper();
        self.a.call_r(RAX);
        self.a.test_r32(RAX, RAX);
        self.a.jcc(Cc::Ne, self.rt.abort);
        self.a.bind(lbl_has_dev);

        let lbl_ed_done = self.a.new_label();
        self.a.test_rr(RSI, RSI);
        self.a.jcc(Cc::E, lbl_ed_done);
        self.a.mov_rm32(RAX, RBX, VEC_STATE);
        self.a.cmp_ri(RAX, STATE_HOST_ONLY);
        let lbl_do_htod = self.a.new_label();
        self.a.jcc(Cc::E, lbl_do_htod);
        self.a.cmp_ri(RAX, STATE_HOST_DIRTY);
        self.a.jcc(Cc::Ne, lbl_ed_done);

        self.a.bind(lbl_do_htod);
        self.a.mov_rm(R8, RBX, VEC_LEN);
        self.a.mov_rm32(RCX, RBX, VEC_ELEM_SHIFT);
        self.a.shl_r_cl(R8);
        self.a.test_rr(R8, R8);
        let lbl_mark_sync = self.a.new_label();
        self.a.jcc(Cc::E, lbl_mark_sync);
        self.a.mov_rm(RCX, RBX, VEC_DEV_PTR);
        self.a.mov_rm(RDX, RBX, VEC_HOST_PTR);
        self.a
            .mov_r_rip(RAX, Target::Data(DATA_CUDA_API + CU_HTOD * 8));
        self.a.vzeroupper();
        self.a.call_r(RAX);
        self.a.test_r32(RAX, RAX);
        self.a.jcc(Cc::Ne, self.rt.abort);
        self.a.bind(lbl_mark_sync);
        self.a.mov_mi32(RBX, VEC_STATE, STATE_SYNCED);

        self.a.bind(lbl_ed_done);
        self.a.add_ri(RSP, 48);
        self.a.pop(RDI);
        self.a.pop(RSI);
        self.a.pop(RBX);
        self.a.ret();

        // __rt_vec_sync_host(rcx = hdr) -> preserves RCX and xmm0..xmm5!
        self.a.bind(self.rt.vec_sync_host);
        self.a.push(RBX);
        self.a.push(RSI);
        self.a.sub_ri(RSP, 88); // (1 + 2)*8 + 88 = 112 (% 16 == 0); [rsp+32..80] spills xmm0..5
        self.a.mov_rr(RBX, RCX);
        self.a.cmp_mi32(RBX, VEC_STATE, STATE_DEV_DIRTY);
        let lbl_sh_done = self.a.new_label();
        self.a.jcc(Cc::Ne, lbl_sh_done);
        self.a.mov_rm(R8, RBX, VEC_LEN);
        self.a.mov_rm32(RCX, RBX, VEC_ELEM_SHIFT);
        self.a.shl_r_cl(R8);
        self.a.test_rr(R8, R8);
        let lbl_sh_sync = self.a.new_label();
        self.a.jcc(Cc::E, lbl_sh_sync);
        for reg in 0..6u8 {
            self.a
                .vmovsd_store(MemBase::Reg(RSP), 32 + (reg as i32) * 8, reg);
        }
        self.a.mov_rm(RCX, RBX, VEC_HOST_PTR);
        self.a.mov_rm(RDX, RBX, VEC_DEV_PTR);
        self.a
            .mov_r_rip(RAX, Target::Data(DATA_CUDA_API + CU_DTOH * 8));
        self.a.vzeroupper();
        self.a.call_r(RAX);
        self.a.test_r32(RAX, RAX);
        self.a.jcc(Cc::Ne, self.rt.abort);
        for reg in 0..6u8 {
            self.a
                .vmovsd_load(reg, MemBase::Reg(RSP), 32 + (reg as i32) * 8);
        }
        self.a.bind(lbl_sh_sync);
        self.a.mov_mi32(RBX, VEC_STATE, STATE_SYNCED);
        self.a.bind(lbl_sh_done);
        self.a.mov_rr(RCX, RBX);
        self.a.add_ri(RSP, 88);
        self.a.pop(RSI);
        self.a.pop(RBX);
        self.a.ret();

        // __rt_cuda_launch(rcx = fn, rdx = gx, r8 = gy, r9 = bx, [rsp+32] = by, [rsp+40] = kp)
        self.a.bind(self.rt.cuda_launch);
        self.a.push(RBX);
        self.a.push(RSI);
        self.a.sub_ri(RSP, 104); // (1 + 2)*8 + 104 = 128 (% 16 == 0)
        // Caller stack args before pushes+sub were at [rsp + 104 + 16 + 8 + ...] = [rsp + 128 + 32/40]!
        self.a.mov_rm(RAX, RSP, 128 + 32); // blockDimY
        self.a.mov_rm(RBX, RSP, 128 + 40); // kernelParams
        // cuLaunchKernel args: rcx=fn, rdx=gx, r8=gy, r9=1 (gz)
        self.a.mov_mr(RSP, 32, R9); // blockDimX
        self.a.mov_mr(RSP, 40, RAX); // blockDimY
        self.a.mov_mi32(RSP, 48, 1); // blockDimZ
        self.a.mov_mi32(RSP, 56, 0); // sharedMemBytes
        self.a.mov_mi32(RSP, 64, 0); // hStream
        self.a.mov_mr(RSP, 72, RBX); // kernelParams
        self.a.mov_mi32(RSP, 80, 0); // extra
        self.a.mov_ri32(R9, 1); // gridDimZ
        self.a
            .mov_r_rip(RAX, Target::Data(DATA_CUDA_API + CU_LAUNCH * 8));
        self.a.vzeroupper();
        self.a.call_r(RAX);
        self.a.test_r32(RAX, RAX);
        self.a.jcc(Cc::Ne, self.rt.abort);
        self.a.add_ri(RSP, 104);
        self.a.pop(RSI);
        self.a.pop(RBX);
        self.a.ret();
    }

    pub(super) fn emit_vec_and_math_helpers(&mut self) {
        // 1. __rt_abort
        self.a.bind(self.rt.abort);
        self.a.and_ri(RSP, -16);
        self.a.sub_ri(RSP, 32);
        self.a.mov_ri32(RCX, 1);
        self.a.call_iat(Import::ExitProcess);

        self.emit_alloc_vec_helper(self.rt.alloc_vec, false);
        self.emit_alloc_vec_helper(self.rt.alloc_vec32, true);
        self.emit_sum_helpers(self.rt.sum_worker, self.rt.sum, false);
        self.emit_sum_helpers(self.rt.sum32_worker, self.rt.sum32, true);
        self.emit_dot_helpers(self.rt.dot_worker, self.rt.dot, false);
        self.emit_dot_helpers(self.rt.dot32_worker, self.rt.dot32, true);
        self.emit_matmul_helpers(self.rt.matmul_worker, self.rt.matmul, false);
        self.emit_matmul_helpers(self.rt.matmul32_worker, self.rt.matmul32, true);
    }

    pub(super) fn emit_alloc_vec_helper(&mut self, lbl: Label, is_f32: bool) {
        let elem_shift: u8 = if is_f32 { 2 } else { 3 };
        let elem_bytes: i32 = if is_f32 { 4 } else { 8 };
        let lane_w: i32 = if is_f32 { 8 } else { 4 };
        // (rcx = n_i64, xmm0 = init_f64) -> rax = 64B-aligned header with raw_ptr & rc=1
        self.a.bind(lbl);
        self.a.push(RBX);
        self.a.push(RSI);
        self.a.push(RDI);
        self.a.push(R12);
        self.a.sub_ri(RSP, 40); // (1 + 4)*8 + 40 = 80 (% 16 == 0)
        if is_f32 {
            self.a.vcvtsd2ss(0, 0);
            self.a.vmovd_r_x(RDI, 0);
        } else {
            self.a.vmovq_r_x(RDI, 0);
        }
        let lbl_nonneg_n = self.a.new_label();
        self.a.test_rr(RCX, RCX);
        self.a.jcc(Cc::G, lbl_nonneg_n);
        self.a.xor_r32(RCX);
        self.a.bind(lbl_nonneg_n);
        self.a.mov_ri32(RAX, 1 << 29);
        self.a.cmp_rr(RCX, RAX);
        self.a.jcc(Cc::A, self.rt.abort);
        self.a.mov_rr(RBX, RCX);
        self.a.mov_rr(RSI, RBX);
        self.a.shl_ri(RSI, elem_shift);
        self.a.add_ri(RSI, 96); // <=31 align + 64 header
        self.a.call_iat(Import::GetProcessHeap);
        self.a.mov_rr(RCX, RAX);
        let lbl_nonzero_init = self.a.new_label();
        let lbl_do_alloc = self.a.new_label();
        self.a.test_rr(RDI, RDI);
        self.a.jcc(Cc::Ne, lbl_nonzero_init);
        self.a.mov_ri32(RDX, 8); // HEAP_ZERO_MEMORY
        self.a.jmp(lbl_do_alloc);
        self.a.bind(lbl_nonzero_init);
        self.a.xor_r32(RDX);
        self.a.bind(lbl_do_alloc);
        self.a.mov_rr(R8, RSI);
        self.a.call_iat(Import::HeapAlloc);
        self.a.test_rr(RAX, RAX);
        self.a.jcc(Cc::E, self.rt.abort);
        self.a.mov_rr(R12, RAX); // save exact unaligned raw_ptr for HeapFree!
        self.a.add_ri(RAX, 31);
        self.a.and_ri(RAX, -32);
        self.a.lea_rm(RDX, RAX, 64); // 32-byte aligned host_ptr
        self.a.mov_mr(RAX, VEC_HOST_PTR, RDX);
        self.a.mov_mr(RAX, VEC_LEN, RBX);
        self.a.mov_mi32(RAX, VEC_DEV_PTR, 0);
        self.a.mov_mi32(RAX, VEC_STATE, STATE_HOST_ONLY);
        self.a.mov_mr(RAX, VEC_RAW_PTR, R12);
        self.a.mov_mi32(RAX, VEC_RC, 1);
        self.a.mov_mi32(RAX, VEC_ELEM_SHIFT, elem_shift as i32);

        let lbl_alloc_done = self.a.new_label();
        self.a.test_rr(RDI, RDI);
        self.a.jcc(Cc::E, lbl_alloc_done);
        self.a.test_rr(RBX, RBX);
        self.a.jcc(Cc::E, lbl_alloc_done);
        if is_f32 {
            self.a.vmovd_x_r(0, RDI);
            self.a.vbroadcastss_x(0, 0);
        } else {
            self.a.vmovq_x_r(0, RDI);
            self.a.vex_rr(2, false, true, 1, 0x19, 0, 0, 0); // vbroadcastsd ymm0, xmm0
        }
        self.a.mov_rr(RCX, RBX);
        let lbl_fill4 = self.a.new_label();
        let lbl_fill1_chk = self.a.new_label();
        let lbl_fill1 = self.a.new_label();
        let lbl_fill_done = self.a.new_label();
        self.a.cmp_ri(RCX, lane_w);
        self.a.jcc(Cc::B, lbl_fill1_chk);
        self.a.bind(lbl_fill4);
        if is_f32 {
            self.a.vmovups_store(MemBase::Reg(RDX), 0, 0);
        } else {
            self.a.vmovupd_store(MemBase::Reg(RDX), 0, 0);
        }
        self.a.add_ri(RDX, 32);
        self.a.sub_ri(RCX, lane_w);
        self.a.cmp_ri(RCX, lane_w);
        self.a.jcc(Cc::Ae, lbl_fill4);
        self.a.bind(lbl_fill1_chk);
        self.a.test_rr(RCX, RCX);
        self.a.jcc(Cc::E, lbl_fill_done);
        self.a.bind(lbl_fill1);
        if is_f32 {
            self.a.vmovss_store(MemBase::Reg(RDX), 0, 0);
        } else {
            self.a.vmovsd_store(MemBase::Reg(RDX), 0, 0);
        }
        self.a.add_ri(RDX, elem_bytes);
        self.a.dec_r(RCX);
        self.a.jcc(Cc::Ne, lbl_fill1);
        self.a.bind(lbl_fill_done);
        self.a.vzeroupper();
        self.a.bind(lbl_alloc_done);
        self.a.add_ri(RSP, 40);
        self.a.pop(R12);
        self.a.pop(RDI);
        self.a.pop(RSI);
        self.a.pop(RBX);
        self.a.ret();
    }

    pub(super) fn emit_sum_helpers(&mut self, worker_lbl: Label, main_lbl: Label, is_f32: bool) {
        let elem_shift: u8 = if is_f32 { 2 } else { 3 };
        let elem_bytes: i32 = if is_f32 { 4 } else { 8 };
        let lane_w: i32 = if is_f32 { 8 } else { 4 };
        let unroll_w: i32 = lane_w * 4;
        let k_data = if is_f32 {
            DATA_CUDA_K_SUM32
        } else {
            DATA_CUDA_K_SUM
        };

        // worker(rcx=wid, rdx=nt, r8=ctx: [host_ptr, len, partial[16]])
        self.a.bind(worker_lbl);
        self.a.push(RBX);
        self.a.push(RSI);
        let lbl_sw_empty = self.a.new_label();
        self.a.mov_rm(R9, R8, 8);
        self.a.mov_rr(R10, RCX);
        self.a.mov_rr(R11, RDX);
        self.a.mov_rr(RAX, R10);
        self.a.mul_r(R9);
        self.a.div_r(R11);
        self.a.mov_rr(RBX, RAX);
        self.a.lea_rm(RAX, R10, 1);
        self.a.mul_r(R9);
        self.a.div_r(R11);
        self.a.sub_rr(RAX, RBX);
        self.a.mov_rr(RDX, RAX);
        self.a.vxorpd_rr(0, 0, 0, true);
        self.a.test_rr(RDX, RDX);
        self.a.jcc(Cc::Le, lbl_sw_empty);
        self.a.mov_rm(RCX, R8, 0);
        self.a.shl_ri(RBX, elem_shift);
        self.a.add_rr(RCX, RBX);
        self.a.vxorpd_rr(1, 1, 1, true);
        self.a.vxorpd_rr(2, 2, 2, true);
        self.a.vxorpd_rr(3, 3, 3, true);
        let lbl_s4 = self.a.new_label();
        let lbl_s4l = self.a.new_label();
        let lbl_sh = self.a.new_label();
        let lbl_s1 = self.a.new_label();
        self.a.cmp_ri(RDX, unroll_w);
        self.a.jcc(Cc::B, lbl_s4);
        let lbl_s16 = self.a.new_label();
        self.a.bind(lbl_s16);
        for k in 0..4u8 {
            if is_f32 {
                self.a
                    .vbinps_rm(0x58, k, k, MemBase::Reg(RCX), (k as i32) * 32, true);
            } else {
                self.a
                    .vbin_rm(0x58, k, k, MemBase::Reg(RCX), (k as i32) * 32, true);
            }
        }
        self.a.add_ri(RCX, 128);
        self.a.sub_ri(RDX, unroll_w);
        self.a.cmp_ri(RDX, unroll_w);
        self.a.jcc(Cc::Ae, lbl_s16);
        self.a.bind(lbl_s4);
        self.a.cmp_ri(RDX, lane_w);
        self.a.jcc(Cc::B, lbl_sh);
        self.a.bind(lbl_s4l);
        if is_f32 {
            self.a.vbinps_rm(0x58, 0, 0, MemBase::Reg(RCX), 0, true);
        } else {
            self.a.vbin_rm(0x58, 0, 0, MemBase::Reg(RCX), 0, true);
        }
        self.a.add_ri(RCX, 32);
        self.a.sub_ri(RDX, lane_w);
        self.a.cmp_ri(RDX, lane_w);
        self.a.jcc(Cc::Ae, lbl_s4l);
        self.a.bind(lbl_sh);
        if is_f32 {
            self.a.hsum_ymm0_to_3_f32();
        } else {
            self.a.hsum_ymm0_to_3();
        }
        self.a.test_rr(RDX, RDX);
        self.a.jcc(Cc::E, lbl_sw_empty);
        self.a.bind(lbl_s1);
        if is_f32 {
            self.a.vmovss_load(1, MemBase::Reg(RCX), 0);
            self.a.vcvtss2sd(1, 1);
            self.a.vbin_rr(0x58, 0, 0, 1, false);
        } else {
            self.a.vbin_rm(0x58, 0, 0, MemBase::Reg(RCX), 0, false);
        }
        self.a.add_ri(RCX, elem_bytes);
        self.a.dec_r(RDX);
        self.a.jcc(Cc::Ne, lbl_s1);
        self.a.bind(lbl_sw_empty);
        self.a
            .vmovsd_store(MemBase::Sib { base: R8, idx: R10, scale: 3 }, 16, 0);
        self.a.vzeroupper();
        self.a.pop(RSI);
        self.a.pop(RBX);
        self.a.ret();

        // main(rcx = hdr) -> xmm0 (auto-tiers ST / MT / GPU)
        self.a.bind(main_lbl);
        self.a.push(RBX);
        self.a.push(RSI);
        self.a.sub_ri(RSP, 232); // (1 + 2)*8 + 232 = 256 (% 16 == 0)
        self.a.mov_rr(RBX, RCX);
        self.a.mov_rm(RSI, RBX, VEC_LEN);
        let lbl_sum_zero = self.a.new_label();
        self.a.test_rr(RSI, RSI);
        self.a.jcc(Cc::Le, lbl_sum_zero);

        let lbl_sum_gpu = self.a.new_label();
        let lbl_sum_cpu = self.a.new_label();
        self.a.cmp_ri(RSI, GPU_VEC_THRESH);
        self.a.jcc(Cc::Ge, lbl_sum_gpu);
        self.a.cmp_ri(RSI, GPU_RESIDENT_MIN_LEN);
        self.a.jcc(Cc::L, lbl_sum_cpu);
        self.a.cmp_mi32(RBX, VEC_STATE, STATE_DEV_DIRTY);
        self.a.jcc(Cc::E, lbl_sum_gpu);
        self.a.cmp_mi32(RBX, VEC_STATE, STATE_SYNCED);
        self.a.jcc(Cc::E, lbl_sum_gpu);
        self.a.jmp(lbl_sum_cpu);

        self.a.bind(lbl_sum_gpu);
        self.a.call_lbl(self.rt.cuda_init);
        self.a.test_rr(RAX, RAX);
        self.a.jcc(Cc::E, lbl_sum_cpu);
        self.emit_trace_1d(
            if is_f32 {
                self.rt.t_gpu_fp32
            } else {
                self.rt.t_gpu_fp64
            },
            RSI,
        );
        self.a.mov_rr(RCX, RBX);
        self.a.mov_ri32(RDX, 1);
        self.a.call_lbl(self.rt.vec_ensure_dev);
        self.a.mov_mr(RSP, 64, RSI);
        self.a.mov_rm(RAX, RBX, VEC_DEV_PTR);
        self.a.mov_mr(RSP, 72, RAX);
        self.a.mov_r_rip(RAX, Target::Data(DATA_CUDA_SCRATCH));
        self.a.mov_mr(RSP, 80, RAX);
        for p in 0..3 {
            self.a.lea_rm(RAX, RSP, 64 + p * 8);
            self.a.mov_mr(RSP, 96 + p * 8, RAX);
        }
        self.a.lea_rm(RAX, RSI, 255);
        self.a.xor_r32(RDX);
        self.a.mov_ri32(RCX, 256);
        self.a.div_r(RCX);
        self.a.cmp_ri(RAX, CUDA_SCRATCH_BLOCKS as i32);
        let lbl_sg_ok = self.a.new_label();
        self.a.jcc(Cc::Be, lbl_sg_ok);
        self.a.mov_ri32(RAX, CUDA_SCRATCH_BLOCKS as u32);
        self.a.bind(lbl_sg_ok);
        self.a.mov_rr(RSI, RAX);
        self.a.mov_r_rip(RCX, Target::Data(k_data));
        self.a.mov_rr(RDX, RSI);
        self.a.mov_ri32(R8, 1);
        self.a.mov_ri32(R9, 256);
        self.a.mov_mi32(RSP, 32, 1);
        self.a.lea_rm(RAX, RSP, 96);
        self.a.mov_mr(RSP, 40, RAX);
        self.a.call_lbl(self.rt.cuda_launch);

        self.a.mov_r_rip(RCX, Target::Data(DATA_CUDA_HBUF));
        self.a.mov_r_rip(RDX, Target::Data(DATA_CUDA_SCRATCH));
        self.a.mov_rr(R8, RSI);
        self.a.shl_ri(R8, 3);
        self.a.mov_r_rip(RAX, Target::Data(DATA_CUDA_API + CU_DTOH * 8));
        self.a.vzeroupper();
        self.a.call_r(RAX);
        self.a.test_r32(RAX, RAX);
        self.a.jcc(Cc::Ne, self.rt.abort);
        self.a.vxorpd_rr(0, 0, 0, false);
        self.a.mov_r_rip(RDX, Target::Data(DATA_CUDA_HBUF));
        let lbl_sg_red = self.a.new_label();
        self.a.bind(lbl_sg_red);
        self.a.vbin_rm(0x58, 0, 0, MemBase::Reg(RDX), 0, false);
        self.a.add_ri(RDX, 8);
        self.a.dec_r(RSI);
        self.a.jcc(Cc::Ne, lbl_sg_red);
        let lbl_sum_ret = self.a.new_label();
        self.a.jmp(lbl_sum_ret);

        self.a.bind(lbl_sum_cpu);
        self.a.mov_rr(RCX, RBX);
        self.a.call_lbl(self.rt.vec_sync_host);
        self.a.mov_rm(RAX, RBX, VEC_HOST_PTR);
        self.a.mov_mr(RSP, 64, RAX);
        self.a.mov_mr(RSP, 72, RSI);
        let lbl_sum_mt = self.a.new_label();
        self.a.cmp_ri(RSI, MT_VEC_THRESH);
        self.a.jcc(Cc::Ge, lbl_sum_mt);
        self.emit_trace_1d(
            if is_f32 {
                self.rt.t_st_fp32
            } else {
                self.rt.t_st_fp64
            },
            RSI,
        );
        self.a.xor_r32(RCX);
        self.a.mov_ri32(RDX, 1);
        self.a.lea_rm(R8, RSP, 64);
        self.a.call_lbl(worker_lbl);
        self.a.vmovsd_load(0, MemBase::Reg(RSP), 80);
        self.a.jmp(lbl_sum_ret);

        self.a.bind(lbl_sum_mt);
        self.emit_trace_1d(
            if is_f32 {
                self.rt.t_mt_fp32
            } else {
                self.rt.t_mt_fp64
            },
            RSI,
        );
        self.a.lea_lbl(RCX, worker_lbl);
        self.a.lea_rm(RDX, RSP, 64);
        self.a.call_lbl(self.rt.pool_run);
        self.a.vxorpd_rr(0, 0, 0, false);
        self.a.mov_r_rip(RCX, Target::Data(DATA_POOL_N));
        self.a.lea_rm(RDX, RSP, 80);
        let lbl_sm_red = self.a.new_label();
        self.a.bind(lbl_sm_red);
        self.a.vbin_rm(0x58, 0, 0, MemBase::Reg(RDX), 0, false);
        self.a.add_ri(RDX, 8);
        self.a.dec_r(RCX);
        self.a.jcc(Cc::Ne, lbl_sm_red);
        self.a.jmp(lbl_sum_ret);

        self.a.bind(lbl_sum_zero);
        self.a.vxorpd_rr(0, 0, 0, false);

        self.a.bind(lbl_sum_ret);
        self.a.vzeroupper();
        self.a.add_ri(RSP, 232);
        self.a.pop(RSI);
        self.a.pop(RBX);
        self.a.ret();
    }

    pub(super) fn emit_dot_helpers(&mut self, worker_lbl: Label, main_lbl: Label, is_f32: bool) {
        let elem_shift: u8 = if is_f32 { 2 } else { 3 };
        let elem_bytes: i32 = if is_f32 { 4 } else { 8 };
        let lane_w: i32 = if is_f32 { 8 } else { 4 };
        let unroll_w: i32 = lane_w * 4;
        let k_data = if is_f32 {
            DATA_CUDA_K_DOT32
        } else {
            DATA_CUDA_K_DOT
        };

        // worker(rcx=wid, rdx=nt, r8=ctx: [a_ptr, b_ptr, len, partial[16]])
        self.a.bind(worker_lbl);
        self.a.push(RBX);
        self.a.push(RSI);
        self.a.push(RDI);
        let lbl_dw_empty = self.a.new_label();
        self.a.mov_rm(R9, R8, 16);
        self.a.mov_rr(R10, RCX);
        self.a.mov_rr(R11, RDX);
        self.a.mov_rr(RAX, R10);
        self.a.mul_r(R9);
        self.a.div_r(R11);
        self.a.mov_rr(RBX, RAX);
        self.a.lea_rm(RAX, R10, 1);
        self.a.mul_r(R9);
        self.a.div_r(R11);
        self.a.sub_rr(RAX, RBX);
        self.a.mov_rr(RSI, RAX);
        self.a.vxorpd_rr(0, 0, 0, true);
        self.a.test_rr(RSI, RSI);
        self.a.jcc(Cc::Le, lbl_dw_empty);
        self.a.shl_ri(RBX, elem_shift);
        self.a.mov_rm(RCX, R8, 0);
        self.a.add_rr(RCX, RBX);
        self.a.mov_rm(RDX, R8, 8);
        self.a.add_rr(RDX, RBX);
        self.a.vxorpd_rr(1, 1, 1, true);
        self.a.vxorpd_rr(2, 2, 2, true);
        self.a.vxorpd_rr(3, 3, 3, true);
        let lbl_d4 = self.a.new_label();
        let lbl_d4l = self.a.new_label();
        let lbl_dh = self.a.new_label();
        let lbl_d1 = self.a.new_label();
        self.a.cmp_ri(RSI, unroll_w);
        self.a.jcc(Cc::B, lbl_d4);
        let lbl_d16 = self.a.new_label();
        self.a.bind(lbl_d16);
        for k in 0..4u8 {
            let tmp = 4 + (k & 1);
            let off = (k as i32) * 32;
            if is_f32 {
                self.a.vmovups_load(tmp, MemBase::Reg(RCX), off);
                self.a.vfma231ps_rm(k, tmp, MemBase::Reg(RDX), off, true);
            } else {
                self.a.vmovupd_load(tmp, MemBase::Reg(RCX), off);
                self.a.vfma231_rm(k, tmp, MemBase::Reg(RDX), off, true);
            }
        }
        self.a.add_ri(RCX, 128);
        self.a.add_ri(RDX, 128);
        self.a.sub_ri(RSI, unroll_w);
        self.a.cmp_ri(RSI, unroll_w);
        self.a.jcc(Cc::Ae, lbl_d16);
        self.a.bind(lbl_d4);
        self.a.cmp_ri(RSI, lane_w);
        self.a.jcc(Cc::B, lbl_dh);
        self.a.bind(lbl_d4l);
        if is_f32 {
            self.a.vmovups_load(4, MemBase::Reg(RCX), 0);
            self.a.vfma231ps_rm(0, 4, MemBase::Reg(RDX), 0, true);
        } else {
            self.a.vmovupd_load(4, MemBase::Reg(RCX), 0);
            self.a.vfma231_rm(0, 4, MemBase::Reg(RDX), 0, true);
        }
        self.a.add_ri(RCX, 32);
        self.a.add_ri(RDX, 32);
        self.a.sub_ri(RSI, lane_w);
        self.a.cmp_ri(RSI, lane_w);
        self.a.jcc(Cc::Ae, lbl_d4l);
        self.a.bind(lbl_dh);
        if is_f32 {
            self.a.hsum_ymm0_to_3_f32();
        } else {
            self.a.hsum_ymm0_to_3();
        }
        self.a.test_rr(RSI, RSI);
        self.a.jcc(Cc::E, lbl_dw_empty);
        self.a.bind(lbl_d1);
        if is_f32 {
            self.a.vmovss_load(4, MemBase::Reg(RCX), 0);
            self.a.vcvtss2sd(4, 4);
            self.a.vmovss_load(5, MemBase::Reg(RDX), 0);
            self.a.vcvtss2sd(5, 5);
            self.a.vfma231_rr(0, 4, 5, false);
        } else {
            self.a.vmovsd_load(4, MemBase::Reg(RCX), 0);
            self.a.vfma231_rm(0, 4, MemBase::Reg(RDX), 0, false);
        }
        self.a.add_ri(RCX, elem_bytes);
        self.a.add_ri(RDX, elem_bytes);
        self.a.dec_r(RSI);
        self.a.jcc(Cc::Ne, lbl_d1);
        self.a.bind(lbl_dw_empty);
        self.a
            .vmovsd_store(MemBase::Sib { base: R8, idx: R10, scale: 3 }, 24, 0);
        self.a.vzeroupper();
        self.a.pop(RDI);
        self.a.pop(RSI);
        self.a.pop(RBX);
        self.a.ret();

        // main(rcx = a, rdx = b) -> xmm0 (auto-tiers ST / MT / GPU)
        self.a.bind(main_lbl);
        self.a.push(RBX);
        self.a.push(RSI);
        self.a.push(RDI);
        self.a.sub_ri(RSP, 224); // (1 + 3)*8 + 224 = 256 (% 16 == 0)
        self.a.mov_rr(RBX, RCX);
        self.a.mov_rr(RDI, RDX);
        self.a.mov_rm(RSI, RBX, VEC_LEN);
        self.a.cmp_rm(RSI, RDI, VEC_LEN);
        self.a.jcc(Cc::Ne, self.rt.abort);
        let lbl_dot_zero = self.a.new_label();
        self.a.test_rr(RSI, RSI);
        self.a.jcc(Cc::Le, lbl_dot_zero);

        let lbl_dot_gpu = self.a.new_label();
        let lbl_dot_cpu = self.a.new_label();
        self.a.cmp_ri(RSI, GPU_VEC_THRESH);
        self.a.jcc(Cc::Ge, lbl_dot_gpu);
        self.a.cmp_ri(RSI, GPU_RESIDENT_MIN_LEN);
        self.a.jcc(Cc::L, lbl_dot_cpu);
        self.a.cmp_mi32(RBX, VEC_STATE, STATE_DEV_DIRTY);
        self.a.jcc(Cc::E, lbl_dot_gpu);
        self.a.cmp_mi32(RBX, VEC_STATE, STATE_SYNCED);
        self.a.jcc(Cc::E, lbl_dot_gpu);
        self.a.cmp_mi32(RDI, VEC_STATE, STATE_DEV_DIRTY);
        self.a.jcc(Cc::E, lbl_dot_gpu);
        self.a.cmp_mi32(RDI, VEC_STATE, STATE_SYNCED);
        self.a.jcc(Cc::E, lbl_dot_gpu);
        self.a.jmp(lbl_dot_cpu);

        self.a.bind(lbl_dot_gpu);
        self.a.call_lbl(self.rt.cuda_init);
        self.a.test_rr(RAX, RAX);
        self.a.jcc(Cc::E, lbl_dot_cpu);
        self.emit_trace_1d(
            if is_f32 {
                self.rt.t_gpu_fp32
            } else {
                self.rt.t_gpu_fp64
            },
            RSI,
        );
        self.a.mov_rr(RCX, RBX);
        self.a.mov_ri32(RDX, 1);
        self.a.call_lbl(self.rt.vec_ensure_dev);
        self.a.mov_rr(RCX, RDI);
        self.a.mov_ri32(RDX, 1);
        self.a.call_lbl(self.rt.vec_ensure_dev);

        self.a.mov_mr(RSP, 64, RSI);
        self.a.mov_rm(RAX, RBX, VEC_DEV_PTR);
        self.a.mov_mr(RSP, 72, RAX);
        self.a.mov_rm(RAX, RDI, VEC_DEV_PTR);
        self.a.mov_mr(RSP, 80, RAX);
        self.a.mov_r_rip(RAX, Target::Data(DATA_CUDA_SCRATCH));
        self.a.mov_mr(RSP, 88, RAX);
        for p in 0..4 {
            self.a.lea_rm(RAX, RSP, 64 + p * 8);
            self.a.mov_mr(RSP, 96 + p * 8, RAX);
        }
        self.a.lea_rm(RAX, RSI, 255);
        self.a.xor_r32(RDX);
        self.a.mov_ri32(RCX, 256);
        self.a.div_r(RCX);
        self.a.cmp_ri(RAX, CUDA_SCRATCH_BLOCKS as i32);
        let lbl_dg_ok = self.a.new_label();
        self.a.jcc(Cc::Be, lbl_dg_ok);
        self.a.mov_ri32(RAX, CUDA_SCRATCH_BLOCKS as u32);
        self.a.bind(lbl_dg_ok);
        self.a.mov_rr(RSI, RAX);
        self.a.mov_r_rip(RCX, Target::Data(k_data));
        self.a.mov_rr(RDX, RSI);
        self.a.mov_ri32(R8, 1);
        self.a.mov_ri32(R9, 256);
        self.a.mov_mi32(RSP, 32, 1);
        self.a.lea_rm(RAX, RSP, 96);
        self.a.mov_mr(RSP, 40, RAX);
        self.a.call_lbl(self.rt.cuda_launch);

        self.a.mov_r_rip(RCX, Target::Data(DATA_CUDA_HBUF));
        self.a.mov_r_rip(RDX, Target::Data(DATA_CUDA_SCRATCH));
        self.a.mov_rr(R8, RSI);
        self.a.shl_ri(R8, 3);
        self.a.mov_r_rip(RAX, Target::Data(DATA_CUDA_API + CU_DTOH * 8));
        self.a.vzeroupper();
        self.a.call_r(RAX);
        self.a.test_r32(RAX, RAX);
        self.a.jcc(Cc::Ne, self.rt.abort);
        self.a.vxorpd_rr(0, 0, 0, false);
        self.a.mov_r_rip(RDX, Target::Data(DATA_CUDA_HBUF));
        let lbl_dg_red = self.a.new_label();
        self.a.bind(lbl_dg_red);
        self.a.vbin_rm(0x58, 0, 0, MemBase::Reg(RDX), 0, false);
        self.a.add_ri(RDX, 8);
        self.a.dec_r(RSI);
        self.a.jcc(Cc::Ne, lbl_dg_red);
        let lbl_dot_ret = self.a.new_label();
        self.a.jmp(lbl_dot_ret);

        self.a.bind(lbl_dot_cpu);
        self.a.mov_rr(RCX, RBX);
        self.a.call_lbl(self.rt.vec_sync_host);
        self.a.mov_rr(RCX, RDI);
        self.a.call_lbl(self.rt.vec_sync_host);
        self.a.mov_rm(RAX, RBX, VEC_HOST_PTR);
        self.a.mov_mr(RSP, 64, RAX);
        self.a.mov_rm(RAX, RDI, VEC_HOST_PTR);
        self.a.mov_mr(RSP, 72, RAX);
        self.a.mov_mr(RSP, 80, RSI);
        let lbl_dot_mt = self.a.new_label();
        self.a.cmp_ri(RSI, MT_VEC_THRESH);
        self.a.jcc(Cc::Ge, lbl_dot_mt);
        self.emit_trace_1d(
            if is_f32 {
                self.rt.t_st_fp32
            } else {
                self.rt.t_st_fp64
            },
            RSI,
        );
        self.a.xor_r32(RCX);
        self.a.mov_ri32(RDX, 1);
        self.a.lea_rm(R8, RSP, 64);
        self.a.call_lbl(worker_lbl);
        self.a.vmovsd_load(0, MemBase::Reg(RSP), 88);
        self.a.jmp(lbl_dot_ret);

        self.a.bind(lbl_dot_mt);
        self.emit_trace_1d(
            if is_f32 {
                self.rt.t_mt_fp32
            } else {
                self.rt.t_mt_fp64
            },
            RSI,
        );
        self.a.lea_lbl(RCX, worker_lbl);
        self.a.lea_rm(RDX, RSP, 64);
        self.a.call_lbl(self.rt.pool_run);
        self.a.vxorpd_rr(0, 0, 0, false);
        self.a.mov_r_rip(RCX, Target::Data(DATA_POOL_N));
        self.a.lea_rm(RDX, RSP, 88);
        let lbl_dm_red = self.a.new_label();
        self.a.bind(lbl_dm_red);
        self.a.vbin_rm(0x58, 0, 0, MemBase::Reg(RDX), 0, false);
        self.a.add_ri(RDX, 8);
        self.a.dec_r(RCX);
        self.a.jcc(Cc::Ne, lbl_dm_red);
        self.a.jmp(lbl_dot_ret);

        self.a.bind(lbl_dot_zero);
        self.a.vxorpd_rr(0, 0, 0, false);

        self.a.bind(lbl_dot_ret);
        self.a.vzeroupper();
        self.a.add_ri(RSP, 224);
        self.a.pop(RDI);
        self.a.pop(RSI);
        self.a.pop(RBX);
        self.a.ret();
    }

    pub(super) fn emit_matmul_helpers(&mut self, worker_lbl: Label, main_lbl: Label, is_f32: bool) {
        let elem_shift: u8 = if is_f32 { 2 } else { 3 };
        let elem_bytes: i32 = if is_f32 { 4 } else { 8 };
        let lane_w: i32 = if is_f32 { 8 } else { 4 };
        let unroll_w: i32 = lane_w * 4;
        let alloc_lbl = if is_f32 {
            self.rt.alloc_vec32
        } else {
            self.rt.alloc_vec
        };
        let gpu_thresh = if is_f32 {
            GPU_MATMUL32_THRESH
        } else {
            GPU_MATMUL_THRESH
        };

        // worker(rcx=wid, rdx=nt, r8=ctx: [a_ptr, b_ptr, c_ptr, m, k, n])
        self.a.bind(worker_lbl);
        self.a.push(RBX);
        self.a.push(RSI);
        self.a.push(RDI);
        self.a.push(R12);
        self.a.push(R13);
        self.a.push(R14);
        self.a.push(R15);
        self.a.mov_rm(R9, R8, 24);
        self.a.mov_rr(R10, RCX);
        self.a.mov_rr(R11, RDX);
        self.a.mov_rr(RAX, R10);
        self.a.mul_r(R9);
        self.a.div_r(R11);
        self.a.mov_rr(R12, RAX);
        self.a.lea_rm(RAX, R10, 1);
        self.a.mul_r(R9);
        self.a.div_r(R11);
        self.a.mov_rr(R13, RAX);
        let lbl_mw_done = self.a.new_label();
        self.a.cmp_rr(R12, R13);
        self.a.jcc(Cc::Ge, lbl_mw_done);

        self.a.mov_rm(R14, R8, 32); // k
        self.a.mov_rm(R15, R8, 40); // n
        let lbl_row_loop = self.a.new_label();
        let lbl_k_loop = self.a.new_label();
        let lbl_k_next = self.a.new_label();
        let lbl_j16 = self.a.new_label();
        let lbl_j4_chk = self.a.new_label();
        let lbl_j4 = self.a.new_label();
        let lbl_j1_chk = self.a.new_label();
        let lbl_j1 = self.a.new_label();

        self.a.bind(lbl_row_loop);
        self.a.mov_rr(RAX, R12);
        self.a.imul_rr(RAX, R14);
        self.a.shl_ri(RAX, elem_shift);
        self.a.mov_rm(R9, R8, 0);
        self.a.add_rr(R9, RAX);

        self.a.mov_rr(RBX, R12);
        self.a.imul_rr(RBX, R15);
        self.a.shl_ri(RBX, elem_shift);
        self.a.mov_rm(R10, R8, 16);
        self.a.add_rr(R10, RBX);

        self.a.mov_rm(R11, R8, 8);
        self.a.xor_r32(RCX);

        self.a.bind(lbl_k_loop);
        if is_f32 {
            self.a.vbroadcastss_m(4, R9, 0);
        } else {
            self.a.vbroadcastsd_m(4, R9, 0);
        }
        self.a.mov_rr(RSI, R10);
        self.a.mov_rr(RDI, R11);
        self.a.mov_rr(RDX, R15);

        self.a.cmp_ri(RDX, unroll_w);
        self.a.jcc(Cc::B, lbl_j4_chk);
        self.a.bind(lbl_j16);
        for u in 0..4i32 {
            let off = u * 32;
            if is_f32 {
                self.a.vmovups_load(u as u8, MemBase::Reg(RSI), off);
                self.a
                    .vfma231ps_rm(u as u8, 4, MemBase::Reg(RDI), off, true);
                self.a.vmovups_store(MemBase::Reg(RSI), off, u as u8);
            } else {
                self.a.vmovupd_load(u as u8, MemBase::Reg(RSI), off);
                self.a
                    .vfma231_rm(u as u8, 4, MemBase::Reg(RDI), off, true);
                self.a.vmovupd_store(MemBase::Reg(RSI), off, u as u8);
            }
        }
        self.a.add_ri(RSI, 128);
        self.a.add_ri(RDI, 128);
        self.a.sub_ri(RDX, unroll_w);
        self.a.cmp_ri(RDX, unroll_w);
        self.a.jcc(Cc::Ae, lbl_j16);

        self.a.bind(lbl_j4_chk);
        self.a.cmp_ri(RDX, lane_w);
        self.a.jcc(Cc::B, lbl_j1_chk);
        self.a.bind(lbl_j4);
        if is_f32 {
            self.a.vmovups_load(0, MemBase::Reg(RSI), 0);
            self.a.vfma231ps_rm(0, 4, MemBase::Reg(RDI), 0, true);
            self.a.vmovups_store(MemBase::Reg(RSI), 0, 0);
        } else {
            self.a.vmovupd_load(0, MemBase::Reg(RSI), 0);
            self.a.vfma231_rm(0, 4, MemBase::Reg(RDI), 0, true);
            self.a.vmovupd_store(MemBase::Reg(RSI), 0, 0);
        }
        self.a.add_ri(RSI, 32);
        self.a.add_ri(RDI, 32);
        self.a.sub_ri(RDX, lane_w);
        self.a.cmp_ri(RDX, lane_w);
        self.a.jcc(Cc::Ae, lbl_j4);

        self.a.bind(lbl_j1_chk);
        self.a.test_rr(RDX, RDX);
        self.a.jcc(Cc::E, lbl_k_next);
        self.a.bind(lbl_j1);
        if is_f32 {
            self.a.vmovss_load(0, MemBase::Reg(RSI), 0);
            self.a.vfma231ps_rm(0, 4, MemBase::Reg(RDI), 0, false);
            self.a.vmovss_store(MemBase::Reg(RSI), 0, 0);
        } else {
            self.a.vmovsd_load(0, MemBase::Reg(RSI), 0);
            self.a.vfma231_rm(0, 4, MemBase::Reg(RDI), 0, false);
            self.a.vmovsd_store(MemBase::Reg(RSI), 0, 0);
        }
        self.a.add_ri(RSI, elem_bytes);
        self.a.add_ri(RDI, elem_bytes);
        self.a.dec_r(RDX);
        self.a.jcc(Cc::Ne, lbl_j1);

        self.a.bind(lbl_k_next);
        self.a.add_ri(R9, elem_bytes);
        self.a.mov_rr(RAX, R15);
        self.a.shl_ri(RAX, elem_shift);
        self.a.add_rr(R11, RAX);
        self.a.inc_r(RCX);
        self.a.cmp_rr(RCX, R14);
        self.a.jcc(Cc::L, lbl_k_loop);

        self.a.inc_r(R12);
        self.a.cmp_rr(R12, R13);
        self.a.jcc(Cc::L, lbl_row_loop);

        self.a.bind(lbl_mw_done);
        self.a.vzeroupper();
        self.a.pop(R15);
        self.a.pop(R14);
        self.a.pop(R13);
        self.a.pop(R12);
        self.a.pop(RDI);
        self.a.pop(RSI);
        self.a.pop(RBX);
        self.a.ret();

        // main(rcx=a, rdx=b, r8=m, r9=k, [rsp+32]=n) -> rax=c
        self.a.bind(main_lbl);
        self.a.push(RBX);
        self.a.push(RSI);
        self.a.push(RDI);
        self.a.push(R12);
        self.a.push(R13);
        self.a.push(R14);
        self.a.push(R15);
        self.a.sub_ri(RSP, 224); // (1 + 7)*8 + 224 = 288 (% 16 == 0)
        self.a.mov_rr(R12, RCX); // a_hdr
        self.a.mov_rr(R13, RDX); // b_hdr
        self.a.mov_rr(R14, R8); // m
        self.a.mov_rr(R15, R9); // k
        self.a.mov_rm(RBX, RSP, 320); // n

        self.a.test_rr(R14, R14);
        self.a.jcc(Cc::S, self.rt.abort);
        self.a.test_rr(R15, R15);
        self.a.jcc(Cc::S, self.rt.abort);
        self.a.test_rr(RBX, RBX);
        self.a.jcc(Cc::S, self.rt.abort);

        self.a.mov_rr(RAX, R14);
        self.a.imul_rr(RAX, R15);
        self.a.jo(self.rt.abort);
        self.a.cmp_rm(RAX, R12, VEC_LEN);
        self.a.jcc(Cc::Ne, self.rt.abort);

        self.a.mov_rr(RAX, R15);
        self.a.imul_rr(RAX, RBX);
        self.a.jo(self.rt.abort);
        self.a.cmp_rm(RAX, R13, VEC_LEN);
        self.a.jcc(Cc::Ne, self.rt.abort);

        self.a.mov_rr(RCX, R14);
        self.a.imul_rr(RCX, RBX);
        self.a.jo(self.rt.abort);
        self.a.mov_rr(RSI, RCX);
        self.a.vxorpd_rr(0, 0, 0, false);
        self.a.call_lbl(alloc_lbl);
        self.a.mov_rr(RDI, RAX);

        let lbl_mm_ret = self.a.new_label();
        self.a.test_rr(RSI, RSI);
        self.a.jcc(Cc::E, lbl_mm_ret);
        self.a.test_rr(R15, R15);
        self.a.jcc(Cc::E, lbl_mm_ret);

        self.a.mov_rr(RAX, R14);
        self.a.imul_rr(RAX, R15);
        self.a.imul_rr(RAX, RBX);
        let lbl_mm_gpu = self.a.new_label();
        let lbl_mm_cpu = self.a.new_label();
        self.a.jo(lbl_mm_gpu);
        self.a.mov_ri64(RCX, gpu_thresh as u64);
        self.a.cmp_rr(RAX, RCX);
        self.a.jcc(Cc::Ge, lbl_mm_gpu);
        self.a.cmp_ri(RAX, 32_768);
        self.a.jcc(Cc::L, lbl_mm_cpu);
        self.a.cmp_mi32(R12, VEC_STATE, STATE_DEV_DIRTY);
        self.a.jcc(Cc::E, lbl_mm_gpu);
        self.a.cmp_mi32(R13, VEC_STATE, STATE_DEV_DIRTY);
        self.a.jcc(Cc::E, lbl_mm_gpu);
        self.a.jmp(lbl_mm_cpu);

        // GPU tiled / Tensor Core WMMA matmul
        self.a.bind(lbl_mm_gpu);
        self.a.call_lbl(self.rt.cuda_init);
        self.a.test_rr(RAX, RAX);
        self.a.jcc(Cc::E, lbl_mm_cpu);
        self.emit_trace_mm(
            if is_f32 && self.opts.strict_fp32 {
                self.rt.t_gpu_fp32_mm
            } else if is_f32 {
                self.rt.t_gpu_wmma
            } else {
                self.rt.t_gpu_fp64
            },
            R14,
            R15,
            RBX,
        );
        self.a.mov_rr(RCX, R12);
        self.a.mov_ri32(RDX, 1);
        self.a.call_lbl(self.rt.vec_ensure_dev);
        self.a.mov_rr(RCX, R13);
        self.a.mov_ri32(RDX, 1);
        self.a.call_lbl(self.rt.vec_ensure_dev);
        self.a.mov_rr(RCX, RDI);
        self.a.xor_r32(RDX);
        self.a.call_lbl(self.rt.vec_ensure_dev);

        self.a.mov_rm(RAX, R12, VEC_DEV_PTR);
        self.a.mov_mr(RSP, 64, RAX);
        self.a.mov_rm(RAX, R13, VEC_DEV_PTR);
        self.a.mov_mr(RSP, 72, RAX);
        self.a.mov_rm(RAX, RDI, VEC_DEV_PTR);
        self.a.mov_mr(RSP, 80, RAX);
        self.a.mov_mr(RSP, 88, R14);
        self.a.mov_mr(RSP, 96, R15);
        self.a.mov_mr(RSP, 104, RBX);
        for p in 0..6 {
            self.a.lea_rm(RAX, RSP, 64 + p * 8);
            self.a.mov_mr(RSP, 112 + p * 8, RAX);
        }
        if is_f32 && self.opts.strict_fp32 {
            // k_matmul32_fp32: 32x32 CTA tile, block = (16, 16) pure IEEE FP32
            self.a.lea_rm(RAX, RBX, 31);
            self.a.xor_r32(RDX);
            self.a.mov_ri32(RCX, 32);
            self.a.div_r(RCX);
            self.a.mov_rr(RSI, RAX); // gx
            self.a.lea_rm(RAX, R14, 31);
            self.a.xor_r32(RDX);
            self.a.div_r(RCX); // gy

            self.a.mov_r_rip(RCX, Target::Data(DATA_CUDA_K_MATMUL32));
            self.a.mov_rr(RDX, RSI);
            self.a.mov_rr(R8, RAX);
            self.a.mov_ri32(R9, 16);
            self.a.mov_mi32(RSP, 32, 16);
        } else if is_f32 {
            // k_matmul32: 64x64 CTA tile, block = (128, 1) TF32 Tensor Core WMMA
            self.a.lea_rm(RAX, RBX, 63);
            self.a.xor_r32(RDX);
            self.a.mov_ri32(RCX, 64);
            self.a.div_r(RCX);
            self.a.mov_rr(RSI, RAX); // gx
            self.a.lea_rm(RAX, R14, 63);
            self.a.xor_r32(RDX);
            self.a.div_r(RCX); // gy

            self.a.mov_r_rip(RCX, Target::Data(DATA_CUDA_K_MATMUL32));
            self.a.mov_rr(RDX, RSI);
            self.a.mov_rr(R8, RAX);
            self.a.mov_ri32(R9, 128);
            self.a.mov_mi32(RSP, 32, 1);
        } else {
            // k_matmul: 16x16 CTA tile, block = (16, 16) FP64
            self.a.lea_rm(RAX, RBX, 15);
            self.a.xor_r32(RDX);
            self.a.mov_ri32(RCX, 16);
            self.a.div_r(RCX);
            self.a.mov_rr(RSI, RAX);
            self.a.lea_rm(RAX, R14, 15);
            self.a.xor_r32(RDX);
            self.a.div_r(RCX);

            self.a.mov_r_rip(RCX, Target::Data(DATA_CUDA_K_MATMUL));
            self.a.mov_rr(RDX, RSI);
            self.a.mov_rr(R8, RAX);
            self.a.mov_ri32(R9, 16);
            self.a.mov_mi32(RSP, 32, 16);
        }
        self.a.lea_rm(RAX, RSP, 112);
        self.a.mov_mr(RSP, 40, RAX);
        self.a.call_lbl(self.rt.cuda_launch);
        self.a.mov_mi32(RDI, VEC_STATE, STATE_DEV_DIRTY);
        self.a.jmp(lbl_mm_ret);

        // CPU matmul (ST / MT)
        self.a.bind(lbl_mm_cpu);
        self.a.mov_rr(RCX, R12);
        self.a.call_lbl(self.rt.vec_sync_host);
        self.a.mov_rr(RCX, R13);
        self.a.call_lbl(self.rt.vec_sync_host);

        self.a.mov_rm(RAX, R12, VEC_HOST_PTR);
        self.a.mov_mr(RSP, 64, RAX);
        self.a.mov_rm(RAX, R13, VEC_HOST_PTR);
        self.a.mov_mr(RSP, 72, RAX);
        self.a.mov_rm(RAX, RDI, VEC_HOST_PTR);
        self.a.mov_mr(RSP, 80, RAX);
        self.a.mov_mr(RSP, 88, R14);
        self.a.mov_mr(RSP, 96, R15);
        self.a.mov_mr(RSP, 104, RBX);

        self.a.mov_rr(RAX, R14);
        self.a.imul_rr(RAX, R15);
        self.a.imul_rr(RAX, RBX);
        let lbl_mm_mt = self.a.new_label();
        self.a.jo(lbl_mm_mt);
        self.a.cmp_ri(RAX, MT_MATMUL_THRESH as i32);
        self.a.jcc(Cc::Ge, lbl_mm_mt);

        self.emit_trace_mm(
            if is_f32 {
                self.rt.t_st_fp32
            } else {
                self.rt.t_st_fp64
            },
            R14,
            R15,
            RBX,
        );
        self.a.xor_r32(RCX);
        self.a.mov_ri32(RDX, 1);
        self.a.lea_rm(R8, RSP, 64);
        self.a.call_lbl(worker_lbl);
        self.a.jmp(lbl_mm_ret);

        self.a.bind(lbl_mm_mt);
        self.emit_trace_mm(
            if is_f32 {
                self.rt.t_mt_fp32
            } else {
                self.rt.t_mt_fp64
            },
            R14,
            R15,
            RBX,
        );
        self.a.lea_lbl(RCX, worker_lbl);
        self.a.lea_rm(RDX, RSP, 64);
        self.a.call_lbl(self.rt.pool_run);

        self.a.bind(lbl_mm_ret);
        self.a.mov_rr(RAX, RDI);
        self.a.add_ri(RSP, 224);
        self.a.pop(R15);
        self.a.pop(R14);
        self.a.pop(R13);
        self.a.pop(R12);
        self.a.pop(RDI);
        self.a.pop(RSI);
        self.a.pop(RBX);
        self.a.ret();
    }

    pub(super) fn emit_nonmath_helpers(&mut self) {
        // __rt_spin_ns(rcx = ns): calibrated sub-microsecond QPC busy-wait
        self.a.bind(self.rt.spin_ns);
        let lbl_spin_ret = self.a.new_label();
        self.a.test_rr(RCX, RCX);
        self.a.jcc(Cc::E, lbl_spin_ret);
        self.a.push(RBX);
        self.a.push(RSI);
        self.a.sub_ri(RSP, 40); // (1 + 2)*8 + 40 = 64 (% 16 == 0)
        self.a.mov_rr(RAX, RCX);
        self.a.mov_r_rip(RCX, Target::Data(DATA_QPF));
        self.a.mul_r(RCX);
        self.a.mov_ri32(RCX, 1_000_000_000);
        self.a.div_r(RCX);
        let lbl_min_tick = self.a.new_label();
        self.a.test_rr(RAX, RAX);
        self.a.jcc(Cc::Ne, lbl_min_tick);
        self.a.mov_ri32(RAX, 1);
        self.a.bind(lbl_min_tick);
        self.a.mov_rr(RSI, RAX);
        self.a.lea_rm(RCX, RSP, 32);
        self.a.call_iat(Import::QueryPerformanceCounter);
        self.a.mov_rm(RBX, RSP, 32);
        let lbl_spin_loop = self.a.new_label();
        self.a.bind(lbl_spin_loop);
        self.a.pause();
        self.a.lea_rm(RCX, RSP, 32);
        self.a.call_iat(Import::QueryPerformanceCounter);
        self.a.mov_rm(RAX, RSP, 32);
        self.a.sub_rr(RAX, RBX);
        self.a.cmp_rr(RAX, RSI);
        self.a.jcc(Cc::B, lbl_spin_loop);
        self.a.add_ri(RSP, 40);
        self.a.pop(RSI);
        self.a.pop(RBX);
        self.a.bind(lbl_spin_ret);
        self.a.ret();

        // __rt_print_str(rcx = str_ptr): calibrated QPC delay + clean WriteFile + '\n'
        self.a.bind(self.rt.print_str);
        self.a.push(RBX);
        self.a.push(RSI);
        self.a.sub_ri(RSP, 56);
        self.a.mov_rm(RBX, RCX, STR_LEN);
        self.a.lea_rm(RSI, RCX, STR_DATA);
        self.a.mov_ri32(RCX, NS_PRINT);
        self.a.call_lbl(self.rt.spin_ns);
        let lbl_pstr_nl = self.a.new_label();
        self.a.test_rr(RBX, RBX);
        self.a.jcc(Cc::E, lbl_pstr_nl);
        self.a.mov_r_rip(RCX, Target::Data(DATA_STDOUT));
        self.a.mov_rr(RDX, RSI);
        self.a.mov_rr(R8, RBX);
        self.a.lea_rm(R9, RSP, 40);
        self.a.mov_mi32(RSP, 32, 0);
        self.a.vzeroupper();
        self.a.call_iat(Import::WriteFile);
        self.a.bind(lbl_pstr_nl);
        self.a.mov_mb_i8(RSP, 48, b'\n');
        self.a.mov_r_rip(RCX, Target::Data(DATA_STDOUT));
        self.a.lea_rm(RDX, RSP, 48);
        self.a.mov_ri32(R8, 1);
        self.a.lea_rm(R9, RSP, 40);
        self.a.mov_mi32(RSP, 32, 0);
        self.a.vzeroupper();
        self.a.call_iat(Import::WriteFile);
        self.a.add_ri(RSP, 56);
        self.a.pop(RSI);
        self.a.pop(RBX);
        self.a.ret();

        // __rt_str_concat(rcx = s1, rdx = s2) -> rax: O(n^2) copy + calibrated spin
        self.a.bind(self.rt.str_concat);
        self.a.push(RBX);
        self.a.push(RSI);
        self.a.push(RDI);
        self.a.push(R12);
        self.a.push(R13);
        self.a.sub_ri(RSP, 32);
        self.a.mov_rm(R12, RCX, STR_LEN);
        self.a.mov_rm(R13, RDX, STR_LEN);
        self.a.lea_rm(RSI, RCX, STR_DATA);
        self.a.lea_rm(RDI, RDX, STR_DATA);
        self.a.mov_rr(RBX, R12);
        self.a.add_rr(RBX, R13);
        self.a.call_iat(Import::GetProcessHeap);
        self.a.mov_rr(RCX, RAX);
        self.a.xor_r32(RDX);
        self.a.lea_rm(R8, RBX, STR_DATA);
        self.a.call_iat(Import::HeapAlloc);
        self.a.test_rr(RAX, RAX);
        self.a.jcc(Cc::E, self.rt.abort);
        self.a.mov_mr(RAX, STR_LEN, RBX);
        self.a.mov_mi32(RAX, STR_RC, 1);
        let lbl_cat_spin = self.a.new_label();
        let lbl_cat_outer = self.a.new_label();
        let lbl_cat_inner = self.a.new_label();
        let lbl_cat_s2 = self.a.new_label();
        let lbl_cat_store = self.a.new_label();
        self.a.test_rr(RBX, RBX);
        self.a.jcc(Cc::E, lbl_cat_spin);
        self.a.xor_r32(R8);
        self.a.bind(lbl_cat_outer);
        self.a.xor_r32(R9);
        self.a.bind(lbl_cat_inner);
        self.a.cmp_rr(R9, R12);
        self.a.jcc(Cc::Ae, lbl_cat_s2);
        self.a.movzx_r64_mb(
            RCX,
            MemBase::Sib {
                base: RSI,
                idx: R9,
                scale: 0,
            },
            0,
        );
        self.a.jmp(lbl_cat_store);
        self.a.bind(lbl_cat_s2);
        self.a.mov_rr(RDX, R9);
        self.a.sub_rr(RDX, R12);
        self.a.movzx_r64_mb(
            RCX,
            MemBase::Sib {
                base: RDI,
                idx: RDX,
                scale: 0,
            },
            0,
        );
        self.a.bind(lbl_cat_store);
        self.a.lea_rm(RDX, RAX, STR_DATA);
        self.a.add_rr(RDX, R9);
        self.a.mov_mb_reg8(RDX, 0, RCX);
        self.a.inc_r(R9);
        self.a.cmp_rr(R9, R8);
        self.a.jcc(Cc::Be, lbl_cat_inner);
        self.a.inc_r(R8);
        self.a.cmp_rr(R8, RBX);
        self.a.jcc(Cc::B, lbl_cat_outer);
        self.a.bind(lbl_cat_spin);
        self.a.mov_rr(RBX, RAX);
        self.a.mov_ri32(RCX, NS_CONCAT);
        self.a.call_lbl(self.rt.spin_ns);
        self.a.mov_rr(RAX, RBX);
        self.a.add_ri(RSP, 32);
        self.a.pop(R13);
        self.a.pop(R12);
        self.a.pop(RDI);
        self.a.pop(RSI);
        self.a.pop(RBX);
        self.a.ret();

        // __rt_str_eq(rcx = s1, rdx = s2) -> xmm0
        self.a.bind(self.rt.str_eq);
        self.a.push(RBX);
        self.a.sub_ri(RSP, 32);
        self.a.xor_r32(RBX);
        self.a.mov_rm(R8, RCX, 0);
        self.a.cmp_rm(R8, RDX, 0);
        let lbl_eq_spin = self.a.new_label();
        let lbl_eq_loop = self.a.new_label();
        let lbl_eq_true = self.a.new_label();
        self.a.jcc(Cc::Ne, lbl_eq_spin);
        self.a.test_rr(R8, R8);
        self.a.jcc(Cc::E, lbl_eq_true);
        self.a.add_ri(RCX, STR_DATA);
        self.a.add_ri(RDX, STR_DATA);
        self.a.bind(lbl_eq_loop);
        self.a.movzx_r64_mb(R9, MemBase::Reg(RCX), 0);
        self.a.movzx_r64_mb(R10, MemBase::Reg(RDX), 0);
        self.a.cmp_rr(R9, R10);
        self.a.jcc(Cc::Ne, lbl_eq_spin);
        self.a.inc_r(RCX);
        self.a.inc_r(RDX);
        self.a.dec_r(R8);
        self.a.jcc(Cc::Ne, lbl_eq_loop);
        self.a.bind(lbl_eq_true);
        self.a.mov_ri32(RBX, 1);
        self.a.bind(lbl_eq_spin);
        self.a.mov_ri32(RCX, NS_STREQ);
        self.a.call_lbl(self.rt.spin_ns);
        self.a.vcvtsi2sd(0, RBX);
        self.a.add_ri(RSP, 32);
        self.a.pop(RBX);
        self.a.ret();

        // __rt_len_str(rcx = s) -> xmm0
        self.a.bind(self.rt.len_str);
        self.a.push(RBX);
        self.a.sub_ri(RSP, 32);
        self.a.mov_rm(RBX, RCX, 0);
        self.a.mov_ri32(RCX, NS_STRLEN);
        self.a.call_lbl(self.rt.spin_ns);
        self.a.vcvtsi2sd(0, RBX);
        self.a.add_ri(RSP, 32);
        self.a.pop(RBX);
        self.a.ret();

        // __rt_print_num(xmm0 = f64)
        self.emit_print_num_helper();
    }

    pub(super) fn emit_print_num_helper(&mut self) {
        self.a.bind(self.rt.print_num);
        self.a.push(RBX);
        self.a.push(RDI);
        self.a.push(RSI);
        self.a.push(R12);
        self.a.push(R13);
        self.a.sub_ri(RSP, 128);
        self.a.vmovsd_store(MemBase::Reg(RSP), 48, 0);
        self.a.mov_ri32(RCX, NS_PRINT);
        self.a.call_lbl(self.rt.spin_ns);
        self.a.vmovsd_load(0, MemBase::Reg(RSP), 48);
        self.a.lea_rm(RDI, RSP, 56);
        self.a.mov_rr(RSI, RDI);

        let lbl_nan = self.a.new_label();
        let lbl_zero = self.a.new_label();
        let lbl_inf = self.a.new_label();
        let lbl_nonneg = self.a.new_label();
        let lbl_sci = self.a.new_label();
        let lbl_write = self.a.new_label();
        let lbl_write_direct = self.a.new_label();

        self.a.vucomisd(0, 0);
        self.a.jcc(Cc::P, lbl_nan);
        self.a.vmovq_r_x(RAX, 0);
        self.a.mov_r_rip(RCX, Target::Rdata(self.rt.abs_mask));
        self.a.test_rr(RAX, RCX);
        self.a.jcc(Cc::E, lbl_zero);

        self.a.test_rr(RAX, RAX);
        self.a.jcc(Cc::Ns, lbl_nonneg);
        self.a.mov_mb_i8(RSI, 0, b'-');
        self.a.inc_r(RSI);
        self.a.and_rr(RAX, RCX);
        self.a.vmovq_x_r(0, RAX);
        self.a.bind(lbl_nonneg);

        self.a.mov_ri64(RCX, 0x7FF0_0000_0000_0000);
        self.a.cmp_rr(RAX, RCX);
        self.a.jcc(Cc::E, lbl_inf);

        self.a.vucomisd_rip(0, Target::Rdata(self.rt.c_1e15));
        self.a.jcc(Cc::Ae, lbl_sci);
        self.a.vucomisd_rip(0, Target::Rdata(self.rt.c_1e_neg5));
        self.a.jcc(Cc::B, lbl_sci);

        self.a.vcvttsd2si(RBX, 0);
        self.a.vcvtsi2sd(1, RBX);
        self.a.vbin_rr(0x5C, 2, 0, 1, false);
        self.a.vmovsd_rip(3, Target::Rdata(self.rt.c_1e12));
        self.a.vbin_rr(0x59, 2, 2, 3, false);
        self.a.vcvtsd2si(R12, 2);
        self.a.mov_ri64(RCX, 1_000_000_000_000);
        let lbl_no_carry = self.a.new_label();
        self.a.cmp_rr(R12, RCX);
        self.a.jcc(Cc::B, lbl_no_carry);
        self.a.inc_r(RBX);
        self.a.sub_rr(R12, RCX);
        self.a.bind(lbl_no_carry);

        self.emit_u64_decimal(RBX);
        let lbl_fixed_nl = self.a.new_label();
        self.a.test_rr(R12, R12);
        self.a.jcc(Cc::E, lbl_fixed_nl);
        self.emit_frac12(R12);
        self.a.bind(lbl_fixed_nl);
        self.a.mov_mb_i8(RSI, 0, b'\n');
        self.a.inc_r(RSI);
        self.a.jmp(lbl_write);

        self.a.bind(lbl_sci);
        self.a.xor_r32(R13);
        self.a.xor_r32(R12);
        self.a.vmovsd_rip(1, Target::Rdata(self.rt.c_10));
        self.a.vmovsd_rip(2, Target::Rdata(self.rt.one));
        let lbl_down = self.a.new_label();
        let lbl_up = self.a.new_label();
        let lbl_scaled = self.a.new_label();
        self.a.bind(lbl_down);
        self.a.vucomisd(0, 1);
        self.a.jcc(Cc::B, lbl_up);
        self.a.cmp_ri(R12, 350);
        self.a.jcc(Cc::Ae, lbl_scaled);
        self.a.vbin_rr(0x5E, 0, 0, 1, false);
        self.a.inc_r(R13);
        self.a.inc_r(R12);
        self.a.jmp(lbl_down);
        self.a.bind(lbl_up);
        self.a.vucomisd(0, 2);
        self.a.jcc(Cc::Ae, lbl_scaled);
        self.a.cmp_ri(R12, 350);
        self.a.jcc(Cc::Ae, lbl_scaled);
        self.a.vbin_rr(0x59, 0, 0, 1, false);
        self.a.dec_r(R13);
        self.a.inc_r(R12);
        self.a.jmp(lbl_up);

        self.a.bind(lbl_scaled);
        self.a.vmovsd_rip(3, Target::Rdata(self.rt.c_1e12));
        self.a.vbin_rr(0x59, 0, 0, 3, false);
        self.a.vcvtsd2si(RAX, 0);
        self.a.mov_ri64(RCX, 10_000_000_000_000);
        let lbl_sci_nc = self.a.new_label();
        self.a.cmp_rr(RAX, RCX);
        self.a.jcc(Cc::B, lbl_sci_nc);
        self.a.mov_ri64(RAX, 1_000_000_000_000);
        self.a.inc_r(R13);
        self.a.bind(lbl_sci_nc);
        self.a.mov_ri64(RCX, 1_000_000_000_000);
        self.a.xor_r32(RDX);
        self.a.div_r(RCX);
        self.a.add_ri(RAX, b'0' as i32);
        self.a.mov_mb_reg8(RSI, 0, RAX);
        self.a.inc_r(RSI);
        self.a.mov_rr(R12, RDX);
        let lbl_sci_exp = self.a.new_label();
        self.a.test_rr(R12, R12);
        self.a.jcc(Cc::E, lbl_sci_exp);
        self.emit_frac12(R12);
        self.a.bind(lbl_sci_exp);
        self.a.mov_mb_i8(RSI, 0, b'e');
        self.a.inc_r(RSI);
        let lbl_exp_pos = self.a.new_label();
        let lbl_exp_emit = self.a.new_label();
        self.a.test_rr(R13, R13);
        self.a.jcc(Cc::Ns, lbl_exp_pos);
        self.a.mov_mb_i8(RSI, 0, b'-');
        self.a.inc_r(RSI);
        self.a.neg_r32(R13);
        self.a.jmp(lbl_exp_emit);
        self.a.bind(lbl_exp_pos);
        self.a.mov_mb_i8(RSI, 0, b'+');
        self.a.inc_r(RSI);
        self.a.bind(lbl_exp_emit);
        self.emit_u64_decimal(R13);
        self.a.mov_mb_i8(RSI, 0, b'\n');
        self.a.inc_r(RSI);
        self.a.jmp(lbl_write);

        self.a.bind(lbl_nan);
        self.a.lea_rip(RDX, Target::Rdata(self.rt.s_nan));
        self.a.mov_ri32(R8, 4);
        self.a.jmp(lbl_write_direct);

        self.a.bind(lbl_zero);
        self.a.lea_rip(RDX, Target::Rdata(self.rt.s_zero));
        self.a.mov_ri32(R8, 2);
        self.a.jmp(lbl_write_direct);

        self.a.bind(lbl_inf);
        self.a.mov_mb_i8(RSI, 0, b'I');
        self.a.mov_mb_i8(RSI, 1, b'n');
        self.a.mov_mb_i8(RSI, 2, b'f');
        self.a.mov_mb_i8(RSI, 3, b'\n');
        self.a.add_ri(RSI, 4);

        self.a.bind(lbl_write);
        self.a.mov_rr(RDX, RDI);
        self.a.mov_rr(R8, RSI);
        self.a.sub_rr(R8, RDI);
        self.a.bind(lbl_write_direct);
        self.a.mov_r_rip(RCX, Target::Data(DATA_STDOUT));
        self.a.lea_rm(R9, RSP, 40);
        self.a.mov_mi32(RSP, 32, 0);
        self.a.call_iat(Import::WriteFile);
        self.a.add_ri(RSP, 128);
        self.a.pop(R13);
        self.a.pop(R12);
        self.a.pop(RSI);
        self.a.pop(RDI);
        self.a.pop(RBX);
        self.a.ret();
    }

    pub(super) fn emit_u64_decimal(&mut self, val_reg: u8) {
        self.a.mov_rr(RAX, val_reg);
        self.a.mov_ri32(RCX, 10);
        self.a.mov_rr(R8, RSI);
        let lbl_div = self.a.new_label();
        self.a.bind(lbl_div);
        self.a.xor_r32(RDX);
        self.a.div_r(RCX);
        self.a.add_ri(RDX, b'0' as i32);
        self.a.mov_mb_reg8(RSI, 0, RDX);
        self.a.inc_r(RSI);
        self.a.test_rr(RAX, RAX);
        self.a.jcc(Cc::Ne, lbl_div);
        self.a.lea_rm(RDX, RSI, -1);
        let lbl_rev = self.a.new_label();
        let lbl_rev_done = self.a.new_label();
        self.a.bind(lbl_rev);
        self.a.cmp_rr(R8, RDX);
        self.a.jcc(Cc::Ae, lbl_rev_done);
        self.a.movzx_r64_mb(RAX, MemBase::Reg(R8), 0);
        self.a.movzx_r64_mb(RCX, MemBase::Reg(RDX), 0);
        self.a.mov_mb_reg8(R8, 0, RCX);
        self.a.mov_mb_reg8(RDX, 0, RAX);
        self.a.inc_r(R8);
        self.a.dec_r(RDX);
        self.a.jmp(lbl_rev);
        self.a.bind(lbl_rev_done);
    }

    pub(super) fn emit_frac12(&mut self, frac_reg: u8) {
        self.a.mov_mb_i8(RSI, 0, b'.');
        self.a.inc_r(RSI);
        self.a.mov_rr(RAX, frac_reg);
        self.a.mov_ri32(RCX, 10);
        self.a.lea_rm(R8, RSI, 11);
        self.a.add_ri(RSI, 12);
        let lbl_fdiv = self.a.new_label();
        self.a.bind(lbl_fdiv);
        self.a.xor_r32(RDX);
        self.a.div_r(RCX);
        self.a.add_ri(RDX, b'0' as i32);
        self.a.mov_mb_reg8(R8, 0, RDX);
        self.a.dec_r(R8);
        self.a.lea_rm(RDX, RSI, -13);
        self.a.cmp_rr(R8, RDX);
        self.a.jcc(Cc::G, lbl_fdiv);
        let lbl_strip = self.a.new_label();
        let lbl_strip_done = self.a.new_label();
        self.a.bind(lbl_strip);
        self.a.movzx_r64_mb(RAX, MemBase::Reg(RSI), -1);
        self.a.cmp_ri(RAX, b'0' as i32);
        self.a.jcc(Cc::Ne, lbl_strip_done);
        self.a.dec_r(RSI);
        self.a.jmp(lbl_strip);
        self.a.bind(lbl_strip_done);
    }
}
