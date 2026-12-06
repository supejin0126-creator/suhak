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

        // Load fixed CUDA kernels and k_vp_0..
        self.a.mov_r_rip(R13, Target::Data(DATA_CUDA_MOD));
        let fixed_kernels = [
            (DATA_CUDA_K_DOT, self.rt.s_k_dot),
            (DATA_CUDA_K_SUM, self.rt.s_k_sum),
            (DATA_CUDA_K_MATMUL, self.rt.s_k_matmul),
            (DATA_CUDA_K_DOT32, self.rt.s_k_dot32),
            (DATA_CUDA_K_SUM32, self.rt.s_k_sum32),
            (
                DATA_CUDA_K_MATMUL32,
                match self.opts.matmul32_mode {
                    Matmul32Mode::StrictFp32 => self.rt.s_k_matmul32_fp32,
                    Matmul32Mode::Tf32Wmma => self.rt.s_k_matmul32,
                    Matmul32Mode::Fp16Wmma => self.rt.s_k_matmul32_fp16,
                },
            ),
            (DATA_CUDA_K_RAND, self.rt.s_k_rand),
            (DATA_CUDA_K_RANDN, self.rt.s_k_randn),
            (DATA_CUDA_K_RAND32, self.rt.s_k_rand32),
            (DATA_CUDA_K_RANDN32, self.rt.s_k_randn32),
            (DATA_CUDA_K_TRANSPOSE, self.rt.s_k_transpose),
            (DATA_CUDA_K_TRANSPOSE32, self.rt.s_k_transpose32),
            (DATA_CUDA_K_ARGMAX, self.rt.s_k_argmax),
            (DATA_CUDA_K_ARGMAX32, self.rt.s_k_argmax32),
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

        // Allocate device scratch (DATA_CUDA_SCRATCH) + host staging (DATA_CUDA_HBUF) (16B per block for argmax)
        self.a.lea_rip(RCX, Target::Data(DATA_CUDA_SCRATCH));
        self.a.mov_ri32(RDX, (CUDA_SCRATCH_BLOCKS * 16) as u32);
        self.a.mov_rm(RAX, R12, (CU_MEM_ALLOC * 8) as i32);
        self.a.call_r(RAX);
        self.a.test_r32(RAX, RAX);
        self.a.jcc(Cc::Ne, lbl_cu_fail);

        self.a.call_iat(Import::GetProcessHeap);
        self.a.mov_rr(RCX, RAX);
        self.a.xor_r32(RDX);
        self.a.mov_ri32(R8, (CUDA_SCRATCH_BLOCKS * 16) as u32);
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
        self.emit_matmul_helpers(
            self.rt.matmul_worker,
            self.rt.matmul,
            self.rt.matmul_into,
            false,
        );
        self.emit_matmul_helpers(
            self.rt.matmul32_worker,
            self.rt.matmul32,
            self.rt.matmul32_into,
            true,
        );
        self.emit_splitmix64_helper();
        self.emit_scalar_rand_helpers();
        self.emit_rand_vec_helpers(false, false);
        self.emit_rand_vec_helpers(false, true);
        self.emit_rand_vec_helpers(true, false);
        self.emit_rand_vec_helpers(true, true);
        self.emit_transpose_helpers(false);
        self.emit_transpose_helpers(true);
        self.emit_argmax_helpers(false);
        self.emit_argmax_helpers(true);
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

    pub(super) fn emit_matmul_helpers(
        &mut self,
        worker_lbl: Label,
        main_lbl: Label,
        into_lbl: Label,
        is_f32: bool,
    ) {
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

        // worker(rcx=wid, rdx=nt, r8=ctx: [a_ptr, b_ptr, c_ptr, m, k, n, beta, beta_mode])
        self.a.bind(worker_lbl);
        self.a.push(RBX);
        self.a.push(RSI);
        self.a.push(RDI);
        self.a.push(R12);
        self.a.push(R13);
        self.a.push(R14);
        self.a.push(R15);
        self.a.mov_rm(R9, R8, 24); // m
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
        let lbl_row_next = self.a.new_label();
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
        self.a.add_rr(R9, RAX); // row of A

        self.a.mov_rr(RBX, R12);
        self.a.imul_rr(RBX, R15);
        self.a.shl_ri(RBX, elem_shift);
        self.a.mov_rm(R10, R8, 16);
        self.a.add_rr(R10, RBX); // row of C

        // Pre-scale C[row, 0..n] by beta (0=zero, 1=keep, 2=mul beta)
        self.a.mov_rm(RAX, R8, 56);
        let lbl_beta_ready = self.a.new_label();
        self.a.cmp_ri(RAX, 1);
        self.a.jcc(Cc::E, lbl_beta_ready);
        let lbl_scale_row = self.a.new_label();
        self.a.test_rr(RAX, RAX);
        self.a.jcc(Cc::Ne, lbl_scale_row);
        // Zero row
        self.a.vxorpd_rr(0, 0, 0, true);
        self.a.mov_rr(RSI, R10);
        self.a.mov_rr(RDX, R15);
        let lbl_z4 = self.a.new_label();
        let lbl_z1_chk = self.a.new_label();
        let lbl_z1 = self.a.new_label();
        self.a.cmp_ri(RDX, lane_w);
        self.a.jcc(Cc::B, lbl_z1_chk);
        self.a.bind(lbl_z4);
        if is_f32 {
            self.a.vmovups_store(MemBase::Reg(RSI), 0, 0);
        } else {
            self.a.vmovupd_store(MemBase::Reg(RSI), 0, 0);
        }
        self.a.add_ri(RSI, 32);
        self.a.sub_ri(RDX, lane_w);
        self.a.cmp_ri(RDX, lane_w);
        self.a.jcc(Cc::Ae, lbl_z4);
        self.a.bind(lbl_z1_chk);
        self.a.test_rr(RDX, RDX);
        self.a.jcc(Cc::E, lbl_beta_ready);
        self.a.bind(lbl_z1);
        if is_f32 {
            self.a.vmovss_store(MemBase::Reg(RSI), 0, 0);
        } else {
            self.a.vmovsd_store(MemBase::Reg(RSI), 0, 0);
        }
        self.a.add_ri(RSI, elem_bytes);
        self.a.dec_r(RDX);
        self.a.jcc(Cc::Ne, lbl_z1);
        self.a.jmp(lbl_beta_ready);

        self.a.bind(lbl_scale_row);
        if is_f32 {
            self.a.vbroadcastss_m(1, R8, 48);
        } else {
            self.a.vbroadcastsd_m(1, R8, 48);
        }
        self.a.mov_rr(RSI, R10);
        self.a.mov_rr(RDX, R15);
        let lbl_b4 = self.a.new_label();
        let lbl_b1_chk = self.a.new_label();
        let lbl_b1 = self.a.new_label();
        self.a.cmp_ri(RDX, lane_w);
        self.a.jcc(Cc::B, lbl_b1_chk);
        self.a.bind(lbl_b4);
        if is_f32 {
            self.a.vmovups_load(0, MemBase::Reg(RSI), 0);
            self.a.vbinps_rr(0x59, 0, 0, 1, true);
            self.a.vmovups_store(MemBase::Reg(RSI), 0, 0);
        } else {
            self.a.vmovupd_load(0, MemBase::Reg(RSI), 0);
            self.a.vbin_rr(0x59, 0, 0, 1, true);
            self.a.vmovupd_store(MemBase::Reg(RSI), 0, 0);
        }
        self.a.add_ri(RSI, 32);
        self.a.sub_ri(RDX, lane_w);
        self.a.cmp_ri(RDX, lane_w);
        self.a.jcc(Cc::Ae, lbl_b4);
        self.a.bind(lbl_b1_chk);
        self.a.test_rr(RDX, RDX);
        self.a.jcc(Cc::E, lbl_beta_ready);
        self.a.bind(lbl_b1);
        if is_f32 {
            self.a.vmovss_load(0, MemBase::Reg(RSI), 0);
            self.a.vbinps_rr(0x59, 0, 0, 1, false);
            self.a.vmovss_store(MemBase::Reg(RSI), 0, 0);
        } else {
            self.a.vmovsd_load(0, MemBase::Reg(RSI), 0);
            self.a.vbin_rr(0x59, 0, 0, 1, false);
            self.a.vmovsd_store(MemBase::Reg(RSI), 0, 0);
        }
        self.a.add_ri(RSI, elem_bytes);
        self.a.dec_r(RDX);
        self.a.jcc(Cc::Ne, lbl_b1);

        self.a.bind(lbl_beta_ready);
        self.a.test_rr(R14, R14);
        self.a.jcc(Cc::E, lbl_row_next);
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

        self.a.bind(lbl_row_next);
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
        self.a.push(R12);
        self.a.push(R13);
        self.a.push(R14);
        self.a.sub_ri(RSP, 80); // (1 + 5)*8 + 80 = 128 (% 16 == 0)
        self.a.mov_rr(R12, RCX); // a
        self.a.mov_rr(R13, RDX); // b
        self.a.mov_rr(R14, R8);  // m
        self.a.mov_rr(RSI, R9);  // k
        self.a.mov_rm(RBX, RSP, 128 + 32); // n
        self.a.test_rr(R14, R14);
        self.a.jcc(Cc::S, self.rt.abort);
        self.a.test_rr(RSI, RSI);
        self.a.jcc(Cc::S, self.rt.abort);
        self.a.test_rr(RBX, RBX);
        self.a.jcc(Cc::S, self.rt.abort);
        self.a.mov_rr(RAX, R14);
        self.a.imul_rr(RAX, RSI);
        self.a.jo(self.rt.abort);
        self.a.cmp_rm(RAX, R12, VEC_LEN);
        self.a.jcc(Cc::Ne, self.rt.abort);
        self.a.mov_rr(RAX, RSI);
        self.a.imul_rr(RAX, RBX);
        self.a.jo(self.rt.abort);
        self.a.cmp_rm(RAX, R13, VEC_LEN);
        self.a.jcc(Cc::Ne, self.rt.abort);
        self.a.mov_rr(RCX, R14);
        self.a.imul_rr(RCX, RBX);
        self.a.jo(self.rt.abort);
        self.a.vxorpd_rr(0, 0, 0, false);
        self.a.call_lbl(alloc_lbl);
        self.a.mov_rr(RCX, RAX); // c
        let lbl_alloc_done = self.a.new_label();
        self.a.test_rr(R14, R14);
        self.a.jcc(Cc::E, lbl_alloc_done);
        self.a.test_rr(RSI, RSI);
        self.a.jcc(Cc::E, lbl_alloc_done);
        self.a.test_rr(RBX, RBX);
        self.a.jcc(Cc::E, lbl_alloc_done);
        self.a.mov_mr(RSP, 56, RAX);
        self.a.mov_mr(RSP, 32, RSI); // k
        self.a.mov_mr(RSP, 40, RBX); // n
        self.a.xor_r32(RAX);
        self.a.mov_mr(RSP, 48, RAX); // beta = 0.0
        self.a.mov_rr(RDX, R12);
        self.a.mov_rr(R8, R13);
        self.a.mov_rr(R9, R14);
        self.a.call_lbl(into_lbl);
        self.a.mov_rm(RCX, RSP, 56);
        self.a.bind(lbl_alloc_done);
        self.a.mov_rr(RAX, RCX);
        self.a.add_ri(RSP, 80);
        self.a.pop(R14);
        self.a.pop(R13);
        self.a.pop(R12);
        self.a.pop(RSI);
        self.a.pop(RBX);
        self.a.ret();

        // into_lbl(rcx=c, rdx=a, r8=b, r9=m, [rsp+32]=k, [rsp+40]=n, [rsp+48]=beta_f64)
        self.a.bind(into_lbl);
        self.a.push(RBX);
        self.a.push(RSI);
        self.a.push(RDI);
        self.a.push(R12);
        self.a.push(R13);
        self.a.push(R14);
        self.a.push(R15);
        self.a.sub_ri(RSP, 224); // (1 + 7)*8 + 224 = 288 (% 16 == 0)
        self.a.mov_rr(RDI, RCX); // c_hdr
        self.a.mov_rr(R12, RDX); // a_hdr
        self.a.mov_rr(R13, R8);  // b_hdr
        self.a.mov_rr(R14, R9);  // m
        self.a.mov_rm(R15, RSP, 320); // k
        self.a.mov_rm(RBX, RSP, 328); // n

        // Validate c != a && c != b and dimensions
        self.a.cmp_rr(RDI, R12);
        self.a.jcc(Cc::E, self.rt.abort);
        self.a.cmp_rr(RDI, R13);
        self.a.jcc(Cc::E, self.rt.abort);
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

        self.a.mov_rr(RAX, R14);
        self.a.imul_rr(RAX, RBX);
        self.a.jo(self.rt.abort);
        self.a.cmp_rm(RAX, RDI, VEC_LEN);
        self.a.jcc(Cc::Ne, self.rt.abort);

        let lbl_mm_ret = self.a.new_label();
        self.a.test_rr(RAX, RAX); // m * n == 0
        self.a.jcc(Cc::E, lbl_mm_ret);

        // Classify beta -> beta_mode [rsp+120] and store typed beta at [rsp+112]
        self.a.vmovsd_load(0, MemBase::Reg(RSP), 336);
        if is_f32 {
            self.a.vcvtsd2ss(1, 0);
            self.a.vmovss_store(MemBase::Reg(RSP), 112, 1);
        } else {
            self.a.vmovsd_store(MemBase::Reg(RSP), 112, 0);
        }
        self.a.vxorpd_rr(1, 1, 1, false);
        self.a.vucomisd(0, 1);
        let lbl_chk_b1 = self.a.new_label();
        let lbl_beta_classified = self.a.new_label();
        self.a.jcc(Cc::P, lbl_chk_b1);
        self.a.jcc(Cc::Ne, lbl_chk_b1);
        self.a.mov_mi32(RSP, 120, 0);
        self.a.jmp(lbl_beta_classified);
        self.a.bind(lbl_chk_b1);
        self.a.vmovsd_rip(1, Target::Rdata(self.rt.one));
        self.a.vucomisd(0, 1);
        let lbl_b_other = self.a.new_label();
        self.a.jcc(Cc::P, lbl_b_other);
        self.a.jcc(Cc::Ne, lbl_b_other);
        self.a.mov_mi32(RSP, 120, 1);
        self.a.jmp(lbl_beta_classified);
        self.a.bind(lbl_b_other);
        self.a.mov_mi32(RSP, 120, 2);
        self.a.bind(lbl_beta_classified);

        let lbl_mm_gpu = self.a.new_label();
        let lbl_mm_cpu = self.a.new_label();
        // Guard CUDA maxGridSize[1] = 65535 so tall matrices fall back to CPU without wasted HtoD.
        let tile_m: i64 = if is_f32 {
            match self.opts.matmul32_mode {
                Matmul32Mode::StrictFp32 => 32,
                Matmul32Mode::Tf32Wmma => 64,
                Matmul32Mode::Fp16Wmma => 128,
            }
        } else {
            16
        };
        self.a.cmp_ri(R14, (65535 * tile_m) as i32);
        self.a.jcc(Cc::A, lbl_mm_cpu);
        self.a.mov_rr(RAX, R14);
        self.a.imul_rr(RAX, R15);
        self.a.imul_rr(RAX, RBX);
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
        self.a.cmp_mi32(RSP, 120, 0);
        self.a.jcc(Cc::E, lbl_mm_cpu);
        self.a.cmp_mi32(RDI, VEC_STATE, STATE_DEV_DIRTY);
        self.a.jcc(Cc::E, lbl_mm_gpu);
        self.a.jmp(lbl_mm_cpu);

        // GPU tiled / Tensor Core WMMA matmul
        self.a.bind(lbl_mm_gpu);
        self.a.call_lbl(self.rt.cuda_init);
        self.a.test_rr(RAX, RAX);
        self.a.jcc(Cc::E, lbl_mm_cpu);
        self.emit_trace_mm(
            if is_f32 {
                match self.opts.matmul32_mode {
                    Matmul32Mode::StrictFp32 => self.rt.t_gpu_fp32_mm,
                    Matmul32Mode::Tf32Wmma => self.rt.t_gpu_wmma,
                    Matmul32Mode::Fp16Wmma => self.rt.t_gpu_wmma_fp16,
                }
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
        let lbl_c_ensure = self.a.new_label();
        self.a.cmp_mi32(RSP, 120, 0);
        self.a.jcc(Cc::E, lbl_c_ensure);
        self.a.mov_ri32(RDX, 1);
        self.a.bind(lbl_c_ensure);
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
        // [RSP+112] already holds beta
        for p in 0..7 {
            self.a.lea_rm(RAX, RSP, 64 + p * 8);
            self.a.mov_mr(RSP, 128 + p * 8, RAX);
        }
        if is_f32 {
            match self.opts.matmul32_mode {
                Matmul32Mode::StrictFp32 => {
                    self.a.lea_rm(RAX, RBX, 31);
                    self.a.xor_r32(RDX);
                    self.a.mov_ri32(RCX, 32);
                    self.a.div_r(RCX);
                    self.a.mov_rr(RSI, RAX);
                    self.a.lea_rm(RAX, R14, 31);
                    self.a.xor_r32(RDX);
                    self.a.div_r(RCX);

                    self.a.mov_r_rip(RCX, Target::Data(DATA_CUDA_K_MATMUL32));
                    self.a.mov_rr(RDX, RSI);
                    self.a.mov_rr(R8, RAX);
                    self.a.mov_ri32(R9, 16);
                    self.a.mov_mi32(RSP, 32, 16);
                }
                Matmul32Mode::Tf32Wmma => {
                    self.a.lea_rm(RAX, RBX, 63);
                    self.a.xor_r32(RDX);
                    self.a.mov_ri32(RCX, 64);
                    self.a.div_r(RCX);
                    self.a.mov_rr(RSI, RAX);
                    self.a.lea_rm(RAX, R14, 63);
                    self.a.xor_r32(RDX);
                    self.a.div_r(RCX);

                    self.a.mov_r_rip(RCX, Target::Data(DATA_CUDA_K_MATMUL32));
                    self.a.mov_rr(RDX, RSI);
                    self.a.mov_rr(R8, RAX);
                    self.a.mov_ri32(R9, 128);
                    self.a.mov_mi32(RSP, 32, 1);
                }
                Matmul32Mode::Fp16Wmma => {
                    self.a.lea_rm(RAX, RBX, 63);
                    self.a.xor_r32(RDX);
                    self.a.mov_ri32(RCX, 64);
                    self.a.div_r(RCX);
                    self.a.mov_rr(RSI, RAX);
                    self.a.lea_rm(RAX, R14, 127);
                    self.a.xor_r32(RDX);
                    self.a.mov_ri32(RCX, 128);
                    self.a.div_r(RCX);

                    self.a.mov_r_rip(RCX, Target::Data(DATA_CUDA_K_MATMUL32));
                    self.a.mov_rr(RDX, RSI);
                    self.a.mov_rr(R8, RAX);
                    self.a.mov_ri32(R9, 256);
                    self.a.mov_mi32(RSP, 32, 1);
                }
            }
        } else {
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
        self.a.lea_rm(RAX, RSP, 128);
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
        let lbl_c_synced = self.a.new_label();
        self.a.cmp_mi32(RSP, 120, 0);
        self.a.jcc(Cc::E, lbl_c_synced);
        self.a.mov_rr(RCX, RDI);
        self.a.call_lbl(self.rt.vec_sync_host);
        self.a.bind(lbl_c_synced);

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
        let lbl_after_cpu_mm = self.a.new_label();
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
        self.a.jmp(lbl_after_cpu_mm);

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

        self.a.bind(lbl_after_cpu_mm);
        self.a.mov_rm32(RAX, RDI, VEC_STATE);
        self.a.test_rr(RAX, RAX);
        self.a.jcc(Cc::E, lbl_mm_ret);
        self.a.mov_mi32(RDI, VEC_STATE, STATE_HOST_DIRTY);

        self.a.bind(lbl_mm_ret);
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

    pub(super) fn emit_splitmix64_helper(&mut self) {
        // __rt_splitmix64(rax = x) -> rax = mix64(x) (preserves all GPRs except rax)
        self.a.bind(self.rt.splitmix64);
        self.a.push(RCX);
        self.a.push(RDX);
        self.a.mov_ri64(RDX, 0x9E37_79B9_7F4A_7C15);
        self.a.add_rr(RAX, RDX);
        self.a.mov_rr(RCX, RAX);
        self.a.shr_ri(RCX, 30);
        self.a.xor_rr(RAX, RCX);
        self.a.mov_ri64(RDX, 0xBF58_476D_1CE4_E5B9);
        self.a.imul_rr(RAX, RDX);
        self.a.mov_rr(RCX, RAX);
        self.a.shr_ri(RCX, 27);
        self.a.xor_rr(RAX, RCX);
        self.a.mov_ri64(RDX, 0x94D0_49BB_1331_11EB);
        self.a.imul_rr(RAX, RDX);
        self.a.mov_rr(RCX, RAX);
        self.a.shr_ri(RCX, 31);
        self.a.xor_rr(RAX, RCX);
        self.a.pop(RDX);
        self.a.pop(RCX);
        self.a.ret();
    }

    pub(super) fn emit_scalar_rand_helpers(&mut self) {
        // __rt_rand_num() -> xmm0 in [0, 1)
        self.a.bind(self.rt.rand_num);
        self.a.mov_ri32(RAX, 1);
        self.a.lea_rip(RCX, Target::Data(DATA_RNG_CTR));
        self.a.lock_xadd_mr(RCX, 0, RAX);
        self.a.call_lbl(self.rt.splitmix64);
        self.a.call_lbl(self.rt.splitmix64);
        self.a.shr_ri(RAX, 12);
        self.a.mov_ri64(RCX, 0x3FF0_0000_0000_0000);
        self.a.or_rr(RAX, RCX);
        self.a.vmovq_x_r(0, RAX);
        self.a.vmovsd_rip(1, Target::Rdata(self.rt.one));
        self.a.vbin_rr(0x5C, 0, 0, 1, false);
        self.a.ret();

        // __rt_randn_num() -> xmm0 ~ N(0, 1) via Box-Muller
        self.a.bind(self.rt.randn_num);
        self.a.push(RBX);
        self.a.sub_ri(RSP, 48); // (1 + 1)*8 + 48 = 64 (% 16 == 0)
        self.a.mov_ri32(RAX, 1);
        self.a.lea_rip(RCX, Target::Data(DATA_RNG_CTR));
        self.a.lock_xadd_mr(RCX, 0, RAX);
        self.a.call_lbl(self.rt.splitmix64);
        self.a.mov_rr(RBX, RAX); // base
        self.a.call_lbl(self.rt.splitmix64);
        self.a.shr_ri(RAX, 12);
        self.a.mov_ri64(RCX, 0x3FF0_0000_0000_0000);
        self.a.or_rr(RAX, RCX);
        self.a.vmovq_x_r(1, RAX);
        self.a.vmovsd_rip(0, Target::Rdata(self.rt.c_2));
        self.a.vbin_rr(0x5C, 0, 0, 1, false); // u1 in (0, 1]
        self.a.call_lbl(self.rt.log_ymm);
        self.a.vmovsd_rip(1, Target::Rdata(self.rt.c_n2));
        self.a.vbin_rr(0x59, 0, 0, 1, false);
        self.a.vsqrt(0, 0, false);
        self.a.vmovsd_store(MemBase::Reg(RSP), 32, 0);

        self.a.mov_rr(RAX, RBX);
        self.a.mov_ri64(RCX, 0x9E37_79B9_7F4A_7C15);
        self.a.add_rr(RAX, RCX);
        self.a.call_lbl(self.rt.splitmix64);
        self.a.shr_ri(RAX, 12);
        self.a.mov_ri64(RCX, 0x3FF0_0000_0000_0000);
        self.a.or_rr(RAX, RCX);
        self.a.vmovq_x_r(0, RAX);
        self.a.vmovsd_rip(1, Target::Rdata(self.rt.one));
        self.a.vbin_rr(0x5C, 0, 0, 1, false); // u2 in [0, 1)
        self.a.vmovsd_rip(1, Target::Rdata(self.rt.c_two_pi));
        self.a.vbin_rr(0x59, 0, 0, 1, false);
        self.a.call_lbl(self.rt.cos_ymm);
        self.a.vbin_rm(0x59, 0, 0, MemBase::Reg(RSP), 32, false);
        self.a.vzeroupper();
        self.a.add_ri(RSP, 48);
        self.a.pop(RBX);
        self.a.ret();
    }

    pub(super) fn emit_rand_vec_helpers(&mut self, is_f32: bool, is_normal: bool) {
        let (worker_lbl, main_lbl, k_data, alloc_lbl) = match (is_f32, is_normal) {
            (false, false) => (
                self.rt.rand_vec_worker,
                self.rt.rand_vec,
                DATA_CUDA_K_RAND,
                self.rt.alloc_vec,
            ),
            (false, true) => (
                self.rt.randn_vec_worker,
                self.rt.randn_vec,
                DATA_CUDA_K_RANDN,
                self.rt.alloc_vec,
            ),
            (true, false) => (
                self.rt.rand32_vec_worker,
                self.rt.rand32_vec,
                DATA_CUDA_K_RAND32,
                self.rt.alloc_vec32,
            ),
            (true, true) => (
                self.rt.randn32_vec_worker,
                self.rt.randn32_vec,
                DATA_CUDA_K_RANDN32,
                self.rt.alloc_vec32,
            ),
        };
        let elem_shift: u8 = if is_f32 { 2 } else { 3 };
        let elem_bytes: i32 = if is_f32 { 4 } else { 8 };
        let vec_w: i32 = if is_f32 { 8 } else { 4 };

        // worker(rcx=wid, rdx=nt, r8=ctx: [out_ptr, len, base])
        self.a.bind(worker_lbl);
        self.a.push(RBP);
        self.a.mov_rr(RBP, RSP);
        for &r in &[RBX, RSI, RDI, R12, R13, R14, R15] {
            self.a.push(r);
        }
        self.a.and_ri(RSP, -32);
        self.a.sub_ri(RSP, 448); // [0..320) ymm6..15, [320..448) spills
        for i in 0..10u8 {
            self.a.vmovups_store(MemBase::Reg(RSP), (i as i32) * 32, 6 + i);
        }

        self.a.mov_rm(R9, R8, 8); // len
        self.a.mov_rr(R10, RCX);
        self.a.mov_rr(R11, RDX);
        self.a.mov_rr(RAX, R10);
        self.a.mul_r(R9);
        self.a.div_r(R11);
        self.a.mov_rr(R12, RAX); // start
        self.a.lea_rm(RAX, R10, 1);
        self.a.mul_r(R9);
        self.a.div_r(R11);
        self.a.mov_rr(R14, RAX); // end
        self.a.sub_rr(R14, R12); // rem = end - start
        let lbl_rw_done = self.a.new_label();
        self.a.test_rr(R14, R14);
        self.a.jcc(Cc::Le, lbl_rw_done);

        self.a.mov_rm(R13, R8, 0);
        self.a.mov_rr(RAX, R12);
        self.a.shl_ri(RAX, elem_shift);
        self.a.add_rr(R13, RAX); // out_ptr + start*eb
        self.a.mov_rm(R15, R8, 16); // base

        // Load SplitMix64 constants into ymm8..14
        self.a.vbroadcastsd_rip(8, Target::Rdata(self.rt.c_sm_c1));
        self.a.vbroadcastsd_rip(9, Target::Rdata(self.rt.c_sm_c2_lo));
        self.a.vbroadcastsd_rip(10, Target::Rdata(self.rt.c_sm_c2_hi));
        self.a.vbroadcastsd_rip(11, Target::Rdata(self.rt.c_sm_c3_lo));
        self.a.vbroadcastsd_rip(12, Target::Rdata(self.rt.c_sm_c3_hi));
        if is_f32 {
            self.a.vbroadcastss_rip(13, Target::Rdata(self.rt.f32_one_bits));
        } else {
            self.a.vbroadcastsd_rip(13, Target::Rdata(self.rt.c_one_bits));
        }
        self.a.vbroadcastsd_rip(
            14,
            Target::Rdata(if is_normal {
                self.rt.c_sm_step8
            } else {
                self.rt.c_sm_step4
            }),
        );

        // ymm15 = base + (start * (is_normal ? 2 : 1)) * C1 + init_offsets
        self.a.mov_rr(RAX, R12);
        if is_normal {
            self.a.shl_ri(RAX, 1);
        }
        self.a.mov_ri64(RCX, 0x9E37_79B9_7F4A_7C15);
        self.a.imul_rr(RAX, RCX);
        self.a.add_rr(RAX, R15);
        self.a.mov_mr(RSP, 384, RAX);
        self.a.vbroadcastsd_m(15, RSP, 384);
        self.a.vmovupd_rip(
            0,
            Target::Rdata(if is_normal {
                self.rt.v_sm_init_2offsets
            } else {
                self.rt.v_sm_init_offsets
            }),
        );
        self.a.vpaddq(15, 15, 0);

        let emit_mix_ymm = |a: &mut Asm, reg: u8, t1: u8, t2: u8| {
            a.vpaddq(reg, reg, 8);
            a.vpsrlq(t1, reg, 30, true);
            a.vpxor(reg, reg, t1, true);
            a.vpsrlq(t1, reg, 32, true);
            a.vpmuludq(t2, reg, 9);
            a.vpmuludq(t1, t1, 9);
            a.vpmuludq(reg, reg, 10);
            a.vpaddq(t1, t1, reg);
            a.vpsllq(t1, t1, 32, true);
            a.vpaddq(reg, t2, t1);
            a.vpsrlq(t1, reg, 27, true);
            a.vpxor(reg, reg, t1, true);
            a.vpsrlq(t1, reg, 32, true);
            a.vpmuludq(t2, reg, 11);
            a.vpmuludq(t1, t1, 11);
            a.vpmuludq(reg, reg, 12);
            a.vpaddq(t1, t1, reg);
            a.vpsllq(t1, t1, 32, true);
            a.vpaddq(reg, t2, t1);
            a.vpsrlq(t1, reg, 31, true);
            a.vpxor(reg, reg, t1, true);
        };

        let lbl_tail_chk = self.a.new_label();
        let lbl_vec_loop = self.a.new_label();
        self.a.cmp_ri(R14, vec_w);
        self.a.jcc(Cc::L, lbl_tail_chk);
        self.a.bind(lbl_vec_loop);
        match (is_f32, is_normal) {
            (false, false) => {
                self.a.vmovapd_rr(0, 15, true);
                self.a.vpaddq(15, 15, 14);
                emit_mix_ymm(&mut self.a, 0, 1, 2);
                self.a.vpsrlq(0, 0, 12, true);
                self.a.vpor(0, 0, 13, true);
                self.a.vbin_rr(0x5C, 0, 0, 13, true);
                self.a.vmovupd_store(MemBase::Reg(R13), 0, 0);
            }
            (true, false) => {
                self.a.vmovapd_rr(0, 15, true);
                self.a.vpaddq(15, 15, 14);
                emit_mix_ymm(&mut self.a, 0, 2, 3);
                self.a.vpsrlq(0, 0, 41, true);
                self.a.vpor(0, 0, 13, true);
                self.a.vmovupd_rip(2, Target::Rdata(self.rt.v_perm_lo32));
                self.a.vpermps(0, 2, 0);

                self.a.vmovapd_rr(1, 15, true);
                self.a.vpaddq(15, 15, 14);
                emit_mix_ymm(&mut self.a, 1, 2, 3);
                self.a.vpsrlq(1, 1, 41, true);
                self.a.vpor(1, 1, 13, true);
                self.a.vmovupd_rip(2, Target::Rdata(self.rt.v_perm_lo32));
                self.a.vpermps(1, 2, 1);

                self.a.vinsertf128(0, 0, 1, 1);
                self.a.vbinps_rr(0x5C, 0, 0, 13, true);
                self.a.vmovups_store(MemBase::Reg(R13), 0, 0);
            }
            (false, true) => {
                self.a.vmovapd_rr(0, 15, true);
                self.a.vpaddq(1, 15, 8);
                self.a.vpaddq(15, 15, 14);
                emit_mix_ymm(&mut self.a, 0, 2, 3);
                emit_mix_ymm(&mut self.a, 1, 2, 3);
                self.a.vmovupd_store(MemBase::Reg(RSP), 320, 1);
                self.a.vpsrlq(0, 0, 12, true);
                self.a.vpor(0, 0, 13, true);
                self.a.vbroadcastsd_rip(1, Target::Rdata(self.rt.c_2));
                self.a.vbin_rr(0x5C, 0, 1, 0, true);
                self.a.call_lbl(self.rt.log_ymm);
                self.a.vbroadcastsd_rip(1, Target::Rdata(self.rt.c_n2));
                self.a.vbin_rr(0x59, 0, 0, 1, true);
                self.a.vsqrt(0, 0, true);
                self.a.vmovupd_store(MemBase::Reg(RSP), 352, 0);

                self.a.vmovupd_load(0, MemBase::Reg(RSP), 320);
                self.a.vpsrlq(0, 0, 12, true);
                self.a.vpor(0, 0, 13, true);
                self.a.vbin_rr(0x5C, 0, 0, 13, true);
                self.a.vbroadcastsd_rip(1, Target::Rdata(self.rt.c_two_pi));
                self.a.vbin_rr(0x59, 0, 0, 1, true);
                self.a.call_lbl(self.rt.cos_ymm);
                self.a.vbin_rm(0x59, 0, 0, MemBase::Reg(RSP), 352, true);
                self.a.vmovupd_store(MemBase::Reg(R13), 0, 0);
            }
            (true, true) => {
                self.a.vmovapd_rr(0, 15, true);
                self.a.vpaddq(1, 15, 8);
                self.a.vpaddq(15, 15, 14);
                emit_mix_ymm(&mut self.a, 0, 2, 3);
                emit_mix_ymm(&mut self.a, 1, 2, 3);
                self.a.vpsrlq(0, 0, 41, true);
                self.a.vpor(0, 0, 13, true);
                self.a.vpsrlq(1, 1, 41, true);
                self.a.vpor(1, 1, 13, true);
                self.a.vmovupd_rip(2, Target::Rdata(self.rt.v_perm_lo32));
                self.a.vpermps(0, 2, 0);
                self.a.vpermps(1, 2, 1);
                self.a.vmovups_store(MemBase::Reg(RSP), 416, 0);
                self.a.vmovups_store(MemBase::Reg(RSP), 320, 1);

                self.a.vmovapd_rr(0, 15, true);
                self.a.vpaddq(1, 15, 8);
                self.a.vpaddq(15, 15, 14);
                emit_mix_ymm(&mut self.a, 0, 2, 3);
                emit_mix_ymm(&mut self.a, 1, 2, 3);
                self.a.vpsrlq(0, 0, 41, true);
                self.a.vpor(0, 0, 13, true);
                self.a.vpsrlq(1, 1, 41, true);
                self.a.vpor(1, 1, 13, true);
                self.a.vmovupd_rip(2, Target::Rdata(self.rt.v_perm_lo32));
                self.a.vpermps(2, 2, 0);
                self.a.vmovupd_rip(3, Target::Rdata(self.rt.v_perm_lo32));
                self.a.vpermps(3, 3, 1);

                self.a.vmovups_load(0, MemBase::Reg(RSP), 416);
                self.a.vinsertf128(0, 0, 2, 1);
                self.a.vbroadcastss_rip(4, Target::Rdata(self.rt.f32_two));
                self.a.vbinps_rr(0x5C, 0, 4, 0, true); // u1

                self.a.vmovups_load(1, MemBase::Reg(RSP), 320);
                self.a.vinsertf128(1, 1, 3, 1);
                self.a.vmovups_store(MemBase::Reg(RSP), 320, 1); // u2+1

                self.a.call_lbl(self.rt.log_ymm_f32);
                self.a.vbroadcastss_rip(1, Target::Rdata(self.rt.f32_n2));
                self.a.vbinps_rr(0x59, 0, 0, 1, true);
                self.a.vsqrtps(0, 0, true);
                self.a.vmovups_store(MemBase::Reg(RSP), 352, 0);

                self.a.vmovups_load(0, MemBase::Reg(RSP), 320);
                self.a.vbinps_rr(0x5C, 0, 0, 13, true);
                self.a.vbroadcastss_rip(1, Target::Rdata(self.rt.f32_two_pi));
                self.a.vbinps_rr(0x59, 0, 0, 1, true);
                self.a.call_lbl(self.rt.cos_ymm_f32);
                self.a.vbinps_rm(0x59, 0, 0, MemBase::Reg(RSP), 352, true);
                self.a.vmovups_store(MemBase::Reg(R13), 0, 0);
            }
        }
        self.a.add_ri(R13, 32);
        self.a.add_ri(R12, vec_w);
        self.a.sub_ri(R14, vec_w);
        self.a.cmp_ri(R14, vec_w);
        self.a.jcc(Cc::Ge, lbl_vec_loop);

        // Scalar tail
        self.a.bind(lbl_tail_chk);
        self.a.test_rr(R14, R14);
        self.a.jcc(Cc::Le, lbl_rw_done);
        let lbl_tail = self.a.new_label();
        self.a.bind(lbl_tail);
        self.a.mov_rr(RAX, R12);
        if is_normal {
            self.a.shl_ri(RAX, 1);
        }
        self.a.mov_ri64(RCX, 0x9E37_79B9_7F4A_7C15);
        self.a.imul_rr(RAX, RCX);
        self.a.add_rr(RAX, R15);
        self.a.mov_rr(RBX, RAX); // s1
        self.a.call_lbl(self.rt.splitmix64);
        if !is_normal {
            if is_f32 {
                self.a.shr_ri(RAX, 41);
                self.a.mov_ri32(RCX, 0x3F80_0000);
                self.a.or_rr(RAX, RCX);
                self.a.vmovd_x_r(0, RAX);
                self.a.vmovss_rip(1, Target::Rdata(self.rt.f32_one));
                self.a.vbinps_rr(0x5C, 0, 0, 1, false);
                self.a.vmovss_store(MemBase::Reg(R13), 0, 0);
            } else {
                self.a.shr_ri(RAX, 12);
                self.a.mov_ri64(RCX, 0x3FF0_0000_0000_0000);
                self.a.or_rr(RAX, RCX);
                self.a.vmovq_x_r(0, RAX);
                self.a.vmovsd_rip(1, Target::Rdata(self.rt.one));
                self.a.vbin_rr(0x5C, 0, 0, 1, false);
                self.a.vmovsd_store(MemBase::Reg(R13), 0, 0);
            }
        } else if is_f32 {
            self.a.shr_ri(RAX, 41);
            self.a.mov_ri32(RCX, 0x3F80_0000);
            self.a.or_rr(RAX, RCX);
            self.a.vmovd_x_r(1, RAX);
            self.a.vmovss_rip(0, Target::Rdata(self.rt.f32_two));
            self.a.vbinps_rr(0x5C, 0, 0, 1, false);
            self.a.call_lbl(self.rt.log_ymm_f32);
            self.a.vmovss_rip(1, Target::Rdata(self.rt.f32_n2));
            self.a.vbinps_rr(0x59, 0, 0, 1, false);
            self.a.vsqrtps(0, 0, false);
            self.a.vmovss_store(MemBase::Reg(RSP), 352, 0);

            self.a.mov_rr(RAX, RBX);
            self.a.mov_ri64(RCX, 0x9E37_79B9_7F4A_7C15);
            self.a.add_rr(RAX, RCX);
            self.a.call_lbl(self.rt.splitmix64);
            self.a.shr_ri(RAX, 41);
            self.a.mov_ri32(RCX, 0x3F80_0000);
            self.a.or_rr(RAX, RCX);
            self.a.vmovd_x_r(0, RAX);
            self.a.vmovss_rip(1, Target::Rdata(self.rt.f32_one));
            self.a.vbinps_rr(0x5C, 0, 0, 1, false);
            self.a.vmovss_rip(1, Target::Rdata(self.rt.f32_two_pi));
            self.a.vbinps_rr(0x59, 0, 0, 1, false);
            self.a.call_lbl(self.rt.cos_ymm_f32);
            self.a.vbinps_rm(0x59, 0, 0, MemBase::Reg(RSP), 352, false);
            self.a.vmovss_store(MemBase::Reg(R13), 0, 0);
        } else {
            self.a.shr_ri(RAX, 12);
            self.a.mov_ri64(RCX, 0x3FF0_0000_0000_0000);
            self.a.or_rr(RAX, RCX);
            self.a.vmovq_x_r(1, RAX);
            self.a.vmovsd_rip(0, Target::Rdata(self.rt.c_2));
            self.a.vbin_rr(0x5C, 0, 0, 1, false);
            self.a.call_lbl(self.rt.log_ymm);
            self.a.vmovsd_rip(1, Target::Rdata(self.rt.c_n2));
            self.a.vbin_rr(0x59, 0, 0, 1, false);
            self.a.vsqrt(0, 0, false);
            self.a.vmovsd_store(MemBase::Reg(RSP), 352, 0);

            self.a.mov_rr(RAX, RBX);
            self.a.mov_ri64(RCX, 0x9E37_79B9_7F4A_7C15);
            self.a.add_rr(RAX, RCX);
            self.a.call_lbl(self.rt.splitmix64);
            self.a.shr_ri(RAX, 12);
            self.a.mov_ri64(RCX, 0x3FF0_0000_0000_0000);
            self.a.or_rr(RAX, RCX);
            self.a.vmovq_x_r(0, RAX);
            self.a.vmovsd_rip(1, Target::Rdata(self.rt.one));
            self.a.vbin_rr(0x5C, 0, 0, 1, false);
            self.a.vmovsd_rip(1, Target::Rdata(self.rt.c_two_pi));
            self.a.vbin_rr(0x59, 0, 0, 1, false);
            self.a.call_lbl(self.rt.cos_ymm);
            self.a.vbin_rm(0x59, 0, 0, MemBase::Reg(RSP), 352, false);
            self.a.vmovsd_store(MemBase::Reg(R13), 0, 0);
        }
        self.a.add_ri(R13, elem_bytes);
        self.a.inc_r(R12);
        self.a.dec_r(R14);
        self.a.jcc(Cc::Ne, lbl_tail);

        self.a.bind(lbl_rw_done);
        for i in 0..10u8 {
            self.a.vmovups_load(6 + i, MemBase::Reg(RSP), (i as i32) * 32);
        }
        self.a.vzeroupper();
        self.a.lea_rm(RSP, RBP, -56);
        for &r in &[R15, R14, R13, R12, RDI, RSI, RBX] {
            self.a.pop(r);
        }
        self.a.pop(RBP);
        self.a.ret();

        // main(rcx=len_i64, rdx=seed_u64) -> rax=hdr
        self.a.bind(main_lbl);
        self.a.push(RBX);
        self.a.push(RSI);
        self.a.push(RDI);
        self.a.sub_ri(RSP, 128); // (1 + 3)*8 + 128 = 160 (% 16 == 0)
        self.a.mov_rr(RDI, RDX); // raw seed
        self.a.vxorpd_rr(0, 0, 0, false);
        self.a.call_lbl(alloc_lbl);
        self.a.mov_rr(RBX, RAX); // hdr
        self.a.mov_rm(RSI, RBX, VEC_LEN);
        let lbl_done = self.a.new_label();
        self.a.test_rr(RSI, RSI);
        self.a.jcc(Cc::Le, lbl_done);

        let lbl_cpu = self.a.new_label();
        self.a.cmp_ri(RSI, GPU_RAND_THRESH);
        self.a.jcc(Cc::L, lbl_cpu);
        self.a.call_lbl(self.rt.cuda_init);
        self.a.test_rr(RAX, RAX);
        self.a.jcc(Cc::E, lbl_cpu);
        self.emit_trace_1d(
            if is_f32 {
                self.rt.t_gpu_fp32
            } else {
                self.rt.t_gpu_fp64
            },
            RSI,
        );
        self.a.mov_rr(RCX, RBX);
        self.a.xor_r32(RDX);
        self.a.call_lbl(self.rt.vec_ensure_dev);
        self.a.mov_mr(RSP, 64, RSI);
        self.a.mov_rm(RAX, RBX, VEC_DEV_PTR);
        self.a.mov_mr(RSP, 72, RAX);
        self.a.mov_mr(RSP, 80, RDI); // raw seed
        for p in 0..3 {
            self.a.lea_rm(RAX, RSP, 64 + p * 8);
            self.a.mov_mr(RSP, 96 + p * 8, RAX);
        }
        self.a.lea_rm(RAX, RSI, 255);
        self.a.xor_r32(RDX);
        self.a.mov_ri32(RCX, 256);
        self.a.div_r(RCX);
        self.a.cmp_ri(RAX, 4096);
        let lbl_gx_ok = self.a.new_label();
        self.a.jcc(Cc::Be, lbl_gx_ok);
        self.a.mov_ri32(RAX, 4096);
        self.a.bind(lbl_gx_ok);
        self.a.mov_r_rip(RCX, Target::Data(k_data));
        self.a.mov_rr(RDX, RAX);
        self.a.mov_ri32(R8, 1);
        self.a.mov_ri32(R9, 256);
        self.a.mov_mi32(RSP, 32, 1);
        self.a.lea_rm(RAX, RSP, 96);
        self.a.mov_mr(RSP, 40, RAX);
        self.a.call_lbl(self.rt.cuda_launch);
        self.a.mov_mi32(RBX, VEC_STATE, STATE_DEV_DIRTY);
        self.a.jmp(lbl_done);

        self.a.bind(lbl_cpu);
        self.a.mov_rr(RAX, RDI);
        self.a.call_lbl(self.rt.splitmix64);
        self.a.mov_mr(RSP, 80, RAX); // base
        self.a.mov_rm(RAX, RBX, VEC_HOST_PTR);
        self.a.mov_mr(RSP, 64, RAX);
        self.a.mov_mr(RSP, 72, RSI);

        let mt_thresh = if is_normal {
            MT_TRIG_THRESH
        } else {
            MT_VEC_THRESH
        };
        let lbl_mt = self.a.new_label();
        self.a.cmp_ri(RSI, mt_thresh);
        self.a.jcc(Cc::Ge, lbl_mt);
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
        self.a.jmp(lbl_done);

        self.a.bind(lbl_mt);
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

        self.a.bind(lbl_done);
        self.a.mov_rr(RAX, RBX);
        self.a.add_ri(RSP, 128);
        self.a.pop(RDI);
        self.a.pop(RSI);
        self.a.pop(RBX);
        self.a.ret();
    }

    pub(super) fn emit_transpose_helpers(&mut self, is_f32: bool) {
        let (worker_lbl, main_lbl, k_data, alloc_lbl) = if is_f32 {
            (
                self.rt.transpose32_worker,
                self.rt.transpose32,
                DATA_CUDA_K_TRANSPOSE32,
                self.rt.alloc_vec32,
            )
        } else {
            (
                self.rt.transpose_worker,
                self.rt.transpose,
                DATA_CUDA_K_TRANSPOSE,
                self.rt.alloc_vec,
            )
        };
        let sh: u8 = if is_f32 { 2 } else { 3 };
        let w: i32 = if is_f32 { 8 } else { 4 };

        // worker(rcx=wid, rdx=nt, r8=ctx: [in_ptr, out_ptr, rows, cols])
        self.a.bind(worker_lbl);
        self.a.push(RBP);
        self.a.mov_rr(RBP, RSP);
        for &r in &[RBX, RSI, RDI, R12, R13, R14, R15] {
            self.a.push(r);
        }
        self.a.and_ri(RSP, -32);
        self.a.sub_ri(RSP, 416); // [0..320) ymm6..15, [320..416) tile locals
        for i in 0..10u8 {
            self.a.vmovups_store(MemBase::Reg(RSP), (i as i32) * 32, 6 + i);
        }

        // ctx[0]=in_ptr, ctx[8]=out_ptr, ctx[16]=rows, ctx[24]=cols
        self.a.mov_rm(R14, R8, 0);
        self.a.mov_rm(R15, R8, 8);
        self.a.mov_rm(R10, R8, 16); // rows
        self.a.mov_rm(R11, R8, 24); // cols
        self.a.mov_mr(RSP, 320, R10); // rows
        self.a.mov_mr(RSP, 328, R11); // cols
        self.a.mov_rr(RAX, R11);
        self.a.shl_ri(RAX, sh);
        self.a.mov_mr(RSP, 336, RAX); // in_stride_bytes = cols * eb
        self.a.mov_rr(RAX, R10);
        self.a.shl_ri(RAX, sh);
        self.a.mov_mr(RSP, 344, RAX); // out_stride_bytes = rows * eb

        // gx = (cols + 31) >> 5, gy = (rows + 31) >> 5, total_tiles = gx * gy
        self.a.lea_rm(RAX, R11, 31);
        self.a.shr_ri(RAX, 5);
        self.a.mov_mr(RSP, 352, RAX); // gx
        self.a.lea_rm(RBX, R10, 31);
        self.a.shr_ri(RBX, 5);
        self.a.imul_rr(RBX, RAX); // total_tiles

        self.a.mov_rr(R9, RCX); // wid
        self.a.mov_rr(R10, RDX); // nt
        self.a.mov_rr(RAX, R9);
        self.a.mul_r(RBX);
        self.a.div_r(R10);
        self.a.mov_rr(R12, RAX); // t_cur
        self.a.lea_rm(RAX, R9, 1);
        self.a.mul_r(RBX);
        self.a.div_r(R10);
        self.a.mov_mr(RSP, 360, RAX); // t_end

        let lbl_tw_done = self.a.new_label();
        let lbl_tile_loop = self.a.new_label();
        self.a.cmp_rr(R12, RAX);
        self.a.jcc(Cc::Ge, lbl_tw_done);

        self.a.bind(lbl_tile_loop);
        // by = (t / gx) * 32, bx = (t % gx) * 32
        self.a.mov_rr(RAX, R12);
        self.a.xor_r32(RDX);
        self.a.mov_rm(RCX, RSP, 352);
        self.a.div_r(RCX);
        self.a.shl_ri(RAX, 5); // by
        self.a.shl_ri(RDX, 5); // bx
        self.a.lea_rm(RCX, RAX, 32);
        self.a.mov_rm(RSI, RSP, 320); // rows
        self.a.cmp_rr(RCX, RSI);
        let lbl_re_ok = self.a.new_label();
        self.a.jcc(Cc::Le, lbl_re_ok);
        self.a.mov_rr(RCX, RSI);
        self.a.bind(lbl_re_ok);
        self.a.mov_mr(RSP, 368, RCX); // r_end
        self.a.lea_rm(RCX, RDX, 32);
        self.a.mov_rm(RSI, RSP, 328); // cols
        self.a.cmp_rr(RCX, RSI);
        let lbl_ce_ok = self.a.new_label();
        self.a.jcc(Cc::Le, lbl_ce_ok);
        self.a.mov_rr(RCX, RSI);
        self.a.bind(lbl_ce_ok);
        self.a.mov_mr(RSP, 376, RCX); // c_end
        self.a.mov_mr(RSP, 384, RDX); // bx saved
        self.a.mov_rr(RBX, RAX); // r = by

        let lbl_r_loop = self.a.new_label();
        let lbl_tile_next = self.a.new_label();
        self.a.bind(lbl_r_loop);
        self.a.mov_rm(RCX, RSP, 368); // r_end
        self.a.cmp_rr(RBX, RCX);
        self.a.jcc(Cc::Ge, lbl_tile_next);
        self.a.sub_rr(RCX, RBX);
        let lbl_r_scalar = self.a.new_label();
        self.a.cmp_ri(RCX, w);
        self.a.jcc(Cc::L, lbl_r_scalar);

        // Full w-row strip: AVX2 w x w blocks + scalar col remainder
        self.a.mov_rm(R13, RSP, 384); // c = bx
        let lbl_c_vec = self.a.new_label();
        let lbl_c_tail_chk = self.a.new_label();
        let lbl_c_tail = self.a.new_label();
        let lbl_r_step_vec = self.a.new_label();
        self.a.bind(lbl_c_vec);
        self.a.mov_rm(RCX, RSP, 376); // c_end
        self.a.sub_rr(RCX, R13);
        self.a.cmp_ri(RCX, w);
        self.a.jcc(Cc::L, lbl_c_tail_chk);

        // src = in_ptr + (r * cols + c) * eb; dst = out_ptr + (c * rows + r) * eb
        self.a.mov_rm(RSI, RSP, 336); // in_stride
        self.a.mov_rr(RAX, RBX);
        self.a.imul_rr(RAX, RSI);
        self.a.mov_rr(RDX, R13);
        self.a.shl_ri(RDX, sh);
        self.a.add_rr(RAX, RDX);
        self.a.add_rr(RAX, R14); // src ptr

        self.a.mov_rm(RDI, RSP, 344); // out_stride
        self.a.mov_rr(RDX, R13);
        self.a.imul_rr(RDX, RDI);
        self.a.mov_rr(RCX, RBX);
        self.a.shl_ri(RCX, sh);
        self.a.add_rr(RDX, RCX);
        self.a.add_rr(RDX, R15); // dst ptr

        if !is_f32 {
            // 4x4 f64 transpose in ymm0..7
            for k in 0..4u8 {
                self.a.vmovupd_load(k, MemBase::Reg(RAX), 0);
                if k < 3 {
                    self.a.add_rr(RAX, RSI);
                }
            }
            self.a.vunpcklpd(4, 0, 1, true);
            self.a.vunpckhpd_l(5, 0, 1, true);
            self.a.vunpcklpd(6, 2, 3, true);
            self.a.vunpckhpd_l(7, 2, 3, true);
            self.a.vperm2f128(0, 4, 6, 0x20);
            self.a.vperm2f128(1, 5, 7, 0x20);
            self.a.vperm2f128(2, 4, 6, 0x31);
            self.a.vperm2f128(3, 5, 7, 0x31);
            for k in 0..4u8 {
                self.a.vmovupd_store(MemBase::Reg(RDX), 0, k);
                if k < 3 {
                    self.a.add_rr(RDX, RDI);
                }
            }
        } else {
            // 8x8 f32 transpose in ymm0..15
            for k in 0..8u8 {
                self.a.vmovups_load(k, MemBase::Reg(RAX), 0);
                if k < 7 {
                    self.a.add_rr(RAX, RSI);
                }
            }
            self.a.vunpcklps(8, 0, 1, true);
            self.a.vunpckhps(9, 0, 1, true);
            self.a.vunpcklps(10, 2, 3, true);
            self.a.vunpckhps(11, 2, 3, true);
            self.a.vunpcklps(12, 4, 5, true);
            self.a.vunpckhps(13, 4, 5, true);
            self.a.vunpcklps(14, 6, 7, true);
            self.a.vunpckhps(15, 6, 7, true);

            self.a.vshufps(0, 8, 10, 0x44, true);
            self.a.vshufps(1, 8, 10, 0xEE, true);
            self.a.vshufps(2, 9, 11, 0x44, true);
            self.a.vshufps(3, 9, 11, 0xEE, true);
            self.a.vshufps(4, 12, 14, 0x44, true);
            self.a.vshufps(5, 12, 14, 0xEE, true);
            self.a.vshufps(6, 13, 15, 0x44, true);
            self.a.vshufps(7, 13, 15, 0xEE, true);

            self.a.vperm2f128(8, 0, 4, 0x20);
            self.a.vperm2f128(9, 1, 5, 0x20);
            self.a.vperm2f128(10, 2, 6, 0x20);
            self.a.vperm2f128(11, 3, 7, 0x20);
            self.a.vperm2f128(12, 0, 4, 0x31);
            self.a.vperm2f128(13, 1, 5, 0x31);
            self.a.vperm2f128(14, 2, 6, 0x31);
            self.a.vperm2f128(15, 3, 7, 0x31);
            for k in 0..8u8 {
                self.a.vmovups_store(MemBase::Reg(RDX), 0, 8 + k);
                if k < 7 {
                    self.a.add_rr(RDX, RDI);
                }
            }
        }
        self.a.add_ri(R13, w);
        self.a.jmp(lbl_c_vec);

        self.a.bind(lbl_c_tail_chk);
        self.a.mov_rm(RCX, RSP, 376);
        self.a.cmp_rr(R13, RCX);
        self.a.jcc(Cc::Ge, lbl_r_step_vec);
        self.a.bind(lbl_c_tail);
        for rr in 0..w {
            self.a.mov_rm(RSI, RSP, 336);
            self.a.lea_rm(RAX, RBX, rr);
            self.a.imul_rr(RAX, RSI);
            self.a.mov_rr(RDX, R13);
            self.a.shl_ri(RDX, sh);
            self.a.add_rr(RAX, RDX);
            self.a.add_rr(RAX, R14);

            self.a.mov_rm(RDI, RSP, 344);
            self.a.mov_rr(RDX, R13);
            self.a.imul_rr(RDX, RDI);
            self.a.lea_rm(RCX, RBX, rr);
            self.a.shl_ri(RCX, sh);
            self.a.add_rr(RDX, RCX);
            self.a.add_rr(RDX, R15);

            if is_f32 {
                self.a.vmovss_load(0, MemBase::Reg(RAX), 0);
                self.a.vmovss_store(MemBase::Reg(RDX), 0, 0);
            } else {
                self.a.vmovsd_load(0, MemBase::Reg(RAX), 0);
                self.a.vmovsd_store(MemBase::Reg(RDX), 0, 0);
            }
        }
        self.a.inc_r(R13);
        self.a.mov_rm(RCX, RSP, 376);
        self.a.cmp_rr(R13, RCX);
        self.a.jcc(Cc::L, lbl_c_tail);

        self.a.bind(lbl_r_step_vec);
        self.a.add_ri(RBX, w);
        self.a.jmp(lbl_r_loop);

        // Partial remainder rows < w
        self.a.bind(lbl_r_scalar);
        let lbl_rs_loop = self.a.new_label();
        self.a.bind(lbl_rs_loop);
        self.a.mov_rm(RCX, RSP, 368);
        self.a.cmp_rr(RBX, RCX);
        self.a.jcc(Cc::Ge, lbl_tile_next);
        self.a.mov_rm(R13, RSP, 384); // c = bx
        let lbl_cs_loop = self.a.new_label();
        let lbl_rs_next = self.a.new_label();
        self.a.bind(lbl_cs_loop);
        self.a.mov_rm(RCX, RSP, 376);
        self.a.cmp_rr(R13, RCX);
        self.a.jcc(Cc::Ge, lbl_rs_next);

        self.a.mov_rm(RSI, RSP, 336);
        self.a.mov_rr(RAX, RBX);
        self.a.imul_rr(RAX, RSI);
        self.a.mov_rr(RDX, R13);
        self.a.shl_ri(RDX, sh);
        self.a.add_rr(RAX, RDX);
        self.a.add_rr(RAX, R14);

        self.a.mov_rm(RDI, RSP, 344);
        self.a.mov_rr(RDX, R13);
        self.a.imul_rr(RDX, RDI);
        self.a.mov_rr(RCX, RBX);
        self.a.shl_ri(RCX, sh);
        self.a.add_rr(RDX, RCX);
        self.a.add_rr(RDX, R15);

        if is_f32 {
            self.a.vmovss_load(0, MemBase::Reg(RAX), 0);
            self.a.vmovss_store(MemBase::Reg(RDX), 0, 0);
        } else {
            self.a.vmovsd_load(0, MemBase::Reg(RAX), 0);
            self.a.vmovsd_store(MemBase::Reg(RDX), 0, 0);
        }
        self.a.inc_r(R13);
        self.a.jmp(lbl_cs_loop);
        self.a.bind(lbl_rs_next);
        self.a.inc_r(RBX);
        self.a.jmp(lbl_rs_loop);

        self.a.bind(lbl_tile_next);
        self.a.inc_r(R12);
        self.a.mov_rm(RAX, RSP, 360);
        self.a.cmp_rr(R12, RAX);
        self.a.jcc(Cc::L, lbl_tile_loop);

        self.a.bind(lbl_tw_done);
        for i in 0..10u8 {
            self.a.vmovups_load(6 + i, MemBase::Reg(RSP), (i as i32) * 32);
        }
        self.a.vzeroupper();
        self.a.lea_rm(RSP, RBP, -56);
        for &r in &[R15, R14, R13, R12, RDI, RSI, RBX] {
            self.a.pop(r);
        }
        self.a.pop(RBP);
        self.a.ret();

        // main(rcx=a_hdr, rdx=rows, r8=cols) -> rax=out_hdr
        self.a.bind(main_lbl);
        self.a.push(RBX);
        self.a.push(RSI);
        self.a.push(RDI);
        self.a.push(R12);
        self.a.push(R13);
        self.a.push(R14);
        self.a.sub_ri(RSP, 136); // (1 + 6)*8 + 136 = 192 (% 16 == 0)
        self.a.mov_rr(R12, RCX); // a_hdr
        self.a.mov_rr(R13, RDX); // rows
        self.a.mov_rr(R14, R8);  // cols

        self.a.test_rr(R13, R13);
        self.a.jcc(Cc::S, self.rt.abort);
        self.a.test_rr(R14, R14);
        self.a.jcc(Cc::S, self.rt.abort);
        self.a.mov_rr(RAX, R13);
        self.a.imul_rr(RAX, R14);
        self.a.jo(self.rt.abort);
        self.a.cmp_rm(RAX, R12, VEC_LEN);
        self.a.jcc(Cc::Ne, self.rt.abort);

        self.a.mov_rr(RSI, RAX); // total = rows * cols
        self.a.mov_rr(RCX, RAX);
        self.a.vxorpd_rr(0, 0, 0, false);
        self.a.call_lbl(alloc_lbl);
        self.a.mov_rr(RBX, RAX); // out_hdr

        let lbl_done = self.a.new_label();
        self.a.test_rr(RSI, RSI);
        self.a.jcc(Cc::E, lbl_done);

        let lbl_gpu = self.a.new_label();
        let lbl_cpu = self.a.new_label();
        // Guard CUDA maxGridSize[1] = 65535 (tile_h = 32 -> max rows = 2_097_120).
        self.a.cmp_ri(R13, 65535 * 32);
        self.a.jcc(Cc::A, lbl_cpu);
        self.a.mov_ri64(RCX, GPU_VEC_THRESH as u64);
        self.a.cmp_rr(RSI, RCX);
        self.a.jcc(Cc::Ge, lbl_gpu);
        self.a.cmp_ri(RSI, GPU_RESIDENT_MIN_LEN);
        self.a.jcc(Cc::L, lbl_cpu);
        self.a.cmp_mi32(R12, VEC_STATE, STATE_DEV_DIRTY);
        self.a.jcc(Cc::E, lbl_gpu);
        self.a.cmp_mi32(R12, VEC_STATE, STATE_SYNCED);
        self.a.jcc(Cc::E, lbl_gpu);
        self.a.jmp(lbl_cpu);

        self.a.bind(lbl_gpu);
        self.a.call_lbl(self.rt.cuda_init);
        self.a.test_rr(RAX, RAX);
        self.a.jcc(Cc::E, lbl_cpu);
        self.emit_trace_1d(
            if is_f32 {
                self.rt.t_gpu_fp32
            } else {
                self.rt.t_gpu_fp64
            },
            RSI,
        );
        self.a.mov_rr(RCX, R12);
        self.a.mov_ri32(RDX, 1);
        self.a.call_lbl(self.rt.vec_ensure_dev);
        self.a.mov_rr(RCX, RBX);
        self.a.xor_r32(RDX);
        self.a.call_lbl(self.rt.vec_ensure_dev);

        self.a.mov_rm(RAX, R12, VEC_DEV_PTR);
        self.a.mov_mr(RSP, 64, RAX);
        self.a.mov_rm(RAX, RBX, VEC_DEV_PTR);
        self.a.mov_mr(RSP, 72, RAX);
        self.a.mov_mr(RSP, 80, R13); // rows
        self.a.mov_mr(RSP, 88, R14); // cols
        for p in 0..4 {
            self.a.lea_rm(RAX, RSP, 64 + p * 8);
            self.a.mov_mr(RSP, 96 + p * 8, RAX);
        }
        // gx = (cols + 31)/32, gy = (rows + 31)/32, block = (32, 8)
        self.a.lea_rm(RAX, R14, 31);
        self.a.shr_ri(RAX, 5);
        self.a.mov_rr(RDI, RAX);
        self.a.lea_rm(RAX, R13, 31);
        self.a.shr_ri(RAX, 5);
        self.a.mov_r_rip(RCX, Target::Data(k_data));
        self.a.mov_rr(RDX, RDI);
        self.a.mov_rr(R8, RAX);
        self.a.mov_ri32(R9, 32);
        self.a.mov_mi32(RSP, 32, 8);
        self.a.lea_rm(RAX, RSP, 96);
        self.a.mov_mr(RSP, 40, RAX);
        self.a.call_lbl(self.rt.cuda_launch);
        self.a.mov_mi32(RBX, VEC_STATE, STATE_DEV_DIRTY);
        self.a.jmp(lbl_done);

        self.a.bind(lbl_cpu);
        self.a.mov_rr(RCX, R12);
        self.a.call_lbl(self.rt.vec_sync_host);
        self.a.mov_rm(RAX, R12, VEC_HOST_PTR);
        self.a.mov_mr(RSP, 64, RAX);
        self.a.mov_rm(RAX, RBX, VEC_HOST_PTR);
        self.a.mov_mr(RSP, 72, RAX);
        self.a.mov_mr(RSP, 80, R13);
        self.a.mov_mr(RSP, 88, R14);

        let lbl_mt = self.a.new_label();
        self.a.cmp_ri(RSI, MT_VEC_THRESH);
        self.a.jcc(Cc::Ge, lbl_mt);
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
        self.a.jmp(lbl_done);

        self.a.bind(lbl_mt);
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

        self.a.bind(lbl_done);
        self.a.mov_rr(RAX, RBX);
        self.a.add_ri(RSP, 136);
        self.a.pop(R14);
        self.a.pop(R13);
        self.a.pop(R12);
        self.a.pop(RDI);
        self.a.pop(RSI);
        self.a.pop(RBX);
        self.a.ret();
    }

    pub(super) fn emit_argmax_helpers(&mut self, is_f32: bool) {
        let (worker_lbl, main_lbl, k_data) = if is_f32 {
            (
                self.rt.argmax32_worker,
                self.rt.argmax32,
                DATA_CUDA_K_ARGMAX32,
            )
        } else {
            (self.rt.argmax_worker, self.rt.argmax, DATA_CUDA_K_ARGMAX)
        };
        let eb: i32 = if is_f32 { 4 } else { 8 };
        let sh: u8 = if is_f32 { 2 } else { 3 };
        let lane_w: i32 = if is_f32 { 8 } else { 4 };

        // worker(rcx=wid, rdx=nt, r8=ctx: [in_ptr, len, pairs[16]...])
        self.a.bind(worker_lbl);
        self.a.push(RBX);
        self.a.push(RSI);
        self.a.push(RDI);
        self.a.push(R12);
        self.a.push(R13);
        self.a.sub_ri(RSP, 96); // (1 + 5)*8 + 96 = 144 (% 16 == 0)

        self.a.mov_rm(R9, R8, 8); // len
        self.a.mov_rr(R10, RCX); // wid
        self.a.mov_rr(R11, RDX); // nt
        self.a.mov_rr(RAX, R10);
        self.a.mul_r(R9);
        self.a.div_r(R11);
        self.a.mov_rr(R12, RAX); // start
        self.a.lea_rm(RAX, R10, 1);
        self.a.mul_r(R9);
        self.a.div_r(R11);
        self.a.mov_rr(R13, RAX); // end

        self.a.mov_rm(R9, R8, 0); // in_ptr
        self.a.mov_rr(RSI, R13);
        self.a.sub_rr(RSI, R12); // rem = end - start
        let lbl_empty_slice = self.a.new_label();
        let lbl_scalar_init = self.a.new_label();
        let lbl_store_pair = self.a.new_label();
        self.a.test_rr(RSI, RSI);
        self.a.jcc(Cc::Le, lbl_empty_slice);

        self.a.mov_rr(RDI, R12);
        self.a.shl_ri(RDI, sh);
        self.a.add_rr(RDI, R9); // cur_ptr
        self.a.cmp_ri(RSI, lane_w);
        self.a.jcc(Cc::L, lbl_scalar_init);

        // Vectorized AVX2 argmax scan (uses ymm0..ymm5 only)
        if is_f32 {
            self.a.vmovups_load(0, MemBase::Reg(RDI), 0);
            self.a.mov_mr(RSP, 64, R12);
            self.a.vbroadcastss_m(1, RSP, 64);
            self.a.vmovupd_rip(2, Target::Rdata(self.rt.v_idx_0_7_d));
            self.a.vpaddd(1, 1, 2);
            self.a.vbroadcastss_rip(3, Target::Rdata(self.rt.v_idx_8_d));
            self.a.vpaddd(2, 1, 3);
        } else {
            self.a.vmovupd_load(0, MemBase::Reg(RDI), 0);
            self.a.mov_mr(RSP, 64, R12);
            self.a.vbroadcastsd_m(1, RSP, 64);
            self.a.vmovupd_rip(2, Target::Rdata(self.rt.v_idx_0_3_q));
            self.a.vpaddq(1, 1, 2);
            self.a.vbroadcastsd_rip(3, Target::Rdata(self.rt.v_idx_4_q));
            self.a.vpaddq(2, 1, 3);
        }
        self.a.add_ri(RDI, 32);
        self.a.add_ri(R12, lane_w);
        self.a.sub_ri(RSI, lane_w);

        let lbl_vloop = self.a.new_label();
        let lbl_vdone = self.a.new_label();
        self.a.bind(lbl_vloop);
        self.a.cmp_ri(RSI, lane_w);
        self.a.jcc(Cc::L, lbl_vdone);
        if is_f32 {
            self.a.vmovups_load(4, MemBase::Reg(RDI), 0);
            self.a.vcmpps(5, 4, 0, 14);
            self.a.vblendvps(0, 0, 4, 5);
            self.a.vblendvps(1, 1, 2, 5);
            self.a.vpaddd(2, 2, 3);
        } else {
            self.a.vmovupd_load(4, MemBase::Reg(RDI), 0);
            self.a.vcmppd(5, 4, 0, 14);
            self.a.vblendvpd(0, 0, 4, 5);
            self.a.vblendvpd(1, 1, 2, 5);
            self.a.vpaddq(2, 2, 3);
        }
        self.a.add_ri(RDI, 32);
        self.a.add_ri(R12, lane_w);
        self.a.sub_ri(RSI, lane_w);
        self.a.jmp(lbl_vloop);

        self.a.bind(lbl_vdone);
        self.a.vmovupd_store(MemBase::Reg(RSP), 0, 0);
        self.a.vmovupd_store(MemBase::Reg(RSP), 32, 1);
        if is_f32 {
            self.a.vmovss_load(0, MemBase::Reg(RSP), 0);
            self.a.mov_rm32(RBX, RSP, 32);
        } else {
            self.a.vmovsd_load(0, MemBase::Reg(RSP), 0);
            self.a.mov_rm(RBX, RSP, 32);
        }
        for k in 1..lane_w {
            if is_f32 {
                self.a.vmovss_load(1, MemBase::Reg(RSP), k * 4);
                self.a.mov_rm32(RCX, RSP, 32 + k * 4);
                self.a.vucomiss(1, 0);
            } else {
                self.a.vmovsd_load(1, MemBase::Reg(RSP), k * 8);
                self.a.mov_rm(RCX, RSP, 32 + k * 8);
                self.a.vucomisd(1, 0);
            }
            let lbl_take = self.a.new_label();
            let lbl_skip = self.a.new_label();
            self.a.jcc(Cc::P, lbl_skip);
            self.a.jcc(Cc::A, lbl_take);
            self.a.jcc(Cc::B, lbl_skip);
            self.a.cmp_rr(RCX, RBX);
            self.a.jcc(Cc::Ae, lbl_skip);
            self.a.bind(lbl_take);
            self.a.vmovapd_rr(0, 1, false);
            self.a.mov_rr(RBX, RCX);
            self.a.bind(lbl_skip);
        }
        let lbl_tail_loop = self.a.new_label();
        self.a.jmp(lbl_tail_loop);

        self.a.bind(lbl_scalar_init);
        if is_f32 {
            self.a.vmovss_load(0, MemBase::Reg(RDI), 0);
        } else {
            self.a.vmovsd_load(0, MemBase::Reg(RDI), 0);
        }
        self.a.mov_rr(RBX, R12);
        self.a.add_ri(RDI, eb);
        self.a.inc_r(R12);
        self.a.dec_r(RSI);

        self.a.bind(lbl_tail_loop);
        self.a.test_rr(RSI, RSI);
        self.a.jcc(Cc::Le, lbl_store_pair);
        if is_f32 {
            self.a.vmovss_load(1, MemBase::Reg(RDI), 0);
            self.a.vucomiss(1, 0);
        } else {
            self.a.vmovsd_load(1, MemBase::Reg(RDI), 0);
            self.a.vucomisd(1, 0);
        }
        let lbl_t_take = self.a.new_label();
        let lbl_t_skip = self.a.new_label();
        self.a.jcc(Cc::P, lbl_t_skip);
        self.a.jcc(Cc::A, lbl_t_take);
        self.a.jcc(Cc::B, lbl_t_skip);
        self.a.cmp_rr(R12, RBX);
        self.a.jcc(Cc::Ae, lbl_t_skip);
        self.a.bind(lbl_t_take);
        self.a.vmovapd_rr(0, 1, false);
        self.a.mov_rr(RBX, R12);
        self.a.bind(lbl_t_skip);
        self.a.add_ri(RDI, eb);
        self.a.inc_r(R12);
        self.a.dec_r(RSI);
        self.a.jmp(lbl_tail_loop);

        self.a.bind(lbl_empty_slice);
        if is_f32 {
            self.a.vmovss_load(0, MemBase::Reg(R9), 0);
        } else {
            self.a.vmovsd_load(0, MemBase::Reg(R9), 0);
        }
        self.a.xor_r32(RBX);

        self.a.bind(lbl_store_pair);
        if is_f32 {
            self.a.vcvtss2sd(0, 0);
        }
        self.a.shl_ri(R10, 4);
        self.a.add_rr(R10, R8);
        self.a.vmovsd_store(MemBase::Reg(R10), 16, 0);
        self.a.mov_mr(R10, 24, RBX);
        self.a.vzeroupper();
        self.a.add_ri(RSP, 96);
        self.a.pop(R13);
        self.a.pop(R12);
        self.a.pop(RDI);
        self.a.pop(RSI);
        self.a.pop(RBX);
        self.a.ret();

        // main(rcx=hdr) -> xmm0 = argmax index (Num)
        self.a.bind(main_lbl);
        self.a.push(RBX);
        self.a.push(RSI);
        self.a.sub_ri(RSP, 360); // (1 + 2)*8 + 360 = 384 (% 16 == 0)
        self.a.mov_rr(RBX, RCX);
        self.a.mov_rm(RSI, RBX, VEC_LEN);
        self.a.test_rr(RSI, RSI);
        self.a.jcc(Cc::Le, self.rt.abort);

        let lbl_gpu = self.a.new_label();
        let lbl_cpu = self.a.new_label();
        let lbl_merge_pairs = self.a.new_label();
        self.a.cmp_ri(RSI, GPU_VEC_THRESH);
        self.a.jcc(Cc::Ge, lbl_gpu);
        self.a.cmp_ri(RSI, GPU_RESIDENT_MIN_LEN);
        self.a.jcc(Cc::L, lbl_cpu);
        self.a.cmp_mi32(RBX, VEC_STATE, STATE_DEV_DIRTY);
        self.a.jcc(Cc::E, lbl_gpu);
        self.a.cmp_mi32(RBX, VEC_STATE, STATE_SYNCED);
        self.a.jcc(Cc::E, lbl_gpu);
        self.a.jmp(lbl_cpu);

        self.a.bind(lbl_gpu);
        self.a.call_lbl(self.rt.cuda_init);
        self.a.test_rr(RAX, RAX);
        self.a.jcc(Cc::E, lbl_cpu);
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
        let lbl_ag_ok = self.a.new_label();
        self.a.jcc(Cc::Be, lbl_ag_ok);
        self.a.mov_ri32(RAX, CUDA_SCRATCH_BLOCKS as u32);
        self.a.bind(lbl_ag_ok);
        self.a.mov_rr(RSI, RAX); // nblocks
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
        self.a.shl_ri(R8, 4); // nblocks * 16 bytes
        self.a.mov_r_rip(RAX, Target::Data(DATA_CUDA_API + CU_DTOH * 8));
        self.a.vzeroupper();
        self.a.call_r(RAX);
        self.a.test_r32(RAX, RAX);
        self.a.jcc(Cc::Ne, self.rt.abort);
        self.a.mov_rr(RCX, RSI);
        self.a.mov_r_rip(RDX, Target::Data(DATA_CUDA_HBUF));
        self.a.jmp(lbl_merge_pairs);

        self.a.bind(lbl_cpu);
        self.a.mov_rr(RCX, RBX);
        self.a.call_lbl(self.rt.vec_sync_host);
        self.a.mov_rm(RAX, RBX, VEC_HOST_PTR);
        self.a.mov_mr(RSP, 64, RAX);
        self.a.mov_mr(RSP, 72, RSI);

        let lbl_mt = self.a.new_label();
        self.a.cmp_ri(RSI, MT_VEC_THRESH);
        self.a.jcc(Cc::Ge, lbl_mt);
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
        self.a.mov_rm(RAX, RSP, 88);
        self.a.vcvtsi2sd(0, RAX);
        let lbl_ret = self.a.new_label();
        self.a.jmp(lbl_ret);

        self.a.bind(lbl_mt);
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
        self.a.mov_r_rip(RCX, Target::Data(DATA_POOL_N));
        self.a.lea_rm(RDX, RSP, 80);

        // Merge RCX pairs at RDX -> index in RAX -> xmm0
        self.a.bind(lbl_merge_pairs);
        self.a.vmovsd_load(0, MemBase::Reg(RDX), 0);
        self.a.mov_rm(RAX, RDX, 8);
        self.a.add_ri(RDX, 16);
        self.a.dec_r(RCX);
        let lbl_mp_loop = self.a.new_label();
        let lbl_mp_done = self.a.new_label();
        self.a.bind(lbl_mp_loop);
        self.a.test_rr(RCX, RCX);
        self.a.jcc(Cc::Le, lbl_mp_done);
        self.a.vmovsd_load(1, MemBase::Reg(RDX), 0);
        self.a.mov_rm(R8, RDX, 8);
        self.a.vucomisd(1, 0);
        let lbl_m_take = self.a.new_label();
        let lbl_m_skip = self.a.new_label();
        self.a.jcc(Cc::P, lbl_m_skip);
        self.a.jcc(Cc::A, lbl_m_take);
        self.a.jcc(Cc::B, lbl_m_skip);
        self.a.cmp_rr(R8, RAX);
        self.a.jcc(Cc::Ae, lbl_m_skip);
        self.a.bind(lbl_m_take);
        self.a.vmovapd_rr(0, 1, false);
        self.a.mov_rr(RAX, R8);
        self.a.bind(lbl_m_skip);
        self.a.add_ri(RDX, 16);
        self.a.dec_r(RCX);
        self.a.jmp(lbl_mp_loop);
        self.a.bind(lbl_mp_done);
        self.a.vcvtsi2sd(0, RAX);

        self.a.bind(lbl_ret);
        self.a.add_ri(RSP, 360);
        self.a.pop(RSI);
        self.a.pop(RBX);
        self.a.ret();
    }
}
