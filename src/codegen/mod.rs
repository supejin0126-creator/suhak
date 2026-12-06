//! Native Windows x86-64 + AVX2 + FMA3 + Multi-Thread + CUDA (`nvcuda.dll`) code generator.

use std::collections::HashMap;

use crate::ast::{
    BinOp, Builtin, CompileOptions, FmaOp, FnId, Matmul32Mode, Type, TypedExpr, TypedExprKind,
    TypedFn, TypedProgram, TypedStmt, UnOp, VarId, VarInfo, VecBuiltin, VecExpr, VecLoopKind,
    VecPlan, VecStore,
};
use crate::pe::{self, Import};
use crate::ptx;

mod asm;
mod math;
mod runtime;
mod stmt;
mod vecloop;

use asm::{Asm, Cc, Label, MemBase, Target};

const RAX: u8 = 0;
const RCX: u8 = 1;
const RDX: u8 = 2;
const RBX: u8 = 3;
const RSP: u8 = 4;
const RBP: u8 = 5;
const RSI: u8 = 6;
const RDI: u8 = 7;
const R8: u8 = 8;
const R9: u8 = 9;
const R10: u8 = 10;
const R11: u8 = 11;
const R12: u8 = 12;
const R13: u8 = 13;
const R14: u8 = 14;
const R15: u8 = 15;

const VEC_PTR_REGS: [u8; 6] = [RSI, RDI, R8, R9, R10, R11];
const LOOP_GPR_REGS: [u8; 4] = [R12, R13, R14, R15];
const WIN64_ARG_GPRS: [u8; 4] = [RCX, RDX, R8, R9];

// Tier crossover thresholds (empirical for Ryzen 7 8845HS + RTX 4060).
const MT_VEC_THRESH: i32 = 524_288;
const MT_TRIG_THRESH: i32 = 8_192;
const MT_MATMUL_THRESH: i64 = 262_144;
const GPU_VEC_THRESH: i32 = 262_144;
const GPU_TRIG_THRESH: i32 = 32_768;
const GPU_MATMUL_THRESH: i64 = 4_000_000;
const GPU_MATMUL32_THRESH: i64 = 1_000_000;
const GPU_RAND_THRESH: i32 = 32_768;
const GPU_RESIDENT_MIN_LEN: i32 = 4_096;
const CUDA_SCRATCH_BLOCKS: usize = 256;

// Calibrated non-math QPC delays (ns) targeting ~1/5 Python 3.11 speed.
const NS_CONCAT: u32 = 295;
const NS_STREQ: u32 = 225;
const NS_STRLEN: u32 = 155;
const NS_PRINT: u32 = 400;
const NS_NONMATH_FN: u32 = 200;

// .data layout offsets
const DATA_STDOUT: u32 = 0;
const DATA_QPF: u32 = 8;
const DATA_START_QPC: u32 = 16;
const DATA_POOL_INIT: u32 = 24;
const DATA_POOL_N: u32 = 32;
const DATA_POOL_FN: u32 = 40;
const DATA_POOL_CTX: u32 = 48;
const DATA_POOL_START_EV: u32 = 64; // [u64; 16]
const DATA_POOL_DONE_EV: u32 = 192; // [u64; 16]
const DATA_CUDA_STATE: u32 = 320; // 0=uninit, 1=ready, 2=unavailable
const DATA_CUDA_CTX: u32 = 328;
const DATA_CUDA_MOD: u32 = 336;
const DATA_CUDA_SCRATCH: u32 = 344;
const DATA_CUDA_HBUF: u32 = 352;
const DATA_CUDA_API: u32 = 360; // [u64; 13]
const DATA_STDERR: u32 = 464;
const DATA_CUDA_K_DOT: u32 = 472;
const DATA_CUDA_K_SUM: u32 = 480;
const DATA_CUDA_K_MATMUL: u32 = 488;
const DATA_CUDA_K_DOT32: u32 = 496;
const DATA_CUDA_K_SUM32: u32 = 504;
const DATA_CUDA_K_MATMUL32: u32 = 512;
const DATA_RNG_CTR: u32 = 520;
const DATA_CUDA_K_RAND: u32 = 528;
const DATA_CUDA_K_RANDN: u32 = 536;
const DATA_CUDA_K_RAND32: u32 = 544;
const DATA_CUDA_K_RANDN32: u32 = 552;
const DATA_CUDA_K_TRANSPOSE: u32 = 560;
const DATA_CUDA_K_TRANSPOSE32: u32 = 568;
const DATA_CUDA_K_ARGMAX: u32 = 576;
const DATA_CUDA_K_ARGMAX32: u32 = 584;
const DATA_CUDA_VP_BASE: u32 = 592;

// Indices into DATA_CUDA_API
const CU_INIT: u32 = 0;
const CU_DEV_CNT: u32 = 1;
const CU_DEV_GET: u32 = 2;
const CU_CTX_RETAIN: u32 = 3;
const CU_CTX_SET: u32 = 4;
const CU_MOD_LOAD: u32 = 5;
const CU_MOD_GETFN: u32 = 6;
const CU_MEM_ALLOC: u32 = 7;
const CU_MEM_FREE: u32 = 8;
const CU_HTOD: u32 = 9;
const CU_DTOH: u32 = 10;
const CU_LAUNCH: u32 = 11;
const CU_SYNC: u32 = 12;

const CUDA_API_NAMES: [&str; 13] = [
    "cuInit\0",
    "cuDeviceGetCount\0",
    "cuDeviceGet\0",
    "cuDevicePrimaryCtxRetain\0",
    "cuCtxSetCurrent\0",
    "cuModuleLoadData\0",
    "cuModuleGetFunction\0",
    "cuMemAlloc_v2\0",
    "cuMemFree_v2\0",
    "cuMemcpyHtoD_v2\0",
    "cuMemcpyDtoH_v2\0",
    "cuLaunchKernel\0",
    "cuCtxSynchronize\0",
];

// Str header offsets: {len (0), rc (8), bytes... (16)} (rc = -1 for .rdata literals)
const STR_LEN: i32 = 0;
const STR_RC: i32 = 8;
const STR_DATA: i32 = 16;

// Vec/Vec32 56-byte header inside 64B aligned prefix:
// {host_ptr (0), len (8), dev_ptr (16), state (24), raw_ptr (32), rc (40), elem_shift (48)}
const VEC_HOST_PTR: i32 = 0;
const VEC_LEN: i32 = 8;
const VEC_DEV_PTR: i32 = 16;
const VEC_STATE: i32 = 24;
const VEC_RAW_PTR: i32 = 32;
const VEC_RC: i32 = 40;
const VEC_ELEM_SHIFT: i32 = 48;

const STATE_HOST_ONLY: i32 = 0;
const STATE_SYNCED: i32 = 1;
const STATE_DEV_DIRTY: i32 = 2;
const STATE_HOST_DIRTY: i32 = 3;

struct RtLabels {
    abort: Label,
    spin_ns: Label,
    alloc_vec: Label,
    alloc_vec32: Label,
    retain_str: Label,
    release_str: Label,
    retain_vec: Label,
    release_vec: Label,
    trace_tier: Label,
    sum: Label,
    sum_worker: Label,
    sum32: Label,
    sum32_worker: Label,
    dot: Label,
    dot_worker: Label,
    dot32: Label,
    dot32_worker: Label,
    matmul: Label,
    matmul_worker: Label,
    matmul_into: Label,
    matmul32: Label,
    matmul32_worker: Label,
    matmul32_into: Label,
    splitmix64: Label,
    rand_num: Label,
    randn_num: Label,
    rand_vec: Label,
    rand_vec_worker: Label,
    randn_vec: Label,
    randn_vec_worker: Label,
    rand32_vec: Label,
    rand32_vec_worker: Label,
    randn32_vec: Label,
    randn32_vec_worker: Label,
    transpose: Label,
    transpose_worker: Label,
    transpose32: Label,
    transpose32_worker: Label,
    argmax: Label,
    argmax_worker: Label,
    argmax32: Label,
    argmax32_worker: Label,
    print_str: Label,
    print_num: Label,
    str_concat: Label,
    str_eq: Label,
    len_str: Label,
    pool_init: Label,
    pool_run: Label,
    worker_proc: Label,
    cuda_init: Label,
    vec_ensure_dev: Label,
    vec_sync_host: Label,
    cuda_launch: Label,
    exp_ymm: Label,
    log_ymm: Label,
    sin_ymm: Label,
    cos_ymm: Label,
    sincos_ymm: Label,
    tanh_ymm: Label,
    pow_ymm: Label,
    exp_ymm_f32: Label,
    log_ymm_f32: Label,
    sin_ymm_f32: Label,
    cos_ymm_f32: Label,
    sincos_ymm_f32: Label,
    tanh_ymm_f32: Label,
    pow_ymm_f32: Label,
    fmod_sd: Label,
    fmod_ss: Label,
    fmod_ymm: Label,
    fmod_ymm_f32: Label,
    abs_mask: u32,
    neg_mask: u32,
    abs_mask_f32: u32,
    neg_mask_f32: u32,
    one: u32,
    c_2: u32,
    c_n2: u32,
    c_20: u32,
    c_0125: u32,
    c_two51: u32,
    c_two_pi: u32,
    c_sm_c1: u32,
    c_sm_c2_lo: u32,
    c_sm_c2_hi: u32,
    c_sm_c3_lo: u32,
    c_sm_c3_hi: u32,
    c_sm_step4: u32,
    c_sm_step8: u32,
    v_sm_init_offsets: u32,
    v_sm_init_2offsets: u32,
    v_perm_lo32: u32,
    v_idx_0_3_q: u32,
    v_idx_4_q: u32,
    v_idx_0_7_d: u32,
    v_idx_8_d: u32,
    c_one_bits: u32,
    f32_one_bits: u32,
    f32_two_pi: u32,
    c_10: u32,
    c_1e15: u32,
    c_1e_neg5: u32,
    c_1e12: u32,
    s_nan: u32,
    s_zero: u32,
    // Math constants in .rdata (FP64)
    c_half: u32,
    c_n_half: u32,
    c_qnan: u32,
    c_pinf: u32,
    c_ninf: u32,
    c_inv_ln2: u32,
    c_ln2_hi: u32,
    c_ln2_lo: u32,
    c_exp_ovf: u32,
    c_exp_udf: u32,
    c_magic_i52: u32,
    c_magic_bias52: u32,
    c_magic_e52: u32,
    c_magic_e1023: u32,
    c_min_pos: u32,
    c_two54: u32,
    c_mant_mask: u32,
    c_sqrt2: u32,
    c_n54: u32,
    c_inv_pio2: u32,
    c_pio2_1: u32,
    c_pio2_2: u32,
    c_pio2_3: u32,
    // Math constants in .rdata (FP32)
    f32_one: u32,
    f32_half: u32,
    f32_two: u32,
    f32_n2: u32,
    f32_10: u32,
    f32_0125: u32,
    f32_two22: u32,
    f32_qnan: u32,
    f32_pinf: u32,
    f32_ninf: u32,
    f32_inv_ln2: u32,
    f32_ln2_hi: u32,
    f32_ln2_lo: u32,
    f32_exp_ovf: u32,
    f32_exp_udf: u32,
    f32_i127: u32,
    f32_i1: u32,
    f32_min_pos: u32,
    f32_two24: u32,
    f32_mant_mask: u32,
    f32_sqrt2: u32,
    f32_n24: u32,
    f32_inv_pio2: u32,
    f32_pio2_1: u32,
    f32_pio2_2: u32,
    f32_pio2_3: u32,
    s_nvcuda: u32,
    s_cu_names: [u32; 13],
    s_ptx_src: u32,
    s_k_dot: u32,
    s_k_sum: u32,
    s_k_matmul: u32,
    s_k_dot32: u32,
    s_k_sum32: u32,
    s_k_matmul32: u32,
    s_k_matmul32_fp16: u32,
    s_k_matmul32_fp32: u32,
    s_k_rand: u32,
    s_k_randn: u32,
    s_k_rand32: u32,
    s_k_randn32: u32,
    s_k_transpose: u32,
    s_k_transpose32: u32,
    s_k_argmax: u32,
    s_k_argmax32: u32,
    t_gpu_fp64: u32,
    t_gpu_fp32: u32,
    t_gpu_wmma: u32,
    t_gpu_wmma_fp16: u32,
    t_gpu_fp32_mm: u32,
    t_mt_fp64: u32,
    t_mt_fp32: u32,
    t_st_fp64: u32,
    t_st_fp32: u32,
}

#[derive(Clone, Copy)]
struct LoopCtx {
    break_lbl: Label,
    continue_lbl: Label,
    scope_depth: usize,
}

struct DeferredVecWorker {
    lbl: Label,
    plan: VecPlan,
    cached_scalars: usize,
    has_trig: bool,
}

struct Compiler<'a> {
    prog: &'a TypedProgram,
    opts: CompileOptions,
    a: Asm,
    rt: RtLabels,
    fn_labels: Vec<Label>,
    vp_kernel_names: Vec<u32>,
    deferred_vp: Vec<DeferredVecWorker>,
    // Current function / main frame state
    cur_vars: Vec<VarInfo>,
    var_base_off: i32,
    extra_loop_base: i32,
    eval_base: i32,
    vec_plan_base: i32,
    xmm_map: Vec<(VarId, u8)>,
    gpr_loop_map: Vec<(VarId, u8)>,
    scopes: Vec<Vec<VarId>>,
    loop_stack: Vec<LoopCtx>,
    fn_epilogue: Option<Label>,
}

impl<'a> Compiler<'a> {
    fn slot_off(&self, id: VarId) -> i32 {
        self.var_base_off - (id.0 as i32) * 8
    }

    fn eval_off(&self, depth: usize) -> i32 {
        self.eval_base - (depth as i32) * 8
    }

    fn xmm_reg_for(&self, id: VarId) -> Option<u8> {
        self.xmm_map.iter().find(|&&(v, _)| v == id).map(|&(_, r)| r)
    }

    fn gpr_reg_for(&self, id: VarId) -> Option<u8> {
        self.gpr_loop_map
            .iter()
            .find(|&&(v, _)| v == id)
            .map(|&(_, r)| r)
    }

    fn flush_xmm_map(&mut self) {
        for &(var, reg) in &self.xmm_map {
            let off = self.slot_off(var);
            self.a.vmovsd_store(MemBase::Reg(RBP), off, reg);
        }
    }

    fn reload_xmm_map(&mut self) {
        for &(var, reg) in &self.xmm_map {
            let off = self.slot_off(var);
            self.a.vmovsd_load(reg, MemBase::Reg(RBP), off);
        }
    }

    fn emit_program(mut self) -> Result<Vec<u8>, String> {
        // Emit main entry point at TEXT_RVA.
        self.emit_body_frame(None, &self.prog.vars.clone(), &self.prog.stmts.clone(), true);

        // Emit user functions __fn_0, __fn_1, ...
        for idx in 0..self.prog.fns.len() {
            let f = self.prog.fns[idx].clone();
            let lbl = self.fn_labels[idx];
            self.a.bind(lbl);
            self.emit_body_frame(Some(&f), &f.vars, &f.body, false);
        }

        // Emit deferred CPU VecPlan workers.
        let workers = std::mem::take(&mut self.deferred_vp);
        for w in workers {
            self.emit_vec_worker(w);
        }

        // Emit shared runtime helpers.
        self.emit_runtime_helpers();

        let data_size = DATA_CUDA_VP_BASE + (self.vp_kernel_names.len() as u32) * 8;
        self.a.finish(data_size)
    }

    fn emit_body_frame(
        &mut self,
        fn_opt: Option<&TypedFn>,
        vars: &[VarInfo],
        stmts: &[TypedStmt],
        is_main: bool,
    ) {
        self.cur_vars = vars.to_vec();
        self.xmm_map.clear();
        self.gpr_loop_map.clear();

        let max_eval = stmts.iter().map(stmt_eval_depth).max().unwrap_or(1).max(4) + 6;
        let max_loops = stmts.iter().map(stmt_loop_depth).max().unwrap_or(0).max(1);
        let max_call_args = stmts.iter().map(stmt_max_call_args).max().unwrap_or(0).max(6);
        let (max_vec_accesses, max_scalars, max_vec_depth) =
            stmts.iter().fold((0usize, 0usize, 1usize), |acc, s| {
                let (v, sc, d) = stmt_vec_needs(s);
                (acc.0.max(v), acc.1.max(sc), acc.2.max(d))
            });

        let xmm_save_bytes = if is_main { 0 } else { 10 * 16 };
        let vars_bytes = (vars.len() as i32) * 8;
        let extra_loop_bytes = (max_loops as i32) * 16;
        let eval_bytes = (max_eval as i32) * 8;
        let call_arg_bytes = (max_call_args as i32) * 8;
        // Space for VecPlan stack ctx: len + ptrs + eff_offs + scalars + partial[16] + CUDA ptrs/vals
        let vp_ctx_bytes =
            ((8 + max_vec_accesses * 4 + max_scalars * 3 + 16 + 16) as i32) * 8 + (max_vec_depth as i32) * 64;

        let mut cur_off = -(56 + xmm_save_bytes + 8);
        self.var_base_off = cur_off;
        cur_off -= vars_bytes;
        self.extra_loop_base = cur_off;
        cur_off -= extra_loop_bytes;
        self.eval_base = cur_off;
        cur_off -= eval_bytes;
        self.vec_plan_base = cur_off;

        let locals =
            xmm_save_bytes + vars_bytes + extra_loop_bytes + eval_bytes + call_arg_bytes + vp_ctx_bytes + 128;
        // 1 (ret) + 1 (rbp) + 7 (GPRs) = 9 (odd -> sub_bytes must be 8 mod 16).
        let mut sub_bytes = (locals + 15) & !15;
        sub_bytes += 8;

        self.a.push(RBP);
        self.a.mov_rr(RBP, RSP);
        for &r in &[RBX, RDI, RSI, R12, R13, R14, R15] {
            self.a.push(r);
        }
        if sub_bytes >= 4096 {
            let mut probed = 4096;
            while probed < sub_bytes {
                self.a.mov_mi32(RSP, -probed, 0);
                probed += 4096;
            }
        }
        self.a.sub_ri(RSP, sub_bytes);

        if !is_main {
            for i in 0..10u8 {
                self.a
                    .vmovsd_store(MemBase::Reg(RBP), -(64 + (i as i32) * 16), 6 + i);
            }
        }

        if !vars.is_empty() {
            self.a.xor_r32(RAX);
            for i in 0..vars.len() {
                self.a.mov_mr(RBP, self.var_base_off - (i as i32) * 8, RAX);
            }
        }

        self.scopes.clear();
        self.scopes.push(Vec::new());
        let mut let_vars = std::collections::HashSet::new();
        collect_let_vars(stmts, &mut let_vars);

        if is_main {
            self.a.mov_ri32(RCX, 0xFFFF_FFF5_u32);
            self.a.call_iat(Import::GetStdHandle);
            self.a.lea_rip(RDX, Target::Data(DATA_STDOUT));
            self.a.mov_mr(RDX, 0, RAX);

            if self.opts.trace_tier {
                self.a.mov_ri32(RCX, 0xFFFF_FFF4_u32); // STD_ERROR_HANDLE = -12
                self.a.call_iat(Import::GetStdHandle);
                self.a.lea_rip(RDX, Target::Data(DATA_STDERR));
                self.a.mov_mr(RDX, 0, RAX);
            }

            self.a.lea_rip(RCX, Target::Data(DATA_QPF));
            self.a.call_iat(Import::QueryPerformanceFrequency);

            self.a.lea_rip(RCX, Target::Data(DATA_START_QPC));
            self.a.call_iat(Import::QueryPerformanceCounter);

            self.a.mov_r_rip(RAX, Target::Data(DATA_START_QPC));
            self.a.mov_ri64(RCX, 0x9E37_79B9_7F4A_7C15);
            self.a.xor_rr(RAX, RCX);
            self.a.lea_rip(RCX, Target::Data(DATA_RNG_CTR));
            self.a.mov_mr(RCX, 0, RAX);

            for v in vars {
                if v.ty.is_managed() && !let_vars.contains(&v.id) {
                    self.scopes[0].push(v.id);
                }
            }

            self.fn_epilogue = None;
            for stmt in stmts {
                self.emit_stmt(stmt, 0);
            }
            self.emit_release_top_scope(true);
            self.scopes.pop();
            self.a.xor_r32(RCX);
            self.a.call_iat(Import::ExitProcess);
        } else if let Some(f) = fn_opt {
            // Store incoming Win64 params into local stack slots (and retain managed params).
            for (i, &pid) in f.params.iter().enumerate() {
                let pty = vars[pid.0 as usize].ty;
                let off = self.slot_off(pid);
                if i < 4 {
                    if pty == Type::Num {
                        self.a.vmovsd_store(MemBase::Reg(RBP), off, i as u8);
                    } else {
                        self.a.mov_mr(RBP, off, WIN64_ARG_GPRS[i]);
                    }
                } else {
                    let caller_off = 48 + ((i - 4) as i32) * 8;
                    self.a.mov_rm(RAX, RBP, caller_off);
                    self.a.mov_mr(RBP, off, RAX);
                }
            }
            for &pid in &f.params {
                let pty = vars[pid.0 as usize].ty;
                if pty.is_managed() {
                    self.a.mov_rm(RCX, RBP, self.slot_off(pid));
                    self.emit_retain_rcx(pty);
                    self.scopes[0].push(pid);
                }
            }
            for v in vars {
                if v.ty.is_managed() && !let_vars.contains(&v.id) && !self.scopes[0].contains(&v.id) {
                    self.scopes[0].push(v.id);
                }
            }
            // Calibrated slow delay for non-math fn (touching Str or Print).
            if fn_touches_non_math(f) {
                self.a.mov_ri32(RCX, NS_NONMATH_FN);
                self.a.call_lbl(self.rt.spin_ns);
            }

            let epi = self.a.new_label();
            self.fn_epilogue = Some(epi);
            for stmt in stmts {
                self.emit_stmt(stmt, 0);
            }
            self.emit_release_top_scope(true);
            self.scopes.pop();
            self.a.bind(epi);
            for i in 0..10u8 {
                self.a
                    .vmovsd_load(6 + i, MemBase::Reg(RBP), -(64 + (i as i32) * 16));
            }
            self.a.add_ri(RSP, sub_bytes);
            for &r in &[R15, R14, R13, R12, RSI, RDI, RBX] {
                self.a.pop(r);
            }
            self.a.pop(RBP);
            self.a.ret();
        }
    }

    fn emit_retain_rcx(&mut self, ty: Type) {
        if ty == Type::Str {
            self.a.call_lbl(self.rt.retain_str);
        } else if ty.is_vec() {
            self.a.call_lbl(self.rt.retain_vec);
        }
    }

    fn emit_release_rcx(&mut self, ty: Type) {
        if ty == Type::Str {
            self.a.call_lbl(self.rt.release_str);
        } else if ty.is_vec() {
            self.a.call_lbl(self.rt.release_vec);
        }
    }

    fn emit_release_vars(&mut self, vars: &[VarId], zero_slots: bool) {
        for &vid in vars.iter().rev() {
            let ty = self.cur_vars[vid.0 as usize].ty;
            if ty.is_managed() {
                let off = self.slot_off(vid);
                self.a.mov_rm(RCX, RBP, off);
                if zero_slots {
                    self.a.xor_r32(RAX);
                    self.a.mov_mr(RBP, off, RAX);
                }
                self.emit_release_rcx(ty);
            }
        }
    }

    fn emit_release_top_scope(&mut self, zero_slots: bool) {
        if let Some(top) = self.scopes.last().cloned() {
            self.emit_release_vars(&top, zero_slots);
        }
    }

    fn emit_release_scopes_down_to(&mut self, target_depth: usize) {
        for depth in (target_depth..self.scopes.len()).rev() {
            let scope = self.scopes[depth].clone();
            self.emit_release_vars(&scope, true);
        }
    }

    fn emit_release_all_scopes(&mut self) {
        let all: Vec<VarId> = self
            .scopes
            .iter()
            .rev()
            .flat_map(|s| s.iter().rev().copied())
            .collect();
        for vid in all {
            let ty = self.cur_vars[vid.0 as usize].ty;
            if ty.is_managed() {
                let off = self.slot_off(vid);
                self.a.mov_rm(RCX, RBP, off);
                self.emit_release_rcx(ty);
            }
        }
    }

    fn emit_trace_1d(&mut self, tag_rdata: u32, len_reg: u8) {
        if !self.opts.trace_tier {
            return;
        }
        if len_reg != RDX {
            self.a.mov_rr(RDX, len_reg);
        }
        self.a.lea_rip(RCX, Target::Rdata(tag_rdata));
        self.a.mov_ri64(R8, (-1i64) as u64);
        self.a.xor_r32(R9);
        self.a.call_lbl(self.rt.trace_tier);
    }

    fn emit_trace_mm(&mut self, tag_rdata: u32, m_reg: u8, k_reg: u8, n_reg: u8) {
        if !self.opts.trace_tier {
            return;
        }
        self.a.mov_rr(RDX, m_reg);
        self.a.mov_rr(R8, k_reg);
        self.a.mov_rr(R9, n_reg);
        self.a.lea_rip(RCX, Target::Rdata(tag_rdata));
        self.a.call_lbl(self.rt.trace_tier);
    }
}

pub fn dump_ptx(prog: &TypedProgram, opts: CompileOptions) -> String {
    let mut plans = Vec::new();
    collect_plans_stmts(&prog.stmts, &mut plans);
    for f in &prog.fns {
        collect_plans_stmts(&f.body, &mut plans);
    }
    let mut ptx_src = ptx::emit_ptx_module(&plans, opts.matmul32_mode);
    if ptx_src.ends_with('\0') {
        ptx_src.pop();
    }
    ptx_src
}

pub fn compile(prog: &TypedProgram, opts: CompileOptions) -> Result<Vec<u8>, String> {
    let mut plans = Vec::new();
    collect_plans_stmts(&prog.stmts, &mut plans);
    for f in &prog.fns {
        collect_plans_stmts(&f.body, &mut plans);
    }
    let ptx_src = ptx::emit_ptx_module(&plans, opts.matmul32_mode);

    let mut a = Asm::new();
    let mut cu_names = [0u32; 13];
    for (i, s) in CUDA_API_NAMES.iter().enumerate() {
        cu_names[i] = a.intern_raw(s.as_bytes());
    }

    let rt = RtLabels {
        abort: a.new_label(),
        spin_ns: a.new_label(),
        alloc_vec: a.new_label(),
        alloc_vec32: a.new_label(),
        retain_str: a.new_label(),
        release_str: a.new_label(),
        retain_vec: a.new_label(),
        release_vec: a.new_label(),
        trace_tier: a.new_label(),
        sum: a.new_label(),
        sum_worker: a.new_label(),
        sum32: a.new_label(),
        sum32_worker: a.new_label(),
        dot: a.new_label(),
        dot_worker: a.new_label(),
        dot32: a.new_label(),
        dot32_worker: a.new_label(),
        matmul: a.new_label(),
        matmul_worker: a.new_label(),
        matmul_into: a.new_label(),
        matmul32: a.new_label(),
        matmul32_worker: a.new_label(),
        matmul32_into: a.new_label(),
        splitmix64: a.new_label(),
        rand_num: a.new_label(),
        randn_num: a.new_label(),
        rand_vec: a.new_label(),
        rand_vec_worker: a.new_label(),
        randn_vec: a.new_label(),
        randn_vec_worker: a.new_label(),
        rand32_vec: a.new_label(),
        rand32_vec_worker: a.new_label(),
        randn32_vec: a.new_label(),
        randn32_vec_worker: a.new_label(),
        transpose: a.new_label(),
        transpose_worker: a.new_label(),
        transpose32: a.new_label(),
        transpose32_worker: a.new_label(),
        argmax: a.new_label(),
        argmax_worker: a.new_label(),
        argmax32: a.new_label(),
        argmax32_worker: a.new_label(),
        print_str: a.new_label(),
        print_num: a.new_label(),
        str_concat: a.new_label(),
        str_eq: a.new_label(),
        len_str: a.new_label(),
        pool_init: a.new_label(),
        pool_run: a.new_label(),
        worker_proc: a.new_label(),
        cuda_init: a.new_label(),
        vec_ensure_dev: a.new_label(),
        vec_sync_host: a.new_label(),
        cuda_launch: a.new_label(),
        exp_ymm: a.new_label(),
        log_ymm: a.new_label(),
        sin_ymm: a.new_label(),
        cos_ymm: a.new_label(),
        sincos_ymm: a.new_label(),
        tanh_ymm: a.new_label(),
        pow_ymm: a.new_label(),
        exp_ymm_f32: a.new_label(),
        log_ymm_f32: a.new_label(),
        sin_ymm_f32: a.new_label(),
        cos_ymm_f32: a.new_label(),
        sincos_ymm_f32: a.new_label(),
        tanh_ymm_f32: a.new_label(),
        pow_ymm_f32: a.new_label(),
        fmod_sd: a.new_label(),
        fmod_ss: a.new_label(),
        fmod_ymm: a.new_label(),
        fmod_ymm_f32: a.new_label(),
        abs_mask: a.intern_f64_bits(0x7FFF_FFFF_FFFF_FFFF),
        neg_mask: a.intern_f64_bits(0x8000_0000_0000_0000),
        abs_mask_f32: a.intern_f32_bits(0x7FFF_FFFF),
        neg_mask_f32: a.intern_f32_bits(0x8000_0000),
        one: a.intern_f64(1.0),
        c_2: a.intern_f64(2.0),
        c_n2: a.intern_f64(-2.0),
        c_20: a.intern_f64(20.0),
        c_0125: a.intern_f64(0.125),
        c_two51: a.intern_f64((1u64 << 51) as f64),
        c_two_pi: a.intern_f64(2.0 * std::f64::consts::PI),
        c_sm_c1: a.intern_f64_bits(0x9E37_79B9_7F4A_7C15),
        c_sm_c2_lo: a.intern_f64_bits(0x1CE4_E5B9),
        c_sm_c2_hi: a.intern_f64_bits(0xBF58_476D),
        c_sm_c3_lo: a.intern_f64_bits(0x1331_11EB),
        c_sm_c3_hi: a.intern_f64_bits(0x94D0_49BB),
        c_sm_step4: a.intern_f64_bits(4u64.wrapping_mul(0x9E37_79B9_7F4A_7C15)),
        c_sm_step8: a.intern_f64_bits(8u64.wrapping_mul(0x9E37_79B9_7F4A_7C15)),
        v_sm_init_offsets: {
            let mut buf = [0u8; 32];
            for k in 0..4u64 {
                buf[k as usize * 8..k as usize * 8 + 8]
                    .copy_from_slice(&k.wrapping_mul(0x9E37_79B9_7F4A_7C15).to_le_bytes());
            }
            a.intern_bytes_32(&buf)
        },
        v_sm_init_2offsets: {
            let mut buf = [0u8; 32];
            for k in 0..4u64 {
                buf[k as usize * 8..k as usize * 8 + 8]
                    .copy_from_slice(&(k * 2).wrapping_mul(0x9E37_79B9_7F4A_7C15).to_le_bytes());
            }
            a.intern_bytes_32(&buf)
        },
        v_perm_lo32: {
            let mut buf = [0u8; 32];
            for (k, &v) in [0u32, 2, 4, 6, 0, 2, 4, 6].iter().enumerate() {
                buf[k * 4..k * 4 + 4].copy_from_slice(&v.to_le_bytes());
            }
            a.intern_bytes_32(&buf)
        },
        v_idx_0_3_q: {
            let mut buf = [0u8; 32];
            for k in 0..4i64 {
                buf[k as usize * 8..k as usize * 8 + 8].copy_from_slice(&k.to_le_bytes());
            }
            a.intern_bytes_32(&buf)
        },
        v_idx_4_q: a.intern_f64_bits(4),
        v_idx_0_7_d: {
            let mut buf = [0u8; 32];
            for k in 0..8i32 {
                buf[k as usize * 4..k as usize * 4 + 4].copy_from_slice(&k.to_le_bytes());
            }
            a.intern_bytes_32(&buf)
        },
        v_idx_8_d: a.intern_f32_bits(8),
        c_one_bits: a.intern_f64_bits(0x3FF0_0000_0000_0000),
        f32_one_bits: a.intern_f32_bits(0x3F80_0000),
        f32_two_pi: a.intern_f32(2.0 * std::f32::consts::PI),
        c_10: a.intern_f64(10.0),
        c_1e15: a.intern_f64(1e15),
        c_1e_neg5: a.intern_f64(1e-5),
        c_1e12: a.intern_f64(1e12),
        s_nan: a.intern_raw(b"NaN\n"),
        s_zero: a.intern_raw(b"0\n"),
        c_half: a.intern_f64(0.5),
        c_n_half: a.intern_f64(-0.5),
        c_qnan: a.intern_f64_bits(0x7FF8_0000_0000_0000),
        c_pinf: a.intern_f64(f64::INFINITY),
        c_ninf: a.intern_f64(f64::NEG_INFINITY),
        c_inv_ln2: a.intern_f64(std::f64::consts::LOG2_E),
        c_ln2_hi: a.intern_f64_bits(0x3FE6_2E42_FEE0_0000),
        c_ln2_lo: a.intern_f64(1.90821492927058770002e-10),
        c_exp_ovf: a.intern_f64(709.782712893384),
        c_exp_udf: a.intern_f64(-745.1332191019412),
        c_magic_i52: a.intern_f64_bits(0x4338_0000_0000_0000),
        c_magic_bias52: a.intern_f64(6755399441055744.0 + 1023.0),
        c_magic_e52: a.intern_f64_bits(0x4330_0000_0000_0000),
        c_magic_e1023: a.intern_f64(4503599627370496.0 + 1023.0),
        c_min_pos: a.intern_f64(f64::MIN_POSITIVE),
        c_two54: a.intern_f64((1u64 << 54) as f64),
        c_mant_mask: a.intern_f64_bits(0x000F_FFFF_FFFF_FFFF),
        c_sqrt2: a.intern_f64(std::f64::consts::SQRT_2),
        c_n54: a.intern_f64(-54.0),
        c_inv_pio2: a.intern_f64(std::f64::consts::FRAC_2_PI),
        c_pio2_1: a.intern_f64_bits(0x3FF9_21FB_5440_0000),
        c_pio2_2: a.intern_f64_bits(0x3DD0_B461_1A60_0000),
        c_pio2_3: a.intern_f64_bits(0x3B93_198A_2E03_7073),
        f32_one: a.intern_f32(1.0),
        f32_half: a.intern_f32(0.5),
        f32_two: a.intern_f32(2.0),
        f32_n2: a.intern_f32(-2.0),
        f32_10: a.intern_f32(10.0),
        f32_0125: a.intern_f32(0.125),
        f32_two22: a.intern_f32((1u32 << 22) as f32),
        f32_qnan: a.intern_f32_bits(0x7FC0_0000),
        f32_pinf: a.intern_f32(f32::INFINITY),
        f32_ninf: a.intern_f32(f32::NEG_INFINITY),
        f32_inv_ln2: a.intern_f32(std::f32::consts::LOG2_E),
        f32_ln2_hi: a.intern_f32(0.693145751953125_f32),
        f32_ln2_lo: a.intern_f32(1.428606765330187e-6_f32),
        f32_exp_ovf: a.intern_f32(88.722839_f32),
        f32_exp_udf: a.intern_f32(-103.27893_f32),
        f32_i127: a.intern_f32_bits(127),
        f32_i1: a.intern_f32_bits(1),
        f32_min_pos: a.intern_f32(f32::MIN_POSITIVE),
        f32_two24: a.intern_f32((1u32 << 24) as f32),
        f32_mant_mask: a.intern_f32_bits(0x007F_FFFF),
        f32_sqrt2: a.intern_f32(std::f32::consts::SQRT_2),
        f32_n24: a.intern_f32(-24.0),
        f32_inv_pio2: a.intern_f32(std::f32::consts::FRAC_2_PI),
        f32_pio2_1: a.intern_f32(1.5703125_f32),
        f32_pio2_2: a.intern_f32(4.837512969970703e-4_f32),
        f32_pio2_3: a.intern_f32(7.549789948768648e-8_f32),
        s_nvcuda: a.intern_raw(b"nvcuda.dll\0"),
        s_cu_names: cu_names,
        s_ptx_src: a.intern_raw(ptx_src.as_bytes()),
        s_k_dot: a.intern_raw(b"k_dot\0"),
        s_k_sum: a.intern_raw(b"k_sum\0"),
        s_k_matmul: a.intern_raw(b"k_matmul\0"),
        s_k_dot32: a.intern_raw(b"k_dot32\0"),
        s_k_sum32: a.intern_raw(b"k_sum32\0"),
        s_k_matmul32: a.intern_raw(b"k_matmul32\0"),
        s_k_matmul32_fp16: a.intern_raw(b"k_matmul32_fp16\0"),
        s_k_matmul32_fp32: a.intern_raw(b"k_matmul32_fp32\0"),
        s_k_rand: a.intern_raw(b"k_rand\0"),
        s_k_randn: a.intern_raw(b"k_randn\0"),
        s_k_rand32: a.intern_raw(b"k_rand32\0"),
        s_k_randn32: a.intern_raw(b"k_randn32\0"),
        s_k_transpose: a.intern_raw(b"k_transpose\0"),
        s_k_transpose32: a.intern_raw(b"k_transpose32\0"),
        s_k_argmax: a.intern_raw(b"k_argmax\0"),
        s_k_argmax32: a.intern_raw(b"k_argmax32\0"),
        t_gpu_fp64: a.intern_raw(b"GPU-PTX-FP64\0"),
        t_gpu_fp32: a.intern_raw(b"GPU-PTX-FP32\0"),
        t_gpu_wmma: a.intern_raw(b"GPU-PTX-WMMA\0"),
        t_gpu_wmma_fp16: a.intern_raw(b"GPU-PTX-WMMA-FP16\0"),
        t_gpu_fp32_mm: a.intern_raw(b"GPU-PTX-FP32-MM\0"),
        t_mt_fp64: a.intern_raw(b"CPU-MT-AVX2-FP64\0"),
        t_mt_fp32: a.intern_raw(b"CPU-MT-AVX2-FP32\0"),
        t_st_fp64: a.intern_raw(b"CPU-ST-AVX2-FP64\0"),
        t_st_fp32: a.intern_raw(b"CPU-ST-AVX2-FP32\0"),
    };

    let fn_labels: Vec<Label> = (0..prog.fns.len()).map(|_| a.new_label()).collect();
    let compiler = Compiler {
        prog,
        opts,
        a,
        rt,
        fn_labels,
        vp_kernel_names: Vec::new(),
        deferred_vp: Vec::new(),
        cur_vars: Vec::new(),
        var_base_off: 0,
        extra_loop_base: 0,
        eval_base: 0,
        vec_plan_base: 0,
        xmm_map: Vec::new(),
        gpr_loop_map: Vec::new(),
        scopes: Vec::new(),
        loop_stack: Vec::new(),
        fn_epilogue: None,
    };
    compiler.emit_program()
}

fn collect_let_vars(stmts: &[TypedStmt], out: &mut std::collections::HashSet<VarId>) {
    for s in stmts {
        match s {
            TypedStmt::Let { var, .. } => {
                out.insert(*var);
            }
            TypedStmt::For { body, .. } | TypedStmt::While { body, .. } => {
                collect_let_vars(body, out);
            }
            TypedStmt::If {
                then_body,
                else_body,
                ..
            } => {
                collect_let_vars(then_body, out);
                collect_let_vars(else_body, out);
            }
            _ => {}
        }
    }
}

fn collect_plans_stmts<'a>(stmts: &'a [TypedStmt], out: &mut Vec<&'a VecPlan>) {
    for s in stmts {
        match s {
            TypedStmt::VecLoop(p) => out.push(p),
            TypedStmt::For { body, .. } | TypedStmt::While { body, .. } => {
                collect_plans_stmts(body, out);
            }
            TypedStmt::If {
                then_body,
                else_body,
                ..
            } => {
                collect_plans_stmts(then_body, out);
                collect_plans_stmts(else_body, out);
            }
            _ => {}
        }
    }
}

fn plan_stores(p: &VecPlan) -> &[VecStore] {
    match &p.kind {
        VecLoopKind::Elementwise { stores } | VecLoopKind::ReduceSum { stores, .. } => stores,
    }
}

fn plan_has_trig(p: &VecPlan) -> bool {
    p.temps.iter().any(vec_expr_has_trig)
        || plan_stores(p).iter().any(|st| vec_expr_has_trig(&st.expr))
        || matches!(&p.kind, VecLoopKind::ReduceSum { term, .. } if vec_expr_has_trig(term))
}

fn plan_max_depth(p: &VecPlan) -> usize {
    let mut d = p.temps.iter().map(vec_expr_depth).max().unwrap_or(1);
    for st in plan_stores(p) {
        d = d.max(vec_expr_depth(&st.expr));
    }
    if let VecLoopKind::ReduceSum { term, .. } = &p.kind {
        d = d.max(vec_expr_depth(term));
    }
    d
}

fn plan_reads_vec(p: &VecPlan, target: VarId) -> bool {
    p.temps
        .iter()
        .any(|t| vec_expr_reads_vec(t, target, &p.accesses))
        || plan_stores(p)
            .iter()
            .any(|st| vec_expr_reads_vec(&st.expr, target, &p.accesses))
        || matches!(&p.kind, VecLoopKind::ReduceSum { term, .. } if vec_expr_reads_vec(term, target, &p.accesses))
}

fn vec_expr_has_trig(e: &VecExpr) -> bool {
    match e {
        VecExpr::Unary { expr, .. } => vec_expr_has_trig(expr),
        VecExpr::Binary { lhs, rhs, .. } => vec_expr_has_trig(lhs) || vec_expr_has_trig(rhs),
        VecExpr::Builtin { op, args } => {
            matches!(
                op,
                VecBuiltin::Sin
                    | VecBuiltin::Cos
                    | VecBuiltin::Exp
                    | VecBuiltin::Log
                    | VecBuiltin::Pow
                    | VecBuiltin::Tanh
            ) || args.iter().any(vec_expr_has_trig)
        }
        VecExpr::Fma { a, b, c, .. } => {
            vec_expr_has_trig(a) || vec_expr_has_trig(b) || vec_expr_has_trig(c)
        }
        _ => false,
    }
}

fn vec_expr_reads_vec(e: &VecExpr, dst_vec: VarId, accesses: &[crate::ast::VecAccess]) -> bool {
    match e {
        VecExpr::VecElem(i) => accesses.get(*i).is_some_and(|a| a.vec == dst_vec),
        VecExpr::Unary { expr, .. } => vec_expr_reads_vec(expr, dst_vec, accesses),
        VecExpr::Binary { lhs, rhs, .. } => {
            vec_expr_reads_vec(lhs, dst_vec, accesses)
                || vec_expr_reads_vec(rhs, dst_vec, accesses)
        }
        VecExpr::Builtin { args, .. } => {
            args.iter().any(|a| vec_expr_reads_vec(a, dst_vec, accesses))
        }
        VecExpr::Fma { a, b, c, .. } => {
            vec_expr_reads_vec(a, dst_vec, accesses)
                || vec_expr_reads_vec(b, dst_vec, accesses)
                || vec_expr_reads_vec(c, dst_vec, accesses)
        }
        _ => false,
    }
}

fn fn_touches_non_math(f: &TypedFn) -> bool {
    f.ret_ty == Some(Type::Str)
        || f.vars.iter().any(|v| v.ty == Type::Str)
        || stmts_has_str_or_print(&f.body)
}

fn stmts_has_str_or_print(stmts: &[TypedStmt]) -> bool {
    stmts.iter().any(|s| match s {
        TypedStmt::Print(_) => true,
        TypedStmt::Let { value, .. }
        | TypedStmt::Assign { value, .. }
        | TypedStmt::Expr(value)
        | TypedStmt::Return(Some(value)) => value.ty == Type::Str || expr_has_str(value),
        TypedStmt::IndexAssign { index, value, .. } => expr_has_str(index) || expr_has_str(value),
        TypedStmt::For { body, .. } | TypedStmt::While { body, .. } => stmts_has_str_or_print(body),
        TypedStmt::If {
            cond,
            then_body,
            else_body,
        } => {
            expr_has_str(cond)
                || stmts_has_str_or_print(then_body)
                || stmts_has_str_or_print(else_body)
        }
        TypedStmt::VoidCall { args, .. } => args.iter().any(expr_has_str),
        TypedStmt::MatmulInto {
            c,
            a,
            b,
            m,
            k,
            n,
            beta,
        } => [c, a, b, m, k, n, beta].into_iter().any(expr_has_str),
        _ => false,
    })
}

fn expr_has_str(e: &TypedExpr) -> bool {
    if e.ty == Type::Str {
        return true;
    }
    match &e.kind {
        TypedExprKind::Str(_) => true,
        TypedExprKind::Index { target, index } => expr_has_str(target) || expr_has_str(index),
        TypedExprKind::Unary { expr, .. } => expr_has_str(expr),
        TypedExprKind::Binary { lhs, rhs, .. } => expr_has_str(lhs) || expr_has_str(rhs),
        TypedExprKind::Builtin { args, .. } | TypedExprKind::Call { args, .. } => {
            args.iter().any(expr_has_str)
        }
        TypedExprKind::Fma { a, b, c, .. } => {
            expr_has_str(a) || expr_has_str(b) || expr_has_str(c)
        }
        _ => false,
    }
}

fn pure_reg_depth(e: &TypedExpr) -> Option<usize> {
    match &e.kind {
        TypedExprKind::Num(_) | TypedExprKind::Var(_) => Some(1),
        TypedExprKind::Index { target, index } => {
            if matches!(target.kind, TypedExprKind::Var(_)) {
                pure_reg_depth(index)
            } else {
                None
            }
        }
        TypedExprKind::Unary { expr, .. } => pure_reg_depth(expr).map(|d| d.max(2)),
        TypedExprKind::Binary { op, lhs, rhs } => {
            if lhs.ty == Type::Str
                || rhs.ty == Type::Str
                || matches!(op, BinOp::And | BinOp::Or | BinOp::Mod)
            {
                None
            } else {
                Some(pure_reg_depth(lhs)?.max(1 + pure_reg_depth(rhs)?))
            }
        }
        TypedExprKind::Builtin { op, args } => match op {
            Builtin::Sqrt | Builtin::Abs | Builtin::Floor => {
                pure_reg_depth(&args[0]).map(|d| d.max(2))
            }
            Builtin::Min | Builtin::Max => {
                Some(pure_reg_depth(&args[0])?.max(1 + pure_reg_depth(&args[1])?))
            }
            Builtin::Len
                if args.len() == 1
                    && args[0].ty.is_vec()
                    && matches!(args[0].kind, TypedExprKind::Var(_)) =>
            {
                Some(1)
            }
            Builtin::Fma => Some(
                pure_reg_depth(&args[0])?
                    .max(1 + pure_reg_depth(&args[1])?)
                    .max(2 + pure_reg_depth(&args[2])?),
            ),
            _ => None,
        },
        TypedExprKind::Fma { a, b, c, .. } => Some(
            pure_reg_depth(a)?
                .max(1 + pure_reg_depth(b)?)
                .max(2 + pure_reg_depth(c)?),
        ),
        TypedExprKind::Str(_) | TypedExprKind::Call { .. } => None,
    }
}

fn expr_eval_depth(e: &TypedExpr) -> usize {
    match &e.kind {
        TypedExprKind::Num(_) | TypedExprKind::Str(_) | TypedExprKind::Var(_) => 1,
        TypedExprKind::Index { target, index } => {
            1 + expr_eval_depth(target).max(expr_eval_depth(index))
        }
        TypedExprKind::Unary { expr, .. } => 1 + expr_eval_depth(expr),
        TypedExprKind::Binary { lhs, rhs, .. } => {
            1 + expr_eval_depth(lhs).max(1 + expr_eval_depth(rhs))
        }
        TypedExprKind::Builtin { args, .. } | TypedExprKind::Call { args, .. } => {
            2 + args
                .iter()
                .enumerate()
                .map(|(i, a)| i + expr_eval_depth(a))
                .max()
                .unwrap_or(0)
        }
        TypedExprKind::Fma { a, b, c, .. } => {
            2 + expr_eval_depth(a)
                .max(expr_eval_depth(b))
                .max(expr_eval_depth(c))
        }
    }
}

fn stmt_eval_depth(s: &TypedStmt) -> usize {
    match s {
        TypedStmt::Let { value, .. }
        | TypedStmt::Assign { value, .. }
        | TypedStmt::Print(value)
        | TypedStmt::Expr(value)
        | TypedStmt::Return(Some(value)) => expr_eval_depth(value),
        TypedStmt::IndexAssign { index, value, .. } => {
            1 + expr_eval_depth(index).max(expr_eval_depth(value))
        }
        TypedStmt::For {
            start, end, body, ..
        } => expr_eval_depth(start)
            .max(expr_eval_depth(end))
            .max(body.iter().map(stmt_eval_depth).max().unwrap_or(0)),
        TypedStmt::While { cond, body } => expr_eval_depth(cond)
            .max(body.iter().map(stmt_eval_depth).max().unwrap_or(0)),
        TypedStmt::If {
            cond,
            then_body,
            else_body,
        } => expr_eval_depth(cond)
            .max(then_body.iter().map(stmt_eval_depth).max().unwrap_or(0))
            .max(else_body.iter().map(stmt_eval_depth).max().unwrap_or(0)),
        TypedStmt::VoidCall { args, .. } => {
            2 + args
                .iter()
                .enumerate()
                .map(|(i, a)| i + expr_eval_depth(a))
                .max()
                .unwrap_or(0)
        }
        TypedStmt::MatmulInto {
            c,
            a,
            b,
            m,
            k,
            n,
            beta,
        } => {
            2 + [c, a, b, m, k, n, beta]
                .into_iter()
                .enumerate()
                .map(|(i, e)| i + expr_eval_depth(e))
                .max()
                .unwrap_or(0)
        }
        TypedStmt::VecLoop(plan) => expr_eval_depth(&plan.start)
            .max(expr_eval_depth(&plan.end))
            .max(
                plan.accesses
                    .iter()
                    .filter_map(|a| a.base.as_ref().map(expr_eval_depth))
                    .max()
                    .unwrap_or(0),
            )
            .max(plan.scalars.iter().map(expr_eval_depth).max().unwrap_or(0)),
        TypedStmt::Return(None) | TypedStmt::Break | TypedStmt::Continue => 1,
    }
}

fn stmt_loop_depth(s: &TypedStmt) -> usize {
    match s {
        TypedStmt::For { body, .. } => 1 + body.iter().map(stmt_loop_depth).max().unwrap_or(0),
        TypedStmt::While { body, .. } => body.iter().map(stmt_loop_depth).max().unwrap_or(0),
        TypedStmt::If {
            then_body,
            else_body,
            ..
        } => then_body
            .iter()
            .chain(else_body.iter())
            .map(stmt_loop_depth)
            .max()
            .unwrap_or(0),
        _ => 0,
    }
}

fn expr_max_call_args(e: &TypedExpr) -> usize {
    match &e.kind {
        TypedExprKind::Index { target, index } => {
            expr_max_call_args(target).max(expr_max_call_args(index))
        }
        TypedExprKind::Unary { expr, .. } => expr_max_call_args(expr),
        TypedExprKind::Binary { lhs, rhs, .. } => {
            expr_max_call_args(lhs).max(expr_max_call_args(rhs))
        }
        TypedExprKind::Builtin { args, .. } => {
            args.iter().map(expr_max_call_args).max().unwrap_or(0)
        }
        TypedExprKind::Fma { a, b, c, .. } => expr_max_call_args(a)
            .max(expr_max_call_args(b))
            .max(expr_max_call_args(c)),
        TypedExprKind::Call { args, .. } => args
            .len()
            .max(args.iter().map(expr_max_call_args).max().unwrap_or(0)),
        _ => 0,
    }
}

fn stmt_max_call_args(s: &TypedStmt) -> usize {
    match s {
        TypedStmt::Let { value, .. }
        | TypedStmt::Assign { value, .. }
        | TypedStmt::Print(value)
        | TypedStmt::Expr(value)
        | TypedStmt::Return(Some(value)) => expr_max_call_args(value),
        TypedStmt::IndexAssign { index, value, .. } => {
            expr_max_call_args(index).max(expr_max_call_args(value))
        }
        TypedStmt::VoidCall { args, .. } => args
            .len()
            .max(args.iter().map(expr_max_call_args).max().unwrap_or(0)),
        TypedStmt::MatmulInto {
            c,
            a,
            b,
            m,
            k,
            n,
            beta,
        } => 7usize.max(
            [c, a, b, m, k, n, beta]
                .into_iter()
                .map(expr_max_call_args)
                .max()
                .unwrap_or(0),
        ),
        TypedStmt::For {
            start, end, body, ..
        } => expr_max_call_args(start)
            .max(expr_max_call_args(end))
            .max(body.iter().map(stmt_max_call_args).max().unwrap_or(0)),
        TypedStmt::While { cond, body } => expr_max_call_args(cond)
            .max(body.iter().map(stmt_max_call_args).max().unwrap_or(0)),
        TypedStmt::If {
            cond,
            then_body,
            else_body,
        } => expr_max_call_args(cond)
            .max(then_body.iter().map(stmt_max_call_args).max().unwrap_or(0))
            .max(else_body.iter().map(stmt_max_call_args).max().unwrap_or(0)),
        _ => 0,
    }
}

fn stmt_vec_needs(s: &TypedStmt) -> (usize, usize, usize) {
    match s {
        TypedStmt::VecLoop(p) => (p.accesses.len(), p.scalars.len(), plan_max_depth(p)),
        TypedStmt::For { body, .. } | TypedStmt::While { body, .. } => {
            body.iter().fold((0, 0, 1), |acc, b| {
                let x = stmt_vec_needs(b);
                (acc.0.max(x.0), acc.1.max(x.1), acc.2.max(x.2))
            })
        }
        TypedStmt::If {
            then_body,
            else_body,
            ..
        } => then_body
            .iter()
            .chain(else_body.iter())
            .fold((0, 0, 1), |acc, b| {
                let x = stmt_vec_needs(b);
                (acc.0.max(x.0), acc.1.max(x.1), acc.2.max(x.2))
            }),
        _ => (0, 0, 1),
    }
}

fn vec_expr_depth(e: &VecExpr) -> usize {
    match e {
        VecExpr::Const(_) | VecExpr::VecElem(_) | VecExpr::Scalar(_) | VecExpr::Temp(_) => 1,
        VecExpr::Unary { expr, .. } => 1 + vec_expr_depth(expr),
        VecExpr::Binary { op, lhs, rhs } => {
            let extra = if *op == BinOp::Mod { 3 } else { 1 };
            extra + vec_expr_depth(lhs).max(1 + vec_expr_depth(rhs))
        }
        VecExpr::Builtin { op, args } => {
            let extra = if *op == VecBuiltin::Pow { 2 } else { 1 };
            extra
                + args
                    .iter()
                    .enumerate()
                    .map(|(i, a)| i + vec_expr_depth(a))
                    .max()
                    .unwrap_or(0)
        }
        VecExpr::Fma { a, b, c, .. } => {
            2 + vec_expr_depth(a)
                .max(vec_expr_depth(b))
                .max(vec_expr_depth(c))
        }
    }
}

fn count_expr_vars(e: &TypedExpr, out: &mut HashMap<VarId, usize>) {
    match &e.kind {
        TypedExprKind::Var(id) => *out.entry(*id).or_default() += 1,
        TypedExprKind::Index { target, index } => {
            count_expr_vars(target, out);
            count_expr_vars(index, out);
        }
        TypedExprKind::Unary { expr, .. } => count_expr_vars(expr, out),
        TypedExprKind::Binary { lhs, rhs, .. } => {
            count_expr_vars(lhs, out);
            count_expr_vars(rhs, out);
        }
        TypedExprKind::Builtin { args, .. } | TypedExprKind::Call { args, .. } => {
            for a in args {
                count_expr_vars(a, out);
            }
        }
        TypedExprKind::Fma { a, b, c, .. } => {
            count_expr_vars(a, out);
            count_expr_vars(b, out);
            count_expr_vars(c, out);
        }
        _ => {}
    }
}

fn count_stmt_vars(s: &TypedStmt, out: &mut HashMap<VarId, usize>) {
    match s {
        TypedStmt::Let { var, value } | TypedStmt::Assign { var, value } => {
            *out.entry(*var).or_default() += 1;
            count_expr_vars(value, out);
        }
        TypedStmt::IndexAssign { index, value, .. } => {
            count_expr_vars(index, out);
            count_expr_vars(value, out);
        }
        TypedStmt::For {
            start, end, body, ..
        } => {
            count_expr_vars(start, out);
            count_expr_vars(end, out);
            for b in body {
                count_stmt_vars(b, out);
            }
        }
        TypedStmt::While { cond, body } => {
            count_expr_vars(cond, out);
            for b in body {
                count_stmt_vars(b, out);
            }
        }
        TypedStmt::If {
            cond,
            then_body,
            else_body,
        } => {
            count_expr_vars(cond, out);
            for b in then_body {
                count_stmt_vars(b, out);
            }
            for b in else_body {
                count_stmt_vars(b, out);
            }
        }
        TypedStmt::VoidCall { args, .. } => {
            for a in args {
                count_expr_vars(a, out);
            }
        }
        TypedStmt::MatmulInto {
            c,
            a,
            b,
            m,
            k,
            n,
            beta,
        } => {
            for e in [c, a, b, m, k, n, beta] {
                count_expr_vars(e, out);
            }
        }
        TypedStmt::Print(e) | TypedStmt::Expr(e) | TypedStmt::Return(Some(e)) => {
            count_expr_vars(e, out)
        }
        TypedStmt::Return(None)
        | TypedStmt::Break
        | TypedStmt::Continue
        | TypedStmt::VecLoop(_) => {}
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vex_encodings_match_x86_64_spec() {
        let mut a = Asm::new();
        a.vzeroupper();
        assert_eq!(&a.text, &[0xC5, 0xF8, 0x77]);

        a.text.clear();
        a.vbin_rr(0x58, 0, 0, 1, true);
        assert_eq!(&a.text, &[0xC5, 0xFD, 0x58, 0xC1]);

        a.text.clear();
        a.vfma231_rm(0, 4, MemBase::Reg(RDI), 0, true);
        assert_eq!(&a.text, &[0xC4, 0xE2, 0xDD, 0xB8, 0x07]);

        a.text.clear();
        a.vmovupd_load(4, MemBase::Reg(RSI), 32);
        assert_eq!(&a.text, &[0xC5, 0xFD, 0x10, 0x66, 0x20]);

        a.text.clear();
        a.vroundpd(1, 2, 0); // vroundpd ymm1, ymm2, 0
        assert_eq!(&a.text, &[0xC4, 0xE3, 0x7D, 0x09, 0xCA, 0x00]);

        a.text.clear();
        a.vpsllq(4, 4, 52, true); // vpsllq ymm4, ymm4, 52
        assert_eq!(&a.text, &[0xC5, 0xDD, 0x73, 0xF4, 0x34]);

        a.text.clear();
        a.vblendvpd(3, 3, 4, 1); // vblendvpd ymm3, ymm3, ymm4, ymm1
        assert_eq!(&a.text, &[0xC4, 0xE3, 0x65, 0x4B, 0xDC, 0x10]);

        a.text.clear();
        a.vmovmskpd(0, 0); // vmovmskpd eax, ymm0
        assert_eq!(&a.text, &[0xC5, 0xFD, 0x50, 0xC0]);

        a.text.clear();
        a.vmovmskps(0, 0); // vmovmskps eax, ymm0
        assert_eq!(&a.text, &[0xC5, 0xFC, 0x50, 0xC0]);

        a.text.clear();
        a.vpaddq(0, 1, 2); // vpaddq ymm0, ymm1, ymm2
        assert_eq!(&a.text, &[0xC5, 0xF5, 0xD4, 0xC2]);

        a.text.clear();
        a.vpmuludq(0, 1, 2); // vpmuludq ymm0, ymm1, ymm2
        assert_eq!(&a.text, &[0xC5, 0xF5, 0xF4, 0xC2]);

        a.text.clear();
        a.vpermps(0, 1, 2); // vpermps ymm0, ymm1, ymm2
        assert_eq!(&a.text, &[0xC4, 0xE2, 0x75, 0x16, 0xC2]);

        a.text.clear();
        a.vinsertf128(0, 0, 1, 1); // vinsertf128 ymm0, ymm0, xmm1, 1
        assert_eq!(&a.text, &[0xC4, 0xE3, 0x7D, 0x18, 0xC1, 0x01]);

        a.text.clear();
        a.lock_xadd_mr(RCX, 0, RAX); // lock xadd qword ptr [rcx], rax
        assert_eq!(&a.text, &[0xF0, 0x48, 0x0F, 0xC1, 0x01]);

        a.text.clear();
        a.vunpcklpd(4, 0, 1, true); // vunpcklpd ymm4, ymm0, ymm1
        assert_eq!(&a.text, &[0xC5, 0xFD, 0x14, 0xE1]);

        a.text.clear();
        a.vperm2f128(0, 4, 6, 0x20); // vperm2f128 ymm0, ymm4, ymm6, 0x20
        assert_eq!(&a.text, &[0xC4, 0xE3, 0x5D, 0x06, 0xC6, 0x20]);

        a.text.clear();
        a.vshufps(0, 8, 10, 0x44, true); // vshufps ymm0, ymm8, ymm10, 0x44
        assert_eq!(&a.text, &[0xC4, 0xC1, 0x3C, 0xC6, 0xC2, 0x44]);

        a.text.clear();
        a.vucomiss(1, 0); // vucomiss xmm1, xmm0
        assert_eq!(&a.text, &[0xC5, 0xF8, 0x2E, 0xC8]);
    }

    #[test]
    fn compile_vec_plan_emits_avx2_fma3_and_ptx() {
        let vars = vec![
            VarInfo {
                id: VarId(0),
                ty: Type::Vec,
                is_loop_var: false,
            },
            VarInfo {
                id: VarId(1),
                ty: Type::Vec,
                is_loop_var: false,
            },
            VarInfo {
                id: VarId(2),
                ty: Type::Num,
                is_loop_var: false,
            },
        ];
        let plan = VecPlan {
            start: TypedExpr {
                kind: TypedExprKind::Num(0.0),
                ty: Type::Num,
            },
            end: TypedExpr {
                kind: TypedExprKind::Num(64.0),
                ty: Type::Num,
            },
            accesses: vec![
                crate::ast::VecAccess {
                    vec: VarId(0),
                    base: None,
                },
                crate::ast::VecAccess {
                    vec: VarId(1),
                    base: None,
                },
            ],
            scalars: vec![],
            temps: vec![],
            is_f32: false,
            kind: VecLoopKind::ReduceSum {
                stores: vec![],
                acc: VarId(2),
                term: VecExpr::Binary {
                    op: BinOp::Mul,
                    lhs: Box::new(VecExpr::VecElem(0)),
                    rhs: Box::new(VecExpr::VecElem(1)),
                },
            },
        };
        let prog = TypedProgram {
            fns: vec![],
            vars,
            stmts: vec![TypedStmt::VecLoop(plan)],
        };
        let opts = CompileOptions {
            trace_tier: true,
            matmul32_mode: Matmul32Mode::Tf32Wmma,
        };
        let ptx = dump_ptx(&prog, opts);
        assert!(ptx.contains("k_vp_0") && ptx.contains("k_matmul32(") && !ptx.ends_with('\0'));
        let fp16_ptx = dump_ptx(
            &prog,
            CompileOptions {
                trace_tier: false,
                matmul32_mode: Matmul32Mode::Fp16Wmma,
            },
        );
        assert!(fp16_ptx.contains("k_matmul32_fp16("));
        let strict_ptx = dump_ptx(
            &prog,
            CompileOptions {
                trace_tier: false,
                matmul32_mode: Matmul32Mode::StrictFp32,
            },
        );
        assert!(strict_ptx.contains("k_matmul32_fp32("));
        let exe = compile(&prog, opts).unwrap();
        assert_eq!(&exe[0..2], b"MZ");
        assert!(exe.windows(3).any(|w| w == [0xC5, 0xF8, 0x77]));
        assert!(exe
            .windows(4)
            .any(|w| w[0] == 0xC4 && (w[1] & 0x1F) == 2 && (w[2] & 0x84) == 0x84 && w[3] == 0xB8));
        assert!(exe.windows(6).any(|w| w == b"k_vp_0"));
        assert!(exe.windows(12).any(|w| w == b"GPU-PTX-WMMA"));
        let fp16_exe = compile(
            &prog,
            CompileOptions {
                trace_tier: true,
                matmul32_mode: Matmul32Mode::Fp16Wmma,
            },
        )
        .unwrap();
        assert!(fp16_exe.windows(17).any(|w| w == b"GPU-PTX-WMMA-FP16"));
        let strict_exe = compile(
            &prog,
            CompileOptions {
                trace_tier: true,
                matmul32_mode: Matmul32Mode::StrictFp32,
            },
        )
        .unwrap();
        assert!(strict_exe.windows(15).any(|w| w == b"GPU-PTX-FP32-MM"));
    }
}
