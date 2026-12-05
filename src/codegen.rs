//! Native Windows x86-64 + AVX2 + FMA3 + Multi-Thread + CUDA (`nvcuda.dll`) code generator.

use std::collections::HashMap;

use crate::ast::{
    BinOp, Builtin, CompileOptions, FmaOp, FnId, Type, TypedExpr, TypedExprKind, TypedFn,
    TypedProgram, TypedStmt, UnOp, VarId, VarInfo, VecAccess, VecBuiltin, VecExpr, VecLoopKind,
    VecPlan,
};
use crate::pe::{self, Import};
use crate::ptx;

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
const DATA_CUDA_VP_BASE: u32 = 520;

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

#[derive(Clone, Copy)]
enum Cc {
    B = 0x2,
    Ae = 0x3,
    E = 0x4,
    Ne = 0x5,
    Be = 0x6,
    A = 0x7,
    S = 0x8,
    Ns = 0x9,
    P = 0xA,
    Np = 0xB,
    L = 0xC,
    Ge = 0xD,
    Le = 0xE,
    G = 0xF,
}

#[derive(Clone, Copy)]
enum Target {
    Rdata(u32),
    Data(u32),
    Iat(Import),
}

#[derive(Clone, Copy)]
struct Label(usize);

#[derive(Clone, Copy)]
enum MemBase {
    Reg(u8),
    Sib { base: u8, idx: u8, scale: u8 },
}

struct Asm {
    text: Vec<u8>,
    rdata: Vec<u8>,
    consts: HashMap<u64, u32>,
    consts32: HashMap<u32, u32>,
    strings: HashMap<String, u32>,
    patches: Vec<(usize, usize, Target)>,
    labels: Vec<Option<usize>>,
    fixups: Vec<(usize, usize, usize)>,
}

impl Asm {
    fn new() -> Self {
        Self {
            text: Vec::with_capacity(8192),
            rdata: Vec::with_capacity(4096),
            consts: HashMap::new(),
            consts32: HashMap::new(),
            strings: HashMap::new(),
            patches: Vec::new(),
            labels: Vec::new(),
            fixups: Vec::new(),
        }
    }

    fn new_label(&mut self) -> Label {
        let id = self.labels.len();
        self.labels.push(None);
        Label(id)
    }

    fn bind(&mut self, lbl: Label) {
        self.labels[lbl.0] = Some(self.text.len());
    }

    fn intern_f64_bits(&mut self, bits: u64) -> u32 {
        if let Some(&off) = self.consts.get(&bits) {
            return off;
        }
        while self.rdata.len() & 7 != 0 {
            self.rdata.push(0);
        }
        let off = self.rdata.len() as u32;
        self.rdata.extend_from_slice(&bits.to_le_bytes());
        self.consts.insert(bits, off);
        off
    }

    fn intern_f64(&mut self, v: f64) -> u32 {
        self.intern_f64_bits(v.to_bits())
    }

    fn intern_f32_bits(&mut self, bits: u32) -> u32 {
        if let Some(&off) = self.consts32.get(&bits) {
            return off;
        }
        while self.rdata.len() & 3 != 0 {
            self.rdata.push(0);
        }
        let off = self.rdata.len() as u32;
        self.rdata.extend_from_slice(&bits.to_le_bytes());
        self.consts32.insert(bits, off);
        off
    }

    fn intern_f32(&mut self, v: f32) -> u32 {
        self.intern_f32_bits(v.to_bits())
    }

    fn intern_str(&mut self, s: &str) -> u32 {
        if let Some(&off) = self.strings.get(s) {
            return off;
        }
        while self.rdata.len() & 7 != 0 {
            self.rdata.push(0);
        }
        let off = self.rdata.len() as u32;
        self.rdata
            .extend_from_slice(&(s.len() as u64).to_le_bytes());
        self.rdata.extend_from_slice(&(-1i64).to_le_bytes()); // immortal rc = -1
        self.rdata.extend_from_slice(s.as_bytes());
        self.strings.insert(s.to_owned(), off);
        off
    }

    fn intern_raw(&mut self, bytes: &[u8]) -> u32 {
        let off = self.rdata.len() as u32;
        self.rdata.extend_from_slice(bytes);
        off
    }

    fn emit_rex(&mut self, w: bool, r: u8, x: u8, b: u8) {
        let byte = 0x40
            | ((w as u8) << 3)
            | (((r >> 3) & 1) << 2)
            | (((x >> 3) & 1) << 1)
            | ((b >> 3) & 1);
        if byte != 0x40 {
            self.text.push(byte);
        }
    }

    fn emit_modrm_mem(&mut self, reg: u8, mem: MemBase, disp: i32) {
        let (base, idx_opt) = match mem {
            MemBase::Reg(b) => (b, None),
            MemBase::Sib { base, idx, .. } => (base, Some(idx)),
        };
        let mod_bits = if disp == 0 && (base & 7) != 5 {
            0b00
        } else if (-128..=127).contains(&disp) {
            0b01
        } else {
            0b10
        };
        let rm = if idx_opt.is_some() || (base & 7) == 4 {
            4
        } else {
            base & 7
        };
        self.text
            .push((mod_bits << 6) | ((reg & 7) << 3) | (rm & 7));
        if let MemBase::Sib { base, idx, scale } = mem {
            self.text
                .push(((scale & 3) << 6) | ((idx & 7) << 3) | (base & 7));
        } else if (base & 7) == 4 {
            self.text.push(0x24);
        }
        match mod_bits {
            0b01 => self.text.push(disp as i8 as u8),
            0b10 => self.text.extend_from_slice(&disp.to_le_bytes()),
            _ => {}
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_vex(
        &mut self,
        map: u8,
        w: bool,
        l: bool,
        pp: u8,
        reg: u8,
        vvvv: u8,
        x: u8,
        b: u8,
    ) {
        let r_inv = (!(reg >> 3)) & 1;
        let x_inv = (!(x >> 3)) & 1;
        let b_inv = (!(b >> 3)) & 1;
        let v_inv = (!vvvv) & 0x0F;
        if map == 1 && !w && x_inv == 1 && b_inv == 1 {
            self.text.push(0xC5);
            self.text
                .push((r_inv << 7) | (v_inv << 3) | ((l as u8) << 2) | (pp & 3));
        } else {
            self.text.push(0xC4);
            self.text
                .push((r_inv << 7) | (x_inv << 6) | (b_inv << 5) | (map & 0x1F));
            self.text.push(
                ((w as u8) << 7) | (v_inv << 3) | ((l as u8) << 2) | (pp & 3),
            );
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn vex_rr(&mut self, map: u8, w: bool, l: bool, pp: u8, op: u8, reg: u8, vvvv: u8, rm: u8) {
        self.emit_vex(map, w, l, pp, reg, vvvv, 0, rm);
        self.text.push(op);
        self.text.push(0xC0 | ((reg & 7) << 3) | (rm & 7));
    }

    #[allow(clippy::too_many_arguments)]
    fn vex_rm(
        &mut self,
        map: u8,
        w: bool,
        l: bool,
        pp: u8,
        op: u8,
        reg: u8,
        vvvv: u8,
        mem: MemBase,
        disp: i32,
    ) {
        let (base, idx) = match mem {
            MemBase::Reg(b) => (b, 0),
            MemBase::Sib { base, idx, .. } => (base, idx),
        };
        self.emit_vex(map, w, l, pp, reg, vvvv, idx, base);
        self.text.push(op);
        self.emit_modrm_mem(reg, mem, disp);
    }

    #[allow(clippy::too_many_arguments)]
    fn vex_rip(&mut self, map: u8, w: bool, l: bool, pp: u8, op: u8, reg: u8, vvvv: u8, tgt: Target) {
        self.emit_vex(map, w, l, pp, reg, vvvv, 0, 0);
        self.text.push(op);
        self.text.push(((reg & 7) << 3) | 5);
        let disp_off = self.text.len();
        self.text.extend_from_slice(&0i32.to_le_bytes());
        self.patches.push((disp_off, self.text.len(), tgt));
    }

    // --- Basic x86-64 instructions ---
    fn push(&mut self, r: u8) {
        self.emit_rex(false, 0, 0, r);
        self.text.push(0x50 + (r & 7));
    }
    fn pop(&mut self, r: u8) {
        self.emit_rex(false, 0, 0, r);
        self.text.push(0x58 + (r & 7));
    }
    fn ret(&mut self) {
        self.text.push(0xC3);
    }
    fn pause(&mut self) {
        self.text.extend_from_slice(&[0xF3, 0x90]);
    }
    fn mov_rr(&mut self, dst: u8, src: u8) {
        self.emit_rex(true, src, 0, dst);
        self.text.push(0x89);
        self.text.push(0xC0 | ((src & 7) << 3) | (dst & 7));
    }
    fn mov_ri64(&mut self, dst: u8, imm: u64) {
        self.emit_rex(true, 0, 0, dst);
        self.text.push(0xB8 + (dst & 7));
        self.text.extend_from_slice(&imm.to_le_bytes());
    }
    fn mov_ri32(&mut self, dst: u8, imm: u32) {
        self.emit_rex(false, 0, 0, dst);
        self.text.push(0xB8 + (dst & 7));
        self.text.extend_from_slice(&imm.to_le_bytes());
    }
    fn mov_rm(&mut self, dst: u8, base: u8, disp: i32) {
        self.emit_rex(true, dst, 0, base);
        self.text.push(0x8B);
        self.emit_modrm_mem(dst, MemBase::Reg(base), disp);
    }
    fn mov_rm32(&mut self, dst: u8, base: u8, disp: i32) {
        self.emit_rex(false, dst, 0, base);
        self.text.push(0x8B);
        self.emit_modrm_mem(dst, MemBase::Reg(base), disp);
    }
    fn mov_mr(&mut self, base: u8, disp: i32, src: u8) {
        self.emit_rex(true, src, 0, base);
        self.text.push(0x89);
        self.emit_modrm_mem(src, MemBase::Reg(base), disp);
    }
    fn mov_sib_mr(&mut self, base: u8, idx: u8, scale: u8, disp: i32, src: u8) {
        self.emit_rex(true, src, idx, base);
        self.text.push(0x89);
        self.emit_modrm_mem(src, MemBase::Sib { base, idx, scale }, disp);
    }
    fn mov_sib_rm(&mut self, dst: u8, base: u8, idx: u8, scale: u8, disp: i32) {
        self.emit_rex(true, dst, idx, base);
        self.text.push(0x8B);
        self.emit_modrm_mem(dst, MemBase::Sib { base, idx, scale }, disp);
    }
    fn mov_mi32(&mut self, base: u8, disp: i32, imm: i32) {
        self.emit_rex(true, 0, 0, base);
        self.text.push(0xC7);
        self.emit_modrm_mem(0, MemBase::Reg(base), disp);
        self.text.extend_from_slice(&imm.to_le_bytes());
    }
    fn mov_mb_i8(&mut self, base: u8, disp: i32, imm: u8) {
        self.emit_rex(false, 0, 0, base);
        self.text.push(0xC6);
        self.emit_modrm_mem(0, MemBase::Reg(base), disp);
        self.text.push(imm);
    }
    fn mov_mb_reg8(&mut self, base: u8, disp: i32, src: u8) {
        if src >= 4 || base >= 8 {
            self.text
                .push(0x40 | (((src >> 3) & 1) << 2) | ((base >> 3) & 1));
        }
        self.text.push(0x88);
        self.emit_modrm_mem(src, MemBase::Reg(base), disp);
    }
    fn movzx_r64_mb(&mut self, dst: u8, mem: MemBase, disp: i32) {
        let (base, idx) = match mem {
            MemBase::Reg(b) => (b, 0),
            MemBase::Sib { base, idx, .. } => (base, idx),
        };
        self.emit_rex(true, dst, idx, base);
        self.text.extend_from_slice(&[0x0F, 0xB6]);
        self.emit_modrm_mem(dst, mem, disp);
    }
    fn lea_rm(&mut self, dst: u8, base: u8, disp: i32) {
        self.emit_rex(true, dst, 0, base);
        self.text.push(0x8D);
        self.emit_modrm_mem(dst, MemBase::Reg(base), disp);
    }
    fn lea_rip(&mut self, dst: u8, tgt: Target) {
        self.emit_rex(true, dst, 0, 0);
        self.text.push(0x8D);
        self.text.push(((dst & 7) << 3) | 5);
        let disp_off = self.text.len();
        self.text.extend_from_slice(&0i32.to_le_bytes());
        self.patches.push((disp_off, self.text.len(), tgt));
    }
    fn lea_lbl(&mut self, dst: u8, lbl: Label) {
        self.emit_rex(true, dst, 0, 0);
        self.text.push(0x8D);
        self.text.push(((dst & 7) << 3) | 5);
        let disp_off = self.text.len();
        self.text.extend_from_slice(&0i32.to_le_bytes());
        self.fixups.push((disp_off, self.text.len(), lbl.0));
    }
    fn mov_r_rip(&mut self, dst: u8, tgt: Target) {
        self.emit_rex(true, dst, 0, 0);
        self.text.push(0x8B);
        self.text.push(((dst & 7) << 3) | 5);
        let disp_off = self.text.len();
        self.text.extend_from_slice(&0i32.to_le_bytes());
        self.patches.push((disp_off, self.text.len(), tgt));
    }
    fn alu_ri32(&mut self, subop: u8, dst: u8, imm: i32) {
        self.emit_rex(true, 0, 0, dst);
        if (-128..=127).contains(&imm) {
            self.text.push(0x83);
            self.text.push(0xC0 | ((subop & 7) << 3) | (dst & 7));
            self.text.push(imm as i8 as u8);
        } else {
            self.text.push(0x81);
            self.text.push(0xC0 | ((subop & 7) << 3) | (dst & 7));
            self.text.extend_from_slice(&imm.to_le_bytes());
        }
    }
    fn add_ri(&mut self, dst: u8, imm: i32) {
        self.alu_ri32(0, dst, imm);
    }
    fn sub_ri(&mut self, dst: u8, imm: i32) {
        self.alu_ri32(5, dst, imm);
    }
    fn and_ri(&mut self, dst: u8, imm: i32) {
        self.alu_ri32(4, dst, imm);
    }
    fn cmp_ri(&mut self, dst: u8, imm: i32) {
        self.alu_ri32(7, dst, imm);
    }
    fn shl_ri(&mut self, dst: u8, imm: u8) {
        self.emit_rex(true, 0, 0, dst);
        self.text.extend_from_slice(&[0xC1, 0xE0 | (dst & 7), imm]);
    }
    fn add_rr(&mut self, dst: u8, src: u8) {
        self.emit_rex(true, src, 0, dst);
        self.text.push(0x01);
        self.text.push(0xC0 | ((src & 7) << 3) | (dst & 7));
    }
    fn sub_rr(&mut self, dst: u8, src: u8) {
        self.emit_rex(true, src, 0, dst);
        self.text.push(0x29);
        self.text.push(0xC0 | ((src & 7) << 3) | (dst & 7));
    }
    fn cmp_rr(&mut self, lhs: u8, rhs: u8) {
        self.emit_rex(true, rhs, 0, lhs);
        self.text.push(0x39);
        self.text.push(0xC0 | ((rhs & 7) << 3) | (lhs & 7));
    }
    fn cmp_rm(&mut self, lhs: u8, base: u8, disp: i32) {
        self.emit_rex(true, lhs, 0, base);
        self.text.push(0x3B);
        self.emit_modrm_mem(lhs, MemBase::Reg(base), disp);
    }
    fn cmp_mi32(&mut self, base: u8, disp: i32, imm: i32) {
        self.emit_rex(true, 0, 0, base);
        if (-128..=127).contains(&imm) {
            self.text.push(0x83);
            self.emit_modrm_mem(7, MemBase::Reg(base), disp);
            self.text.push(imm as i8 as u8);
        } else {
            self.text.push(0x81);
            self.emit_modrm_mem(7, MemBase::Reg(base), disp);
            self.text.extend_from_slice(&imm.to_le_bytes());
        }
    }
    fn add_mi(&mut self, base: u8, disp: i32, imm: i32) {
        self.emit_rex(true, 0, 0, base);
        if (-128..=127).contains(&imm) {
            self.text.push(0x83);
            self.emit_modrm_mem(0, MemBase::Reg(base), disp);
            self.text.push(imm as i8 as u8);
        } else {
            self.text.push(0x81);
            self.emit_modrm_mem(0, MemBase::Reg(base), disp);
            self.text.extend_from_slice(&imm.to_le_bytes());
        }
    }
    fn and_rr(&mut self, dst: u8, src: u8) {
        self.emit_rex(true, src, 0, dst);
        self.text.push(0x21);
        self.text.push(0xC0 | ((src & 7) << 3) | (dst & 7));
    }
    fn test_rr(&mut self, a: u8, b: u8) {
        self.emit_rex(true, b, 0, a);
        self.text.push(0x85);
        self.text.push(0xC0 | ((b & 7) << 3) | (a & 7));
    }
    fn test_r32(&mut self, a: u8, b: u8) {
        self.emit_rex(false, b, 0, a);
        self.text.push(0x85);
        self.text.push(0xC0 | ((b & 7) << 3) | (a & 7));
    }
    fn xor_r32(&mut self, r: u8) {
        self.emit_rex(false, r, 0, r);
        self.text.push(0x31);
        self.text.push(0xC0 | ((r & 7) << 3) | (r & 7));
    }
    fn inc_r(&mut self, r: u8) {
        self.emit_rex(true, 0, 0, r);
        self.text.push(0xFF);
        self.text.push(0xC0 | (r & 7));
    }
    fn dec_r(&mut self, r: u8) {
        self.emit_rex(true, 0, 0, r);
        self.text.push(0xFF);
        self.text.push(0xC8 | (r & 7));
    }
    fn inc_m(&mut self, base: u8, disp: i32) {
        self.emit_rex(true, 0, 0, base);
        self.text.push(0xFF);
        self.emit_modrm_mem(0, MemBase::Reg(base), disp);
    }
    fn dec_m(&mut self, base: u8, disp: i32) {
        self.emit_rex(true, 0, 0, base);
        self.text.push(0xFF);
        self.emit_modrm_mem(1, MemBase::Reg(base), disp);
    }
    fn shl_r_cl(&mut self, r: u8) {
        self.emit_rex(true, 0, 0, r);
        self.text.push(0xD3);
        self.text.push(0xE0 | (r & 7));
    }
    fn neg_r32(&mut self, r: u8) {
        self.emit_rex(false, 0, 0, r);
        self.text.push(0xF7);
        self.text.push(0xD8 | (r & 7));
    }
    fn imul_rr(&mut self, dst: u8, src: u8) {
        self.emit_rex(true, dst, 0, src);
        self.text
            .extend_from_slice(&[0x0F, 0xAF, 0xC0 | ((dst & 7) << 3) | (src & 7)]);
    }
    fn mul_r(&mut self, r: u8) {
        self.emit_rex(true, 0, 0, r);
        self.text.push(0xF7);
        self.text.push(0xE0 | (r & 7));
    }
    fn div_r(&mut self, r: u8) {
        self.emit_rex(true, 0, 0, r);
        self.text.push(0xF7);
        self.text.push(0xF0 | (r & 7));
    }
    fn setcc(&mut self, cc: Cc, r8: u8) {
        self.text
            .extend_from_slice(&[0x0F, 0x90 + (cc as u8), 0xC0 | (r8 & 7)]);
    }
    fn and_r8(&mut self, dst: u8, src: u8) {
        self.text
            .extend_from_slice(&[0x20, 0xC0 | ((src & 7) << 3) | (dst & 7)]);
    }
    fn or_r8(&mut self, dst: u8, src: u8) {
        self.text
            .extend_from_slice(&[0x08, 0xC0 | ((src & 7) << 3) | (dst & 7)]);
    }
    fn movzx_r32_r8(&mut self, dst: u8, src: u8) {
        self.emit_rex(false, dst, 0, src);
        self.text
            .extend_from_slice(&[0x0F, 0xB6, 0xC0 | ((dst & 7) << 3) | (src & 7)]);
    }

    fn jmp(&mut self, lbl: Label) {
        self.text.push(0xE9);
        let disp_off = self.text.len();
        self.text.extend_from_slice(&0i32.to_le_bytes());
        self.fixups.push((disp_off, self.text.len(), lbl.0));
    }
    fn jcc(&mut self, cc: Cc, lbl: Label) {
        self.text.push(0x0F);
        self.text.push(0x80 + (cc as u8));
        let disp_off = self.text.len();
        self.text.extend_from_slice(&0i32.to_le_bytes());
        self.fixups.push((disp_off, self.text.len(), lbl.0));
    }
    fn jo(&mut self, lbl: Label) {
        self.text.extend_from_slice(&[0x0F, 0x80]);
        let disp_off = self.text.len();
        self.text.extend_from_slice(&0i32.to_le_bytes());
        self.fixups.push((disp_off, self.text.len(), lbl.0));
    }
    fn call_lbl(&mut self, lbl: Label) {
        self.text.push(0xE8);
        let disp_off = self.text.len();
        self.text.extend_from_slice(&0i32.to_le_bytes());
        self.fixups.push((disp_off, self.text.len(), lbl.0));
    }
    fn call_r(&mut self, r: u8) {
        self.emit_rex(false, 0, 0, r);
        self.text.extend_from_slice(&[0xFF, 0xD0 | (r & 7)]);
    }
    fn call_iat(&mut self, imp: Import) {
        self.vzeroupper();
        self.text.extend_from_slice(&[0xFF, 0x15]);
        let disp_off = self.text.len();
        self.text.extend_from_slice(&0i32.to_le_bytes());
        self.patches
            .push((disp_off, self.text.len(), Target::Iat(imp)));
    }

    // --- AVX / AVX2 / FMA3 instructions ---
    fn vzeroupper(&mut self) {
        self.text.extend_from_slice(&[0xC5, 0xF8, 0x77]);
    }
    fn vmovapd_rr(&mut self, dst: u8, src: u8, l: bool) {
        self.vex_rr(1, false, l, 1, 0x28, dst, 0, src);
    }
    fn vxorpd_rr(&mut self, dst: u8, a: u8, b: u8, l: bool) {
        self.vex_rr(1, false, l, 1, 0x57, dst, a, b);
    }
    fn vandpd_rr(&mut self, dst: u8, a: u8, b: u8, l: bool) {
        self.vex_rr(1, false, l, 1, 0x54, dst, a, b);
    }
    fn vpand(&mut self, dst: u8, a: u8, b: u8, l: bool) {
        self.vex_rr(1, false, l, 1, 0xDB, dst, a, b);
    }
    fn vpor(&mut self, dst: u8, a: u8, b: u8, l: bool) {
        self.vex_rr(1, false, l, 1, 0xEB, dst, a, b);
    }
    fn vpsllq(&mut self, dst: u8, src: u8, imm: u8, l: bool) {
        self.vex_rr(1, false, l, 1, 0x73, 6, dst, src);
        self.text.push(imm);
    }
    fn vpsrlq(&mut self, dst: u8, src: u8, imm: u8, l: bool) {
        self.vex_rr(1, false, l, 1, 0x73, 2, dst, src);
        self.text.push(imm);
    }
    fn vroundpd(&mut self, dst: u8, src: u8, imm: u8) {
        self.vex_rr(3, false, true, 1, 0x09, dst, 0, src);
        self.text.push(imm);
    }
    fn vcmppd(&mut self, dst: u8, a: u8, b: u8, imm: u8) {
        self.vex_rr(1, false, true, 1, 0xC2, dst, a, b);
        self.text.push(imm);
    }
    fn vblendvpd(&mut self, dst: u8, a: u8, b: u8, mask: u8) {
        self.vex_rr(3, false, true, 1, 0x4B, dst, a, b);
        self.text.push(mask << 4);
    }
    fn vmovsd_load(&mut self, dst: u8, mem: MemBase, disp: i32) {
        self.vex_rm(1, false, false, 3, 0x10, dst, 0, mem, disp);
    }
    fn vmovsd_store(&mut self, mem: MemBase, disp: i32, src: u8) {
        self.vex_rm(1, false, false, 3, 0x11, src, 0, mem, disp);
    }
    fn vmovsd_rip(&mut self, dst: u8, tgt: Target) {
        self.vex_rip(1, false, false, 3, 0x10, dst, 0, tgt);
    }
    fn vmovupd_load(&mut self, dst: u8, mem: MemBase, disp: i32) {
        self.vex_rm(1, false, true, 1, 0x10, dst, 0, mem, disp);
    }
    fn vmovupd_store(&mut self, mem: MemBase, disp: i32, src: u8) {
        self.vex_rm(1, false, true, 1, 0x11, src, 0, mem, disp);
    }
    fn vbroadcastsd_m(&mut self, dst: u8, base: u8, disp: i32) {
        self.vex_rm(2, false, true, 1, 0x19, dst, 0, MemBase::Reg(base), disp);
    }
    fn vbroadcastsd_rip(&mut self, dst: u8, tgt: Target) {
        self.vex_rip(2, false, true, 1, 0x19, dst, 0, tgt);
    }
    fn vmovq_r_x(&mut self, dst: u8, src: u8) {
        self.vex_rr(1, true, false, 1, 0x7E, src, 0, dst);
    }
    fn vmovq_x_r(&mut self, dst: u8, src: u8) {
        self.vex_rr(1, true, false, 1, 0x6E, dst, 0, src);
    }
    fn vcvtsi2sd(&mut self, dst: u8, src_gpr: u8) {
        self.vex_rr(1, true, false, 3, 0x2A, dst, dst, src_gpr);
    }
    fn vcvttsd2si(&mut self, dst_gpr: u8, src: u8) {
        self.vex_rr(1, true, false, 3, 0x2C, dst_gpr, 0, src);
    }
    fn vcvtsd2si(&mut self, dst_gpr: u8, src: u8) {
        self.vex_rr(1, true, false, 3, 0x2D, dst_gpr, 0, src);
    }
    fn vucomisd(&mut self, a: u8, b: u8) {
        self.vex_rr(1, false, false, 1, 0x2E, a, 0, b);
    }
    fn vucomisd_rip(&mut self, a: u8, tgt: Target) {
        self.vex_rip(1, false, false, 1, 0x2E, a, 0, tgt);
    }
    fn vsqrt(&mut self, dst: u8, src: u8, l: bool) {
        let pp = if l { 1 } else { 3 };
        let vvvv = if l { 0 } else { dst };
        self.vex_rr(1, false, l, pp, 0x51, dst, vvvv, src);
    }
    fn vbin_rr(&mut self, op: u8, dst: u8, a: u8, b: u8, l: bool) {
        let pp = if l { 1 } else { 3 };
        self.vex_rr(1, false, l, pp, op, dst, a, b);
    }
    fn vbin_rm(&mut self, op: u8, dst: u8, a: u8, mem: MemBase, disp: i32, l: bool) {
        let pp = if l { 1 } else { 3 };
        self.vex_rm(1, false, l, pp, op, dst, a, mem, disp);
    }
    fn vfma213_rr(&mut self, op: FmaOp, a: u8, b: u8, c: u8, l: bool) {
        let opcode = match (op, l) {
            (FmaOp::Fmadd, true) => 0xA8,
            (FmaOp::Fmadd, false) => 0xA9,
            (FmaOp::Fmsub, true) => 0xAA,
            (FmaOp::Fmsub, false) => 0xAB,
        };
        self.vex_rr(2, true, l, 1, opcode, a, b, c);
    }
    fn vfnmadd213_rr(&mut self, a: u8, b: u8, c: u8, l: bool) {
        let opcode = if l { 0xAC } else { 0xAD };
        self.vex_rr(2, true, l, 1, opcode, a, b, c);
    }
    fn vfnmadd231_rr(&mut self, dst: u8, a: u8, b: u8, l: bool) {
        let opcode = if l { 0xBC } else { 0xBD };
        self.vex_rr(2, true, l, 1, opcode, dst, a, b);
    }
    fn vfma231_rm(&mut self, dst: u8, a: u8, mem: MemBase, disp: i32, l: bool) {
        let opcode = if l { 0xB8 } else { 0xB9 };
        self.vex_rm(2, true, l, 1, opcode, dst, a, mem, disp);
    }
    fn vfma231_rr(&mut self, dst: u8, a: u8, b: u8, l: bool) {
        let opcode = if l { 0xB8 } else { 0xB9 };
        self.vex_rr(2, true, l, 1, opcode, dst, a, b);
    }
    fn vextractf128(&mut self, dst_xmm: u8, src_ymm: u8, imm: u8) {
        self.vex_rr(3, false, true, 1, 0x19, src_ymm, 0, dst_xmm);
        self.text.push(imm);
    }
    fn vunpckhpd(&mut self, dst: u8, a: u8, b: u8) {
        self.vex_rr(1, false, false, 1, 0x15, dst, a, b);
    }

    fn hsum_ymm0_to_3(&mut self) {
        self.vbin_rr(0x58, 0, 0, 1, true);
        self.vbin_rr(0x58, 2, 2, 3, true);
        self.vbin_rr(0x58, 0, 0, 2, true);
        self.vextractf128(1, 0, 1);
        self.vex_rr(1, false, false, 1, 0x58, 0, 0, 1);
        self.vunpckhpd(1, 0, 0);
        self.vbin_rr(0x58, 0, 0, 1, false);
    }

    // --- FP32 (AVX2 + FMA3) instructions ---
    fn vmovss_load(&mut self, dst: u8, mem: MemBase, disp: i32) {
        self.vex_rm(1, false, false, 2, 0x10, dst, 0, mem, disp);
    }
    fn vmovss_store(&mut self, mem: MemBase, disp: i32, src: u8) {
        self.vex_rm(1, false, false, 2, 0x11, src, 0, mem, disp);
    }
    fn vmovss_rip(&mut self, dst: u8, tgt: Target) {
        self.vex_rip(1, false, false, 2, 0x10, dst, 0, tgt);
    }
    fn vmovups_load(&mut self, dst: u8, mem: MemBase, disp: i32) {
        self.vex_rm(1, false, true, 0, 0x10, dst, 0, mem, disp);
    }
    fn vmovups_store(&mut self, mem: MemBase, disp: i32, src: u8) {
        self.vex_rm(1, false, true, 0, 0x11, src, 0, mem, disp);
    }
    fn vbroadcastss_m(&mut self, dst: u8, base: u8, disp: i32) {
        self.vex_rm(2, false, true, 1, 0x18, dst, 0, MemBase::Reg(base), disp);
    }
    fn vbroadcastss_rip(&mut self, dst: u8, tgt: Target) {
        self.vex_rip(2, false, true, 1, 0x18, dst, 0, tgt);
    }
    fn vbroadcastss_x(&mut self, dst: u8, src_xmm: u8) {
        self.vex_rr(2, false, true, 1, 0x18, dst, 0, src_xmm);
    }
    fn vcvtss2sd(&mut self, dst: u8, src: u8) {
        self.vex_rr(1, false, false, 2, 0x5A, dst, dst, src);
    }
    fn vcvtsd2ss(&mut self, dst: u8, src: u8) {
        self.vex_rr(1, false, false, 3, 0x5A, dst, dst, src);
    }
    fn vcvtps2pd(&mut self, dst_ymm: u8, src_xmm: u8) {
        self.vex_rr(1, false, true, 0, 0x5A, dst_ymm, 0, src_xmm);
    }
    fn vmovd_r_x(&mut self, dst_gpr: u8, src_xmm: u8) {
        self.vex_rr(1, false, false, 1, 0x7E, src_xmm, 0, dst_gpr);
    }
    fn vmovd_x_r(&mut self, dst_xmm: u8, src_gpr: u8) {
        self.vex_rr(1, false, false, 1, 0x6E, dst_xmm, 0, src_gpr);
    }
    fn vxorps_rr(&mut self, dst: u8, a: u8, b: u8, l: bool) {
        self.vex_rr(1, false, l, 0, 0x57, dst, a, b);
    }
    fn vandps_rr(&mut self, dst: u8, a: u8, b: u8, l: bool) {
        self.vex_rr(1, false, l, 0, 0x54, dst, a, b);
    }
    fn vbinps_rr(&mut self, op: u8, dst: u8, a: u8, b: u8, l: bool) {
        let pp = if l { 0 } else { 2 };
        self.vex_rr(1, false, l, pp, op, dst, a, b);
    }
    fn vbinps_rm(&mut self, op: u8, dst: u8, a: u8, mem: MemBase, disp: i32, l: bool) {
        let pp = if l { 0 } else { 2 };
        self.vex_rm(1, false, l, pp, op, dst, a, mem, disp);
    }
    fn vsqrtps(&mut self, dst: u8, src: u8, l: bool) {
        let pp = if l { 0 } else { 2 };
        let vvvv = if l { 0 } else { dst };
        self.vex_rr(1, false, l, pp, 0x51, dst, vvvv, src);
    }
    fn vfma213ps_rr(&mut self, op: FmaOp, a: u8, b: u8, c: u8, l: bool) {
        let opcode = match (op, l) {
            (FmaOp::Fmadd, true) => 0xA8,
            (FmaOp::Fmadd, false) => 0xA9,
            (FmaOp::Fmsub, true) => 0xAA,
            (FmaOp::Fmsub, false) => 0xAB,
        };
        self.vex_rr(2, false, l, 1, opcode, a, b, c);
    }
    fn vfnmadd213ps_rr(&mut self, a: u8, b: u8, c: u8, l: bool) {
        let opcode = if l { 0xAC } else { 0xAD };
        self.vex_rr(2, false, l, 1, opcode, a, b, c);
    }
    fn vfnmadd231ps_rr(&mut self, dst: u8, a: u8, b: u8, l: bool) {
        let opcode = if l { 0xBC } else { 0xBD };
        self.vex_rr(2, false, l, 1, opcode, dst, a, b);
    }
    fn vfma231ps_rm(&mut self, dst: u8, a: u8, mem: MemBase, disp: i32, l: bool) {
        let opcode = if l { 0xB8 } else { 0xB9 };
        self.vex_rm(2, false, l, 1, opcode, dst, a, mem, disp);
    }
    fn vfma231ps_rr(&mut self, dst: u8, a: u8, b: u8, l: bool) {
        let opcode = if l { 0xB8 } else { 0xB9 };
        self.vex_rr(2, false, l, 1, opcode, dst, a, b);
    }
    fn vroundps(&mut self, dst: u8, src: u8, imm: u8) {
        self.vex_rr(3, false, true, 1, 0x08, dst, 0, src);
        self.text.push(imm);
    }
    fn vcmpps(&mut self, dst: u8, a: u8, b: u8, imm: u8) {
        self.vex_rr(1, false, true, 0, 0xC2, dst, a, b);
        self.text.push(imm);
    }
    fn vblendvps(&mut self, dst: u8, a: u8, b: u8, mask: u8) {
        self.vex_rr(3, false, true, 1, 0x4A, dst, a, b);
        self.text.push(mask << 4);
    }
    fn vcvttps2dq(&mut self, dst: u8, src: u8) {
        self.vex_rr(1, false, true, 2, 0x5B, dst, 0, src);
    }
    fn vcvtdq2ps(&mut self, dst: u8, src: u8) {
        self.vex_rr(1, false, true, 0, 0x5B, dst, 0, src);
    }
    fn vpaddd(&mut self, dst: u8, a: u8, b: u8) {
        self.vex_rr(1, false, true, 1, 0xFE, dst, a, b);
    }
    fn vpsubd(&mut self, dst: u8, a: u8, b: u8) {
        self.vex_rr(1, false, true, 1, 0xFA, dst, a, b);
    }
    fn vpslld(&mut self, dst: u8, src: u8, imm: u8) {
        self.vex_rr(1, false, true, 1, 0x72, 6, dst, src);
        self.text.push(imm);
    }
    fn vpsrld(&mut self, dst: u8, src: u8, imm: u8) {
        self.vex_rr(1, false, true, 1, 0x72, 2, dst, src);
        self.text.push(imm);
    }
    fn vpsrad(&mut self, dst: u8, src: u8, imm: u8) {
        self.vex_rr(1, false, true, 1, 0x72, 4, dst, src);
        self.text.push(imm);
    }
    fn hsum_ymm0_to_3_f32(&mut self) {
        self.vbinps_rr(0x58, 0, 0, 1, true);
        self.vbinps_rr(0x58, 2, 2, 3, true);
        self.vbinps_rr(0x58, 0, 0, 2, true);
        self.vextractf128(1, 0, 1);
        self.vcvtps2pd(0, 0);
        self.vcvtps2pd(1, 1);
        self.vbin_rr(0x58, 0, 0, 1, true);
        self.vextractf128(1, 0, 1);
        self.vex_rr(1, false, false, 1, 0x58, 0, 0, 1);
        self.vunpckhpd(1, 0, 0);
        self.vbin_rr(0x58, 0, 0, 1, false);
    }

    fn finish(mut self, data_size: u32) -> Result<Vec<u8>, String> {
        for (disp_off, next_ip, lbl_id) in self.fixups {
            let target = self.labels[lbl_id].ok_or("unbound label")?;
            let rel = i32::try_from(target as isize - next_ip as isize)
                .map_err(|_| "jump offset overflow")?;
            self.text[disp_off..disp_off + 4].copy_from_slice(&rel.to_le_bytes());
        }
        let lay = pe::layout(self.text.len(), self.rdata.len(), data_size)?;
        for (disp_off, next_ip, tgt) in self.patches {
            let target_rva = match tgt {
                Target::Rdata(off) => lay.rdata_rva + off,
                Target::Data(off) => lay.data_rva + off,
                Target::Iat(imp) => lay.iat_rvas[imp as usize],
            };
            let rip_rva = lay.text_rva + next_ip as u32;
            let rel = i32::try_from(target_rva as i64 - rip_rva as i64)
                .map_err(|_| "RIP-relative offset overflow")?;
            self.text[disp_off..disp_off + 4].copy_from_slice(&rel.to_le_bytes());
        }
        pe::emit_pe(&self.text, &self.rdata, data_size)
    }
}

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
    matmul32: Label,
    matmul32_worker: Label,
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
    exp_ymm_f32: Label,
    log_ymm_f32: Label,
    sin_ymm_f32: Label,
    cos_ymm_f32: Label,
    sincos_ymm_f32: Label,
    abs_mask: u32,
    neg_mask: u32,
    abs_mask_f32: u32,
    neg_mask_f32: u32,
    one: u32,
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
    t_gpu_fp64: u32,
    t_gpu_fp32: u32,
    t_gpu_wmma: u32,
    t_mt_fp64: u32,
    t_mt_fp32: u32,
    t_st_fp64: u32,
    t_st_fp32: u32,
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

    fn emit_stmt(&mut self, stmt: &TypedStmt, loop_depth: usize) {
        match stmt {
            TypedStmt::Let { var, value } => {
                let ty = self.cur_vars[var.0 as usize].ty;
                if ty == Type::Num {
                    if let Some(reg) = self.xmm_reg_for(*var) {
                        self.eval_num(value, 0, 0);
                        if reg != 0 {
                            self.a.vmovapd_rr(reg, 0, false);
                        }
                    } else {
                        self.eval_num(value, 0, 0);
                        self.a
                            .vmovsd_store(MemBase::Reg(RBP), self.slot_off(*var), 0);
                    }
                } else {
                    let already = self.scopes.iter().any(|sc| sc.contains(var));
                    if !already {
                        if let Some(top) = self.scopes.last_mut() {
                            top.push(*var);
                        }
                    }
                    self.eval_ptr(value, 0);
                    let off = self.slot_off(*var);
                    self.a.mov_rm(RCX, RBP, off);
                    self.a.mov_mr(RBP, off, RAX);
                    self.emit_release_rcx(ty);
                }
            }
            TypedStmt::Assign { var, value } => {
                let ty = self.cur_vars[var.0 as usize].ty;
                if ty == Type::Num {
                    if let Some(reg) = self.xmm_reg_for(*var) {
                        self.eval_num(value, 0, 0);
                        if reg != 0 {
                            self.a.vmovapd_rr(reg, 0, false);
                        }
                    } else {
                        self.eval_num(value, 0, 0);
                        self.a
                            .vmovsd_store(MemBase::Reg(RBP), self.slot_off(*var), 0);
                    }
                } else {
                    self.eval_ptr(value, 0);
                    let off = self.slot_off(*var);
                    self.a.mov_rm(RCX, RBP, off);
                    self.a.mov_mr(RBP, off, RAX);
                    self.emit_release_rcx(ty);
                }
            }
            TypedStmt::IndexAssign { vec, index, value } => {
                let is_f32 = self.cur_vars[vec.0 as usize].ty == Type::Vec32;
                self.eval_num(value, 0, 0);
                let spill = self.eval_off(0);
                self.a.vmovsd_store(MemBase::Reg(RBP), spill, 0);
                self.eval_i64(index, 0, 1);
                self.a.mov_rm(RCX, RBP, self.slot_off(*vec));
                // Save index in RDX across optional sync helper.
                self.a.mov_rr(RDX, RAX);
                let lbl_synced = self.a.new_label();
                self.a.cmp_mi32(RCX, VEC_STATE, STATE_DEV_DIRTY);
                self.a.jcc(Cc::Ne, lbl_synced);
                let idx_spill = self.eval_off(1);
                self.a.mov_mr(RBP, idx_spill, RDX);
                self.a.call_lbl(self.rt.vec_sync_host);
                self.a.mov_rm(RDX, RBP, idx_spill);
                self.a.bind(lbl_synced);

                self.a.cmp_rm(RDX, RCX, VEC_LEN);
                self.a.jcc(Cc::Ae, self.rt.abort);
                let lbl_not_sync = self.a.new_label();
                self.a.cmp_mi32(RCX, VEC_STATE, STATE_SYNCED);
                self.a.jcc(Cc::Ne, lbl_not_sync);
                self.a.mov_mi32(RCX, VEC_STATE, STATE_HOST_DIRTY);
                self.a.bind(lbl_not_sync);

                self.a.mov_rm(RCX, RCX, VEC_HOST_PTR);
                self.a.vmovsd_load(0, MemBase::Reg(RBP), spill);
                if is_f32 {
                    self.a.vcvtsd2ss(0, 0);
                    self.a.vmovss_store(
                        MemBase::Sib {
                            base: RCX,
                            idx: RDX,
                            scale: 2,
                        },
                        0,
                        0,
                    );
                } else {
                    self.a.vmovsd_store(
                        MemBase::Sib {
                            base: RCX,
                            idx: RDX,
                            scale: 3,
                        },
                        0,
                        0,
                    );
                }
            }
            TypedStmt::For {
                var,
                start,
                end,
                body,
            } => {
                self.eval_i64(start, 0, 0);
                let start_spill = self.extra_loop_base - (loop_depth as i32) * 16;
                self.a.mov_mr(RBP, start_spill, RAX);
                self.eval_i64(end, 0, 0);
                let end_spill = start_spill - 8;
                self.a.mov_mr(RBP, end_spill, RAX);
                let r_end = RAX;
                let r_start = RCX;
                self.a.mov_rm(r_start, RBP, start_spill);
                self.a.cmp_rr(r_start, r_end);
                let lbl_done = self.a.new_label();
                self.a.jcc(Cc::Ge, lbl_done);

                let used_gprs = self.gpr_loop_map.len();
                let reg_opt = LOOP_GPR_REGS.get(used_gprs).copied();
                if let Some(r) = reg_opt {
                    self.a.mov_rr(r, r_start);
                    self.gpr_loop_map.push((*var, r));
                } else {
                    self.a.mov_mr(RBP, self.slot_off(*var), r_start);
                }

                let newly_pinned = self.pin_loop_scalars(body, None);

                let lbl_head = self.a.new_label();
                self.a.bind(lbl_head);
                self.scopes.push(Vec::new());
                for s in body {
                    self.emit_stmt(s, loop_depth + 1);
                }
                self.emit_release_top_scope(true);
                self.scopes.pop();

                if let Some(r) = reg_opt {
                    self.a.inc_r(r);
                    self.a.cmp_rm(r, RBP, end_spill);
                    self.a.jcc(Cc::L, lbl_head);
                    self.gpr_loop_map.pop();
                } else {
                    let off = self.slot_off(*var);
                    self.a.add_mi(RBP, off, 1);
                    self.a.mov_rm(RAX, RBP, off);
                    self.a.cmp_rm(RAX, RBP, end_spill);
                    self.a.jcc(Cc::L, lbl_head);
                }

                self.unpin_loop_scalars(newly_pinned);
                self.a.bind(lbl_done);
            }
            TypedStmt::While { cond, body } => {
                let newly_pinned = self.pin_loop_scalars(body, Some(cond));
                let lbl_head = self.a.new_label();
                let lbl_done = self.a.new_label();
                self.a.bind(lbl_head);
                self.eval_num(cond, 0, 0);
                self.emit_branch_if_falsy(0, lbl_done);
                self.scopes.push(Vec::new());
                for s in body {
                    self.emit_stmt(s, loop_depth);
                }
                self.emit_release_top_scope(true);
                self.scopes.pop();
                self.a.jmp(lbl_head);
                self.a.bind(lbl_done);
                self.unpin_loop_scalars(newly_pinned);
            }
            TypedStmt::If {
                cond,
                then_body,
                else_body,
            } => {
                self.eval_num(cond, 0, 0);
                let lbl_else = self.a.new_label();
                let lbl_end = self.a.new_label();
                self.emit_branch_if_falsy(0, lbl_else);
                self.scopes.push(Vec::new());
                for s in then_body {
                    self.emit_stmt(s, loop_depth);
                }
                self.emit_release_top_scope(true);
                self.scopes.pop();
                if !else_body.is_empty() {
                    self.a.jmp(lbl_end);
                }
                self.a.bind(lbl_else);
                if !else_body.is_empty() {
                    self.scopes.push(Vec::new());
                    for s in else_body {
                        self.emit_stmt(s, loop_depth);
                    }
                    self.emit_release_top_scope(true);
                    self.scopes.pop();
                }
                self.a.bind(lbl_end);
            }
            TypedStmt::Return(opt) => {
                if let Some(e) = opt {
                    if e.ty == Type::Num {
                        self.eval_num(e, 0, 0);
                        let sp = self.eval_off(0);
                        self.a.vmovsd_store(MemBase::Reg(RBP), sp, 0);
                        self.emit_release_all_scopes();
                        self.a.vmovsd_load(0, MemBase::Reg(RBP), sp);
                    } else {
                        self.eval_ptr(e, 0);
                        let sp = self.eval_off(0);
                        self.a.mov_mr(RBP, sp, RAX);
                        self.emit_release_all_scopes();
                        self.a.mov_rm(RAX, RBP, sp);
                    }
                } else {
                    self.emit_release_all_scopes();
                }
                if let Some(epi) = self.fn_epilogue {
                    self.a.jmp(epi);
                }
            }
            TypedStmt::VoidCall { func, args } => {
                self.emit_fn_call(*func, args, 0, None);
            }
            TypedStmt::Print(e) => {
                if e.ty == Type::Str {
                    let owned = self.eval_ptr_borrow(e, 0);
                    let sp = self.eval_off(0);
                    if owned {
                        self.a.mov_mr(RBP, sp, RAX);
                    }
                    self.a.mov_rr(RCX, RAX);
                    self.a.call_lbl(self.rt.print_str);
                    if owned {
                        self.a.mov_rm(RCX, RBP, sp);
                        self.emit_release_rcx(Type::Str);
                    }
                } else {
                    self.eval_num(e, 0, 0);
                    self.a.call_lbl(self.rt.print_num);
                }
            }
            TypedStmt::Expr(e) => {
                if e.ty == Type::Num {
                    self.eval_num(e, 0, 0);
                } else {
                    self.eval_ptr(e, 0);
                    self.a.mov_rr(RCX, RAX);
                    self.emit_release_rcx(e.ty);
                }
            }
            TypedStmt::VecLoop(plan) => {
                self.emit_vec_plan(plan);
            }
        }
    }

    fn emit_fn_call(
        &mut self,
        func: FnId,
        args: &[TypedExpr],
        spill_depth: usize,
        ret_ty: Option<Type>,
    ) {
        let mut owned_args: Vec<(i32, Type)> = Vec::new();
        // Evaluate args into spill slots indexed by spill_depth so nested calls never clobber outer args.
        for (i, arg) in args.iter().enumerate() {
            let slot = self.eval_off(spill_depth + i);
            if arg.ty == Type::Num {
                self.eval_num(arg, 0, spill_depth + i + 1);
                self.a.vmovsd_store(MemBase::Reg(RBP), slot, 0);
            } else {
                let owned = self.eval_ptr_borrow(arg, spill_depth + i + 1);
                self.a.mov_mr(RBP, slot, RAX);
                if owned {
                    owned_args.push((slot, arg.ty));
                }
            }
        }
        for (i, arg) in args.iter().enumerate() {
            let slot = self.eval_off(spill_depth + i);
            if i < 4 {
                if arg.ty == Type::Num {
                    self.a.vmovsd_load(i as u8, MemBase::Reg(RBP), slot);
                } else {
                    self.a.mov_rm(WIN64_ARG_GPRS[i], RBP, slot);
                }
            } else {
                self.a.mov_rm(RAX, RBP, slot);
                self.a.mov_mr(RSP, 32 + ((i - 4) as i32) * 8, RAX);
            }
        }
        let lbl = self.fn_labels[func.0 as usize];
        self.a.call_lbl(lbl);

        if !owned_args.is_empty() {
            let r_spill = self.eval_off(spill_depth + args.len());
            match ret_ty {
                Some(Type::Num) => self.a.vmovsd_store(MemBase::Reg(RBP), r_spill, 0),
                Some(_) => self.a.mov_mr(RBP, r_spill, RAX),
                None => {}
            }
            for (slot, ty) in owned_args {
                self.a.mov_rm(RCX, RBP, slot);
                self.emit_release_rcx(ty);
            }
            match ret_ty {
                Some(Type::Num) => self.a.vmovsd_load(0, MemBase::Reg(RBP), r_spill),
                Some(_) => self.a.mov_rm(RAX, RBP, r_spill),
                None => {}
            }
        }
    }

    fn emit_branch_if_falsy(&mut self, xmm: u8, target: Label) {
        self.a.vxorpd_rr(1, 1, 1, false);
        self.a.vucomisd(xmm, 1);
        self.a.jcc(Cc::E, target);
        self.a.jcc(Cc::P, target);
    }

    fn pin_loop_scalars(&mut self, body: &[TypedStmt], extra_cond: Option<&TypedExpr>) -> usize {
        let mut counts: HashMap<VarId, usize> = HashMap::new();
        if let Some(c) = extra_cond {
            count_expr_vars(c, &mut counts);
        }
        for s in body {
            count_stmt_vars(s, &mut counts);
        }
        let mut cands: Vec<(VarId, usize)> = counts
            .into_iter()
            .filter(|(id, _)| {
                let info = &self.cur_vars[id.0 as usize];
                info.ty == Type::Num && !info.is_loop_var && self.xmm_reg_for(*id).is_none()
            })
            .collect();
        cands.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0 .0.cmp(&b.0 .0)));

        let mut added = 0;
        for (var, _) in cands {
            let free = (6u8..=15).find(|&r| !self.xmm_map.iter().any(|&(_, used)| used == r));
            let Some(reg) = free else { break };
            let off = self.slot_off(var);
            self.a.vmovsd_load(reg, MemBase::Reg(RBP), off);
            self.xmm_map.push((var, reg));
            added += 1;
        }
        added
    }

    fn unpin_loop_scalars(&mut self, count: usize) {
        for _ in 0..count {
            if let Some((var, reg)) = self.xmm_map.pop() {
                let off = self.slot_off(var);
                self.a.vmovsd_store(MemBase::Reg(RBP), off, reg);
            }
        }
    }

    fn eval_i64(&mut self, e: &TypedExpr, tmp_xmm: u8, spill_depth: usize) {
        if let TypedExprKind::Var(id) = e.kind {
            if self.cur_vars[id.0 as usize].is_loop_var {
                if let Some(r) = self.gpr_reg_for(id) {
                    self.a.mov_rr(RAX, r);
                } else {
                    self.a.mov_rm(RAX, RBP, self.slot_off(id));
                }
                return;
            }
        }
        if let TypedExprKind::Builtin {
            op: Builtin::Len,
            args,
        } = &e.kind
        {
            if args.len() == 1 && args[0].ty.is_vec() {
                let owned = self.eval_ptr_borrow(&args[0], spill_depth);
                let sp = self.eval_off(spill_depth);
                if owned {
                    self.a.mov_rr(RCX, RAX);
                    self.a.mov_rm(RAX, RAX, VEC_LEN);
                    self.a.mov_mr(RBP, sp, RAX);
                    self.emit_release_rcx(args[0].ty);
                    self.a.mov_rm(RAX, RBP, sp);
                } else {
                    self.a.mov_rm(RAX, RAX, VEC_LEN);
                }
                return;
            }
        }
        if let TypedExprKind::Num(c) = e.kind {
            if c.is_finite() && c >= (i64::MIN as f64) && c < (i64::MAX as f64) {
                let v = c as i64;
                if v == 0 {
                    self.a.xor_r32(RAX);
                } else if v >= 0 && v <= u32::MAX as i64 {
                    self.a.mov_ri32(RAX, v as u32);
                } else {
                    self.a.mov_ri64(RAX, v as u64);
                }
                return;
            }
        }
        self.eval_num(e, tmp_xmm, spill_depth);
        self.a.vcvttsd2si(RAX, tmp_xmm);
    }

    /// Evaluates a managed pointer expression as a borrowed reference (no retain on Var/Str).
    /// Returns `true` if the result is a fresh owned temp that the caller must release.
    fn eval_ptr_borrow(&mut self, e: &TypedExpr, spill_depth: usize) -> bool {
        match &e.kind {
            TypedExprKind::Str(s) => {
                let off = self.a.intern_str(s);
                self.a.lea_rip(RAX, Target::Rdata(off));
                false
            }
            TypedExprKind::Var(id) => {
                self.a.mov_rm(RAX, RBP, self.slot_off(*id));
                false
            }
            _ => {
                self.eval_ptr(e, spill_depth);
                true
            }
        }
    }

    /// Evaluates a managed pointer expression returning an OWNED (+1 rc) pointer in RAX.
    fn eval_ptr(&mut self, e: &TypedExpr, spill_depth: usize) {
        match &e.kind {
            TypedExprKind::Str(s) => {
                let off = self.a.intern_str(s);
                self.a.lea_rip(RAX, Target::Rdata(off));
            }
            TypedExprKind::Var(id) => {
                self.a.mov_rm(RCX, RBP, self.slot_off(*id));
                self.emit_retain_rcx(e.ty);
                self.a.mov_rr(RAX, RCX);
            }
            TypedExprKind::Builtin {
                op: op @ (Builtin::Vec | Builtin::Vec32),
                args,
            } => {
                self.eval_i64(&args[0], 0, spill_depth);
                let len_spill = self.eval_off(spill_depth);
                self.a.mov_mr(RBP, len_spill, RAX);
                if args.len() >= 2 {
                    self.eval_num(&args[1], 0, spill_depth + 1);
                } else {
                    self.a.vxorpd_rr(0, 0, 0, false);
                }
                self.a.mov_rm(RCX, RBP, len_spill);
                if *op == Builtin::Vec32 {
                    self.a.call_lbl(self.rt.alloc_vec32);
                } else {
                    self.a.call_lbl(self.rt.alloc_vec);
                }
            }
            TypedExprKind::Builtin {
                op: op @ (Builtin::Matmul | Builtin::Matmul32),
                args,
            } => {
                // args = [a, b, m, k, n]
                let sa = self.eval_off(spill_depth);
                let sb = self.eval_off(spill_depth + 1);
                let sm = self.eval_off(spill_depth + 2);
                let sk = self.eval_off(spill_depth + 3);
                let own_a = self.eval_ptr_borrow(&args[0], spill_depth);
                self.a.mov_mr(RBP, sa, RAX);
                let own_b = self.eval_ptr_borrow(&args[1], spill_depth + 1);
                self.a.mov_mr(RBP, sb, RAX);
                self.eval_i64(&args[2], 0, spill_depth + 2);
                self.a.mov_mr(RBP, sm, RAX);
                self.eval_i64(&args[3], 0, spill_depth + 3);
                self.a.mov_mr(RBP, sk, RAX);
                self.eval_i64(&args[4], 0, spill_depth + 4); // n in RAX
                self.a.mov_mr(RSP, 32, RAX);
                self.a.mov_rm(RCX, RBP, sa);
                self.a.mov_rm(RDX, RBP, sb);
                self.a.mov_rm(R8, RBP, sm);
                self.a.mov_rm(R9, RBP, sk);
                if *op == Builtin::Matmul32 {
                    self.a.call_lbl(self.rt.matmul32);
                } else {
                    self.a.call_lbl(self.rt.matmul);
                }
                if own_a || own_b {
                    let sr = self.eval_off(spill_depth + 2);
                    self.a.mov_mr(RBP, sr, RAX);
                    if own_a {
                        self.a.mov_rm(RCX, RBP, sa);
                        self.emit_release_rcx(args[0].ty);
                    }
                    if own_b {
                        self.a.mov_rm(RCX, RBP, sb);
                        self.emit_release_rcx(args[1].ty);
                    }
                    self.a.mov_rm(RAX, RBP, sr);
                }
            }
            TypedExprKind::Binary {
                op: BinOp::Add,
                lhs,
                rhs,
            } => {
                let own_l = self.eval_ptr_borrow(lhs, spill_depth);
                let sl = self.eval_off(spill_depth);
                self.a.mov_mr(RBP, sl, RAX);
                let own_r = self.eval_ptr_borrow(rhs, spill_depth + 1);
                let sr = self.eval_off(spill_depth + 1);
                if own_r {
                    self.a.mov_mr(RBP, sr, RAX);
                }
                self.a.mov_rr(RDX, RAX);
                self.a.mov_rm(RCX, RBP, sl);
                self.a.call_lbl(self.rt.str_concat);
                if own_l || own_r {
                    let sres = self.eval_off(spill_depth + 2);
                    self.a.mov_mr(RBP, sres, RAX);
                    if own_l {
                        self.a.mov_rm(RCX, RBP, sl);
                        self.emit_release_rcx(Type::Str);
                    }
                    if own_r {
                        self.a.mov_rm(RCX, RBP, sr);
                        self.emit_release_rcx(Type::Str);
                    }
                    self.a.mov_rm(RAX, RBP, sres);
                }
            }
            TypedExprKind::Call { func, args } => {
                self.emit_fn_call(*func, args, spill_depth, Some(e.ty));
            }
            _ => unreachable!("non-ptr expression in eval_ptr"),
        }
    }

    fn eval_num(&mut self, e: &TypedExpr, dst: u8, spill_depth: usize) {
        match &e.kind {
            TypedExprKind::Num(c) => {
                if c.to_bits() == 0 {
                    self.a.vxorpd_rr(dst, dst, dst, false);
                } else {
                    let off = self.a.intern_f64(*c);
                    self.a.vmovsd_rip(dst, Target::Rdata(off));
                }
            }
            TypedExprKind::Var(id) => {
                let info = &self.cur_vars[id.0 as usize];
                if info.is_loop_var {
                    if let Some(r) = self.gpr_reg_for(*id) {
                        self.a.vcvtsi2sd(dst, r);
                    } else {
                        self.a.mov_rm(RAX, RBP, self.slot_off(*id));
                        self.a.vcvtsi2sd(dst, RAX);
                    }
                } else if let Some(reg) = self.xmm_reg_for(*id) {
                    if reg != dst {
                        self.a.vmovapd_rr(dst, reg, false);
                    }
                } else {
                    self.a
                        .vmovsd_load(dst, MemBase::Reg(RBP), self.slot_off(*id));
                }
            }
            TypedExprKind::Index { target, index } => {
                let is_f32 = target.ty == Type::Vec32;
                self.eval_i64(index, dst, spill_depth);
                let owned_tgt = if let TypedExprKind::Var(id) = target.kind {
                    self.a.mov_rm(RCX, RBP, self.slot_off(id));
                    false
                } else {
                    let idx_spill = self.eval_off(spill_depth);
                    self.a.mov_mr(RBP, idx_spill, RAX);
                    let owned = self.eval_ptr_borrow(target, spill_depth + 1);
                    self.a.mov_rr(RCX, RAX);
                    self.a.mov_rm(RAX, RBP, idx_spill);
                    owned
                };
                let tgt_spill = self.eval_off(spill_depth + 1);
                if owned_tgt {
                    self.a.mov_mr(RBP, tgt_spill, RCX);
                }
                let lbl_ok = self.a.new_label();
                self.a.cmp_mi32(RCX, VEC_STATE, STATE_DEV_DIRTY);
                self.a.jcc(Cc::Ne, lbl_ok);
                let s = self.eval_off(spill_depth);
                self.a.mov_mr(RBP, s, RAX);
                self.a.call_lbl(self.rt.vec_sync_host);
                self.a.mov_rm(RAX, RBP, s);
                self.a.bind(lbl_ok);

                self.a.cmp_rm(RAX, RCX, VEC_LEN);
                self.a.jcc(Cc::Ae, self.rt.abort);
                self.a.mov_rm(RCX, RCX, VEC_HOST_PTR);
                if is_f32 {
                    self.a.vmovss_load(
                        dst,
                        MemBase::Sib {
                            base: RCX,
                            idx: RAX,
                            scale: 2,
                        },
                        0,
                    );
                    self.a.vcvtss2sd(dst, dst);
                } else {
                    self.a.vmovsd_load(
                        dst,
                        MemBase::Sib {
                            base: RCX,
                            idx: RAX,
                            scale: 3,
                        },
                        0,
                    );
                }
                if owned_tgt {
                    let sres = self.eval_off(spill_depth);
                    self.a.vmovsd_store(MemBase::Reg(RBP), sres, dst);
                    self.a.mov_rm(RCX, RBP, tgt_spill);
                    self.emit_release_rcx(target.ty);
                    self.a.vmovsd_load(dst, MemBase::Reg(RBP), sres);
                }
            }
            TypedExprKind::Unary {
                op: UnOp::Neg,
                expr,
            } => {
                self.eval_num(expr, dst, spill_depth);
                let tmp = dst + 1;
                self.a.vmovsd_rip(tmp, Target::Rdata(self.rt.neg_mask));
                self.a.vxorpd_rr(dst, dst, tmp, false);
            }
            TypedExprKind::Binary { op, lhs, rhs } => {
                if lhs.ty == Type::Str {
                    let own_l = self.eval_ptr_borrow(lhs, spill_depth);
                    let sl = self.eval_off(spill_depth);
                    self.a.mov_mr(RBP, sl, RAX);
                    let own_r = self.eval_ptr_borrow(rhs, spill_depth + 1);
                    let sr = self.eval_off(spill_depth + 1);
                    if own_r {
                        self.a.mov_mr(RBP, sr, RAX);
                    }
                    self.a.mov_rr(RDX, RAX);
                    self.a.mov_rm(RCX, RBP, sl);
                    self.a.call_lbl(self.rt.str_eq);
                    if *op == BinOp::Ne {
                        self.a.vmovsd_rip(1, Target::Rdata(self.rt.one));
                        self.a.vbin_rr(0x5C, 0, 1, 0, false);
                    }
                    if own_l || own_r {
                        let sres = self.eval_off(spill_depth + 2);
                        self.a.vmovsd_store(MemBase::Reg(RBP), sres, 0);
                        if own_l {
                            self.a.mov_rm(RCX, RBP, sl);
                            self.emit_release_rcx(Type::Str);
                        }
                        if own_r {
                            self.a.mov_rm(RCX, RBP, sr);
                            self.emit_release_rcx(Type::Str);
                        }
                        self.a.vmovsd_load(dst, MemBase::Reg(RBP), sres);
                    } else if dst != 0 {
                        self.a.vmovapd_rr(dst, 0, false);
                    }
                    return;
                }
                let (l_reg, r_reg) = self.eval_pair(lhs, rhs, dst, spill_depth);
                match op {
                    BinOp::Add => self.a.vbin_rr(0x58, dst, l_reg, r_reg, false),
                    BinOp::Sub => self.a.vbin_rr(0x5C, dst, l_reg, r_reg, false),
                    BinOp::Mul => self.a.vbin_rr(0x59, dst, l_reg, r_reg, false),
                    BinOp::Div => self.a.vbin_rr(0x5E, dst, l_reg, r_reg, false),
                    BinOp::Eq | BinOp::Ne | BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge => {
                        match op {
                            BinOp::Lt | BinOp::Le => self.a.vucomisd(r_reg, l_reg),
                            _ => self.a.vucomisd(l_reg, r_reg),
                        }
                        match op {
                            BinOp::Eq => {
                                self.a.setcc(Cc::E, RAX);
                                self.a.setcc(Cc::Np, RCX);
                                self.a.and_r8(RAX, RCX);
                            }
                            BinOp::Ne => {
                                self.a.setcc(Cc::Ne, RAX);
                                self.a.setcc(Cc::P, RCX);
                                self.a.or_r8(RAX, RCX);
                            }
                            BinOp::Lt | BinOp::Gt => self.a.setcc(Cc::A, RAX),
                            BinOp::Le | BinOp::Ge => self.a.setcc(Cc::Ae, RAX),
                            _ => unreachable!(),
                        }
                        self.a.movzx_r32_r8(RAX, RAX);
                        self.a.vcvtsi2sd(dst, RAX);
                    }
                }
            }
            TypedExprKind::Builtin { op, args } => match op {
                Builtin::Sqrt => {
                    self.eval_num(&args[0], dst, spill_depth);
                    self.a.vsqrt(dst, dst, false);
                }
                Builtin::Abs => {
                    self.eval_num(&args[0], dst, spill_depth);
                    let tmp = dst + 1;
                    self.a.vmovsd_rip(tmp, Target::Rdata(self.rt.abs_mask));
                    self.a.vandpd_rr(dst, dst, tmp, false);
                }
                Builtin::Min | Builtin::Max => {
                    let (l_reg, r_reg) = self.eval_pair(&args[0], &args[1], dst, spill_depth);
                    let opcode = if *op == Builtin::Min { 0x5D } else { 0x5F };
                    self.a.vbin_rr(opcode, dst, l_reg, r_reg, false);
                }
                Builtin::Sin | Builtin::Cos | Builtin::Exp | Builtin::Log => {
                    self.eval_num(&args[0], 0, spill_depth);
                    let helper = match op {
                        Builtin::Sin => self.rt.sin_ymm,
                        Builtin::Cos => self.rt.cos_ymm,
                        Builtin::Exp => self.rt.exp_ymm,
                        Builtin::Log => self.rt.log_ymm,
                        _ => unreachable!(),
                    };
                    self.a.call_lbl(helper);
                    if dst != 0 {
                        self.a.vmovapd_rr(dst, 0, false);
                    }
                }
                Builtin::Len => {
                    if args[0].ty.is_vec() {
                        let own = self.eval_ptr_borrow(&args[0], spill_depth);
                        if own {
                            self.a.mov_rr(RCX, RAX);
                            self.a.mov_rm(RAX, RAX, VEC_LEN);
                            let s = self.eval_off(spill_depth);
                            self.a.mov_mr(RBP, s, RAX);
                            self.emit_release_rcx(args[0].ty);
                            self.a.mov_rm(RAX, RBP, s);
                        } else {
                            self.a.mov_rm(RAX, RAX, VEC_LEN);
                        }
                        self.a.vcvtsi2sd(dst, RAX);
                    } else {
                        let own = self.eval_ptr_borrow(&args[0], spill_depth);
                        let sp = self.eval_off(spill_depth);
                        if own {
                            self.a.mov_mr(RBP, sp, RAX);
                        }
                        self.a.mov_rr(RCX, RAX);
                        self.a.call_lbl(self.rt.len_str);
                        if own {
                            let sres = self.eval_off(spill_depth + 1);
                            self.a.vmovsd_store(MemBase::Reg(RBP), sres, 0);
                            self.a.mov_rm(RCX, RBP, sp);
                            self.emit_release_rcx(Type::Str);
                            self.a.vmovsd_load(dst, MemBase::Reg(RBP), sres);
                        } else if dst != 0 {
                            self.a.vmovapd_rr(dst, 0, false);
                        }
                    }
                }
                Builtin::Sum => {
                    let own = self.eval_ptr_borrow(&args[0], spill_depth);
                    let sp = self.eval_off(spill_depth);
                    if own {
                        self.a.mov_mr(RBP, sp, RAX);
                    }
                    self.a.mov_rr(RCX, RAX);
                    if args[0].ty == Type::Vec32 {
                        self.a.call_lbl(self.rt.sum32);
                    } else {
                        self.a.call_lbl(self.rt.sum);
                    }
                    if own {
                        let sres = self.eval_off(spill_depth + 1);
                        self.a.vmovsd_store(MemBase::Reg(RBP), sres, 0);
                        self.a.mov_rm(RCX, RBP, sp);
                        self.emit_release_rcx(args[0].ty);
                        self.a.vmovsd_load(dst, MemBase::Reg(RBP), sres);
                    } else if dst != 0 {
                        self.a.vmovapd_rr(dst, 0, false);
                    }
                }
                Builtin::Dot => {
                    let own_a = self.eval_ptr_borrow(&args[0], spill_depth);
                    let sa = self.eval_off(spill_depth);
                    self.a.mov_mr(RBP, sa, RAX);
                    let own_b = self.eval_ptr_borrow(&args[1], spill_depth + 1);
                    let sb = self.eval_off(spill_depth + 1);
                    if own_b {
                        self.a.mov_mr(RBP, sb, RAX);
                    }
                    self.a.mov_rr(RDX, RAX);
                    self.a.mov_rm(RCX, RBP, sa);
                    if args[0].ty == Type::Vec32 {
                        self.a.call_lbl(self.rt.dot32);
                    } else {
                        self.a.call_lbl(self.rt.dot);
                    }
                    if own_a || own_b {
                        let sres = self.eval_off(spill_depth + 2);
                        self.a.vmovsd_store(MemBase::Reg(RBP), sres, 0);
                        if own_a {
                            self.a.mov_rm(RCX, RBP, sa);
                            self.emit_release_rcx(args[0].ty);
                        }
                        if own_b {
                            self.a.mov_rm(RCX, RBP, sb);
                            self.emit_release_rcx(args[1].ty);
                        }
                        self.a.vmovsd_load(dst, MemBase::Reg(RBP), sres);
                    } else if dst != 0 {
                        self.a.vmovapd_rr(dst, 0, false);
                    }
                }
                Builtin::Clock => {
                    // Ensure pending async GPU work completes before reading wall clock.
                    self.a.mov_r_rip(RAX, Target::Data(DATA_CUDA_STATE));
                    let lbl_no_sync = self.a.new_label();
                    self.a.cmp_ri(RAX, 1);
                    self.a.jcc(Cc::Ne, lbl_no_sync);
                    self.a.mov_r_rip(RAX, Target::Data(DATA_CUDA_API + CU_SYNC * 8));
                    self.a.vzeroupper();
                    self.a.call_r(RAX);
                    self.a.bind(lbl_no_sync);

                    self.a.lea_rm(RCX, RSP, 40);
                    self.a.call_iat(Import::QueryPerformanceCounter);
                    self.a.mov_rm(RAX, RSP, 40);
                    self.a.mov_r_rip(RCX, Target::Data(DATA_START_QPC));
                    self.a.sub_rr(RAX, RCX);
                    self.a.vcvtsi2sd(dst, RAX);
                    self.a.mov_r_rip(RCX, Target::Data(DATA_QPF));
                    let tmp = if dst == 1 { 0 } else { 1 };
                    self.a.vcvtsi2sd(tmp, RCX);
                    self.a.vbin_rr(0x5E, dst, dst, tmp, false);
                }
                Builtin::Fma => {
                    self.eval_fma(FmaOp::Fmadd, &args[0], &args[1], &args[2], dst, spill_depth);
                }
                Builtin::Vec
                | Builtin::Vec32
                | Builtin::Matmul
                | Builtin::Matmul32
                | Builtin::Print => unreachable!(),
            },
            TypedExprKind::Fma { op, a, b, c } => {
                self.eval_fma(*op, a, b, c, dst, spill_depth);
            }
            TypedExprKind::Call { func, args } => {
                self.emit_fn_call(*func, args, spill_depth, Some(Type::Num));
                if dst != 0 {
                    self.a.vmovapd_rr(dst, 0, false);
                }
            }
            TypedExprKind::Str(_) => unreachable!(),
        }
    }

    fn eval_pair(
        &mut self,
        lhs: &TypedExpr,
        rhs: &TypedExpr,
        dst: u8,
        spill_depth: usize,
    ) -> (u8, u8) {
        let fits_regs = pure_reg_depth(rhs).is_some_and(|dr| (dst as usize) + 1 + dr <= 6);
        if fits_regs {
            self.eval_num(lhs, dst, spill_depth);
            self.eval_num(rhs, dst + 1, spill_depth);
            (dst, dst + 1)
        } else {
            debug_assert_eq!(dst, 0);
            self.eval_num(lhs, 0, spill_depth);
            let s = self.eval_off(spill_depth);
            self.a.vmovsd_store(MemBase::Reg(RBP), s, 0);
            self.eval_num(rhs, 0, spill_depth + 1);
            self.a.vmovapd_rr(1, 0, false);
            self.a.vmovsd_load(0, MemBase::Reg(RBP), s);
            (0, 1)
        }
    }

    fn eval_fma(
        &mut self,
        op: FmaOp,
        a: &TypedExpr,
        b: &TypedExpr,
        c: &TypedExpr,
        dst: u8,
        spill_depth: usize,
    ) {
        let fits_regs = match (pure_reg_depth(b), pure_reg_depth(c)) {
            (Some(db), Some(dc)) => (dst as usize) + 1 + db <= 6 && (dst as usize) + 2 + dc <= 6,
            _ => false,
        };
        if fits_regs {
            self.eval_num(a, dst, spill_depth);
            self.eval_num(b, dst + 1, spill_depth);
            self.eval_num(c, dst + 2, spill_depth);
            self.a.vfma213_rr(op, dst, dst + 1, dst + 2, false);
        } else {
            debug_assert_eq!(dst, 0);
            let s1 = self.eval_off(spill_depth);
            let s2 = self.eval_off(spill_depth + 1);
            self.eval_num(a, 0, spill_depth);
            self.a.vmovsd_store(MemBase::Reg(RBP), s1, 0);
            self.eval_num(b, 0, spill_depth + 1);
            self.a.vmovsd_store(MemBase::Reg(RBP), s2, 0);
            self.eval_num(c, 0, spill_depth + 2);
            self.a.vmovapd_rr(2, 0, false);
            self.a.vmovsd_load(0, MemBase::Reg(RBP), s1);
            self.a.vmovsd_load(1, MemBase::Reg(RBP), s2);
            self.a.vfma213_rr(op, 0, 1, 2, false);
        }
    }

    // --- Offset VecPlan Dispatch (CPU ST / CPU MT / RTX 4060 CUDA) ---
    fn emit_vec_plan(&mut self, plan: &VecPlan) {
        self.flush_xmm_map();

        // Register plan for PTX module + worker codegen.
        let vp_idx = self.vp_kernel_names.len();
        let kname_off = self.a.intern_raw(format!("k_vp_{vp_idx}\0").as_bytes());
        self.vp_kernel_names.push(kname_off);
        let worker_lbl = self.a.new_label();

        let expr_ref = match &plan.kind {
            VecLoopKind::Elementwise { expr } => expr,
            VecLoopKind::ReduceSum { term, .. } => term,
        };
        let has_trig = vec_expr_has_trig(expr_ref);
        let depth = vec_expr_depth(expr_ref);
        let base_reg: u8 = match &plan.kind {
            VecLoopKind::Elementwise { .. } => 0,
            VecLoopKind::ReduceSum { .. } => 4,
        };
        let cached_scalars = if !has_trig && plan.scalars.len() <= 4 && (base_reg as usize + depth + 2) <= 10 {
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
        // Also track if any vector is DEV_DIRTY / SYNCED for tiering.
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
        let is_elem = matches!(plan.kind, VecLoopKind::Elementwise { .. });
        let dst_is_read = is_elem
            && vec_expr_reads_vec(
                match &plan.kind {
                    VecLoopKind::Elementwise { expr } => expr,
                    _ => unreachable!(),
                },
                plan.accesses[0].vec,
                &plan.accesses,
            );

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

        // Ensure device buffers for all accesses (with partial-slice HtoD safety for dst!).
        for (i, acc) in plan.accesses.iter().enumerate() {
            self.a.mov_rm(RCX, RBP, self.slot_off(acc.vec));
            if is_elem && i == 0 && !dst_is_read {
                // Only skip HtoD if eff_off == 0 && len == dst.len!
                let lbl_need_htod = self.a.new_label();
                let lbl_call_ensure = self.a.new_label();
                self.a.mov_rm(RAX, RBP, off_base);
                self.a.test_rr(RAX, RAX);
                self.a.jcc(Cc::Ne, lbl_need_htod);
                self.a.cmp_rm(RBX, RCX, VEC_LEN);
                self.a.jcc(Cc::Ne, lbl_need_htod);
                self.a.xor_r32(RDX); // need_htod = 0 (alloc only!)
                self.a.jmp(lbl_call_ensure);
                self.a.bind(lbl_need_htod);
                self.a.mov_ri32(RDX, 1);
                self.a.bind(lbl_call_ensure);
            } else {
                self.a.mov_ri32(RDX, 1); // need_htod = 1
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

        match &plan.kind {
            VecLoopKind::Elementwise { .. } => {
                // Mark dst DEV_DIRTY (2)
                self.a.mov_rm(RCX, RBP, self.slot_off(plan.accesses[0].vec));
                self.a.mov_mi32(RCX, VEC_STATE, STATE_DEV_DIRTY);
            }
            VecLoopKind::ReduceSum { acc, .. } => {
                // Copy RSI * 8 bytes from DATA_CUDA_SCRATCH to partial[0..RSI] on stack and sum!
                let partial_base = ctx_base - ((1 + n_acc + n_sc) as i32) * 8;
                self.a.lea_rm(RCX, RBP, partial_base - (CUDA_SCRATCH_BLOCKS as i32 - 16) * 8);
                // Wait: stack only reserved partial[16]! Use fixed scratch in ctx or heap?
                // Wait: RSI <= 256! Wait: why not reduce inside PTX or reserve 256*8 bytes in emit_body_frame, OR sum on GPU?
                // Let's check: reserving 256*8 = 2048 bytes in emit_body_frame ONLY if there's a ReduceSum/Dot/Sum (or in .data!)
                // Putting a single 2048-byte host staging buffer right in HeapAlloc or stack is trivial!
                // Even simpler: use 64 blocks on GPU (`64 * 8 = 512` bytes) OR allocate 2048 bytes in `.data`?
                // Wait: worker threads don't touch it, main thread calls `cuMemcpyDtoH_v2` into `[DATA_CUDA_HOST_BUF]` (2048 bytes in `.data`!!)!
                // YES!! Putting `DATA_CUDA_HOST_BUF` (or reducing with 256 blocks into a 2048-byte buffer in `HeapAlloc` during `cuda_init`) takes 0 stack bytes!
                let _ = partial_base;
                self.a.mov_r_rip(RCX, Target::Data(DATA_CUDA_HBUF)); //Wait: let's add DATA_CUDA_HBUF cleanly!
                self.a.mov_r_rip(RDX, Target::Data(DATA_CUDA_SCRATCH));
                self.a.mov_rr(R8, RSI);
                self.a.shl_ri(R8, 3);
                self.a.mov_r_rip(RAX, Target::Data(DATA_CUDA_API + CU_DTOH * 8));
                self.a.vzeroupper();
                self.a.call_r(RAX);
                self.a.test_r32(RAX, RAX);
                self.a.jcc(Cc::Ne, self.rt.abort);
                // Sum RSI f64s from DATA_CUDA_HBUF + initial acc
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
        }
        self.a.jmp(lbl_done);

        // --- CPU Path (ST / MT) ---
        self.a.bind(lbl_cpu_path);
        // Sync any DEV_DIRTY inputs (and dst if partial or read) + build adjusted host ptrs in ctx[1..1+n_acc]
        for (i, acc) in plan.accesses.iter().enumerate() {
            self.a.mov_rm(RCX, RBP, self.slot_off(acc.vec));
            let lbl_sync_ok = self.a.new_label();
            self.a.cmp_mi32(RCX, VEC_STATE, STATE_DEV_DIRTY);
            self.a.jcc(Cc::Ne, lbl_sync_ok);
            if is_elem && i == 0 && !dst_is_read {
                // Only skip sync if full overwrite (eff_off == 0 && len == dst.len)!
                self.a.mov_rm(RAX, RBP, off_base);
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
        if is_elem {
            // If dst was SYNCED or DEV_DIRTY, mark HOST_DIRTY (3).
            self.a.mov_rm(RCX, RBP, self.slot_off(plan.accesses[0].vec));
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

    fn emit_vec_worker(&mut self, w: DeferredVecWorker) {
        self.a.bind(w.lbl);
        // Win64 entry: rcx = worker_id, rdx = n_threads, r8 = ctx_ptr (grows downward!)
        // Save RBX, RSI, RDI, R12, R13, R14, R15 (7 pushes -> +1 ret = 8 even!)
        self.a.push(RBX);
        self.a.push(RSI);
        self.a.push(RDI);
        self.a.push(R12);
        self.a.push(R13);
        self.a.push(R14);
        self.a.push(R15);

        let n_acc = w.plan.accesses.len();
        let n_sc = w.plan.scalars.len();
        let depth = match &w.plan.kind {
            VecLoopKind::Elementwise { expr } => vec_expr_depth(expr),
            VecLoopKind::ReduceSum { term, .. } => vec_expr_depth(term),
        };
        let extra_vec_slots = n_acc.saturating_sub(6);
        let spill_slots = depth * 2 + 22; // +16 live ymm save +4 scratch/trig slots
        let sub_bytes = (((extra_vec_slots + n_sc + 4) * 8 + spill_slots * 32 + 128 + 15) & !15) + 8;
        self.a.push(RBP);
        self.a.mov_rr(RBP, RSP);
        self.a.sub_ri(RSP, sub_bytes as i32);

        // Compute slice [start_i, end_i) for worker_id
        self.a.mov_rr(R14, RCX); // worker_id
        self.a.mov_rr(R15, RDX); // n_threads
        self.a.mov_rr(R12, R8); // ctx_ptr (grows downward: ctx[i] at [r12 - i*8])
        self.a.mov_rm(R13, R12, 0); // total_len

        // start_i = (worker_id * total_len) / n_threads
        self.a.mov_rr(RAX, R14);
        self.a.mul_r(R13);
        self.a.div_r(R15);
        self.a.mov_rr(RBX, RAX); // RBX = start_i

        // end_i = ((worker_id + 1) * total_len) / n_threads
        self.a.lea_rm(RAX, R14, 1);
        self.a.mul_r(R13);
        self.a.div_r(R15);
        self.a.sub_rr(RAX, RBX); // RAX = my_len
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
        let spill_ymm_base = extra_vec_base - (extra_vec_slots as i32) * 8 - 32;

        // Copy scalars from ctx into worker local slots (or ymm12..15)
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

        // Load and advance vector pointers by start_i * elem_bytes
        self.a.shl_ri(RBX, elem_shift);
        for i in 0..n_acc {
            self.a
                .mov_rm(RAX, R12, -((1 + i) as i32) * 8);
            self.a.add_rr(RAX, RBX);
            if i < VEC_PTR_REGS.len() {
                self.a.mov_rr(VEC_PTR_REGS[i], RAX);
            } else {
                self.a
                    .mov_mr(RBP, extra_vec_base - ((i - 6) as i32) * 8, RAX);
            }
        }

        // Preserve R12 (ctx_ptr), R14 (worker_id) across loop; RCX = my_len
        let lbl_tail4 = self.a.new_label();
        let lbl_tail1 = self.a.new_label();
        let lbl_done = self.a.new_label();

        match &w.plan.kind {
            VecLoopKind::Elementwise { expr } => {
                self.a.cmp_ri(RCX, unroll_w);
                self.a.jcc(Cc::B, lbl_tail4);
                let lbl_l16 = self.a.new_label();
                self.a.bind(lbl_l16);
                for k in 0..4i32 {
                    self.eval_vec_expr(
                        expr,
                        is_f32,
                        true,
                        k * 32,
                        0,
                        reg_limit,
                        w.cached_scalars,
                        scalar_base,
                        extra_vec_base,
                        spill_ymm_base,
                        0,
                    );
                    self.store_vec_elem0(is_f32, true, k * 32, 0);
                }
                self.step_vec_ptrs(n_acc, 128, extra_vec_base);
                self.a.sub_ri(RCX, unroll_w);
                self.a.cmp_ri(RCX, unroll_w);
                self.a.jcc(Cc::Ae, lbl_l16);

                self.a.bind(lbl_tail4);
                self.a.cmp_ri(RCX, lane_w);
                self.a.jcc(Cc::B, lbl_tail1);
                let lbl_l4 = self.a.new_label();
                self.a.bind(lbl_l4);
                self.eval_vec_expr(
                    expr,
                    is_f32,
                    true,
                    0,
                    0,
                    reg_limit,
                    w.cached_scalars,
                    scalar_base,
                    extra_vec_base,
                    spill_ymm_base,
                    0,
                );
                self.store_vec_elem0(is_f32, true, 0, 0);
                self.step_vec_ptrs(n_acc, 32, extra_vec_base);
                self.a.sub_ri(RCX, lane_w);
                self.a.cmp_ri(RCX, lane_w);
                self.a.jcc(Cc::Ae, lbl_l4);

                self.a.bind(lbl_tail1);
                self.a.test_rr(RCX, RCX);
                self.a.jcc(Cc::E, lbl_done);
                let lbl_l1 = self.a.new_label();
                self.a.bind(lbl_l1);
                self.eval_vec_expr(
                    expr,
                    is_f32,
                    false,
                    0,
                    0,
                    reg_limit,
                    w.cached_scalars,
                    scalar_base,
                    extra_vec_base,
                    spill_ymm_base,
                    0,
                );
                self.store_vec_elem0(is_f32, false, 0, 0);
                self.step_vec_ptrs(n_acc, elem_bytes, extra_vec_base);
                self.a.dec_r(RCX);
                self.a.jcc(Cc::Ne, lbl_l1);
            }
            VecLoopKind::ReduceSum { term, .. } => {
                self.a.vxorpd_rr(0, 0, 0, true);
                self.a.vxorpd_rr(1, 1, 1, true);
                self.a.vxorpd_rr(2, 2, 2, true);
                self.a.vxorpd_rr(3, 3, 3, true);

                self.a.cmp_ri(RCX, unroll_w);
                self.a.jcc(Cc::B, lbl_tail4);
                let lbl_l16 = self.a.new_label();
                self.a.bind(lbl_l16);
                for k in 0..4u8 {
                    self.accum_vec_term(
                        term,
                        is_f32,
                        true,
                        (k as i32) * 32,
                        k,
                        4,
                        reg_limit,
                        w.cached_scalars,
                        scalar_base,
                        extra_vec_base,
                        spill_ymm_base,
                        w.has_trig,
                    );
                }
                self.step_vec_ptrs(n_acc, 128, extra_vec_base);
                self.a.sub_ri(RCX, unroll_w);
                self.a.cmp_ri(RCX, unroll_w);
                self.a.jcc(Cc::Ae, lbl_l16);

                self.a.bind(lbl_tail4);
                let lbl_hsum = self.a.new_label();
                self.a.cmp_ri(RCX, lane_w);
                self.a.jcc(Cc::B, lbl_hsum);
                let lbl_l4 = self.a.new_label();
                self.a.bind(lbl_l4);
                self.accum_vec_term(
                    term,
                    is_f32,
                    true,
                    0,
                    0,
                    4,
                    reg_limit,
                    w.cached_scalars,
                    scalar_base,
                    extra_vec_base,
                    spill_ymm_base,
                    w.has_trig,
                );
                self.step_vec_ptrs(n_acc, 32, extra_vec_base);
                self.a.sub_ri(RCX, lane_w);
                self.a.cmp_ri(RCX, lane_w);
                self.a.jcc(Cc::Ae, lbl_l4);

                self.a.bind(lbl_hsum);
                if is_f32 {
                    self.a.hsum_ymm0_to_3_f32();
                } else {
                    self.a.hsum_ymm0_to_3();
                }

                self.a.bind(lbl_tail1);
                self.a.test_rr(RCX, RCX);
                let lbl_store = self.a.new_label();
                self.a.jcc(Cc::E, lbl_store);
                let lbl_l1 = self.a.new_label();
                self.a.bind(lbl_l1);
                self.accum_vec_term(
                    term,
                    is_f32,
                    false,
                    0,
                    0,
                    4,
                    reg_limit,
                    w.cached_scalars,
                    scalar_base,
                    extra_vec_base,
                    spill_ymm_base,
                    w.has_trig,
                );
                self.step_vec_ptrs(n_acc, elem_bytes, extra_vec_base);
                self.a.dec_r(RCX);
                self.a.jcc(Cc::Ne, lbl_l1);

                self.a.bind(lbl_store);
                let p_off = -((1 + n_acc + n_sc) as i32) * 8;
                self.a.mov_rr(RAX, R14);
                self.a.shl_ri(RAX, 3);
                self.a.mov_rr(RDX, R12);
                self.a.sub_rr(RDX, RAX);
                self.a.vmovsd_store(MemBase::Reg(RDX), p_off, 0);
                self.a.jmp(lbl_done);

                self.a.bind(lbl_empty);
                // Store 0.0 into partial[worker_id] if empty slice
                let p_off = -((1 + n_acc + n_sc) as i32) * 8;
                self.a.mov_rr(RAX, R14);
                self.a.shl_ri(RAX, 3);
                self.a.mov_rr(RDX, R12);
                self.a.sub_rr(RDX, RAX);
                self.a.mov_mi32(RDX, p_off, 0);
            }
        }
        if matches!(w.plan.kind, VecLoopKind::Elementwise { .. }) {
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

    fn load_vec_elem(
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

    fn store_vec_elem0(&mut self, is_f32: bool, l: bool, disp: i32, src_reg: u8) {
        let base = VEC_PTR_REGS[0];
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

    fn step_vec_ptrs(&mut self, n_vecs: usize, step: i32, extra_vec_base: i32) {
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
    fn accum_vec_term(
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
    fn eval_vec_expr(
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
                        spill_ymm_base,
                        spill_depth,
                    );
                    if is_f32 {
                        self.a.vsqrtps(dst, dst, l);
                    } else {
                        self.a.vsqrt(dst, dst, l);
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
                        spill_ymm_base,
                        spill_depth,
                    );
                }
                VecBuiltin::Sin | VecBuiltin::Cos | VecBuiltin::Exp | VecBuiltin::Log => {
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
                        (VecBuiltin::Sin, true) => self.rt.sin_ymm_f32,
                        (VecBuiltin::Cos, true) => self.rt.cos_ymm_f32,
                        (VecBuiltin::Exp, true) => self.rt.exp_ymm_f32,
                        (VecBuiltin::Log, true) => self.rt.log_ymm_f32,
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
    fn eval_vec_bin(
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

    fn save_ymm(&mut self, reg: u8, off: i32, l: bool) {
        if l {
            self.a.vmovupd_store(MemBase::Reg(RBP), off, reg);
        } else {
            self.a.vmovsd_store(MemBase::Reg(RBP), off, reg);
        }
    }

    fn restore_ymm(&mut self, reg: u8, off: i32, l: bool) {
        if l {
            self.a.vmovupd_load(reg, MemBase::Reg(RBP), off);
        } else {
            self.a.vmovsd_load(reg, MemBase::Reg(RBP), off);
        }
    }

    // --- Runtime Helpers (Trig, RC/Trace, Thread Pool, CUDA, Vec, Str, Print) ---
    fn emit_runtime_helpers(&mut self) {
        self.emit_trig_helpers();
        self.emit_trig_f32_helpers();
        self.emit_rc_and_trace_helpers();
        self.emit_pool_and_cuda_helpers();
        self.emit_vec_and_math_helpers();
        self.emit_nonmath_helpers();
    }

    fn emit_trig_f32_helpers(&mut self) {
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

    fn emit_rc_and_trace_helpers(&mut self) {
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

    fn emit_trig_helpers(&mut self) {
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

    fn emit_pool_and_cuda_helpers(&mut self) {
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
            (DATA_CUDA_K_MATMUL32, self.rt.s_k_matmul32),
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

    fn emit_vec_and_math_helpers(&mut self) {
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

    fn emit_alloc_vec_helper(&mut self, lbl: Label, is_f32: bool) {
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

    fn emit_sum_helpers(&mut self, worker_lbl: Label, main_lbl: Label, is_f32: bool) {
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

    fn emit_dot_helpers(&mut self, worker_lbl: Label, main_lbl: Label, is_f32: bool) {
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

    fn emit_matmul_helpers(&mut self, worker_lbl: Label, main_lbl: Label, is_f32: bool) {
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
            if is_f32 {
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
        if is_f32 {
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

    fn emit_nonmath_helpers(&mut self) {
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
        self.a.call_iat(Import::WriteFile);
        self.a.bind(lbl_pstr_nl);
        self.a.mov_mb_i8(RSP, 48, b'\n');
        self.a.mov_r_rip(RCX, Target::Data(DATA_STDOUT));
        self.a.lea_rm(RDX, RSP, 48);
        self.a.mov_ri32(R8, 1);
        self.a.lea_rm(R9, RSP, 40);
        self.a.mov_mi32(RSP, 32, 0);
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

    fn emit_print_num_helper(&mut self) {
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

    fn emit_u64_decimal(&mut self, val_reg: u8) {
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

    fn emit_frac12(&mut self, frac_reg: u8) {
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

impl Asm {
    fn add_rm_safe(&mut self, dst: u8, base: u8, disp: i32) {
        self.emit_rex(true, dst, 0, base);
        self.text.push(0x03);
        self.emit_modrm_mem(dst, MemBase::Reg(base), disp);
    }
}

pub fn dump_ptx(prog: &TypedProgram) -> String {
    let mut plans = Vec::new();
    collect_plans_stmts(&prog.stmts, &mut plans);
    for f in &prog.fns {
        collect_plans_stmts(&f.body, &mut plans);
    }
    let mut ptx_src = ptx::emit_ptx_module(&plans);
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
    let ptx_src = ptx::emit_ptx_module(&plans);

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
        matmul32: a.new_label(),
        matmul32_worker: a.new_label(),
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
        exp_ymm_f32: a.new_label(),
        log_ymm_f32: a.new_label(),
        sin_ymm_f32: a.new_label(),
        cos_ymm_f32: a.new_label(),
        sincos_ymm_f32: a.new_label(),
        abs_mask: a.intern_f64_bits(0x7FFF_FFFF_FFFF_FFFF),
        neg_mask: a.intern_f64_bits(0x8000_0000_0000_0000),
        abs_mask_f32: a.intern_f32_bits(0x7FFF_FFFF),
        neg_mask_f32: a.intern_f32_bits(0x8000_0000),
        one: a.intern_f64(1.0),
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
        t_gpu_fp64: a.intern_raw(b"GPU-PTX-FP64\0"),
        t_gpu_fp32: a.intern_raw(b"GPU-PTX-FP32\0"),
        t_gpu_wmma: a.intern_raw(b"GPU-PTX-WMMA\0"),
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

fn vec_expr_has_trig(e: &VecExpr) -> bool {
    match e {
        VecExpr::Unary { expr, .. } => vec_expr_has_trig(expr),
        VecExpr::Binary { lhs, rhs, .. } => vec_expr_has_trig(lhs) || vec_expr_has_trig(rhs),
        VecExpr::Builtin { op, args } => {
            matches!(
                op,
                VecBuiltin::Sin | VecBuiltin::Cos | VecBuiltin::Exp | VecBuiltin::Log
            ) || args.iter().any(vec_expr_has_trig)
        }
        VecExpr::Fma { a, b, c, .. } => {
            vec_expr_has_trig(a) || vec_expr_has_trig(b) || vec_expr_has_trig(c)
        }
        _ => false,
    }
}

fn vec_expr_reads_vec(e: &VecExpr, dst_vec: VarId, accesses: &[VecAccess]) -> bool {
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
        TypedExprKind::Binary { lhs, rhs, .. } => {
            if lhs.ty == Type::Str || rhs.ty == Type::Str {
                None
            } else {
                Some(pure_reg_depth(lhs)?.max(1 + pure_reg_depth(rhs)?))
            }
        }
        TypedExprKind::Builtin { op, args } => match op {
            Builtin::Sqrt | Builtin::Abs => pure_reg_depth(&args[0]).map(|d| d.max(2)),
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
        TypedStmt::Return(None) => 1,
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
        TypedStmt::VecLoop(p) => {
            let d = match &p.kind {
                VecLoopKind::Elementwise { expr } => vec_expr_depth(expr),
                VecLoopKind::ReduceSum { term, .. } => vec_expr_depth(term),
            };
            (p.accesses.len(), p.scalars.len(), d)
        }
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
        VecExpr::Const(_) | VecExpr::VecElem(_) | VecExpr::Scalar(_) => 1,
        VecExpr::Unary { expr, .. } => 1 + vec_expr_depth(expr),
        VecExpr::Binary { lhs, rhs, .. } => {
            1 + vec_expr_depth(lhs).max(1 + vec_expr_depth(rhs))
        }
        VecExpr::Builtin { args, .. } => {
            1 + args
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
        TypedStmt::Print(e) | TypedStmt::Expr(e) | TypedStmt::Return(Some(e)) => {
            count_expr_vars(e, out)
        }
        TypedStmt::Return(None) | TypedStmt::VecLoop(_) => {}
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
            is_f32: false,
            kind: VecLoopKind::ReduceSum {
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
        let ptx = dump_ptx(&prog);
        assert!(ptx.contains("k_vp_0") && ptx.contains("k_matmul32") && !ptx.ends_with('\0'));
        let exe = compile(&prog, CompileOptions { trace_tier: true }).unwrap();
        assert_eq!(&exe[0..2], b"MZ");
        assert!(exe.windows(3).any(|w| w == [0xC5, 0xF8, 0x77]));
        assert!(exe
            .windows(4)
            .any(|w| w[0] == 0xC4 && (w[1] & 0x1F) == 2 && (w[2] & 0x84) == 0x84 && w[3] == 0xB8));
        assert!(exe.windows(6).any(|w| w == b"k_vp_0"));
        assert!(exe.windows(12).any(|w| w == b"GPU-PTX-WMMA"));
    }
}
