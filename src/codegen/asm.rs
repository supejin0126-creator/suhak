use super::*;

#[derive(Clone, Copy)]
pub(super) enum Cc {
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
pub(super) enum Target {
    Rdata(u32),
    Data(u32),
    Iat(Import),
}

#[derive(Clone, Copy)]
pub(super) struct Label(usize);

#[derive(Clone, Copy)]
pub(super) enum MemBase {
    Reg(u8),
    Sib { base: u8, idx: u8, scale: u8 },
}

pub(super) struct Asm {
    pub(super) text: Vec<u8>,
    rdata: Vec<u8>,
    consts: HashMap<u64, u32>,
    consts32: HashMap<u32, u32>,
    strings: HashMap<String, u32>,
    patches: Vec<(usize, usize, Target)>,
    labels: Vec<Option<usize>>,
    fixups: Vec<(usize, usize, usize)>,
}

impl Asm {
    pub(super) fn new() -> Self {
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

    pub(super) fn new_label(&mut self) -> Label {
        let id = self.labels.len();
        self.labels.push(None);
        Label(id)
    }

    pub(super) fn bind(&mut self, lbl: Label) {
        self.labels[lbl.0] = Some(self.text.len());
    }

    pub(super) fn intern_f64_bits(&mut self, bits: u64) -> u32 {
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

    pub(super) fn intern_f64(&mut self, v: f64) -> u32 {
        self.intern_f64_bits(v.to_bits())
    }

    pub(super) fn intern_f32_bits(&mut self, bits: u32) -> u32 {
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

    pub(super) fn intern_f32(&mut self, v: f32) -> u32 {
        self.intern_f32_bits(v.to_bits())
    }

    pub(super) fn intern_bytes_32(&mut self, bytes: &[u8]) -> u32 {
        while self.rdata.len() & 31 != 0 {
            self.rdata.push(0);
        }
        let off = self.rdata.len() as u32;
        self.rdata.extend_from_slice(bytes);
        off
    }

    pub(super) fn intern_str(&mut self, s: &str) -> u32 {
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

    pub(super) fn intern_raw(&mut self, bytes: &[u8]) -> u32 {
        let off = self.rdata.len() as u32;
        self.rdata.extend_from_slice(bytes);
        off
    }

    pub(super) fn emit_rex(&mut self, w: bool, r: u8, x: u8, b: u8) {
        let byte = 0x40
            | ((w as u8) << 3)
            | (((r >> 3) & 1) << 2)
            | (((x >> 3) & 1) << 1)
            | ((b >> 3) & 1);
        if byte != 0x40 {
            self.text.push(byte);
        }
    }

    pub(super) fn emit_modrm_mem(&mut self, reg: u8, mem: MemBase, disp: i32) {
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
    pub(super) fn emit_vex(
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
    pub(super) fn vex_rr(&mut self, map: u8, w: bool, l: bool, pp: u8, op: u8, reg: u8, vvvv: u8, rm: u8) {
        self.emit_vex(map, w, l, pp, reg, vvvv, 0, rm);
        self.text.push(op);
        self.text.push(0xC0 | ((reg & 7) << 3) | (rm & 7));
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn vex_rm(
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
    pub(super) fn vex_rip(&mut self, map: u8, w: bool, l: bool, pp: u8, op: u8, reg: u8, vvvv: u8, tgt: Target) {
        self.emit_vex(map, w, l, pp, reg, vvvv, 0, 0);
        self.text.push(op);
        self.text.push(((reg & 7) << 3) | 5);
        let disp_off = self.text.len();
        self.text.extend_from_slice(&0i32.to_le_bytes());
        self.patches.push((disp_off, self.text.len(), tgt));
    }

    // --- Basic x86-64 instructions ---
    pub(super) fn push(&mut self, r: u8) {
        self.emit_rex(false, 0, 0, r);
        self.text.push(0x50 + (r & 7));
    }
    pub(super) fn pop(&mut self, r: u8) {
        self.emit_rex(false, 0, 0, r);
        self.text.push(0x58 + (r & 7));
    }
    pub(super) fn ret(&mut self) {
        self.text.push(0xC3);
    }
    pub(super) fn pause(&mut self) {
        self.text.extend_from_slice(&[0xF3, 0x90]);
    }
    pub(super) fn mov_rr(&mut self, dst: u8, src: u8) {
        self.emit_rex(true, src, 0, dst);
        self.text.push(0x89);
        self.text.push(0xC0 | ((src & 7) << 3) | (dst & 7));
    }
    pub(super) fn mov_ri64(&mut self, dst: u8, imm: u64) {
        self.emit_rex(true, 0, 0, dst);
        self.text.push(0xB8 + (dst & 7));
        self.text.extend_from_slice(&imm.to_le_bytes());
    }
    pub(super) fn mov_ri32(&mut self, dst: u8, imm: u32) {
        self.emit_rex(false, 0, 0, dst);
        self.text.push(0xB8 + (dst & 7));
        self.text.extend_from_slice(&imm.to_le_bytes());
    }
    pub(super) fn mov_rm(&mut self, dst: u8, base: u8, disp: i32) {
        self.emit_rex(true, dst, 0, base);
        self.text.push(0x8B);
        self.emit_modrm_mem(dst, MemBase::Reg(base), disp);
    }
    pub(super) fn mov_rm32(&mut self, dst: u8, base: u8, disp: i32) {
        self.emit_rex(false, dst, 0, base);
        self.text.push(0x8B);
        self.emit_modrm_mem(dst, MemBase::Reg(base), disp);
    }
    pub(super) fn mov_mr(&mut self, base: u8, disp: i32, src: u8) {
        self.emit_rex(true, src, 0, base);
        self.text.push(0x89);
        self.emit_modrm_mem(src, MemBase::Reg(base), disp);
    }
    pub(super) fn mov_sib_mr(&mut self, base: u8, idx: u8, scale: u8, disp: i32, src: u8) {
        self.emit_rex(true, src, idx, base);
        self.text.push(0x89);
        self.emit_modrm_mem(src, MemBase::Sib { base, idx, scale }, disp);
    }
    pub(super) fn mov_sib_rm(&mut self, dst: u8, base: u8, idx: u8, scale: u8, disp: i32) {
        self.emit_rex(true, dst, idx, base);
        self.text.push(0x8B);
        self.emit_modrm_mem(dst, MemBase::Sib { base, idx, scale }, disp);
    }
    pub(super) fn mov_mi32(&mut self, base: u8, disp: i32, imm: i32) {
        self.emit_rex(true, 0, 0, base);
        self.text.push(0xC7);
        self.emit_modrm_mem(0, MemBase::Reg(base), disp);
        self.text.extend_from_slice(&imm.to_le_bytes());
    }
    pub(super) fn mov_mb_i8(&mut self, base: u8, disp: i32, imm: u8) {
        self.emit_rex(false, 0, 0, base);
        self.text.push(0xC6);
        self.emit_modrm_mem(0, MemBase::Reg(base), disp);
        self.text.push(imm);
    }
    pub(super) fn mov_mb_reg8(&mut self, base: u8, disp: i32, src: u8) {
        if src >= 4 || base >= 8 {
            self.text
                .push(0x40 | (((src >> 3) & 1) << 2) | ((base >> 3) & 1));
        }
        self.text.push(0x88);
        self.emit_modrm_mem(src, MemBase::Reg(base), disp);
    }
    pub(super) fn movzx_r64_mb(&mut self, dst: u8, mem: MemBase, disp: i32) {
        let (base, idx) = match mem {
            MemBase::Reg(b) => (b, 0),
            MemBase::Sib { base, idx, .. } => (base, idx),
        };
        self.emit_rex(true, dst, idx, base);
        self.text.extend_from_slice(&[0x0F, 0xB6]);
        self.emit_modrm_mem(dst, mem, disp);
    }
    pub(super) fn lea_rm(&mut self, dst: u8, base: u8, disp: i32) {
        self.emit_rex(true, dst, 0, base);
        self.text.push(0x8D);
        self.emit_modrm_mem(dst, MemBase::Reg(base), disp);
    }
    pub(super) fn lea_rip(&mut self, dst: u8, tgt: Target) {
        self.emit_rex(true, dst, 0, 0);
        self.text.push(0x8D);
        self.text.push(((dst & 7) << 3) | 5);
        let disp_off = self.text.len();
        self.text.extend_from_slice(&0i32.to_le_bytes());
        self.patches.push((disp_off, self.text.len(), tgt));
    }
    pub(super) fn lea_lbl(&mut self, dst: u8, lbl: Label) {
        self.emit_rex(true, dst, 0, 0);
        self.text.push(0x8D);
        self.text.push(((dst & 7) << 3) | 5);
        let disp_off = self.text.len();
        self.text.extend_from_slice(&0i32.to_le_bytes());
        self.fixups.push((disp_off, self.text.len(), lbl.0));
    }
    pub(super) fn mov_r_rip(&mut self, dst: u8, tgt: Target) {
        self.emit_rex(true, dst, 0, 0);
        self.text.push(0x8B);
        self.text.push(((dst & 7) << 3) | 5);
        let disp_off = self.text.len();
        self.text.extend_from_slice(&0i32.to_le_bytes());
        self.patches.push((disp_off, self.text.len(), tgt));
    }
    pub(super) fn alu_ri32(&mut self, subop: u8, dst: u8, imm: i32) {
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
    pub(super) fn add_ri(&mut self, dst: u8, imm: i32) {
        self.alu_ri32(0, dst, imm);
    }
    pub(super) fn sub_ri(&mut self, dst: u8, imm: i32) {
        self.alu_ri32(5, dst, imm);
    }
    pub(super) fn and_ri(&mut self, dst: u8, imm: i32) {
        self.alu_ri32(4, dst, imm);
    }
    pub(super) fn cmp_ri(&mut self, dst: u8, imm: i32) {
        self.alu_ri32(7, dst, imm);
    }
    pub(super) fn shl_ri(&mut self, dst: u8, imm: u8) {
        self.emit_rex(true, 0, 0, dst);
        self.text.extend_from_slice(&[0xC1, 0xE0 | (dst & 7), imm]);
    }
    pub(super) fn shr_ri(&mut self, dst: u8, imm: u8) {
        self.emit_rex(true, 0, 0, dst);
        self.text.extend_from_slice(&[0xC1, 0xE8 | (dst & 7), imm]);
    }
    pub(super) fn or_rr(&mut self, dst: u8, src: u8) {
        self.emit_rex(true, src, 0, dst);
        self.text.push(0x09);
        self.text.push(0xC0 | ((src & 7) << 3) | (dst & 7));
    }
    pub(super) fn add_rr(&mut self, dst: u8, src: u8) {
        self.emit_rex(true, src, 0, dst);
        self.text.push(0x01);
        self.text.push(0xC0 | ((src & 7) << 3) | (dst & 7));
    }
    pub(super) fn sub_rr(&mut self, dst: u8, src: u8) {
        self.emit_rex(true, src, 0, dst);
        self.text.push(0x29);
        self.text.push(0xC0 | ((src & 7) << 3) | (dst & 7));
    }
    pub(super) fn cmp_rr(&mut self, lhs: u8, rhs: u8) {
        self.emit_rex(true, rhs, 0, lhs);
        self.text.push(0x39);
        self.text.push(0xC0 | ((rhs & 7) << 3) | (lhs & 7));
    }
    pub(super) fn cmp_rm(&mut self, lhs: u8, base: u8, disp: i32) {
        self.emit_rex(true, lhs, 0, base);
        self.text.push(0x3B);
        self.emit_modrm_mem(lhs, MemBase::Reg(base), disp);
    }
    pub(super) fn cmp_mi32(&mut self, base: u8, disp: i32, imm: i32) {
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
    pub(super) fn add_mi(&mut self, base: u8, disp: i32, imm: i32) {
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
    pub(super) fn and_rr(&mut self, dst: u8, src: u8) {
        self.emit_rex(true, src, 0, dst);
        self.text.push(0x21);
        self.text.push(0xC0 | ((src & 7) << 3) | (dst & 7));
    }
    pub(super) fn test_rr(&mut self, a: u8, b: u8) {
        self.emit_rex(true, b, 0, a);
        self.text.push(0x85);
        self.text.push(0xC0 | ((b & 7) << 3) | (a & 7));
    }
    pub(super) fn test_r32(&mut self, a: u8, b: u8) {
        self.emit_rex(false, b, 0, a);
        self.text.push(0x85);
        self.text.push(0xC0 | ((b & 7) << 3) | (a & 7));
    }
    pub(super) fn xor_r32(&mut self, r: u8) {
        self.emit_rex(false, r, 0, r);
        self.text.push(0x31);
        self.text.push(0xC0 | ((r & 7) << 3) | (r & 7));
    }
    pub(super) fn xor_rr(&mut self, dst: u8, src: u8) {
        self.emit_rex(true, src, 0, dst);
        self.text.push(0x31);
        self.text.push(0xC0 | ((src & 7) << 3) | (dst & 7));
    }
    pub(super) fn lock_xadd_mr(&mut self, base: u8, disp: i32, src: u8) {
        self.text.push(0xF0);
        self.emit_rex(true, src, 0, base);
        self.text.extend_from_slice(&[0x0F, 0xC1]);
        self.emit_modrm_mem(src, MemBase::Reg(base), disp);
    }
    pub(super) fn inc_r(&mut self, r: u8) {
        self.emit_rex(true, 0, 0, r);
        self.text.push(0xFF);
        self.text.push(0xC0 | (r & 7));
    }
    pub(super) fn dec_r(&mut self, r: u8) {
        self.emit_rex(true, 0, 0, r);
        self.text.push(0xFF);
        self.text.push(0xC8 | (r & 7));
    }
    pub(super) fn inc_m(&mut self, base: u8, disp: i32) {
        self.emit_rex(true, 0, 0, base);
        self.text.push(0xFF);
        self.emit_modrm_mem(0, MemBase::Reg(base), disp);
    }
    pub(super) fn dec_m(&mut self, base: u8, disp: i32) {
        self.emit_rex(true, 0, 0, base);
        self.text.push(0xFF);
        self.emit_modrm_mem(1, MemBase::Reg(base), disp);
    }
    pub(super) fn shl_r_cl(&mut self, r: u8) {
        self.emit_rex(true, 0, 0, r);
        self.text.push(0xD3);
        self.text.push(0xE0 | (r & 7));
    }
    pub(super) fn shr_r_cl(&mut self, r: u8) {
        self.emit_rex(true, 0, 0, r);
        self.text.push(0xD3);
        self.text.push(0xE8 | (r & 7));
    }
    pub(super) fn neg_r32(&mut self, r: u8) {
        self.emit_rex(false, 0, 0, r);
        self.text.push(0xF7);
        self.text.push(0xD8 | (r & 7));
    }
    pub(super) fn imul_rr(&mut self, dst: u8, src: u8) {
        self.emit_rex(true, dst, 0, src);
        self.text
            .extend_from_slice(&[0x0F, 0xAF, 0xC0 | ((dst & 7) << 3) | (src & 7)]);
    }
    pub(super) fn mul_r(&mut self, r: u8) {
        self.emit_rex(true, 0, 0, r);
        self.text.push(0xF7);
        self.text.push(0xE0 | (r & 7));
    }
    pub(super) fn div_r(&mut self, r: u8) {
        self.emit_rex(true, 0, 0, r);
        self.text.push(0xF7);
        self.text.push(0xF0 | (r & 7));
    }
    pub(super) fn setcc(&mut self, cc: Cc, r8: u8) {
        self.text
            .extend_from_slice(&[0x0F, 0x90 + (cc as u8), 0xC0 | (r8 & 7)]);
    }
    pub(super) fn and_r8(&mut self, dst: u8, src: u8) {
        self.text
            .extend_from_slice(&[0x20, 0xC0 | ((src & 7) << 3) | (dst & 7)]);
    }
    pub(super) fn or_r8(&mut self, dst: u8, src: u8) {
        self.text
            .extend_from_slice(&[0x08, 0xC0 | ((src & 7) << 3) | (dst & 7)]);
    }
    pub(super) fn movzx_r32_r8(&mut self, dst: u8, src: u8) {
        self.emit_rex(false, dst, 0, src);
        self.text
            .extend_from_slice(&[0x0F, 0xB6, 0xC0 | ((dst & 7) << 3) | (src & 7)]);
    }

    pub(super) fn jmp(&mut self, lbl: Label) {
        self.text.push(0xE9);
        let disp_off = self.text.len();
        self.text.extend_from_slice(&0i32.to_le_bytes());
        self.fixups.push((disp_off, self.text.len(), lbl.0));
    }
    pub(super) fn jcc(&mut self, cc: Cc, lbl: Label) {
        self.text.push(0x0F);
        self.text.push(0x80 + (cc as u8));
        let disp_off = self.text.len();
        self.text.extend_from_slice(&0i32.to_le_bytes());
        self.fixups.push((disp_off, self.text.len(), lbl.0));
    }
    pub(super) fn jo(&mut self, lbl: Label) {
        self.text.extend_from_slice(&[0x0F, 0x80]);
        let disp_off = self.text.len();
        self.text.extend_from_slice(&0i32.to_le_bytes());
        self.fixups.push((disp_off, self.text.len(), lbl.0));
    }
    pub(super) fn call_lbl(&mut self, lbl: Label) {
        self.text.push(0xE8);
        let disp_off = self.text.len();
        self.text.extend_from_slice(&0i32.to_le_bytes());
        self.fixups.push((disp_off, self.text.len(), lbl.0));
    }
    pub(super) fn call_r(&mut self, r: u8) {
        self.emit_rex(false, 0, 0, r);
        self.text.extend_from_slice(&[0xFF, 0xD0 | (r & 7)]);
    }
    pub(super) fn call_iat(&mut self, imp: Import) {
        self.vzeroupper();
        self.text.extend_from_slice(&[0xFF, 0x15]);
        let disp_off = self.text.len();
        self.text.extend_from_slice(&0i32.to_le_bytes());
        self.patches
            .push((disp_off, self.text.len(), Target::Iat(imp)));
    }

    // --- AVX / AVX2 / FMA3 instructions ---
    pub(super) fn vzeroupper(&mut self) {
        self.text.extend_from_slice(&[0xC5, 0xF8, 0x77]);
    }
    pub(super) fn vmovapd_rr(&mut self, dst: u8, src: u8, l: bool) {
        self.vex_rr(1, false, l, 1, 0x28, dst, 0, src);
    }
    pub(super) fn vxorpd_rr(&mut self, dst: u8, a: u8, b: u8, l: bool) {
        self.vex_rr(1, false, l, 1, 0x57, dst, a, b);
    }
    pub(super) fn vandpd_rr(&mut self, dst: u8, a: u8, b: u8, l: bool) {
        self.vex_rr(1, false, l, 1, 0x54, dst, a, b);
    }
    pub(super) fn vpand(&mut self, dst: u8, a: u8, b: u8, l: bool) {
        self.vex_rr(1, false, l, 1, 0xDB, dst, a, b);
    }
    pub(super) fn vpor(&mut self, dst: u8, a: u8, b: u8, l: bool) {
        self.vex_rr(1, false, l, 1, 0xEB, dst, a, b);
    }
    pub(super) fn vpxor(&mut self, dst: u8, a: u8, b: u8, l: bool) {
        self.vex_rr(1, false, l, 1, 0xEF, dst, a, b);
    }
    pub(super) fn vpaddq(&mut self, dst: u8, a: u8, b: u8) {
        self.vex_rr(1, false, true, 1, 0xD4, dst, a, b);
    }
    pub(super) fn vpmuludq(&mut self, dst: u8, a: u8, b: u8) {
        self.vex_rr(1, false, true, 1, 0xF4, dst, a, b);
    }
    pub(super) fn vpermps(&mut self, dst: u8, idx: u8, src: u8) {
        self.vex_rr(2, false, true, 1, 0x16, dst, idx, src);
    }
    pub(super) fn vinsertf128(&mut self, dst: u8, a: u8, b: u8, imm: u8) {
        self.vex_rr(3, false, true, 1, 0x18, dst, a, b);
        self.text.push(imm);
    }
    pub(super) fn vperm2f128(&mut self, dst: u8, a: u8, b: u8, imm: u8) {
        self.vex_rr(3, false, true, 1, 0x06, dst, a, b);
        self.text.push(imm);
    }
    pub(super) fn vpsllq(&mut self, dst: u8, src: u8, imm: u8, l: bool) {
        self.vex_rr(1, false, l, 1, 0x73, 6, dst, src);
        self.text.push(imm);
    }
    pub(super) fn vpsrlq(&mut self, dst: u8, src: u8, imm: u8, l: bool) {
        self.vex_rr(1, false, l, 1, 0x73, 2, dst, src);
        self.text.push(imm);
    }
    pub(super) fn vroundsd(&mut self, dst: u8, src: u8, imm: u8) {
        self.vex_rr(3, false, false, 1, 0x0B, dst, dst, src);
        self.text.push(imm);
    }
    pub(super) fn vroundpd(&mut self, dst: u8, src: u8, imm: u8) {
        self.vex_rr(3, false, true, 1, 0x09, dst, 0, src);
        self.text.push(imm);
    }
    pub(super) fn vcmppd(&mut self, dst: u8, a: u8, b: u8, imm: u8) {
        self.vex_rr(1, false, true, 1, 0xC2, dst, a, b);
        self.text.push(imm);
    }
    pub(super) fn vblendvpd(&mut self, dst: u8, a: u8, b: u8, mask: u8) {
        self.vex_rr(3, false, true, 1, 0x4B, dst, a, b);
        self.text.push(mask << 4);
    }
    pub(super) fn vmovmskpd(&mut self, dst_gpr: u8, src_ymm: u8) {
        self.vex_rr(1, false, true, 1, 0x50, dst_gpr, 0, src_ymm);
    }
    pub(super) fn vmovmskps(&mut self, dst_gpr: u8, src_ymm: u8) {
        self.vex_rr(1, false, true, 0, 0x50, dst_gpr, 0, src_ymm);
    }
    pub(super) fn vmovsd_load(&mut self, dst: u8, mem: MemBase, disp: i32) {
        self.vex_rm(1, false, false, 3, 0x10, dst, 0, mem, disp);
    }
    pub(super) fn vmovsd_store(&mut self, mem: MemBase, disp: i32, src: u8) {
        self.vex_rm(1, false, false, 3, 0x11, src, 0, mem, disp);
    }
    pub(super) fn vmovsd_rip(&mut self, dst: u8, tgt: Target) {
        self.vex_rip(1, false, false, 3, 0x10, dst, 0, tgt);
    }
    pub(super) fn vmovupd_load(&mut self, dst: u8, mem: MemBase, disp: i32) {
        self.vex_rm(1, false, true, 1, 0x10, dst, 0, mem, disp);
    }
    pub(super) fn vmovupd_store(&mut self, mem: MemBase, disp: i32, src: u8) {
        self.vex_rm(1, false, true, 1, 0x11, src, 0, mem, disp);
    }
    pub(super) fn vmovupd_rip(&mut self, dst: u8, tgt: Target) {
        self.vex_rip(1, false, true, 1, 0x10, dst, 0, tgt);
    }
    pub(super) fn vbroadcastsd_m(&mut self, dst: u8, base: u8, disp: i32) {
        self.vex_rm(2, false, true, 1, 0x19, dst, 0, MemBase::Reg(base), disp);
    }
    pub(super) fn vbroadcastsd_rip(&mut self, dst: u8, tgt: Target) {
        self.vex_rip(2, false, true, 1, 0x19, dst, 0, tgt);
    }
    pub(super) fn vmovq_r_x(&mut self, dst: u8, src: u8) {
        self.vex_rr(1, true, false, 1, 0x7E, src, 0, dst);
    }
    pub(super) fn vmovq_x_r(&mut self, dst: u8, src: u8) {
        self.vex_rr(1, true, false, 1, 0x6E, dst, 0, src);
    }
    pub(super) fn vcvtsi2sd(&mut self, dst: u8, src_gpr: u8) {
        self.vex_rr(1, true, false, 3, 0x2A, dst, dst, src_gpr);
    }
    pub(super) fn vcvttsd2si(&mut self, dst_gpr: u8, src: u8) {
        self.vex_rr(1, true, false, 3, 0x2C, dst_gpr, 0, src);
    }
    pub(super) fn vcvtsd2si(&mut self, dst_gpr: u8, src: u8) {
        self.vex_rr(1, true, false, 3, 0x2D, dst_gpr, 0, src);
    }
    pub(super) fn vucomisd(&mut self, a: u8, b: u8) {
        self.vex_rr(1, false, false, 1, 0x2E, a, 0, b);
    }
    pub(super) fn vucomisd_rip(&mut self, a: u8, tgt: Target) {
        self.vex_rip(1, false, false, 1, 0x2E, a, 0, tgt);
    }
    pub(super) fn vsqrt(&mut self, dst: u8, src: u8, l: bool) {
        let pp = if l { 1 } else { 3 };
        let vvvv = if l { 0 } else { dst };
        self.vex_rr(1, false, l, pp, 0x51, dst, vvvv, src);
    }
    pub(super) fn vbin_rr(&mut self, op: u8, dst: u8, a: u8, b: u8, l: bool) {
        let pp = if l { 1 } else { 3 };
        self.vex_rr(1, false, l, pp, op, dst, a, b);
    }
    pub(super) fn vbin_rm(&mut self, op: u8, dst: u8, a: u8, mem: MemBase, disp: i32, l: bool) {
        let pp = if l { 1 } else { 3 };
        self.vex_rm(1, false, l, pp, op, dst, a, mem, disp);
    }
    pub(super) fn vfma213_rr(&mut self, op: FmaOp, a: u8, b: u8, c: u8, l: bool) {
        let opcode = match (op, l) {
            (FmaOp::Fmadd, true) => 0xA8,
            (FmaOp::Fmadd, false) => 0xA9,
            (FmaOp::Fmsub, true) => 0xAA,
            (FmaOp::Fmsub, false) => 0xAB,
        };
        self.vex_rr(2, true, l, 1, opcode, a, b, c);
    }
    pub(super) fn vfnmadd213_rr(&mut self, a: u8, b: u8, c: u8, l: bool) {
        let opcode = if l { 0xAC } else { 0xAD };
        self.vex_rr(2, true, l, 1, opcode, a, b, c);
    }
    pub(super) fn vfnmadd231_rr(&mut self, dst: u8, a: u8, b: u8, l: bool) {
        let opcode = if l { 0xBC } else { 0xBD };
        self.vex_rr(2, true, l, 1, opcode, dst, a, b);
    }
    pub(super) fn vfma231_rm(&mut self, dst: u8, a: u8, mem: MemBase, disp: i32, l: bool) {
        let opcode = if l { 0xB8 } else { 0xB9 };
        self.vex_rm(2, true, l, 1, opcode, dst, a, mem, disp);
    }
    pub(super) fn vfma231_rr(&mut self, dst: u8, a: u8, b: u8, l: bool) {
        let opcode = if l { 0xB8 } else { 0xB9 };
        self.vex_rr(2, true, l, 1, opcode, dst, a, b);
    }
    pub(super) fn vextractf128(&mut self, dst_xmm: u8, src_ymm: u8, imm: u8) {
        self.vex_rr(3, false, true, 1, 0x19, src_ymm, 0, dst_xmm);
        self.text.push(imm);
    }
    pub(super) fn vunpcklpd(&mut self, dst: u8, a: u8, b: u8, l: bool) {
        self.vex_rr(1, false, l, 1, 0x14, dst, a, b);
    }
    pub(super) fn vunpckhpd_l(&mut self, dst: u8, a: u8, b: u8, l: bool) {
        self.vex_rr(1, false, l, 1, 0x15, dst, a, b);
    }
    pub(super) fn vunpckhpd(&mut self, dst: u8, a: u8, b: u8) {
        self.vunpckhpd_l(dst, a, b, false);
    }
    pub(super) fn vunpcklps(&mut self, dst: u8, a: u8, b: u8, l: bool) {
        self.vex_rr(1, false, l, 0, 0x14, dst, a, b);
    }
    pub(super) fn vunpckhps(&mut self, dst: u8, a: u8, b: u8, l: bool) {
        self.vex_rr(1, false, l, 0, 0x15, dst, a, b);
    }
    pub(super) fn vshufps(&mut self, dst: u8, a: u8, b: u8, imm: u8, l: bool) {
        self.vex_rr(1, false, l, 0, 0xC6, dst, a, b);
        self.text.push(imm);
    }

    pub(super) fn hsum_ymm0_to_3(&mut self) {
        self.vbin_rr(0x58, 0, 0, 1, true);
        self.vbin_rr(0x58, 2, 2, 3, true);
        self.vbin_rr(0x58, 0, 0, 2, true);
        self.vextractf128(1, 0, 1);
        self.vex_rr(1, false, false, 1, 0x58, 0, 0, 1);
        self.vunpckhpd(1, 0, 0);
        self.vbin_rr(0x58, 0, 0, 1, false);
    }

    // --- FP32 (AVX2 + FMA3) instructions ---
    pub(super) fn vmovss_load(&mut self, dst: u8, mem: MemBase, disp: i32) {
        self.vex_rm(1, false, false, 2, 0x10, dst, 0, mem, disp);
    }
    pub(super) fn vmovss_store(&mut self, mem: MemBase, disp: i32, src: u8) {
        self.vex_rm(1, false, false, 2, 0x11, src, 0, mem, disp);
    }
    pub(super) fn vmovss_rip(&mut self, dst: u8, tgt: Target) {
        self.vex_rip(1, false, false, 2, 0x10, dst, 0, tgt);
    }
    pub(super) fn vmovups_load(&mut self, dst: u8, mem: MemBase, disp: i32) {
        self.vex_rm(1, false, true, 0, 0x10, dst, 0, mem, disp);
    }
    pub(super) fn vmovups_store(&mut self, mem: MemBase, disp: i32, src: u8) {
        self.vex_rm(1, false, true, 0, 0x11, src, 0, mem, disp);
    }
    pub(super) fn vbroadcastss_m(&mut self, dst: u8, base: u8, disp: i32) {
        self.vex_rm(2, false, true, 1, 0x18, dst, 0, MemBase::Reg(base), disp);
    }
    pub(super) fn vbroadcastss_rip(&mut self, dst: u8, tgt: Target) {
        self.vex_rip(2, false, true, 1, 0x18, dst, 0, tgt);
    }
    pub(super) fn vbroadcastss_x(&mut self, dst: u8, src_xmm: u8) {
        self.vex_rr(2, false, true, 1, 0x18, dst, 0, src_xmm);
    }
    pub(super) fn vcvtss2sd(&mut self, dst: u8, src: u8) {
        self.vex_rr(1, false, false, 2, 0x5A, dst, dst, src);
    }
    pub(super) fn vcvtsd2ss(&mut self, dst: u8, src: u8) {
        self.vex_rr(1, false, false, 3, 0x5A, dst, dst, src);
    }
    pub(super) fn vcvtps2pd(&mut self, dst_ymm: u8, src_xmm: u8) {
        self.vex_rr(1, false, true, 0, 0x5A, dst_ymm, 0, src_xmm);
    }
    pub(super) fn vmovd_r_x(&mut self, dst_gpr: u8, src_xmm: u8) {
        self.vex_rr(1, false, false, 1, 0x7E, src_xmm, 0, dst_gpr);
    }
    pub(super) fn vucomiss(&mut self, a: u8, b: u8) {
        self.vex_rr(1, false, false, 0, 0x2E, a, 0, b);
    }
    pub(super) fn vmovd_x_r(&mut self, dst_xmm: u8, src_gpr: u8) {
        self.vex_rr(1, false, false, 1, 0x6E, dst_xmm, 0, src_gpr);
    }
    pub(super) fn vxorps_rr(&mut self, dst: u8, a: u8, b: u8, l: bool) {
        self.vex_rr(1, false, l, 0, 0x57, dst, a, b);
    }
    pub(super) fn vandps_rr(&mut self, dst: u8, a: u8, b: u8, l: bool) {
        self.vex_rr(1, false, l, 0, 0x54, dst, a, b);
    }
    pub(super) fn vbinps_rr(&mut self, op: u8, dst: u8, a: u8, b: u8, l: bool) {
        let pp = if l { 0 } else { 2 };
        self.vex_rr(1, false, l, pp, op, dst, a, b);
    }
    pub(super) fn vbinps_rm(&mut self, op: u8, dst: u8, a: u8, mem: MemBase, disp: i32, l: bool) {
        let pp = if l { 0 } else { 2 };
        self.vex_rm(1, false, l, pp, op, dst, a, mem, disp);
    }
    pub(super) fn vsqrtps(&mut self, dst: u8, src: u8, l: bool) {
        let pp = if l { 0 } else { 2 };
        let vvvv = if l { 0 } else { dst };
        self.vex_rr(1, false, l, pp, 0x51, dst, vvvv, src);
    }
    pub(super) fn vfma213ps_rr(&mut self, op: FmaOp, a: u8, b: u8, c: u8, l: bool) {
        let opcode = match (op, l) {
            (FmaOp::Fmadd, true) => 0xA8,
            (FmaOp::Fmadd, false) => 0xA9,
            (FmaOp::Fmsub, true) => 0xAA,
            (FmaOp::Fmsub, false) => 0xAB,
        };
        self.vex_rr(2, false, l, 1, opcode, a, b, c);
    }
    pub(super) fn vfnmadd213ps_rr(&mut self, a: u8, b: u8, c: u8, l: bool) {
        let opcode = if l { 0xAC } else { 0xAD };
        self.vex_rr(2, false, l, 1, opcode, a, b, c);
    }
    pub(super) fn vfnmadd231ps_rr(&mut self, dst: u8, a: u8, b: u8, l: bool) {
        let opcode = if l { 0xBC } else { 0xBD };
        self.vex_rr(2, false, l, 1, opcode, dst, a, b);
    }
    pub(super) fn vfma231ps_rm(&mut self, dst: u8, a: u8, mem: MemBase, disp: i32, l: bool) {
        let opcode = if l { 0xB8 } else { 0xB9 };
        self.vex_rm(2, false, l, 1, opcode, dst, a, mem, disp);
    }
    pub(super) fn vfma231ps_rr(&mut self, dst: u8, a: u8, b: u8, l: bool) {
        let opcode = if l { 0xB8 } else { 0xB9 };
        self.vex_rr(2, false, l, 1, opcode, dst, a, b);
    }
    pub(super) fn vroundps(&mut self, dst: u8, src: u8, imm: u8) {
        self.vex_rr(3, false, true, 1, 0x08, dst, 0, src);
        self.text.push(imm);
    }
    pub(super) fn vcmpps(&mut self, dst: u8, a: u8, b: u8, imm: u8) {
        self.vex_rr(1, false, true, 0, 0xC2, dst, a, b);
        self.text.push(imm);
    }
    pub(super) fn vblendvps(&mut self, dst: u8, a: u8, b: u8, mask: u8) {
        self.vex_rr(3, false, true, 1, 0x4A, dst, a, b);
        self.text.push(mask << 4);
    }
    pub(super) fn vcvttps2dq(&mut self, dst: u8, src: u8) {
        self.vex_rr(1, false, true, 2, 0x5B, dst, 0, src);
    }
    pub(super) fn vcvtdq2ps(&mut self, dst: u8, src: u8) {
        self.vex_rr(1, false, true, 0, 0x5B, dst, 0, src);
    }
    pub(super) fn vpaddd(&mut self, dst: u8, a: u8, b: u8) {
        self.vex_rr(1, false, true, 1, 0xFE, dst, a, b);
    }
    pub(super) fn vpsubd(&mut self, dst: u8, a: u8, b: u8) {
        self.vex_rr(1, false, true, 1, 0xFA, dst, a, b);
    }
    pub(super) fn vpslld(&mut self, dst: u8, src: u8, imm: u8) {
        self.vex_rr(1, false, true, 1, 0x72, 6, dst, src);
        self.text.push(imm);
    }
    pub(super) fn vpsrld(&mut self, dst: u8, src: u8, imm: u8) {
        self.vex_rr(1, false, true, 1, 0x72, 2, dst, src);
        self.text.push(imm);
    }
    pub(super) fn vpsrad(&mut self, dst: u8, src: u8, imm: u8) {
        self.vex_rr(1, false, true, 1, 0x72, 4, dst, src);
        self.text.push(imm);
    }
    pub(super) fn hsum_ymm0_to_3_f32(&mut self) {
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

    pub(super) fn finish(mut self, data_size: u32) -> Result<Vec<u8>, String> {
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
impl Asm {
    pub(super) fn add_rm_safe(&mut self, dst: u8, base: u8, disp: i32) {
        self.emit_rex(true, dst, 0, base);
        self.text.push(0x03);
        self.emit_modrm_mem(dst, MemBase::Reg(base), disp);
    }
}
