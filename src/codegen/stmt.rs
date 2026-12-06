use super::*;

impl<'a> Compiler<'a> {
    pub(super) fn emit_stmt(&mut self, stmt: &TypedStmt, loop_depth: usize) {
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
                let lbl_zero_skip = self.a.new_label();
                self.a.jcc(Cc::Ge, lbl_zero_skip);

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
                let lbl_continue = self.a.new_label();
                let lbl_break = self.a.new_label();
                let loop_scope_depth = self.scopes.len();
                self.loop_stack.push(LoopCtx {
                    break_lbl: lbl_break,
                    continue_lbl: lbl_continue,
                    scope_depth: loop_scope_depth,
                });
                self.a.bind(lbl_head);
                self.scopes.push(Vec::new());
                for s in body {
                    self.emit_stmt(s, loop_depth + 1);
                }
                self.a.bind(lbl_continue);
                self.emit_release_top_scope(true);
                self.scopes.pop();

                if let Some(r) = reg_opt {
                    self.a.inc_r(r);
                    self.a.cmp_rm(r, RBP, end_spill);
                    self.a.jcc(Cc::L, lbl_head);
                } else {
                    let off = self.slot_off(*var);
                    self.a.add_mi(RBP, off, 1);
                    self.a.mov_rm(RAX, RBP, off);
                    self.a.cmp_rm(RAX, RBP, end_spill);
                    self.a.jcc(Cc::L, lbl_head);
                }

                self.a.bind(lbl_break);
                self.loop_stack.pop();
                if reg_opt.is_some() {
                    self.gpr_loop_map.pop();
                }
                self.unpin_loop_scalars(newly_pinned);
                self.a.bind(lbl_zero_skip);
            }
            TypedStmt::While { cond, body } => {
                let newly_pinned = self.pin_loop_scalars(body, Some(cond));
                let lbl_head = self.a.new_label();
                let lbl_continue = self.a.new_label();
                let lbl_break = self.a.new_label();
                let loop_scope_depth = self.scopes.len();
                self.loop_stack.push(LoopCtx {
                    break_lbl: lbl_break,
                    continue_lbl: lbl_continue,
                    scope_depth: loop_scope_depth,
                });
                self.a.bind(lbl_head);
                self.eval_num(cond, 0, 0);
                self.emit_branch_if_falsy(0, lbl_break);
                self.scopes.push(Vec::new());
                for s in body {
                    self.emit_stmt(s, loop_depth);
                }
                self.a.bind(lbl_continue);
                self.emit_release_top_scope(true);
                self.scopes.pop();
                self.a.jmp(lbl_head);
                self.a.bind(lbl_break);
                self.loop_stack.pop();
                self.unpin_loop_scalars(newly_pinned);
            }
            TypedStmt::Break => {
                let ctx = *self.loop_stack.last().expect("break outside loop");
                self.emit_release_scopes_down_to(ctx.scope_depth);
                self.a.jmp(ctx.break_lbl);
            }
            TypedStmt::Continue => {
                let ctx = *self.loop_stack.last().expect("continue outside loop");
                self.emit_release_scopes_down_to(ctx.scope_depth + 1);
                self.a.jmp(ctx.continue_lbl);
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
            TypedStmt::MatmulInto {
                c,
                a,
                b,
                m,
                k,
                n,
                beta,
            } => {
                let sc = self.eval_off(0);
                let sa = self.eval_off(1);
                let sb = self.eval_off(2);
                let sm = self.eval_off(3);
                let sk = self.eval_off(4);
                let sn = self.eval_off(5);
                let own_c = self.eval_ptr_borrow(c, 0);
                self.a.mov_mr(RBP, sc, RAX);
                let own_a = self.eval_ptr_borrow(a, 1);
                self.a.mov_mr(RBP, sa, RAX);
                let own_b = self.eval_ptr_borrow(b, 2);
                self.a.mov_mr(RBP, sb, RAX);
                self.eval_i64(m, 0, 3);
                self.a.mov_mr(RBP, sm, RAX);
                self.eval_i64(k, 0, 4);
                self.a.mov_mr(RBP, sk, RAX);
                self.eval_i64(n, 0, 5);
                self.a.mov_mr(RBP, sn, RAX);
                self.eval_num(beta, 0, 6);
                self.a.vmovsd_store(MemBase::Reg(RSP), 48, 0);
                self.a.mov_rm(RAX, RBP, sk);
                self.a.mov_mr(RSP, 32, RAX);
                self.a.mov_rm(RAX, RBP, sn);
                self.a.mov_mr(RSP, 40, RAX);
                self.a.mov_rm(RCX, RBP, sc);
                self.a.mov_rm(RDX, RBP, sa);
                self.a.mov_rm(R8, RBP, sb);
                self.a.mov_rm(R9, RBP, sm);
                if c.ty == Type::Vec32 {
                    self.a.call_lbl(self.rt.matmul32_into);
                } else {
                    self.a.call_lbl(self.rt.matmul_into);
                }
                if own_c {
                    self.a.mov_rm(RCX, RBP, sc);
                    self.emit_release_rcx(c.ty);
                }
                if own_a {
                    self.a.mov_rm(RCX, RBP, sa);
                    self.emit_release_rcx(a.ty);
                }
                if own_b {
                    self.a.mov_rm(RCX, RBP, sb);
                    self.emit_release_rcx(b.ty);
                }
            }
            TypedStmt::VecLoop(plan) => {
                self.emit_vec_plan(plan);
            }
        }
    }

    pub(super) fn emit_fn_call(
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

    pub(super) fn emit_branch_if_falsy(&mut self, xmm: u8, target: Label) {
        let zero = if xmm == 1 { 0 } else { 1 };
        self.a.vxorpd_rr(zero, zero, zero, false);
        self.a.vucomisd(xmm, zero);
        self.a.jcc(Cc::E, target);
        self.a.jcc(Cc::P, target);
    }

    pub(super) fn pin_loop_scalars(&mut self, body: &[TypedStmt], extra_cond: Option<&TypedExpr>) -> usize {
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

    pub(super) fn unpin_loop_scalars(&mut self, count: usize) {
        for _ in 0..count {
            if let Some((var, reg)) = self.xmm_map.pop() {
                let off = self.slot_off(var);
                self.a.vmovsd_store(MemBase::Reg(RBP), off, reg);
            }
        }
    }

    pub(super) fn eval_i64(&mut self, e: &TypedExpr, tmp_xmm: u8, spill_depth: usize) {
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
    pub(super) fn eval_ptr_borrow(&mut self, e: &TypedExpr, spill_depth: usize) -> bool {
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
    pub(super) fn eval_ptr(&mut self, e: &TypedExpr, spill_depth: usize) {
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
            TypedExprKind::Builtin {
                op: op @ (Builtin::Rand | Builtin::Randn | Builtin::Rand32 | Builtin::Randn32),
                args,
            } => {
                self.eval_i64(&args[0], 0, spill_depth);
                let sn = self.eval_off(spill_depth);
                self.a.mov_mr(RBP, sn, RAX);
                if args.len() >= 2 {
                    self.eval_i64(&args[1], 0, spill_depth + 1);
                    self.a.mov_rr(RDX, RAX);
                } else {
                    self.a.mov_ri32(RDX, 1);
                    self.a.lea_rip(RCX, Target::Data(DATA_RNG_CTR));
                    self.a.lock_xadd_mr(RCX, 0, RDX);
                }
                self.a.mov_rm(RCX, RBP, sn);
                let helper = match op {
                    Builtin::Rand => self.rt.rand_vec,
                    Builtin::Randn => self.rt.randn_vec,
                    Builtin::Rand32 => self.rt.rand32_vec,
                    Builtin::Randn32 => self.rt.randn32_vec,
                    _ => unreachable!(),
                };
                self.a.call_lbl(helper);
            }
            TypedExprKind::Builtin {
                op: Builtin::Transpose,
                args,
            } => {
                let sa = self.eval_off(spill_depth);
                let sr = self.eval_off(spill_depth + 1);
                let own_a = self.eval_ptr_borrow(&args[0], spill_depth);
                self.a.mov_mr(RBP, sa, RAX);
                self.eval_i64(&args[1], 0, spill_depth + 1);
                self.a.mov_mr(RBP, sr, RAX);
                self.eval_i64(&args[2], 0, spill_depth + 2);
                self.a.mov_rr(R8, RAX);
                self.a.mov_rm(RCX, RBP, sa);
                self.a.mov_rm(RDX, RBP, sr);
                if args[0].ty == Type::Vec32 {
                    self.a.call_lbl(self.rt.transpose32);
                } else {
                    self.a.call_lbl(self.rt.transpose);
                }
                if own_a {
                    self.a.mov_mr(RBP, sr, RAX);
                    self.a.mov_rm(RCX, RBP, sa);
                    self.emit_release_rcx(args[0].ty);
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

    pub(super) fn eval_num(&mut self, e: &TypedExpr, dst: u8, spill_depth: usize) {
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
            TypedExprKind::Unary {
                op: UnOp::Not,
                expr,
            } => {
                self.eval_num(expr, dst, spill_depth);
                let zero = if dst == 1 { 0 } else { 1 };
                self.a.vxorpd_rr(zero, zero, zero, false);
                self.a.vucomisd(dst, zero);
                self.a.setcc(Cc::E, RAX);
                self.a.movzx_r32_r8(RAX, RAX);
                self.a.vcvtsi2sd(dst, RAX);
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
                if *op == BinOp::And {
                    let lbl_false = self.a.new_label();
                    let lbl_end = self.a.new_label();
                    self.eval_num(lhs, 0, spill_depth);
                    self.emit_branch_if_falsy(0, lbl_false);
                    self.eval_num(rhs, 0, spill_depth);
                    self.emit_branch_if_falsy(0, lbl_false);
                    self.a.vmovsd_rip(dst, Target::Rdata(self.rt.one));
                    self.a.jmp(lbl_end);
                    self.a.bind(lbl_false);
                    self.a.vxorpd_rr(dst, dst, dst, false);
                    self.a.bind(lbl_end);
                    return;
                }
                if *op == BinOp::Or {
                    let lbl_true = self.a.new_label();
                    let lbl_false = self.a.new_label();
                    let lbl_end = self.a.new_label();
                    self.eval_num(lhs, 0, spill_depth);
                    self.a.vxorpd_rr(1, 1, 1, false);
                    self.a.vucomisd(0, 1);
                    self.a.jcc(Cc::Ne, lbl_true);
                    self.eval_num(rhs, 0, spill_depth);
                    self.a.vxorpd_rr(1, 1, 1, false);
                    self.a.vucomisd(0, 1);
                    self.a.jcc(Cc::E, lbl_false);
                    self.a.bind(lbl_true);
                    self.a.vmovsd_rip(dst, Target::Rdata(self.rt.one));
                    self.a.jmp(lbl_end);
                    self.a.bind(lbl_false);
                    self.a.vxorpd_rr(dst, dst, dst, false);
                    self.a.bind(lbl_end);
                    return;
                }
                let (l_reg, r_reg) = self.eval_pair(lhs, rhs, dst, spill_depth);
                match op {
                    BinOp::Add => self.a.vbin_rr(0x58, dst, l_reg, r_reg, false),
                    BinOp::Sub => self.a.vbin_rr(0x5C, dst, l_reg, r_reg, false),
                    BinOp::Mul => self.a.vbin_rr(0x59, dst, l_reg, r_reg, false),
                    BinOp::Div => self.a.vbin_rr(0x5E, dst, l_reg, r_reg, false),
                    BinOp::Mod => {
                        debug_assert_eq!((l_reg, r_reg), (0, 1));
                        self.a.call_lbl(self.rt.fmod_sd);
                        if dst != 0 {
                            self.a.vmovapd_rr(dst, 0, false);
                        }
                    }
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
                    BinOp::And | BinOp::Or => unreachable!(),
                }
            }
            TypedExprKind::Builtin { op, args } => match op {
                Builtin::Sqrt => {
                    self.eval_num(&args[0], dst, spill_depth);
                    self.a.vsqrt(dst, dst, false);
                }
                Builtin::Floor => {
                    self.eval_num(&args[0], dst, spill_depth);
                    self.a.vroundsd(dst, dst, 0x09);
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
                Builtin::Pow => {
                    let (l_reg, r_reg) = self.eval_pair(&args[0], &args[1], 0, spill_depth);
                    debug_assert_eq!((l_reg, r_reg), (0, 1));
                    self.a.call_lbl(self.rt.pow_ymm);
                    if dst != 0 {
                        self.a.vmovapd_rr(dst, 0, false);
                    }
                }
                Builtin::Sin | Builtin::Cos | Builtin::Exp | Builtin::Log | Builtin::Tanh => {
                    self.eval_num(&args[0], 0, spill_depth);
                    let helper = match op {
                        Builtin::Sin => self.rt.sin_ymm,
                        Builtin::Cos => self.rt.cos_ymm,
                        Builtin::Exp => self.rt.exp_ymm,
                        Builtin::Log => self.rt.log_ymm,
                        Builtin::Tanh => self.rt.tanh_ymm,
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
                Builtin::Sum | Builtin::Argmax => {
                    let own = self.eval_ptr_borrow(&args[0], spill_depth);
                    let sp = self.eval_off(spill_depth);
                    if own {
                        self.a.mov_mr(RBP, sp, RAX);
                    }
                    self.a.mov_rr(RCX, RAX);
                    let helper = match (op, args[0].ty == Type::Vec32) {
                        (Builtin::Sum, true) => self.rt.sum32,
                        (Builtin::Sum, false) => self.rt.sum,
                        (Builtin::Argmax, true) => self.rt.argmax32,
                        (Builtin::Argmax, false) => self.rt.argmax,
                        _ => unreachable!(),
                    };
                    self.a.call_lbl(helper);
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
                Builtin::Rand => {
                    self.a.call_lbl(self.rt.rand_num);
                    if dst != 0 {
                        self.a.vmovapd_rr(dst, 0, false);
                    }
                }
                Builtin::Randn => {
                    self.a.call_lbl(self.rt.randn_num);
                    if dst != 0 {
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
                | Builtin::Rand32
                | Builtin::Randn32
                | Builtin::Transpose
                | Builtin::Matmul
                | Builtin::Matmul32
                | Builtin::MatmulInto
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

    pub(super) fn eval_pair(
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

    pub(super) fn eval_fma(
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
}
