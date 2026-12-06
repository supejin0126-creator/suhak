use std::collections::{HashMap, HashSet};

use crate::ast::{
    BinOp, Builtin, Expr, ExprKind, FmaOp, FnDef, FnId, Program, Span, Stmt, Type, TypedExpr,
    TypedExprKind, TypedFn, TypedProgram, TypedStmt, UnOp, VarId, VarInfo,
};

pub fn check(prog: &Program) -> Result<TypedProgram, String> {
    let mut errors = Vec::new();
    let mut fn_defs = HashMap::new();
    for f in &prog.fns {
        if Builtin::from_name(&f.name).is_some() {
            errors.push(err(f.span, &format!("cannot redefine builtin '{}'", f.name)));
            continue;
        }
        if fn_defs.contains_key(&f.name) {
            errors.push(err(f.span, &format!("duplicate function '{}'", f.name)));
            continue;
        }
        let mut seen = HashSet::new();
        let mut dup_param = false;
        for p in &f.params {
            if !seen.insert(p.as_str()) {
                errors.push(err(
                    f.span,
                    &format!("duplicate parameter '{p}' in function '{}'", f.name),
                ));
                dup_param = true;
            }
        }
        if !dup_param {
            fn_defs.insert(f.name.clone(), f);
        }
    }

    let mut sema = Sema {
        fn_defs,
        specs: HashMap::new(),
        fn_rets: Vec::new(),
        typed_fns: Vec::new(),
        deferred_recheck: Vec::new(),
        errors,
    };
    let mut main_ctx = ScopeCtx::new(false, false);
    let stmts = sema
        .check_stmts(&mut main_ctx, &prog.stmts)
        .unwrap_or_else(|_| unreachable!("main has no pending recursion"));
    sema.errors.extend(main_ctx.errs);
    sema.drain_deferred();

    if !sema.errors.is_empty() {
        return Err(sema.errors.join("\n"));
    }
    let fns = sema
        .typed_fns
        .into_iter()
        .map(|f| f.expect("all specialized functions checked"))
        .collect();
    Ok(TypedProgram {
        fns,
        vars: main_ctx.vars,
        stmts,
    })
}

fn err(span: Span, msg: &str) -> String {
    format!("{}:{}: {msg}", span.line, span.col)
}

fn ty_name(ty: Type) -> &'static str {
    match ty {
        Type::Num => "num",
        Type::Vec => "vec",
        Type::Vec32 => "vec32",
        Type::Str => "str",
    }
}

fn dummy_expr() -> TypedExpr {
    TypedExpr {
        kind: TypedExprKind::Num(0.0),
        ty: Type::Num,
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum FnRet {
    Inferring,
    Resolved(Option<Type>),
    Poison,
}

struct PendingRet(FnId);

struct ScopeCtx {
    vars: Vec<VarInfo>,
    var_tys: Vec<Option<Type>>,
    scopes: Vec<HashMap<String, VarId>>,
    pending_vars: Vec<HashSet<String>>,
    ret_ty: Option<Option<Type>>,
    ret_poison: bool,
    in_fn: bool,
    allow_pending: bool,
    loop_depth: u32,
    pending_ids: Vec<FnId>,
    saw_pending_val: bool,
    errs: Vec<String>,
}

impl ScopeCtx {
    fn new(in_fn: bool, allow_pending: bool) -> Self {
        Self {
            vars: Vec::new(),
            var_tys: Vec::new(),
            scopes: vec![HashMap::new()],
            pending_vars: vec![HashSet::new()],
            ret_ty: None,
            ret_poison: false,
            in_fn,
            allow_pending,
            loop_depth: 0,
            pending_ids: Vec::new(),
            saw_pending_val: false,
            errs: Vec::new(),
        }
    }

    fn push_scope(&mut self) {
        self.scopes.push(HashMap::new());
        self.pending_vars.push(HashSet::new());
    }

    fn pop_scope(&mut self) {
        self.scopes.pop();
        self.pending_vars.pop();
    }

    fn lookup(&self, name: &str) -> Option<(VarId, Option<Type>, bool)> {
        for scope in self.scopes.iter().rev() {
            if let Some(&id) = scope.get(name) {
                let i = id.0 as usize;
                return Some((id, self.var_tys[i], self.vars[i].is_loop_var));
            }
        }
        None
    }

    fn is_pending_var(&self, name: &str) -> bool {
        self.allow_pending && self.pending_vars.iter().rev().any(|s| s.contains(name))
    }

    fn define_var(&mut self, name: String, ty: Option<Type>, is_loop_var: bool) -> VarId {
        let id = VarId(self.vars.len() as u32);
        self.vars.push(VarInfo {
            id,
            ty: ty.unwrap_or(Type::Num),
            is_loop_var,
        });
        self.var_tys.push(ty);
        self.scopes
            .last_mut()
            .expect("scope stack non-empty")
            .insert(name, id);
        id
    }
}

struct Sema<'a> {
    fn_defs: HashMap<String, &'a FnDef>,
    specs: HashMap<(String, Vec<Type>), FnId>,
    fn_rets: Vec<FnRet>,
    typed_fns: Vec<Option<TypedFn>>,
    deferred_recheck: Vec<(FnId, &'a FnDef, Vec<Type>)>,
    errors: Vec<String>,
}

impl<'a> Sema<'a> {
    fn specialize_fn(
        &mut self,
        ctx: &mut ScopeCtx,
        name: &str,
        arg_types: &[Type],
        span: Span,
    ) -> Result<(FnId, FnRet), PendingRet> {
        let Some(&fn_def) = self.fn_defs.get(name) else {
            ctx.errs.push(err(span, &format!("unknown function '{name}'")));
            return Ok((FnId(0), FnRet::Poison));
        };
        if arg_types.len() != fn_def.params.len() {
            ctx.errs.push(err(
                span,
                &format!(
                    "{name} expects {} argument(s), got {}",
                    fn_def.params.len(),
                    arg_types.len()
                ),
            ));
            return Ok((FnId(0), FnRet::Poison));
        }
        let key = (name.to_string(), arg_types.to_vec());
        if let Some(&id) = self.specs.get(&key) {
            return match self.fn_rets[id.0 as usize] {
                FnRet::Inferring => Err(PendingRet(id)),
                other => Ok((id, other)),
            };
        }

        let id = FnId(self.typed_fns.len() as u32);
        self.specs.insert(key, id);
        self.fn_rets.push(FnRet::Inferring);
        self.typed_fns.push(None);

        let mut fctx = self.init_fn_ctx(fn_def, arg_types, true);
        let body = self.check_stmts(&mut fctx, &fn_def.body)?;
        let ret_state = if fctx.ret_poison {
            FnRet::Poison
        } else {
            match fctx.ret_ty {
                Some(r) => FnRet::Resolved(r),
                None if fctx.saw_pending_val => {
                    fctx.errs.push(err(
                        fn_def.span,
                        &format!("cannot infer return type of recursive function '{name}'"),
                    ));
                    FnRet::Poison
                }
                None => FnRet::Resolved(None),
            }
        };
        self.fn_rets[id.0 as usize] = ret_state;

        if ret_state == FnRet::Poison || fctx.pending_ids.is_empty() {
            if let FnRet::Resolved(Some(_)) = ret_state {
                if !all_paths_return(&body) {
                    fctx.errs.push(err(
                        fn_def.span,
                        &format!("not all code paths return a value in function '{name}'"),
                    ));
                }
            }
            self.errors.extend(fctx.errs);
            let params = (0..fn_def.params.len() as u32).map(VarId).collect();
            self.typed_fns[id.0 as usize] = Some(TypedFn {
                params,
                vars: fctx.vars,
                ret_ty: match ret_state {
                    FnRet::Resolved(r) => r,
                    _ => None,
                },
                body,
            });
        } else if fctx.pending_ids.iter().all(|&pid| pid == id) {
            self.check_fn_strict(id, fn_def, arg_types, ret_state)?;
        } else {
            self.deferred_recheck
                .push((id, fn_def, arg_types.to_vec()));
        }

        Ok((id, ret_state))
    }

    fn init_fn_ctx(&self, fn_def: &FnDef, arg_types: &[Type], allow_pending: bool) -> ScopeCtx {
        let mut ctx = ScopeCtx::new(true, allow_pending);
        for (p, &ty) in fn_def.params.iter().zip(arg_types) {
            ctx.define_var(p.clone(), Some(ty), false);
        }
        ctx
    }

    fn check_fn_strict(
        &mut self,
        id: FnId,
        fn_def: &FnDef,
        arg_types: &[Type],
        ret_state: FnRet,
    ) -> Result<(), PendingRet> {
        let mut fctx = self.init_fn_ctx(fn_def, arg_types, false);
        let body = self.check_stmts(&mut fctx, &fn_def.body)?;
        let ret_ty = match ret_state {
            FnRet::Resolved(r) => r,
            _ => None,
        };
        if ret_ty.is_some() && !fctx.ret_poison && !all_paths_return(&body) {
            fctx.errs.push(err(
                fn_def.span,
                &format!(
                    "not all code paths return a value in function '{}'",
                    fn_def.name
                ),
            ));
        }
        self.errors.extend(fctx.errs);
        let params = (0..fn_def.params.len() as u32).map(VarId).collect();
        self.typed_fns[id.0 as usize] = Some(TypedFn {
            params,
            vars: fctx.vars,
            ret_ty,
            body,
        });
        Ok(())
    }

    fn drain_deferred(&mut self) {
        while let Some((id, fn_def, arg_types)) = self.deferred_recheck.pop() {
            let ret_state = self.fn_rets[id.0 as usize];
            if ret_state != FnRet::Poison {
                let _ = self.check_fn_strict(id, fn_def, &arg_types, ret_state);
            }
        }
    }

    fn check_block(&mut self, ctx: &mut ScopeCtx, stmts: &[Stmt]) -> Result<Vec<TypedStmt>, PendingRet> {
        ctx.push_scope();
        let res = self.check_stmts(ctx, stmts);
        ctx.pop_scope();
        res
    }

    fn check_stmts(&mut self, ctx: &mut ScopeCtx, stmts: &[Stmt]) -> Result<Vec<TypedStmt>, PendingRet> {
        let mut out = Vec::with_capacity(stmts.len());
        for stmt in stmts {
            match self.check_stmt(ctx, stmt) {
                Ok(ts) => out.push(ts),
                Err(PendingRet(pid)) if ctx.allow_pending => {
                    ctx.pending_ids.push(pid);
                    if let Stmt::Let { name, .. } = stmt {
                        ctx.pending_vars
                            .last_mut()
                            .expect("scope stack non-empty")
                            .insert(name.clone());
                    }
                    let is_bare_call = matches!(
                        stmt,
                        Stmt::Expr {
                            expr: Expr {
                                kind: ExprKind::Call { .. },
                                ..
                            },
                            ..
                        }
                    );
                    if !is_bare_call {
                        ctx.saw_pending_val = true;
                    }
                }
                Err(e) => return Err(e),
            }
        }
        Ok(out)
    }

    fn check_stmt(&mut self, ctx: &mut ScopeCtx, stmt: &Stmt) -> Result<TypedStmt, PendingRet> {
        match stmt {
            Stmt::Let { name, value } => {
                let (value, ty) = self.check_expr(ctx, value)?;
                let var = ctx.define_var(name.clone(), ty, false);
                Ok(TypedStmt::Let { var, value })
            }
            Stmt::Assign { name, value, span } => {
                let (value, val_ty) = self.check_expr(ctx, value)?;
                let Some((id, var_ty, is_loop_var)) = ctx.lookup(name) else {
                    if ctx.is_pending_var(name) {
                        return Err(PendingRet(FnId(0)));
                    }
                    ctx.errs
                        .push(err(*span, &format!("undefined variable '{name}'")));
                    return Ok(TypedStmt::Expr(dummy_expr()));
                };
                if is_loop_var {
                    ctx.errs.push(err(
                        *span,
                        &format!("cannot assign to loop variable '{name}'"),
                    ));
                } else if let (Some(expected), Some(got)) = (var_ty, val_ty) {
                    if got != expected {
                        ctx.errs.push(err(
                            *span,
                            &format!(
                                "cannot assign {} to {} variable '{name}'",
                                ty_name(got),
                                ty_name(expected)
                            ),
                        ));
                    }
                }
                Ok(TypedStmt::Assign { var: id, value })
            }
            Stmt::IndexAssign {
                target,
                index,
                value,
                span,
            } => {
                let (index, _) = self.expect_type(ctx, index, Type::Num, "vector index")?;
                let (value, _) = self.expect_type(ctx, value, Type::Num, "vector element")?;
                let Some((id, var_ty, _)) = ctx.lookup(target) else {
                    if ctx.is_pending_var(target) {
                        return Err(PendingRet(FnId(0)));
                    }
                    ctx.errs
                        .push(err(*span, &format!("undefined variable '{target}'")));
                    return Ok(TypedStmt::Expr(dummy_expr()));
                };
                if let Some(ty) = var_ty {
                    if !ty.is_vec() {
                        ctx.errs.push(err(
                            *span,
                            &format!("cannot index {} variable '{target}'", ty_name(ty)),
                        ));
                    }
                }
                Ok(TypedStmt::IndexAssign {
                    vec: id,
                    index,
                    value,
                })
            }
            Stmt::For {
                var,
                start,
                end,
                body,
            } => {
                let (start, _) = self.expect_type(ctx, start, Type::Num, "loop start")?;
                let (end, _) = self.expect_type(ctx, end, Type::Num, "loop end")?;
                ctx.push_scope();
                ctx.loop_depth += 1;
                let var_id = ctx.define_var(var.clone(), Some(Type::Num), true);
                let body_res = self.check_stmts(ctx, body);
                ctx.loop_depth -= 1;
                ctx.pop_scope();
                Ok(TypedStmt::For {
                    var: var_id,
                    start,
                    end,
                    body: body_res?,
                })
            }
            Stmt::While { cond, body } => {
                let (cond, _) = self.expect_type(ctx, cond, Type::Num, "while condition")?;
                ctx.loop_depth += 1;
                let body_res = self.check_block(ctx, body);
                ctx.loop_depth -= 1;
                Ok(TypedStmt::While {
                    cond,
                    body: body_res?,
                })
            }
            Stmt::If {
                cond,
                then_body,
                else_body,
            } => {
                let (cond, _) = self.expect_type(ctx, cond, Type::Num, "if condition")?;
                let then_body = self.check_block(ctx, then_body)?;
                let else_body = self.check_block(ctx, else_body)?;
                Ok(TypedStmt::If {
                    cond,
                    then_body,
                    else_body,
                })
            }
            Stmt::Break { span } => {
                if ctx.loop_depth == 0 {
                    ctx.errs.push(err(*span, "break outside loop"));
                }
                Ok(TypedStmt::Break)
            }
            Stmt::Continue { span } => {
                if ctx.loop_depth == 0 {
                    ctx.errs.push(err(*span, "continue outside loop"));
                }
                Ok(TypedStmt::Continue)
            }
            Stmt::Return { value, span } => {
                if !ctx.in_fn {
                    ctx.errs.push(err(*span, "return outside function"));
                    if let Some(expr) = value {
                        let _ = self.check_expr(ctx, expr)?;
                    }
                    return Ok(TypedStmt::Return(None));
                }
                match value {
                    None => {
                        match ctx.ret_ty {
                            None => ctx.ret_ty = Some(None),
                            Some(None) => {}
                            Some(Some(expected)) => {
                                ctx.errs.push(err(
                                    *span,
                                    &format!("must return {} value", ty_name(expected)),
                                ));
                                ctx.ret_poison = true;
                            }
                        }
                        Ok(TypedStmt::Return(None))
                    }
                    Some(expr) => {
                        let (val, val_ty) = self.check_expr(ctx, expr)?;
                        match (ctx.ret_ty, val_ty) {
                            (_, None) => ctx.ret_poison = true,
                            (None, Some(ty)) => ctx.ret_ty = Some(Some(ty)),
                            (Some(None), Some(_)) => {
                                ctx.errs
                                    .push(err(*span, "void function cannot return a value"));
                                ctx.ret_poison = true;
                            }
                            (Some(Some(expected)), Some(got)) if expected != got => {
                                ctx.errs.push(err(
                                    *span,
                                    &format!(
                                        "return type mismatch: expected {}, got {}",
                                        ty_name(expected),
                                        ty_name(got)
                                    ),
                                ));
                                ctx.ret_poison = true;
                            }
                            (Some(Some(_)), Some(_)) => {}
                        }
                        Ok(TypedStmt::Return(Some(val)))
                    }
                }
            }
            Stmt::Expr { expr, span } => {
                if let ExprKind::Call { name, args } = &expr.kind {
                    if name == "print" {
                        if args.len() != 1 {
                            ctx.errs.push(err(*span, "print expects 1 argument"));
                            for a in args {
                                let _ = self.check_expr(ctx, a)?;
                            }
                            return Ok(TypedStmt::Expr(dummy_expr()));
                        }
                        let (arg, arg_ty) = self.check_expr(ctx, &args[0])?;
                        if let Some(ty) = arg_ty {
                            if !matches!(ty, Type::Num | Type::Str) {
                                ctx.errs.push(err(
                                    args[0].span,
                                    &format!("cannot print {}", ty_name(ty)),
                                ));
                            }
                        }
                        return Ok(TypedStmt::Print(arg));
                    }
                    if name == "matmul_into" {
                        return self.check_matmul_into(ctx, args, *span);
                    }
                    if Builtin::from_name(name).is_none() {
                        let mut typed_args = Vec::with_capacity(args.len());
                        let mut arg_types = Vec::with_capacity(args.len());
                        let mut has_poison = false;
                        for a in args {
                            match self.check_expr(ctx, a) {
                                Ok((t, Some(ty))) => {
                                    arg_types.push(ty);
                                    typed_args.push(t);
                                }
                                Ok((_, None)) => has_poison = true,
                                Err(PendingRet(pid)) if ctx.allow_pending => {
                                    ctx.saw_pending_val = true;
                                    return Err(PendingRet(pid));
                                }
                                Err(e) => return Err(e),
                            }
                        }
                        if has_poison {
                            return Ok(TypedStmt::Expr(dummy_expr()));
                        }
                        let (func, ret) = self.specialize_fn(ctx, name, &arg_types, expr.span)?;
                        return Ok(match ret {
                            FnRet::Resolved(None) => TypedStmt::VoidCall {
                                func,
                                args: typed_args,
                            },
                            FnRet::Resolved(Some(ty)) => TypedStmt::Expr(TypedExpr {
                                kind: TypedExprKind::Call {
                                    func,
                                    args: typed_args,
                                },
                                ty,
                            }),
                            _ => TypedStmt::Expr(dummy_expr()),
                        });
                    }
                }
                let (te, _) = self.check_expr(ctx, expr)?;
                Ok(TypedStmt::Expr(te))
            }
        }
    }

    fn check_matmul_into(
        &mut self,
        ctx: &mut ScopeCtx,
        args: &[Expr],
        span: Span,
    ) -> Result<TypedStmt, PendingRet> {
        let mut typed = Vec::with_capacity(args.len());
        let mut tys = Vec::with_capacity(args.len());
        for a in args {
            let (te, ty) = self.check_expr(ctx, a)?;
            typed.push(te);
            tys.push(ty);
        }
        if !matches!(args.len(), 4 | 6 | 7) {
            ctx.errs.push(err(
                span,
                &format!("matmul_into expects 4, 6, or 7 arguments, got {}", args.len()),
            ));
            return Ok(TypedStmt::Expr(dummy_expr()));
        }
        for (i, ty_opt) in tys.iter().enumerate() {
            if let Some(ty) = ty_opt {
                if i < 3 {
                    if !ty.is_vec() {
                        ctx.errs.push(err(
                            args[i].span,
                            &format!("matmul_into argument {} must be vec or vec32, got {}", i + 1, ty_name(*ty)),
                        ));
                    }
                } else if *ty != Type::Num {
                    ctx.errs.push(err(
                        args[i].span,
                        &format!("matmul_into argument {} must be num, got {}", i + 1, ty_name(*ty)),
                    ));
                }
            }
        }
        if let (Some(tc), Some(ta), Some(tb)) = (tys[0], tys[1], tys[2]) {
            if tc.is_vec() && ta.is_vec() && tb.is_vec() && (tc != ta || tc != tb) {
                ctx.errs.push(err(
                    span,
                    &format!(
                        "matmul_into vector arguments must match, got {}, {}, {}",
                        ty_name(tc),
                        ty_name(ta),
                        ty_name(tb)
                    ),
                ));
            }
        }
        let beta = if typed.len() == 7 {
            typed.pop().unwrap()
        } else {
            dummy_expr()
        };
        let (m, k, n) = if typed.len() == 4 {
            let n = typed.pop().unwrap();
            (n.clone(), n.clone(), n)
        } else {
            let n = typed.pop().unwrap();
            let k = typed.pop().unwrap();
            let m = typed.pop().unwrap();
            (m, k, n)
        };
        let b = typed.pop().unwrap();
        let a = typed.pop().unwrap();
        let c = typed.pop().unwrap();
        Ok(TypedStmt::MatmulInto {
            c,
            a,
            b,
            m,
            k,
            n,
            beta,
        })
    }

    fn expect_type(
        &mut self,
        ctx: &mut ScopeCtx,
        expr: &Expr,
        expected: Type,
        label: &str,
    ) -> Result<(TypedExpr, Option<Type>), PendingRet> {
        let (typed, ty_opt) = self.check_expr(ctx, expr)?;
        if let Some(ty) = ty_opt {
            if ty != expected {
                ctx.errs.push(err(
                    expr.span,
                    &format!("{label} must be {}, got {}", ty_name(expected), ty_name(ty)),
                ));
                return Ok((typed, None));
            }
        }
        Ok((typed, ty_opt))
    }

    fn check_expr(
        &mut self,
        ctx: &mut ScopeCtx,
        expr: &Expr,
    ) -> Result<(TypedExpr, Option<Type>), PendingRet> {
        match &expr.kind {
            ExprKind::Num(v) => Ok((
                TypedExpr {
                    kind: TypedExprKind::Num(*v),
                    ty: Type::Num,
                },
                Some(Type::Num),
            )),
            ExprKind::Str(s) => Ok((
                TypedExpr {
                    kind: TypedExprKind::Str(s.clone()),
                    ty: Type::Str,
                },
                Some(Type::Str),
            )),
            ExprKind::Var(name) => {
                if let Some((id, ty_opt, _)) = ctx.lookup(name) {
                    Ok((
                        TypedExpr {
                            kind: TypedExprKind::Var(id),
                            ty: ty_opt.unwrap_or(Type::Num),
                        },
                        ty_opt,
                    ))
                } else if ctx.is_pending_var(name) {
                    Err(PendingRet(FnId(0)))
                } else {
                    ctx.errs
                        .push(err(expr.span, &format!("undefined variable '{name}'")));
                    Ok((dummy_expr(), None))
                }
            }
            ExprKind::Index { target, index } => {
                let (target_t, target_ty) = self.check_expr(ctx, target)?;
                let (index_t, index_ty) = self.expect_type(ctx, index, Type::Num, "vector index")?;
                if let Some(tty) = target_ty {
                    if !tty.is_vec() {
                        ctx.errs.push(err(
                            target.span,
                            &format!("index target must be vec or vec32, got {}", ty_name(tty)),
                        ));
                        return Ok((dummy_expr(), None));
                    }
                }
                let res_ty = match (target_ty, index_ty) {
                    (Some(_), Some(_)) => Some(Type::Num),
                    _ => None,
                };
                Ok((
                    TypedExpr {
                        kind: TypedExprKind::Index {
                            target: Box::new(target_t),
                            index: Box::new(index_t),
                        },
                        ty: Type::Num,
                    },
                    res_ty,
                ))
            }
            ExprKind::Unary { op, expr: inner } => {
                let label = match op {
                    UnOp::Neg => "unary '-' operand",
                    UnOp::Not => "unary '!' operand",
                };
                let (inner_t, inner_ty) = self.expect_type(ctx, inner, Type::Num, label)?;
                Ok((
                    TypedExpr {
                        kind: TypedExprKind::Unary {
                            op: *op,
                            expr: Box::new(inner_t),
                        },
                        ty: Type::Num,
                    },
                    inner_ty.map(|_| Type::Num),
                ))
            }
            ExprKind::Binary { op, lhs, rhs } => {
                let (l, l_ty) = self.check_expr(ctx, lhs)?;
                let (r, r_ty) = self.check_expr(ctx, rhs)?;
                let out_ty = match (l_ty, r_ty) {
                    (Some(lt), Some(rt)) => match op {
                        BinOp::Add => match (lt, rt) {
                            (Type::Num, Type::Num) => Some(Type::Num),
                            (Type::Str, Type::Str) => Some(Type::Str),
                            _ => {
                                ctx.errs.push(err(
                                    expr.span,
                                    &format!(
                                        "cannot apply '+' to {} and {}",
                                        ty_name(lt),
                                        ty_name(rt)
                                    ),
                                ));
                                None
                            }
                        },
                        BinOp::Eq | BinOp::Ne => match (lt, rt) {
                            (Type::Num, Type::Num) | (Type::Str, Type::Str) => Some(Type::Num),
                            _ => {
                                ctx.errs.push(err(
                                    expr.span,
                                    &format!(
                                        "cannot compare {} and {}",
                                        ty_name(lt),
                                        ty_name(rt)
                                    ),
                                ));
                                None
                            }
                        },
                        _ => {
                            if lt != Type::Num || rt != Type::Num {
                                ctx.errs.push(err(
                                    expr.span,
                                    &format!(
                                        "binary operator requires num operands, got {} and {}",
                                        ty_name(lt),
                                        ty_name(rt)
                                    ),
                                ));
                                None
                            } else {
                                Some(Type::Num)
                            }
                        }
                    },
                    _ => None,
                };
                Ok((
                    TypedExpr {
                        kind: TypedExprKind::Binary {
                            op: *op,
                            lhs: Box::new(l),
                            rhs: Box::new(r),
                        },
                        ty: out_ty.unwrap_or(Type::Num),
                    },
                    out_ty,
                ))
            }
            ExprKind::Call { name, args } => self.check_call(ctx, name, args, expr.span),
        }
    }

    fn check_call(
        &mut self,
        ctx: &mut ScopeCtx,
        name: &str,
        args: &[Expr],
        span: Span,
    ) -> Result<(TypedExpr, Option<Type>), PendingRet> {
        let Some(op) = Builtin::from_name(name) else {
            let mut typed_args = Vec::with_capacity(args.len());
            let mut arg_types = Vec::with_capacity(args.len());
            let mut has_poison = false;
            for a in args {
                let (t, ty_opt) = self.check_expr(ctx, a)?;
                if let Some(ty) = ty_opt {
                    arg_types.push(ty);
                    typed_args.push(t);
                } else {
                    has_poison = true;
                }
            }
            if has_poison {
                return Ok((dummy_expr(), None));
            }
            let (func, ret) = self.specialize_fn(ctx, name, &arg_types, span)?;
            return match ret {
                FnRet::Resolved(Some(ty)) => Ok((
                    TypedExpr {
                        kind: TypedExprKind::Call {
                            func,
                            args: typed_args,
                        },
                        ty,
                    },
                    Some(ty),
                )),
                FnRet::Resolved(None) => {
                    ctx.errs.push(err(
                        span,
                        &format!("void function '{name}' cannot be used as a value"),
                    ));
                    Ok((dummy_expr(), None))
                }
                _ => Ok((dummy_expr(), None)),
            };
        };

        if matches!(op, Builtin::Print | Builtin::MatmulInto) {
            ctx.errs
                .push(err(span, &format!("{name} can only be used as a statement")));
            for a in args {
                let _ = self.check_expr(ctx, a)?;
            }
            return Ok((dummy_expr(), None));
        }

        if matches!(op, Builtin::Matmul | Builtin::Matmul32) {
            let mut typed_args = Vec::with_capacity(5);
            let mut has_poison = false;
            let vec_ty = if op == Builtin::Matmul32 {
                Type::Vec32
            } else {
                Type::Vec
            };
            for (i, arg) in args.iter().enumerate() {
                let expected = if i < 2 { vec_ty } else { Type::Num };
                let (t, ty_opt) = self.expect_type(
                    ctx,
                    arg,
                    expected,
                    &format!("{name} argument {}", i + 1),
                )?;
                if ty_opt.is_none() {
                    has_poison = true;
                }
                typed_args.push(t);
            }
            if args.len() != 3 && args.len() != 5 {
                ctx.errs.push(err(
                    span,
                    &format!("{name} expects 3 or 5 arguments, got {}", args.len()),
                ));
                return Ok((dummy_expr(), None));
            }
            if has_poison {
                return Ok((dummy_expr(), None));
            }
            if typed_args.len() == 3 {
                let n = typed_args[2].clone();
                typed_args.push(n.clone());
                typed_args.push(n);
            }
            return Ok((
                TypedExpr {
                    kind: TypedExprKind::Builtin {
                        op,
                        args: typed_args,
                    },
                    ty: vec_ty,
                },
                Some(vec_ty),
            ));
        }

        let (min_arity, max_arity) = match op {
            Builtin::Clock => (0, 0),
            Builtin::Rand | Builtin::Randn => (0, 2),
            Builtin::Rand32 | Builtin::Randn32 | Builtin::Vec | Builtin::Vec32 => (1, 2),
            Builtin::Sqrt
            | Builtin::Abs
            | Builtin::Sin
            | Builtin::Cos
            | Builtin::Exp
            | Builtin::Log
            | Builtin::Tanh
            | Builtin::Floor
            | Builtin::Sum
            | Builtin::Argmax
            | Builtin::Len => (1, 1),
            Builtin::Min | Builtin::Max | Builtin::Pow | Builtin::Dot => (2, 2),
            Builtin::Fma | Builtin::Transpose => (3, 3),
            Builtin::Matmul | Builtin::Matmul32 | Builtin::MatmulInto | Builtin::Print => {
                unreachable!()
            }
        };

        let mut typed_args = Vec::with_capacity(args.len());
        let mut arg_tys = Vec::with_capacity(args.len());
        let mut has_poison = false;
        for (i, arg) in args.iter().enumerate() {
            let (t, ty_opt) = self.check_expr(ctx, arg)?;
            if let Some(ty) = ty_opt {
                let ok = match op {
                    Builtin::Dot | Builtin::Sum | Builtin::Argmax => ty.is_vec(),
                    Builtin::Transpose => {
                        if i == 0 {
                            ty.is_vec()
                        } else {
                            ty == Type::Num
                        }
                    }
                    Builtin::Len => ty.is_vec() || ty == Type::Str,
                    _ => ty == Type::Num,
                };
                if !ok {
                    ctx.errs.push(err(
                        arg.span,
                        &format!("{name} argument {} has invalid type {}", i + 1, ty_name(ty)),
                    ));
                    has_poison = true;
                }
            } else {
                has_poison = true;
            }
            arg_tys.push(ty_opt);
            typed_args.push(t);
        }

        if args.len() < min_arity || args.len() > max_arity {
            let expected = if min_arity == max_arity {
                format!("{min_arity}")
            } else {
                format!("{min_arity}..={max_arity}")
            };
            ctx.errs.push(err(
                span,
                &format!("{name} expects {expected} argument(s), got {}", args.len()),
            ));
            return Ok((dummy_expr(), None));
        }

        if op == Builtin::Dot {
            if let (Some(t0), Some(t1)) = (arg_tys[0], arg_tys[1]) {
                if t0 != t1 {
                    ctx.errs.push(err(
                        span,
                        &format!(
                            "dot arguments must have matching vector type, got {} and {}",
                            ty_name(t0),
                            ty_name(t1)
                        ),
                    ));
                    has_poison = true;
                }
            }
        }

        if has_poison {
            return Ok((dummy_expr(), None));
        }

        if op == Builtin::Fma {
            let c = typed_args.pop().unwrap();
            let b = typed_args.pop().unwrap();
            let a = typed_args.pop().unwrap();
            return Ok((
                TypedExpr {
                    kind: TypedExprKind::Fma {
                        op: FmaOp::Fmadd,
                        a: Box::new(a),
                        b: Box::new(b),
                        c: Box::new(c),
                    },
                    ty: Type::Num,
                },
                Some(Type::Num),
            ));
        }

        let ty = match op {
            Builtin::Vec => Type::Vec,
            Builtin::Vec32 | Builtin::Rand32 | Builtin::Randn32 => Type::Vec32,
            Builtin::Rand | Builtin::Randn => {
                if typed_args.is_empty() {
                    Type::Num
                } else {
                    Type::Vec
                }
            }
            Builtin::Transpose => arg_tys[0].unwrap(),
            _ => Type::Num,
        };
        Ok((
            TypedExpr {
                kind: TypedExprKind::Builtin {
                    op,
                    args: typed_args,
                },
                ty,
            },
            Some(ty),
        ))
    }
}

fn has_direct_break(stmts: &[TypedStmt]) -> bool {
    stmts.iter().any(|s| match s {
        TypedStmt::Break => true,
        TypedStmt::If {
            then_body,
            else_body,
            ..
        } => has_direct_break(then_body) || has_direct_break(else_body),
        _ => false,
    })
}

fn all_paths_return(stmts: &[TypedStmt]) -> bool {
    stmts.iter().any(|s| match s {
        TypedStmt::Return(_) => true,
        TypedStmt::If {
            then_body,
            else_body,
            ..
        } => !else_body.is_empty() && all_paths_return(then_body) && all_paths_return(else_body),
        TypedStmt::While { cond, body } => {
            matches!(cond.kind, TypedExprKind::Num(v) if v != 0.0 && !v.is_nan())
                && !has_direct_break(body)
        }
        _ => false,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::parser::parse;

    #[test]
    fn check_rejects_type_errors_and_loop_assign() {
        assert!(check(&parse(r#"let x = "a" + 1"#).unwrap()).is_err());
        assert!(check(&parse("for i in 0..5 { i = 2 }").unwrap()).is_err());
        assert!(check(&parse("let v = vec(4)\nprint(v)").unwrap()).is_err());
        assert!(check(&parse("let x = print(1)").unwrap()).is_err());
        assert!(check(&parse(r#"if "x" { print(1) }"#).unwrap()).is_err());
        assert!(check(&parse("return 1").unwrap()).is_err());
    }

    #[test]
    fn check_valid_program_and_fma_lowering() {
        let p = parse("let a = vec(4, 1.0)\nlet s = 0\nfor i in 0..len(a) { s = fma(a[i], 2, s) }\nprint(s)").unwrap();
        let tp = check(&p).unwrap();
        assert_eq!(tp.vars.len(), 3);
        assert!(tp.vars[2].is_loop_var);
        assert!(matches!(tp.stmts[3], TypedStmt::Print(_)));
    }

    #[test]
    fn check_fn_specialization_recursion_and_errors() {
        let src = r#"
fn add(a, b) {
    return a + b
}
fn fact(n) {
    if n > 1 {
        let sub = fact(n - 1)
        return n * sub
    }
    return 1
}
fn even(n) {
    if n > 0 { return odd(n - 1) }
    return 1
}
fn odd(n) {
    if n > 0 { return even(n - 1) }
    return 0
}
fn set0(v, x) {
    v[0] = x
}
let v = vec(2)
set0(v, add(1, 2))
print(add("hi", "!"))
print(fact(5))
print(even(4))
"#;
        let tp = check(&parse(src).unwrap()).unwrap();
        assert_eq!(tp.fns.len(), 6);
        assert!(matches!(tp.stmts[1], TypedStmt::VoidCall { .. }));

        assert!(check(&parse("fn f() { return }\nlet x = f()").unwrap()).is_err());
        assert!(check(&parse("fn f(x) { if x > 0 { return 1 } }\nlet y = f(1)").unwrap()).is_err());
        assert!(check(&parse("fn f(x) { if x > 0 { return 1 } return \"a\" }\nlet y = f(1)").unwrap()).is_err());
        assert!(check(&parse("fn f(x) { return f(x) }\nlet y = f(1)").unwrap()).is_err());
        assert!(check(&parse("let g = 1\nfn f() { return g }\nlet y = f()").unwrap()).is_err());
    }

    #[test]
    fn check_math_builtins_and_matmul_norm() {
        let src = r#"
let a = vec(4, 1.0)
let b = vec(4, 2.0)
let c = matmul(a, b, 2)
let d = matmul(a, b, 2, 2, 1)
let a32 = vec32(4, 1.0)
let b32 = vec32(4)
let c32 = matmul32(a32, b32, 2)
let d32 = matmul32(a32, b32, 2, 2, 1)
b32[0] = a32[0] + 1.0
print(sin(0) + cos(0) + exp(0) + log(1) + len(c) + len(d) + len(c32) + len(d32) + sum(c32) + dot(a32, b32))
"#;
        let tp = check(&parse(src).unwrap()).unwrap();
        assert_eq!(tp.vars.len(), 8);
        assert!(matches!(tp.stmts[0], TypedStmt::Let { .. }));
        assert!(check(&parse("let a = vec(4)\nlet b = vec32(4)\nprint(dot(a, b))").unwrap()).is_err());
        assert!(check(&parse("let a = vec32(4)\nlet c = matmul(a, a, 2)").unwrap()).is_err());
        assert!(check(&parse("let a = vec(4)\nlet c = matmul32(a, a, 2)").unwrap()).is_err());
        assert!(check(&parse("let a = vec32(4)\nprint(a)").unwrap()).is_err());
        assert!(check(&parse("let a = vec(4)\na = vec32(4)").unwrap()).is_err());
    }

    #[test]
    fn check_v4_loop_ctrl_ops_and_builtins() {
        assert!(check(&parse("break").unwrap()).is_err());
        assert!(check(&parse("continue").unwrap()).is_err());
        assert!(check(&parse("for i in 0..3 { break }\ncontinue").unwrap()).is_err());
        assert!(check(&parse("fn f() { break }\nf()").unwrap()).is_err());
        assert!(check(&parse(r#"let x = !"s""#).unwrap()).is_err());
        assert!(check(&parse(r#"let x = "a" && 1"#).unwrap()).is_err());
        assert!(check(&parse(r#"let x = 5 % "a""#).unwrap()).is_err());
        assert!(check(&parse("fn f(x) { while 1 { if x > 0 { break } return 1 } }\nlet y = f(1)").unwrap()).is_err());
        assert!(check(&parse("fn f(x) { while 1 { if x > 0 { return x } x = x + 1 } }\nlet y = f(1)").unwrap()).is_ok());
        assert!(check(&parse("print(pow(2, 3) + tanh(0.5) + floor(2.9) + (!0 && 1 || 0) + (7 % 3))").unwrap()).is_ok());
    }

    #[test]
    fn check_v5_prng_linalg_and_multi_error_recovery() {
        let src = r#"
let r0 = rand() + randn()
let v = rand(4, 123)
let vn = randn(4)
let v32 = rand32(4, 7)
let vn32 = randn32(4)
let vt = transpose(v, 2, 2)
let vt32 = transpose(v32, 2, 2)
let c = vec32(4)
matmul_into(c, v32, vt32, 2)
matmul_into(c, v32, vt32, 2, 2, 2, 0.5)
print(r0 + argmax(vt) + argmax(vt32) + sum(vn) + sum(vn32))
"#;
        let tp = check(&parse(src).unwrap()).unwrap();
        assert!(matches!(tp.stmts[8], TypedStmt::MatmulInto { .. }));
        assert!(matches!(tp.stmts[9], TypedStmt::MatmulInto { .. }));

        // Multi-error recovery without poison cascades:
        let bad = r#"
let x = "a" + 1
let y = x + 1
print(y)
let c = vec(4)
let a = vec32(4)
matmul_into(c, a, a, 2)
break
"#;
        let err = check(&parse(bad).unwrap()).unwrap_err();
        let lines: Vec<_> = err.lines().collect();
        assert_eq!(lines.len(), 3, "expected 3 distinct non-cascading errors, got:\n{err}");
        assert!(check(&parse("let c = vec(4)\nlet x = matmul_into(c, c, c, 2)").unwrap()).is_err());
        assert!(check(&parse("let r = rand32()").unwrap()).is_err());
    }

    #[test]
    fn check_examples_parse_and_typecheck() {
        for path in [
            "examples/bench_math_vs_nonmath.math",
            "examples/matmul.math",
            "examples/mlp.math",
            "examples/nbody.math",
            "examples/heat2d.math",
            "examples/montecarlo.math",
        ] {
            let src = std::fs::read_to_string(path).unwrap();
            let prog = parse(&src).unwrap();
            check(&prog).unwrap();
        }
    }
}
