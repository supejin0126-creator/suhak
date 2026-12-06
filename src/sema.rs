use std::collections::{HashMap, HashSet};

use crate::ast::{
    BinOp, Builtin, Expr, ExprKind, FmaOp, FnDef, FnId, Program, Span, Stmt, Type, TypedExpr,
    TypedExprKind, TypedFn, TypedProgram, TypedStmt, UnOp, VarId, VarInfo,
};

pub fn check(prog: &Program) -> Result<TypedProgram, String> {
    let mut fn_defs = HashMap::new();
    for f in &prog.fns {
        if Builtin::from_name(&f.name).is_some() {
            return Err(err(f.span, &format!("cannot redefine builtin '{}'", f.name)));
        }
        if fn_defs.insert(f.name.clone(), f).is_some() {
            return Err(err(f.span, &format!("duplicate function '{}'", f.name)));
        }
        let mut seen = HashSet::new();
        for p in &f.params {
            if !seen.insert(p.as_str()) {
                return Err(err(
                    f.span,
                    &format!("duplicate parameter '{p}' in function '{}'", f.name),
                ));
            }
        }
    }

    let mut sema = Sema {
        fn_defs,
        specs: HashMap::new(),
        fn_rets: Vec::new(),
        typed_fns: Vec::new(),
        deferred_recheck: Vec::new(),
    };
    let mut main_ctx = ScopeCtx::new(false, false);
    let stmts = sema.check_stmts(&mut main_ctx, &prog.stmts).map_err(|e| match e {
        SemaErr::Fatal(s) => s,
        SemaErr::PendingRet(_) => unreachable!("main has no pending recursion"),
    })?;
    sema.drain_deferred().map_err(|e| match e {
        SemaErr::Fatal(s) => s,
        SemaErr::PendingRet(_) => unreachable!("deferred recheck cannot remain pending"),
    })?;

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

enum SemaErr {
    Fatal(String),
    PendingRet(FnId),
}

struct ScopeCtx {
    vars: Vec<VarInfo>,
    scopes: Vec<HashMap<String, VarId>>,
    pending_vars: Vec<HashSet<String>>,
    ret_ty: Option<Option<Type>>,
    in_fn: bool,
    allow_pending: bool,
    loop_depth: u32,
    pending_ids: Vec<FnId>,
    saw_pending_val: bool,
}

impl ScopeCtx {
    fn new(in_fn: bool, allow_pending: bool) -> Self {
        Self {
            vars: Vec::new(),
            scopes: vec![HashMap::new()],
            pending_vars: vec![HashSet::new()],
            ret_ty: None,
            in_fn,
            allow_pending,
            loop_depth: 0,
            pending_ids: Vec::new(),
            saw_pending_val: false,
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

    fn lookup(&self, name: &str) -> Option<&VarInfo> {
        for scope in self.scopes.iter().rev() {
            if let Some(&id) = scope.get(name) {
                return Some(&self.vars[id.0 as usize]);
            }
        }
        None
    }

    fn is_pending_var(&self, name: &str) -> bool {
        self.allow_pending && self.pending_vars.iter().rev().any(|s| s.contains(name))
    }

    fn define_var(&mut self, name: String, ty: Type, is_loop_var: bool) -> VarId {
        let id = VarId(self.vars.len() as u32);
        self.vars.push(VarInfo {
            id,
            ty,
            is_loop_var,
        });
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
    fn_rets: Vec<Option<Option<Type>>>,
    typed_fns: Vec<Option<TypedFn>>,
    deferred_recheck: Vec<(FnId, &'a FnDef, Vec<Type>)>,
}

impl<'a> Sema<'a> {
    fn specialize_fn(
        &mut self,
        name: &str,
        arg_types: &[Type],
        span: Span,
    ) -> Result<(FnId, Option<Type>), SemaErr> {
        let Some(&fn_def) = self.fn_defs.get(name) else {
            return Err(SemaErr::Fatal(err(
                span,
                &format!("unknown function '{name}'"),
            )));
        };
        if arg_types.len() != fn_def.params.len() {
            return Err(SemaErr::Fatal(err(
                span,
                &format!(
                    "{name} expects {} argument(s), got {}",
                    fn_def.params.len(),
                    arg_types.len()
                ),
            )));
        }
        let key = (name.to_string(), arg_types.to_vec());
        if let Some(&id) = self.specs.get(&key) {
            return match self.fn_rets[id.0 as usize] {
                Some(ret) => Ok((id, ret)),
                None => Err(SemaErr::PendingRet(id)),
            };
        }

        let id = FnId(self.typed_fns.len() as u32);
        self.specs.insert(key, id);
        self.fn_rets.push(None);
        self.typed_fns.push(None);

        let mut ctx = self.init_fn_ctx(fn_def, arg_types, true);
        let body = self.check_stmts(&mut ctx, &fn_def.body)?;
        let ret_ty = match ctx.ret_ty {
            Some(r) => r,
            None if ctx.saw_pending_val => {
                return Err(SemaErr::Fatal(err(
                    fn_def.span,
                    &format!("cannot infer return type of recursive function '{name}'"),
                )));
            }
            None => None,
        };
        self.fn_rets[id.0 as usize] = Some(ret_ty);

        if ctx.pending_ids.is_empty() {
            if ret_ty.is_some() && !all_paths_return(&body) {
                return Err(SemaErr::Fatal(err(
                    fn_def.span,
                    &format!("not all code paths return a value in function '{name}'"),
                )));
            }
            let params = (0..fn_def.params.len() as u32).map(VarId).collect();
            self.typed_fns[id.0 as usize] = Some(TypedFn {
                params,
                vars: ctx.vars,
                ret_ty,
                body,
            });
        } else if ctx.pending_ids.iter().all(|&pid| pid == id) {
            self.check_fn_strict(id, fn_def, arg_types, ret_ty)?;
        } else {
            self.deferred_recheck
                .push((id, fn_def, arg_types.to_vec()));
        }

        Ok((id, ret_ty))
    }

    fn init_fn_ctx(&self, fn_def: &FnDef, arg_types: &[Type], allow_pending: bool) -> ScopeCtx {
        let mut ctx = ScopeCtx::new(true, allow_pending);
        for (p, &ty) in fn_def.params.iter().zip(arg_types) {
            ctx.define_var(p.clone(), ty, false);
        }
        ctx
    }

    fn check_fn_strict(
        &mut self,
        id: FnId,
        fn_def: &FnDef,
        arg_types: &[Type],
        ret_ty: Option<Type>,
    ) -> Result<(), SemaErr> {
        let mut ctx = self.init_fn_ctx(fn_def, arg_types, false);
        let body = self.check_stmts(&mut ctx, &fn_def.body)?;
        if ret_ty.is_some() && !all_paths_return(&body) {
            return Err(SemaErr::Fatal(err(
                fn_def.span,
                &format!(
                    "not all code paths return a value in function '{}'",
                    fn_def.name
                ),
            )));
        }
        let params = (0..fn_def.params.len() as u32).map(VarId).collect();
        self.typed_fns[id.0 as usize] = Some(TypedFn {
            params,
            vars: ctx.vars,
            ret_ty,
            body,
        });
        Ok(())
    }

    fn drain_deferred(&mut self) -> Result<(), SemaErr> {
        while let Some((id, fn_def, arg_types)) = self.deferred_recheck.pop() {
            let ret_ty = self.fn_rets[id.0 as usize].expect("deferred fn return resolved");
            self.check_fn_strict(id, fn_def, &arg_types, ret_ty)?;
        }
        Ok(())
    }

    fn check_block(&mut self, ctx: &mut ScopeCtx, stmts: &[Stmt]) -> Result<Vec<TypedStmt>, SemaErr> {
        ctx.push_scope();
        let res = self.check_stmts(ctx, stmts);
        ctx.pop_scope();
        res
    }

    fn check_stmts(&mut self, ctx: &mut ScopeCtx, stmts: &[Stmt]) -> Result<Vec<TypedStmt>, SemaErr> {
        let mut out = Vec::with_capacity(stmts.len());
        for stmt in stmts {
            match self.check_stmt(ctx, stmt) {
                Ok(ts) => out.push(ts),
                Err(SemaErr::PendingRet(pid)) if ctx.allow_pending => {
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

    fn check_stmt(&mut self, ctx: &mut ScopeCtx, stmt: &Stmt) -> Result<TypedStmt, SemaErr> {
        match stmt {
            Stmt::Let { name, value } => {
                let value = self.check_expr(ctx, value)?;
                let var = ctx.define_var(name.clone(), value.ty, false);
                Ok(TypedStmt::Let { var, value })
            }
            Stmt::Assign { name, value, span } => {
                let Some(info) = ctx.lookup(name).cloned() else {
                    if ctx.is_pending_var(name) {
                        return Err(SemaErr::PendingRet(FnId(0)));
                    }
                    return Err(SemaErr::Fatal(err(
                        *span,
                        &format!("undefined variable '{name}'"),
                    )));
                };
                if info.is_loop_var {
                    return Err(SemaErr::Fatal(err(
                        *span,
                        &format!("cannot assign to loop variable '{name}'"),
                    )));
                }
                let value = self.check_expr(ctx, value)?;
                if value.ty != info.ty {
                    return Err(SemaErr::Fatal(err(
                        *span,
                        &format!(
                            "cannot assign {} to {} variable '{name}'",
                            ty_name(value.ty),
                            ty_name(info.ty)
                        ),
                    )));
                }
                Ok(TypedStmt::Assign {
                    var: info.id,
                    value,
                })
            }
            Stmt::IndexAssign {
                target,
                index,
                value,
                span,
            } => {
                let Some(info) = ctx.lookup(target).cloned() else {
                    if ctx.is_pending_var(target) {
                        return Err(SemaErr::PendingRet(FnId(0)));
                    }
                    return Err(SemaErr::Fatal(err(
                        *span,
                        &format!("undefined variable '{target}'"),
                    )));
                };
                if !info.ty.is_vec() {
                    return Err(SemaErr::Fatal(err(
                        *span,
                        &format!("cannot index {} variable '{target}'", ty_name(info.ty)),
                    )));
                }
                let index = self.expect_type(ctx, index, Type::Num, "vector index")?;
                let value = self.expect_type(ctx, value, Type::Num, "vector element")?;
                Ok(TypedStmt::IndexAssign {
                    vec: info.id,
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
                let start = self.expect_type(ctx, start, Type::Num, "loop start")?;
                let end = self.expect_type(ctx, end, Type::Num, "loop end")?;
                ctx.push_scope();
                ctx.loop_depth += 1;
                let var_id = ctx.define_var(var.clone(), Type::Num, true);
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
                let cond = self.expect_type(ctx, cond, Type::Num, "while condition")?;
                ctx.loop_depth += 1;
                let body_res = self.check_block(ctx, body);
                ctx.loop_depth -= 1;
                Ok(TypedStmt::While {
                    cond,
                    body: body_res?,
                })
            }
            Stmt::Break { span } => {
                if ctx.loop_depth == 0 {
                    return Err(SemaErr::Fatal(err(*span, "break outside loop")));
                }
                Ok(TypedStmt::Break)
            }
            Stmt::Continue { span } => {
                if ctx.loop_depth == 0 {
                    return Err(SemaErr::Fatal(err(*span, "continue outside loop")));
                }
                Ok(TypedStmt::Continue)
            }
            Stmt::If {
                cond,
                then_body,
                else_body,
            } => {
                let cond = self.expect_type(ctx, cond, Type::Num, "if condition")?;
                let then_body = self.check_block(ctx, then_body)?;
                let else_body = self.check_block(ctx, else_body)?;
                Ok(TypedStmt::If {
                    cond,
                    then_body,
                    else_body,
                })
            }
            Stmt::Return { value, span } => {
                if !ctx.in_fn {
                    return Err(SemaErr::Fatal(err(*span, "return outside function")));
                }
                match value {
                    None => {
                        match ctx.ret_ty {
                            None => ctx.ret_ty = Some(None),
                            Some(None) => {}
                            Some(Some(expected)) => {
                                return Err(SemaErr::Fatal(err(
                                    *span,
                                    &format!("must return {} value", ty_name(expected)),
                                )));
                            }
                        }
                        Ok(TypedStmt::Return(None))
                    }
                    Some(expr) => {
                        let val = self.check_expr(ctx, expr)?;
                        match ctx.ret_ty {
                            None => ctx.ret_ty = Some(Some(val.ty)),
                            Some(None) => {
                                return Err(SemaErr::Fatal(err(
                                    *span,
                                    "void function cannot return a value",
                                )));
                            }
                            Some(Some(expected)) if expected != val.ty => {
                                return Err(SemaErr::Fatal(err(
                                    *span,
                                    &format!(
                                        "return type mismatch: expected {}, got {}",
                                        ty_name(expected),
                                        ty_name(val.ty)
                                    ),
                                )));
                            }
                            Some(Some(_)) => {}
                        }
                        Ok(TypedStmt::Return(Some(val)))
                    }
                }
            }
            Stmt::Expr { expr, span } => {
                if let ExprKind::Call { name, args } = &expr.kind {
                    if name == "print" {
                        if args.len() != 1 {
                            return Err(SemaErr::Fatal(err(*span, "print expects 1 argument")));
                        }
                        let arg = self.check_expr(ctx, &args[0])?;
                        if !matches!(arg.ty, Type::Num | Type::Str) {
                            return Err(SemaErr::Fatal(err(
                                args[0].span,
                                &format!("cannot print {}", ty_name(arg.ty)),
                            )));
                        }
                        return Ok(TypedStmt::Print(arg));
                    }
                    if Builtin::from_name(name).is_none() {
                        let mut typed_args = Vec::with_capacity(args.len());
                        let mut arg_types = Vec::with_capacity(args.len());
                        for a in args {
                            match self.check_expr(ctx, a) {
                                Ok(t) => {
                                    arg_types.push(t.ty);
                                    typed_args.push(t);
                                }
                                Err(SemaErr::PendingRet(pid)) if ctx.allow_pending => {
                                    ctx.saw_pending_val = true;
                                    return Err(SemaErr::PendingRet(pid));
                                }
                                Err(e) => return Err(e),
                            }
                        }
                        let (func, ret_ty) = self.specialize_fn(name, &arg_types, expr.span)?;
                        return Ok(match ret_ty {
                            None => TypedStmt::VoidCall {
                                func,
                                args: typed_args,
                            },
                            Some(ty) => TypedStmt::Expr(TypedExpr {
                                kind: TypedExprKind::Call {
                                    func,
                                    args: typed_args,
                                },
                                ty,
                            }),
                        });
                    }
                }
                Ok(TypedStmt::Expr(self.check_expr(ctx, expr)?))
            }
        }
    }

    fn expect_type(
        &mut self,
        ctx: &mut ScopeCtx,
        expr: &Expr,
        expected: Type,
        label: &str,
    ) -> Result<TypedExpr, SemaErr> {
        let typed = self.check_expr(ctx, expr)?;
        if typed.ty != expected {
            return Err(SemaErr::Fatal(err(
                expr.span,
                &format!(
                    "{label} must be {}, got {}",
                    ty_name(expected),
                    ty_name(typed.ty)
                ),
            )));
        }
        Ok(typed)
    }

    fn check_expr(&mut self, ctx: &mut ScopeCtx, expr: &Expr) -> Result<TypedExpr, SemaErr> {
        match &expr.kind {
            ExprKind::Num(v) => Ok(TypedExpr {
                kind: TypedExprKind::Num(*v),
                ty: Type::Num,
            }),
            ExprKind::Str(s) => Ok(TypedExpr {
                kind: TypedExprKind::Str(s.clone()),
                ty: Type::Str,
            }),
            ExprKind::Var(name) => {
                if let Some(info) = ctx.lookup(name) {
                    Ok(TypedExpr {
                        kind: TypedExprKind::Var(info.id),
                        ty: info.ty,
                    })
                } else if ctx.is_pending_var(name) {
                    Err(SemaErr::PendingRet(FnId(0)))
                } else {
                    Err(SemaErr::Fatal(err(
                        expr.span,
                        &format!("undefined variable '{name}'"),
                    )))
                }
            }
            ExprKind::Index { target, index } => {
                let target_t = self.check_expr(ctx, target)?;
                if !target_t.ty.is_vec() {
                    return Err(SemaErr::Fatal(err(
                        target.span,
                        &format!("index target must be vec or vec32, got {}", ty_name(target_t.ty)),
                    )));
                }
                let index_t = self.expect_type(ctx, index, Type::Num, "vector index")?;
                Ok(TypedExpr {
                    kind: TypedExprKind::Index {
                        target: Box::new(target_t),
                        index: Box::new(index_t),
                    },
                    ty: Type::Num,
                })
            }
            ExprKind::Unary { op, expr: inner } => {
                let label = match op {
                    UnOp::Neg => "unary '-' operand",
                    UnOp::Not => "unary '!' operand",
                };
                let inner_t = self.expect_type(ctx, inner, Type::Num, label)?;
                Ok(TypedExpr {
                    kind: TypedExprKind::Unary {
                        op: *op,
                        expr: Box::new(inner_t),
                    },
                    ty: Type::Num,
                })
            }
            ExprKind::Binary { op, lhs, rhs } => {
                let l = self.check_expr(ctx, lhs)?;
                let r = self.check_expr(ctx, rhs)?;
                let ty = match op {
                    BinOp::Add => match (l.ty, r.ty) {
                        (Type::Num, Type::Num) => Type::Num,
                        (Type::Str, Type::Str) => Type::Str,
                        _ => {
                            return Err(SemaErr::Fatal(err(
                                expr.span,
                                &format!(
                                    "cannot apply '+' to {} and {}",
                                    ty_name(l.ty),
                                    ty_name(r.ty)
                                ),
                            )));
                        }
                    },
                    BinOp::Eq | BinOp::Ne => match (l.ty, r.ty) {
                        (Type::Num, Type::Num) | (Type::Str, Type::Str) => Type::Num,
                        _ => {
                            return Err(SemaErr::Fatal(err(
                                expr.span,
                                &format!(
                                    "cannot compare {} and {}",
                                    ty_name(l.ty),
                                    ty_name(r.ty)
                                ),
                            )));
                        }
                    },
                    BinOp::Sub
                    | BinOp::Mul
                    | BinOp::Div
                    | BinOp::Mod
                    | BinOp::Lt
                    | BinOp::Le
                    | BinOp::Gt
                    | BinOp::Ge
                    | BinOp::And
                    | BinOp::Or => {
                        if l.ty != Type::Num || r.ty != Type::Num {
                            return Err(SemaErr::Fatal(err(
                                expr.span,
                                &format!(
                                    "binary operator requires num operands, got {} and {}",
                                    ty_name(l.ty),
                                    ty_name(r.ty)
                                ),
                            )));
                        }
                        Type::Num
                    }
                };
                Ok(TypedExpr {
                    kind: TypedExprKind::Binary {
                        op: *op,
                        lhs: Box::new(l),
                        rhs: Box::new(r),
                    },
                    ty,
                })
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
    ) -> Result<TypedExpr, SemaErr> {
        let Some(op) = Builtin::from_name(name) else {
            let mut typed_args = Vec::with_capacity(args.len());
            let mut arg_types = Vec::with_capacity(args.len());
            for a in args {
                let t = self.check_expr(ctx, a)?;
                arg_types.push(t.ty);
                typed_args.push(t);
            }
            let (func, ret_ty) = self.specialize_fn(name, &arg_types, span)?;
            let Some(ty) = ret_ty else {
                return Err(SemaErr::Fatal(err(
                    span,
                    &format!("void function '{name}' cannot be used as a value"),
                )));
            };
            return Ok(TypedExpr {
                kind: TypedExprKind::Call {
                    func,
                    args: typed_args,
                },
                ty,
            });
        };

        if op == Builtin::Print {
            return Err(SemaErr::Fatal(err(
                span,
                "print can only be used as a statement",
            )));
        }

        if matches!(op, Builtin::Matmul | Builtin::Matmul32) {
            if args.len() != 3 && args.len() != 5 {
                return Err(SemaErr::Fatal(err(
                    span,
                    &format!("{name} expects 3 or 5 arguments, got {}", args.len()),
                )));
            }
            let vec_ty = if op == Builtin::Matmul32 {
                Type::Vec32
            } else {
                Type::Vec
            };
            let mut typed_args = Vec::with_capacity(5);
            for (i, arg) in args.iter().enumerate() {
                let expected = if i < 2 { vec_ty } else { Type::Num };
                typed_args.push(self.expect_type(
                    ctx,
                    arg,
                    expected,
                    &format!("{name} argument {}", i + 1),
                )?);
            }
            if typed_args.len() == 3 {
                let n = typed_args[2].clone();
                typed_args.push(n.clone());
                typed_args.push(n);
            }
            return Ok(TypedExpr {
                kind: TypedExprKind::Builtin {
                    op,
                    args: typed_args,
                },
                ty: vec_ty,
            });
        }

        let (min_arity, max_arity) = match op {
            Builtin::Clock => (0, 0),
            Builtin::Sqrt
            | Builtin::Abs
            | Builtin::Sin
            | Builtin::Cos
            | Builtin::Exp
            | Builtin::Log
            | Builtin::Tanh
            | Builtin::Floor
            | Builtin::Sum
            | Builtin::Len => (1, 1),
            Builtin::Vec | Builtin::Vec32 => (1, 2),
            Builtin::Min | Builtin::Max | Builtin::Pow | Builtin::Dot => (2, 2),
            Builtin::Fma => (3, 3),
            Builtin::Matmul | Builtin::Matmul32 | Builtin::Print => unreachable!(),
        };
        if args.len() < min_arity || args.len() > max_arity {
            let expected = if min_arity == max_arity {
                format!("{min_arity}")
            } else {
                format!("{min_arity}..={max_arity}")
            };
            return Err(SemaErr::Fatal(err(
                span,
                &format!("{name} expects {expected} argument(s), got {}", args.len()),
            )));
        }

        let mut typed_args = Vec::with_capacity(args.len());
        for (i, arg) in args.iter().enumerate() {
            let t = self.check_expr(ctx, arg)?;
            let ok = match op {
                Builtin::Dot | Builtin::Sum => t.ty.is_vec(),
                Builtin::Len => t.ty.is_vec() || t.ty == Type::Str,
                _ => t.ty == Type::Num,
            };
            if !ok {
                return Err(SemaErr::Fatal(err(
                    arg.span,
                    &format!(
                        "{name} argument {} has invalid type {}",
                        i + 1,
                        ty_name(t.ty)
                    ),
                )));
            }
            typed_args.push(t);
        }

        if op == Builtin::Dot && typed_args[0].ty != typed_args[1].ty {
            return Err(SemaErr::Fatal(err(
                span,
                &format!(
                    "dot arguments must have matching vector type, got {} and {}",
                    ty_name(typed_args[0].ty),
                    ty_name(typed_args[1].ty)
                ),
            )));
        }

        if op == Builtin::Fma {
            let c = typed_args.pop().unwrap();
            let b = typed_args.pop().unwrap();
            let a = typed_args.pop().unwrap();
            return Ok(TypedExpr {
                kind: TypedExprKind::Fma {
                    op: FmaOp::Fmadd,
                    a: Box::new(a),
                    b: Box::new(b),
                    c: Box::new(c),
                },
                ty: Type::Num,
            });
        }

        let ty = match op {
            Builtin::Vec => Type::Vec,
            Builtin::Vec32 => Type::Vec32,
            _ => Type::Num,
        };
        Ok(TypedExpr {
            kind: TypedExprKind::Builtin {
                op,
                args: typed_args,
            },
            ty,
        })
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
        // Monomorphic specialization + recursion before base return + mutual recursion.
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
        // add(Num,Num), add(Str,Str), fact(Num), even(Num), odd(Num), set0(Vec,Num) => 6 specs
        assert_eq!(tp.fns.len(), 6);
        assert!(matches!(tp.stmts[1], TypedStmt::VoidCall { .. }));

        // Error cases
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
    fn check_examples_parse_and_typecheck() {
        for path in [
            "examples/bench_math_vs_nonmath.math",
            "examples/matmul.math",
            "examples/mlp.math",
            "examples/nbody.math",
            "examples/heat2d.math",
        ] {
            let src = std::fs::read_to_string(path).unwrap();
            let prog = parse(&src).unwrap();
            check(&prog).unwrap();
        }
    }
}
