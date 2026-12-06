//! AST/TypedIR optimizer, function inliner, and AVX2/CUDA auto-vectorizer for `suhak`.

use std::collections::{HashMap, HashSet};

use crate::ast::{
    BinOp, Builtin, FmaOp, FnId, Type, TypedExpr, TypedExprKind, TypedFn, TypedProgram, TypedStmt,
    UnOp, VarId, VarInfo, VecAccess, VecBuiltin, VecExpr, VecLoopKind, VecPlan, VecStore,
};

pub fn optimize(mut prog: TypedProgram) -> TypedProgram {
    let n_fns = prog.fns.len();
    let non_math = compute_non_math_fns(&prog.fns);
    let recursive = compute_recursive_fns(&prog.fns);
    let inlineable: Vec<bool> = (0..n_fns)
        .map(|i| !non_math[i] && !recursive[i] && can_inline_fn(&prog.fns[i]))
        .collect();

    // Pass 1: inline/fold/prop all functions (including math loops inside non-math fns) before vectorizing.
    for i in 0..n_fns {
        let fns_snapshot = prog.fns.clone();
        let mut f = prog.fns[i].clone();
        f.body = scalar_opt_block(f.body, &mut f.vars, &fns_snapshot, &inlineable);
        prog.fns[i] = f;
    }

    let fns_snapshot = prog.fns.clone();
    let main_scalar = scalar_opt_block(prog.stmts, &mut prog.vars, &fns_snapshot, &inlineable);
    prog.stmts = vectorize_and_contract(main_scalar, &prog.vars, &[]);

    // Pass 2: vectorize remaining function bodies after inlining so callers never inline stale VecLoop IDs.
    for f in &mut prog.fns {
        let vec_params: Vec<VarId> = f
            .params
            .iter()
            .copied()
            .filter(|p| f.vars[p.0 as usize].ty.is_vec())
            .collect();
        let body = std::mem::take(&mut f.body);
        f.body = vectorize_and_contract(body, &f.vars, &vec_params);
    }
    prog
}

fn scalar_opt_block(
    stmts: Vec<TypedStmt>,
    vars: &mut Vec<VarInfo>,
    fns: &[TypedFn],
    inlineable: &[bool],
) -> Vec<TypedStmt> {
    let inlined = inline_stmts(stmts, vars, fns, inlineable, 0);
    let folded = fold_stmts(inlined);
    let proped = prop_for_locals(folded, vars);
    fold_stmts(proped)
}

fn vectorize_and_contract(
    stmts: Vec<TypedStmt>,
    vars: &[VarInfo],
    vec_params: &[VarId],
) -> Vec<TypedStmt> {
    let mut env = AliasEnv::new(vars.len(), vec_params);
    let mut outer_uses = HashMap::new();
    collect_var_counts(&stmts, vars, &mut outer_uses);
    let vectorized = vectorize_stmts_env(stmts, vars, &outer_uses, &mut env);
    contract_stmts(vectorized)
}

// --- Non-math & recursion analysis ---

fn compute_non_math_fns(fns: &[TypedFn]) -> Vec<bool> {
    let mut non_math: Vec<bool> = fns.iter().map(fn_directly_non_math).collect();
    let mut changed = true;
    while changed {
        changed = false;
        for (i, f) in fns.iter().enumerate() {
            if !non_math[i] && stmts_call_any(&f.body, &non_math) {
                non_math[i] = true;
                changed = true;
            }
        }
    }
    non_math
}

fn fn_directly_non_math(f: &TypedFn) -> bool {
    f.ret_ty == Some(Type::Str)
        || f.vars.iter().any(|v| v.ty == Type::Str)
        || stmts_touch_non_math(&f.body)
}

fn stmts_touch_non_math(stmts: &[TypedStmt]) -> bool {
    stmts.iter().any(|s| match s {
        TypedStmt::Print(_) => true,
        TypedStmt::Let { value, .. } | TypedStmt::Assign { value, .. } | TypedStmt::Expr(value) => {
            expr_touches_non_math(value)
        }
        TypedStmt::IndexAssign { index, value, .. } => {
            expr_touches_non_math(index) || expr_touches_non_math(value)
        }
        TypedStmt::For {
            start, end, body, ..
        } => {
            expr_touches_non_math(start)
                || expr_touches_non_math(end)
                || stmts_touch_non_math(body)
        }
        TypedStmt::While { cond, body } => {
            expr_touches_non_math(cond) || stmts_touch_non_math(body)
        }
        TypedStmt::If {
            cond,
            then_body,
            else_body,
        } => {
            expr_touches_non_math(cond)
                || stmts_touch_non_math(then_body)
                || stmts_touch_non_math(else_body)
        }
        TypedStmt::Return(Some(e)) => expr_touches_non_math(e),
        TypedStmt::Return(None) => false,
        TypedStmt::VoidCall { args, .. } => args.iter().any(expr_touches_non_math),
        TypedStmt::MatmulInto {
            c,
            a,
            b,
            m,
            k,
            n,
            beta,
        } => [c, a, b, m, k, n, beta]
            .into_iter()
            .any(expr_touches_non_math),
        TypedStmt::Break | TypedStmt::Continue | TypedStmt::VecLoop(_) => false,
    })
}

fn expr_touches_non_math(e: &TypedExpr) -> bool {
    if e.ty == Type::Str {
        return true;
    }
    match &e.kind {
        TypedExprKind::Str(_) => true,
        TypedExprKind::Index { target, index } => {
            expr_touches_non_math(target) || expr_touches_non_math(index)
        }
        TypedExprKind::Unary { expr, .. } => expr_touches_non_math(expr),
        TypedExprKind::Binary { lhs, rhs, .. } => {
            expr_touches_non_math(lhs) || expr_touches_non_math(rhs)
        }
        TypedExprKind::Builtin { op, args } => {
            *op == Builtin::Print || args.iter().any(expr_touches_non_math)
        }
        TypedExprKind::Fma { a, b, c, .. } => {
            expr_touches_non_math(a) || expr_touches_non_math(b) || expr_touches_non_math(c)
        }
        TypedExprKind::Call { args, .. } => args.iter().any(expr_touches_non_math),
        _ => false,
    }
}

fn stmts_call_any(stmts: &[TypedStmt], flags: &[bool]) -> bool {
    stmts.iter().any(|s| match s {
        TypedStmt::Let { value, .. } | TypedStmt::Assign { value, .. } | TypedStmt::Expr(value) => {
            expr_calls_any(value, flags)
        }
        TypedStmt::IndexAssign { index, value, .. } => {
            expr_calls_any(index, flags) || expr_calls_any(value, flags)
        }
        TypedStmt::For {
            start, end, body, ..
        } => {
            expr_calls_any(start, flags) || expr_calls_any(end, flags) || stmts_call_any(body, flags)
        }
        TypedStmt::While { cond, body } => {
            expr_calls_any(cond, flags) || stmts_call_any(body, flags)
        }
        TypedStmt::If {
            cond,
            then_body,
            else_body,
        } => {
            expr_calls_any(cond, flags)
                || stmts_call_any(then_body, flags)
                || stmts_call_any(else_body, flags)
        }
        TypedStmt::Return(Some(e)) | TypedStmt::Print(e) => expr_calls_any(e, flags),
        TypedStmt::Return(None) | TypedStmt::Break | TypedStmt::Continue | TypedStmt::VecLoop(_) => false,
        TypedStmt::VoidCall { func, args } => {
            flags[func.0 as usize] || args.iter().any(|a| expr_calls_any(a, flags))
        }
        TypedStmt::MatmulInto {
            c,
            a,
            b,
            m,
            k,
            n,
            beta,
        } => [c, a, b, m, k, n, beta]
            .into_iter()
            .any(|e| expr_calls_any(e, flags)),
    })
}

fn expr_calls_any(e: &TypedExpr, flags: &[bool]) -> bool {
    match &e.kind {
        TypedExprKind::Index { target, index } => {
            expr_calls_any(target, flags) || expr_calls_any(index, flags)
        }
        TypedExprKind::Unary { expr, .. } => expr_calls_any(expr, flags),
        TypedExprKind::Binary { lhs, rhs, .. } => {
            expr_calls_any(lhs, flags) || expr_calls_any(rhs, flags)
        }
        TypedExprKind::Builtin { args, .. } => args.iter().any(|a| expr_calls_any(a, flags)),
        TypedExprKind::Fma { a, b, c, .. } => {
            expr_calls_any(a, flags) || expr_calls_any(b, flags) || expr_calls_any(c, flags)
        }
        TypedExprKind::Call { func, args } => {
            flags[func.0 as usize] || args.iter().any(|a| expr_calls_any(a, flags))
        }
        _ => false,
    }
}

fn collect_callees_stmts(stmts: &[TypedStmt], out: &mut Vec<usize>) {
    for s in stmts {
        match s {
            TypedStmt::Let { value, .. }
            | TypedStmt::Assign { value, .. }
            | TypedStmt::Expr(value)
            | TypedStmt::Print(value)
            | TypedStmt::Return(Some(value)) => collect_callees_expr(value, out),
            TypedStmt::IndexAssign { index, value, .. } => {
                collect_callees_expr(index, out);
                collect_callees_expr(value, out);
            }
            TypedStmt::For {
                start, end, body, ..
            } => {
                collect_callees_expr(start, out);
                collect_callees_expr(end, out);
                collect_callees_stmts(body, out);
            }
            TypedStmt::While { cond, body } => {
                collect_callees_expr(cond, out);
                collect_callees_stmts(body, out);
            }
            TypedStmt::If {
                cond,
                then_body,
                else_body,
            } => {
                collect_callees_expr(cond, out);
                collect_callees_stmts(then_body, out);
                collect_callees_stmts(else_body, out);
            }
            TypedStmt::VoidCall { func, args } => {
                out.push(func.0 as usize);
                for a in args {
                    collect_callees_expr(a, out);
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
                    collect_callees_expr(e, out);
                }
            }
            TypedStmt::Return(None)
            | TypedStmt::Break
            | TypedStmt::Continue
            | TypedStmt::VecLoop(_) => {}
        }
    }
}

fn collect_callees_expr(e: &TypedExpr, out: &mut Vec<usize>) {
    match &e.kind {
        TypedExprKind::Index { target, index } => {
            collect_callees_expr(target, out);
            collect_callees_expr(index, out);
        }
        TypedExprKind::Unary { expr, .. } => collect_callees_expr(expr, out),
        TypedExprKind::Binary { lhs, rhs, .. } => {
            collect_callees_expr(lhs, out);
            collect_callees_expr(rhs, out);
        }
        TypedExprKind::Builtin { args, .. } => {
            for a in args {
                collect_callees_expr(a, out);
            }
        }
        TypedExprKind::Fma { a, b, c, .. } => {
            collect_callees_expr(a, out);
            collect_callees_expr(b, out);
            collect_callees_expr(c, out);
        }
        TypedExprKind::Call { func, args } => {
            out.push(func.0 as usize);
            for a in args {
                collect_callees_expr(a, out);
            }
        }
        _ => {}
    }
}

fn compute_recursive_fns(fns: &[TypedFn]) -> Vec<bool> {
    let n = fns.len();
    let mut edges = vec![Vec::new(); n];
    for (i, f) in fns.iter().enumerate() {
        collect_callees_stmts(&f.body, &mut edges[i]);
    }
    let mut rec = vec![false; n];
    for start in 0..n {
        let mut seen = vec![false; n];
        let mut stack = edges[start].clone();
        while let Some(cur) = stack.pop() {
            if cur == start {
                rec[start] = true;
                break;
            }
            if !seen[cur] {
                seen[cur] = true;
                stack.extend_from_slice(&edges[cur]);
            }
        }
    }
    rec
}

// --- Pure-math function inlining ---

fn has_return_in_loop(stmts: &[TypedStmt], in_loop: bool) -> bool {
    stmts.iter().any(|s| match s {
        TypedStmt::Return(_) => in_loop,
        TypedStmt::For { body, .. } | TypedStmt::While { body, .. } => {
            has_return_in_loop(body, true)
        }
        TypedStmt::If {
            then_body,
            else_body,
            ..
        } => has_return_in_loop(then_body, in_loop) || has_return_in_loop(else_body, in_loop),
        TypedStmt::Let { .. }
        | TypedStmt::Assign { .. }
        | TypedStmt::IndexAssign { .. }
        | TypedStmt::Break
        | TypedStmt::Continue
        | TypedStmt::VoidCall { .. }
        | TypedStmt::MatmulInto { .. }
        | TypedStmt::Print(_)
        | TypedStmt::Expr(_)
        | TypedStmt::VecLoop(_) => false,
    })
}

fn stmt_node_count(s: &TypedStmt) -> usize {
    match s {
        TypedStmt::Let { value, .. }
        | TypedStmt::Assign { value, .. }
        | TypedStmt::Expr(value)
        | TypedStmt::Print(value)
        | TypedStmt::Return(Some(value)) => expr_node_count(value),
        TypedStmt::IndexAssign { index, value, .. } => {
            1 + expr_node_count(index) + expr_node_count(value)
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
            1 + [c, a, b, m, k, n, beta]
                .into_iter()
                .map(expr_node_count)
                .sum::<usize>()
        }
        TypedStmt::For { body, .. } | TypedStmt::While { body, .. } => {
            1 + body.iter().map(stmt_node_count).sum::<usize>()
        }
        TypedStmt::If {
            then_body,
            else_body,
            ..
        } => {
            1 + then_body.iter().map(stmt_node_count).sum::<usize>()
                + else_body.iter().map(stmt_node_count).sum::<usize>()
        }
        _ => 1,
    }
}

fn expr_node_count(e: &TypedExpr) -> usize {
    match &e.kind {
        TypedExprKind::Index { target, index } => {
            1 + expr_node_count(target) + expr_node_count(index)
        }
        TypedExprKind::Unary { expr, .. } => 1 + expr_node_count(expr),
        TypedExprKind::Binary { lhs, rhs, .. } => 1 + expr_node_count(lhs) + expr_node_count(rhs),
        TypedExprKind::Builtin { args, .. } | TypedExprKind::Call { args, .. } => {
            1 + args.iter().map(expr_node_count).sum::<usize>()
        }
        TypedExprKind::Fma { a, b, c, .. } => {
            1 + expr_node_count(a) + expr_node_count(b) + expr_node_count(c)
        }
        _ => 1,
    }
}

fn stmts_has_return(stmts: &[TypedStmt]) -> bool {
    stmts.iter().any(|s| match s {
        TypedStmt::Return(_) => true,
        TypedStmt::For { body, .. } | TypedStmt::While { body, .. } => stmts_has_return(body),
        TypedStmt::If {
            then_body,
            else_body,
            ..
        } => stmts_has_return(then_body) || stmts_has_return(else_body),
        TypedStmt::Break
        | TypedStmt::Continue
        | TypedStmt::Let { .. }
        | TypedStmt::Assign { .. }
        | TypedStmt::IndexAssign { .. }
        | TypedStmt::VoidCall { .. }
        | TypedStmt::MatmulInto { .. }
        | TypedStmt::Print(_)
        | TypedStmt::Expr(_)
        | TypedStmt::VecLoop(_) => false,
    })
}

fn returns_terminal_only(stmts: &[TypedStmt]) -> bool {
    let Some((last, head)) = stmts.split_last() else {
        return true;
    };
    if stmts_has_return(head) {
        return false;
    }
    match last {
        TypedStmt::Return(_) => true,
        TypedStmt::If {
            then_body,
            else_body,
            ..
        } => returns_terminal_only(then_body) && returns_terminal_only(else_body),
        other => !stmts_has_return(std::slice::from_ref(other)),
    }
}

fn can_inline_fn(f: &TypedFn) -> bool {
    let nodes: usize = f.body.iter().map(stmt_node_count).sum();
    nodes <= 160
        && !has_return_in_loop(&f.body, false)
        && returns_terminal_only(&normalize_returns(&f.body))
}

fn is_var_reassigned_in_stmts(stmts: &[TypedStmt], target: VarId) -> bool {
    stmts.iter().any(|s| match s {
        TypedStmt::Let { var, .. } | TypedStmt::Assign { var, .. } => *var == target,
        TypedStmt::For { var, body, .. } => *var == target || is_var_reassigned_in_stmts(body, target),
        TypedStmt::While { body, .. } => is_var_reassigned_in_stmts(body, target),
        TypedStmt::If {
            then_body,
            else_body,
            ..
        } => is_var_reassigned_in_stmts(then_body, target) || is_var_reassigned_in_stmts(else_body, target),
        TypedStmt::VecLoop(VecPlan {
            kind: VecLoopKind::ReduceSum { acc, .. },
            ..
        }) => *acc == target,
        _ => false,
    })
}

fn stmts_always_return(stmts: &[TypedStmt]) -> bool {
    matches!(stmts.last(), Some(TypedStmt::Return(_)))
        || matches!(
            stmts.last(),
            Some(TypedStmt::If {
                then_body,
                else_body,
                ..
            }) if !else_body.is_empty() && stmts_always_return(then_body) && stmts_always_return(else_body)
        )
}

/// Normalizes early-return `if cond { ...; return } <rest>` into `if/else` so non-loop returns are terminal.
fn normalize_returns(stmts: &[TypedStmt]) -> Vec<TypedStmt> {
    let mut out = Vec::new();
    for (i, s) in stmts.iter().enumerate() {
        match s {
            TypedStmt::Return(_) => {
                out.push(s.clone());
                break;
            }
            TypedStmt::If {
                cond,
                then_body,
                else_body,
            } => {
                let then_n = normalize_returns(then_body);
                let else_n = normalize_returns(else_body);
                let then_ret = stmts_always_return(&then_n);
                let else_ret = !else_n.is_empty() && stmts_always_return(&else_n);
                let rest = &stmts[i + 1..];
                if then_ret && else_n.is_empty() && !rest.is_empty() {
                    out.push(TypedStmt::If {
                        cond: cond.clone(),
                        then_body: then_n,
                        else_body: normalize_returns(rest),
                    });
                    break;
                } else if then_ret && else_ret {
                    out.push(TypedStmt::If {
                        cond: cond.clone(),
                        then_body: then_n,
                        else_body: else_n,
                    });
                    break;
                } else {
                    out.push(TypedStmt::If {
                        cond: cond.clone(),
                        then_body: then_n,
                        else_body: else_n,
                    });
                }
            }
            other => out.push(other.clone()),
        }
    }
    out
}

fn rewrite_returns(stmts: Vec<TypedStmt>, ret_var: VarId) -> Vec<TypedStmt> {
    stmts
        .into_iter()
        .map(|s| match s {
            TypedStmt::Return(Some(v)) => TypedStmt::Assign {
                var: ret_var,
                value: v,
            },
            TypedStmt::Return(None) => unreachable!(),
            TypedStmt::If {
                cond,
                then_body,
                else_body,
            } => TypedStmt::If {
                cond,
                then_body: rewrite_returns(then_body, ret_var),
                else_body: rewrite_returns(else_body, ret_var),
            },
            other => other,
        })
        .collect()
}

fn strip_void_returns(stmts: Vec<TypedStmt>) -> Vec<TypedStmt> {
    stmts
        .into_iter()
        .filter_map(|s| match s {
            TypedStmt::Return(None) => None,
            TypedStmt::If {
                cond,
                then_body,
                else_body,
            } => Some(TypedStmt::If {
                cond,
                then_body: strip_void_returns(then_body),
                else_body: strip_void_returns(else_body),
            }),
            other => Some(other),
        })
        .collect()
}

fn remap_expr(e: TypedExpr, vmap: &HashMap<VarId, TypedExpr>) -> TypedExpr {
    let ty = e.ty;
    let kind = match e.kind {
        TypedExprKind::Var(id) => {
            if let Some(rep) = vmap.get(&id) {
                return rep.clone();
            }
            TypedExprKind::Var(id)
        }
        TypedExprKind::Index { target, index } => TypedExprKind::Index {
            target: Box::new(remap_expr(*target, vmap)),
            index: Box::new(remap_expr(*index, vmap)),
        },
        TypedExprKind::Unary { op, expr } => TypedExprKind::Unary {
            op,
            expr: Box::new(remap_expr(*expr, vmap)),
        },
        TypedExprKind::Binary { op, lhs, rhs } => TypedExprKind::Binary {
            op,
            lhs: Box::new(remap_expr(*lhs, vmap)),
            rhs: Box::new(remap_expr(*rhs, vmap)),
        },
        TypedExprKind::Builtin { op, args } => TypedExprKind::Builtin {
            op,
            args: args.into_iter().map(|a| remap_expr(a, vmap)).collect(),
        },
        TypedExprKind::Fma { op, a, b, c } => TypedExprKind::Fma {
            op,
            a: Box::new(remap_expr(*a, vmap)),
            b: Box::new(remap_expr(*b, vmap)),
            c: Box::new(remap_expr(*c, vmap)),
        },
        TypedExprKind::Call { func, args } => TypedExprKind::Call {
            func,
            args: args.into_iter().map(|a| remap_expr(a, vmap)).collect(),
        },
        other => other,
    };
    TypedExpr { kind, ty }
}

fn remap_stmts(stmts: Vec<TypedStmt>, vmap: &HashMap<VarId, TypedExpr>) -> Vec<TypedStmt> {
    let map_var = |id: VarId| -> VarId {
        match vmap.get(&id).map(|e| &e.kind) {
            Some(TypedExprKind::Var(new_id)) => *new_id,
            _ => id,
        }
    };
    stmts
        .into_iter()
        .map(|s| match s {
            TypedStmt::Let { var, value } => TypedStmt::Let {
                var: map_var(var),
                value: remap_expr(value, vmap),
            },
            TypedStmt::Assign { var, value } => TypedStmt::Assign {
                var: map_var(var),
                value: remap_expr(value, vmap),
            },
            TypedStmt::IndexAssign { vec, index, value } => TypedStmt::IndexAssign {
                vec: map_var(vec),
                index: remap_expr(index, vmap),
                value: remap_expr(value, vmap),
            },
            TypedStmt::For {
                var,
                start,
                end,
                body,
            } => TypedStmt::For {
                var: map_var(var),
                start: remap_expr(start, vmap),
                end: remap_expr(end, vmap),
                body: remap_stmts(body, vmap),
            },
            TypedStmt::While { cond, body } => TypedStmt::While {
                cond: remap_expr(cond, vmap),
                body: remap_stmts(body, vmap),
            },
            TypedStmt::If {
                cond,
                then_body,
                else_body,
            } => TypedStmt::If {
                cond: remap_expr(cond, vmap),
                then_body: remap_stmts(then_body, vmap),
                else_body: remap_stmts(else_body, vmap),
            },
            TypedStmt::Return(opt) => TypedStmt::Return(opt.map(|e| remap_expr(e, vmap))),
            TypedStmt::VoidCall { func, args } => TypedStmt::VoidCall {
                func,
                args: args.into_iter().map(|a| remap_expr(a, vmap)).collect(),
            },
            TypedStmt::Print(e) => TypedStmt::Print(remap_expr(e, vmap)),
            TypedStmt::Expr(e) => TypedStmt::Expr(remap_expr(e, vmap)),
            TypedStmt::MatmulInto {
                c,
                a,
                b,
                m,
                k,
                n,
                beta,
            } => TypedStmt::MatmulInto {
                c: remap_expr(c, vmap),
                a: remap_expr(a, vmap),
                b: remap_expr(b, vmap),
                m: remap_expr(m, vmap),
                k: remap_expr(k, vmap),
                n: remap_expr(n, vmap),
                beta: remap_expr(beta, vmap),
            },
            TypedStmt::VecLoop(mut plan) => {
                plan.start = remap_expr(plan.start, vmap);
                plan.end = remap_expr(plan.end, vmap);
                for acc in &mut plan.accesses {
                    acc.vec = map_var(acc.vec);
                    acc.base = acc.base.take().map(|b| remap_expr(b, vmap));
                }
                plan.scalars = plan
                    .scalars
                    .into_iter()
                    .map(|s| remap_expr(s, vmap))
                    .collect();
                if let VecLoopKind::ReduceSum { acc, .. } = &mut plan.kind {
                    *acc = map_var(*acc);
                }
                TypedStmt::VecLoop(plan)
            }
            TypedStmt::Break => TypedStmt::Break,
            TypedStmt::Continue => TypedStmt::Continue,
        })
        .collect()
}

fn is_direct_subst_arg(arg: &TypedExpr, param: VarId, body: &[TypedStmt]) -> bool {
    if is_var_reassigned_in_stmts(body, param) {
        return false;
    }
    if arg.ty.is_vec() {
        return matches!(arg.kind, TypedExprKind::Var(_));
    }
    match &arg.kind {
        TypedExprKind::Num(_) | TypedExprKind::Var(_) => true,
        TypedExprKind::Index { target, index } => {
            matches!(target.kind, TypedExprKind::Var(_))
                && matches!(index.kind, TypedExprKind::Var(_))
                && count_var_in_stmts(body, param) <= 2
        }
        _ => false,
    }
}

fn instantiate_fn(
    func_id: FnId,
    args: Vec<TypedExpr>,
    vars: &mut Vec<VarInfo>,
    fns: &[TypedFn],
    inlineable: &[bool],
    depth: usize,
) -> (Vec<TypedStmt>, Option<TypedExpr>) {
    let f = &fns[func_id.0 as usize];
    let mut vmap: HashMap<VarId, TypedExpr> = HashMap::new();
    let mut prefix = Vec::new();
    let param_set: HashSet<VarId> = f.params.iter().copied().collect();

    for (&param_id, arg) in f.params.iter().zip(args.into_iter()) {
        if is_direct_subst_arg(&arg, param_id, &f.body) {
            vmap.insert(param_id, arg);
        } else {
            let pinfo = &f.vars[param_id.0 as usize];
            let new_id = VarId(vars.len() as u32);
            vars.push(VarInfo {
                id: new_id,
                ty: pinfo.ty,
                is_loop_var: false,
            });
            prefix.push(TypedStmt::Let {
                var: new_id,
                value: arg,
            });
            vmap.insert(
                param_id,
                TypedExpr {
                    kind: TypedExprKind::Var(new_id),
                    ty: pinfo.ty,
                },
            );
        }
    }

    for v in &f.vars {
        if !param_set.contains(&v.id) {
            let new_id = VarId(vars.len() as u32);
            vars.push(VarInfo {
                id: new_id,
                ty: v.ty,
                is_loop_var: v.is_loop_var,
            });
            vmap.insert(
                v.id,
                TypedExpr {
                    kind: TypedExprKind::Var(new_id),
                    ty: v.ty,
                },
            );
        }
    }

    let norm = normalize_returns(&f.body);
    let mut remapped = remap_stmts(norm, &vmap);
    remapped = inline_stmts(remapped, vars, fns, inlineable, depth + 1);

    if let Some(rty) = f.ret_ty {
        let single_terminal_ret = matches!(remapped.last(), Some(TypedStmt::Return(Some(_))))
            && !stmts_has_return(&remapped[..remapped.len() - 1]);
        if single_terminal_ret {
            if let Some(TypedStmt::Return(Some(val))) = remapped.pop() {
                prefix.extend(remapped);
                return (prefix, Some(val));
            }
        }
        let ret_id = VarId(vars.len() as u32);
        vars.push(VarInfo {
            id: ret_id,
            ty: rty,
            is_loop_var: false,
        });
        prefix.extend(rewrite_returns(remapped, ret_id));
        (
            prefix,
            Some(TypedExpr {
                kind: TypedExprKind::Var(ret_id),
                ty: rty,
            }),
        )
    } else {
        prefix.extend(strip_void_returns(remapped));
        (prefix, None)
    }
}

fn stmts_has_continue_here(stmts: &[TypedStmt]) -> bool {
    stmts.iter().any(|s| match s {
        TypedStmt::Continue => true,
        TypedStmt::If {
            then_body,
            else_body,
            ..
        } => stmts_has_continue_here(then_body) || stmts_has_continue_here(else_body),
        _ => false,
    })
}

fn inline_expr(
    e: TypedExpr,
    pre: &mut Vec<TypedStmt>,
    vars: &mut Vec<VarInfo>,
    fns: &[TypedFn],
    inlineable: &[bool],
    depth: usize,
    allow_inline: bool,
) -> TypedExpr {
    let ty = e.ty;
    let kind = match e.kind {
        TypedExprKind::Index { target, index } => TypedExprKind::Index {
            target: Box::new(inline_expr(*target, pre, vars, fns, inlineable, depth, allow_inline)),
            index: Box::new(inline_expr(*index, pre, vars, fns, inlineable, depth, allow_inline)),
        },
        TypedExprKind::Unary { op, expr } => TypedExprKind::Unary {
            op,
            expr: Box::new(inline_expr(*expr, pre, vars, fns, inlineable, depth, allow_inline)),
        },
        TypedExprKind::Binary { op, lhs, rhs } => {
            let lhs = Box::new(inline_expr(*lhs, pre, vars, fns, inlineable, depth, allow_inline));
            let rhs_allow = allow_inline && !matches!(op, BinOp::And | BinOp::Or);
            let rhs = Box::new(inline_expr(*rhs, pre, vars, fns, inlineable, depth, rhs_allow));
            TypedExprKind::Binary { op, lhs, rhs }
        }
        TypedExprKind::Builtin { op, args } => TypedExprKind::Builtin {
            op,
            args: args
                .into_iter()
                .map(|a| inline_expr(a, pre, vars, fns, inlineable, depth, allow_inline))
                .collect(),
        },
        TypedExprKind::Fma { op, a, b, c } => TypedExprKind::Fma {
            op,
            a: Box::new(inline_expr(*a, pre, vars, fns, inlineable, depth, allow_inline)),
            b: Box::new(inline_expr(*b, pre, vars, fns, inlineable, depth, allow_inline)),
            c: Box::new(inline_expr(*c, pre, vars, fns, inlineable, depth, allow_inline)),
        },
        TypedExprKind::Call { func, args } => {
            let args: Vec<_> = args
                .into_iter()
                .map(|a| inline_expr(a, pre, vars, fns, inlineable, depth, allow_inline))
                .collect();
            if allow_inline && depth < 8 && inlineable[func.0 as usize] {
                let (stmts, ret_opt) = instantiate_fn(func, args, vars, fns, inlineable, depth);
                pre.extend(stmts);
                return ret_opt.expect("value Call to void fn");
            }
            TypedExprKind::Call { func, args }
        }
        other => other,
    };
    TypedExpr { kind, ty }
}

fn inline_stmts(
    stmts: Vec<TypedStmt>,
    vars: &mut Vec<VarInfo>,
    fns: &[TypedFn],
    inlineable: &[bool],
    depth: usize,
) -> Vec<TypedStmt> {
    if depth >= 8 {
        return stmts;
    }
    let mut out = Vec::with_capacity(stmts.len());
    for stmt in stmts {
        match stmt {
            TypedStmt::Let { var, value } => {
                let value = inline_expr(value, &mut out, vars, fns, inlineable, depth, true);
                out.push(TypedStmt::Let { var, value });
            }
            TypedStmt::Assign { var, value } => {
                let value = inline_expr(value, &mut out, vars, fns, inlineable, depth, true);
                out.push(TypedStmt::Assign { var, value });
            }
            TypedStmt::IndexAssign { vec, index, value } => {
                let index = inline_expr(index, &mut out, vars, fns, inlineable, depth, true);
                let value = inline_expr(value, &mut out, vars, fns, inlineable, depth, true);
                out.push(TypedStmt::IndexAssign { vec, index, value });
            }
            TypedStmt::For {
                var,
                start,
                end,
                body,
            } => {
                let start = inline_expr(start, &mut out, vars, fns, inlineable, depth, true);
                let end = inline_expr(end, &mut out, vars, fns, inlineable, depth, true);
                let body = inline_stmts(body, vars, fns, inlineable, depth);
                out.push(TypedStmt::For {
                    var,
                    start,
                    end,
                    body,
                });
            }
            TypedStmt::While { cond, body } => {
                let mut cond_pre = Vec::new();
                let cond = inline_expr(cond, &mut cond_pre, vars, fns, inlineable, depth, true);
                let mut body = inline_stmts(body, vars, fns, inlineable, depth);
                if !cond_pre.is_empty() {
                    if stmts_has_continue_here(&body) {
                        let mut new_body = cond_pre;
                        new_body.push(TypedStmt::If {
                            cond: TypedExpr {
                                kind: TypedExprKind::Unary {
                                    op: UnOp::Not,
                                    expr: Box::new(cond),
                                },
                                ty: Type::Num,
                            },
                            then_body: vec![TypedStmt::Break],
                            else_body: Vec::new(),
                        });
                        new_body.extend(body);
                        out.push(TypedStmt::While {
                            cond: num_expr(1.0),
                            body: new_body,
                        });
                        continue;
                    }
                    out.extend(cond_pre.clone());
                    body.extend(cond_pre);
                }
                out.push(TypedStmt::While { cond, body });
            }
            TypedStmt::If {
                cond,
                then_body,
                else_body,
            } => {
                let cond = inline_expr(cond, &mut out, vars, fns, inlineable, depth, true);
                out.push(TypedStmt::If {
                    cond,
                    then_body: inline_stmts(then_body, vars, fns, inlineable, depth),
                    else_body: inline_stmts(else_body, vars, fns, inlineable, depth),
                });
            }
            TypedStmt::Return(opt) => {
                let opt = opt.map(|e| inline_expr(e, &mut out, vars, fns, inlineable, depth, true));
                out.push(TypedStmt::Return(opt));
            }
            TypedStmt::VoidCall { func, args } => {
                let args: Vec<_> = args
                    .into_iter()
                    .map(|a| inline_expr(a, &mut out, vars, fns, inlineable, depth, true))
                    .collect();
                if inlineable[func.0 as usize] {
                    let (stmts, _) = instantiate_fn(func, args, vars, fns, inlineable, depth);
                    out.extend(stmts);
                } else {
                    out.push(TypedStmt::VoidCall { func, args });
                }
            }
            TypedStmt::Print(e) => {
                let e = inline_expr(e, &mut out, vars, fns, inlineable, depth, true);
                out.push(TypedStmt::Print(e));
            }
            TypedStmt::Expr(e) => {
                let e = inline_expr(e, &mut out, vars, fns, inlineable, depth, true);
                out.push(TypedStmt::Expr(e));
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
                let c = inline_expr(c, &mut out, vars, fns, inlineable, depth, true);
                let a = inline_expr(a, &mut out, vars, fns, inlineable, depth, true);
                let b = inline_expr(b, &mut out, vars, fns, inlineable, depth, true);
                let m = inline_expr(m, &mut out, vars, fns, inlineable, depth, true);
                let k = inline_expr(k, &mut out, vars, fns, inlineable, depth, true);
                let n = inline_expr(n, &mut out, vars, fns, inlineable, depth, true);
                let beta = inline_expr(beta, &mut out, vars, fns, inlineable, depth, true);
                out.push(TypedStmt::MatmulInto {
                    c,
                    a,
                    b,
                    m,
                    k,
                    n,
                    beta,
                });
            }
            TypedStmt::VecLoop(p) => out.push(TypedStmt::VecLoop(p)),
            TypedStmt::Break => out.push(TypedStmt::Break),
            TypedStmt::Continue => out.push(TypedStmt::Continue),
        }
    }
    out
}

// --- Local scalar propagation inside `for` bodies ---

fn count_var_in_expr(e: &TypedExpr, target: VarId) -> usize {
    match &e.kind {
        TypedExprKind::Var(id) => usize::from(*id == target),
        TypedExprKind::Index { target: t, index } => {
            count_var_in_expr(t, target) + count_var_in_expr(index, target)
        }
        TypedExprKind::Unary { expr, .. } => count_var_in_expr(expr, target),
        TypedExprKind::Binary { lhs, rhs, .. } => {
            count_var_in_expr(lhs, target) + count_var_in_expr(rhs, target)
        }
        TypedExprKind::Builtin { args, .. } | TypedExprKind::Call { args, .. } => {
            args.iter().map(|a| count_var_in_expr(a, target)).sum()
        }
        TypedExprKind::Fma { a, b, c, .. } => {
            count_var_in_expr(a, target)
                + count_var_in_expr(b, target)
                + count_var_in_expr(c, target)
        }
        _ => 0,
    }
}

fn count_var_in_stmts(stmts: &[TypedStmt], target: VarId) -> usize {
    stmts
        .iter()
        .map(|s| match s {
            TypedStmt::Let { var, value } | TypedStmt::Assign { var, value } => {
                usize::from(*var == target) + count_var_in_expr(value, target)
            }
            TypedStmt::IndexAssign { vec, index, value } => {
                usize::from(*vec == target)
                    + count_var_in_expr(index, target)
                    + count_var_in_expr(value, target)
            }
            TypedStmt::For {
                var,
                start,
                end,
                body,
            } => {
                usize::from(*var == target)
                    + count_var_in_expr(start, target)
                    + count_var_in_expr(end, target)
                    + count_var_in_stmts(body, target)
            }
            TypedStmt::While { cond, body } => {
                count_var_in_expr(cond, target) + count_var_in_stmts(body, target)
            }
            TypedStmt::If {
                cond,
                then_body,
                else_body,
            } => {
                count_var_in_expr(cond, target)
                    + count_var_in_stmts(then_body, target)
                    + count_var_in_stmts(else_body, target)
            }
            TypedStmt::Return(Some(e)) | TypedStmt::Print(e) | TypedStmt::Expr(e) => {
                count_var_in_expr(e, target)
            }
            TypedStmt::VoidCall { args, .. } => {
                args.iter().map(|a| count_var_in_expr(a, target)).sum()
            }
            TypedStmt::MatmulInto {
                c,
                a,
                b,
                m,
                k,
                n,
                beta,
            } => [c, a, b, m, k, n, beta]
                .into_iter()
                .map(|e| count_var_in_expr(e, target))
                .sum(),
            TypedStmt::VecLoop(plan) => {
                let mut c = count_var_in_expr(&plan.start, target)
                    + count_var_in_expr(&plan.end, target);
                for acc in &plan.accesses {
                    if acc.vec == target {
                        c += 1;
                    }
                    if let Some(b) = &acc.base {
                        c += count_var_in_expr(b, target);
                    }
                }
                for sc in &plan.scalars {
                    c += count_var_in_expr(sc, target);
                }
                if let VecLoopKind::ReduceSum { acc, .. } = &plan.kind {
                    if *acc == target {
                        c += 1;
                    }
                }
                c
            }
            TypedStmt::Return(None) | TypedStmt::Break | TypedStmt::Continue => 0,
        })
        .sum()
}

fn is_propagatable_rhs(e: &TypedExpr) -> bool {
    match &e.kind {
        TypedExprKind::Num(_) | TypedExprKind::Var(_) => true,
        TypedExprKind::Index { target, index } => {
            is_propagatable_rhs(target) && is_propagatable_rhs(index)
        }
        TypedExprKind::Unary { expr, .. } => is_propagatable_rhs(expr),
        TypedExprKind::Binary { lhs, rhs, .. } => {
            e.ty == Type::Num && is_propagatable_rhs(lhs) && is_propagatable_rhs(rhs)
        }
        TypedExprKind::Builtin { op, args } => {
            matches!(
                op,
                Builtin::Sqrt
                    | Builtin::Abs
                    | Builtin::Min
                    | Builtin::Max
                    | Builtin::Sin
                    | Builtin::Cos
                    | Builtin::Exp
                    | Builtin::Log
                    | Builtin::Pow
                    | Builtin::Tanh
                    | Builtin::Floor
                    | Builtin::Fma
            ) && args.iter().all(is_propagatable_rhs)
                || (*op == Builtin::Len && args.len() == 1 && args[0].ty.is_vec())
        }
        TypedExprKind::Fma { a, b, c, .. } => {
            is_propagatable_rhs(a) && is_propagatable_rhs(b) && is_propagatable_rhs(c)
        }
        _ => false,
    }
}

fn has_index_or_mut_hazard(e: &TypedExpr, body: &[TypedStmt]) -> bool {
    if !expr_has_index(e) {
        return false;
    }
    if body.is_empty() {
        return true;
    }
    let prefix_ok = body[..body.len() - 1]
        .iter()
        .all(|s| matches!(s, TypedStmt::Let { .. } | TypedStmt::Assign { .. }));
    let last_ok = matches!(
        body.last(),
        Some(TypedStmt::Let { .. } | TypedStmt::Assign { .. } | TypedStmt::IndexAssign { .. })
    );
    !(prefix_ok && last_ok)
}

fn expr_has_index(e: &TypedExpr) -> bool {
    match &e.kind {
        TypedExprKind::Index { .. } => true,
        TypedExprKind::Unary { expr, .. } => expr_has_index(expr),
        TypedExprKind::Binary { lhs, rhs, .. } => expr_has_index(lhs) || expr_has_index(rhs),
        TypedExprKind::Builtin { args, .. } => args.iter().any(expr_has_index),
        TypedExprKind::Fma { a, b, c, .. } => {
            expr_has_index(a) || expr_has_index(b) || expr_has_index(c)
        }
        _ => false,
    }
}

fn subst_var_expr(e: TypedExpr, target: VarId, rep: &TypedExpr) -> TypedExpr {
    let mut map = HashMap::new();
    map.insert(target, rep.clone());
    remap_expr(e, &map)
}

fn subst_var_stmts(stmts: Vec<TypedStmt>, target: VarId, rep: &TypedExpr) -> Vec<TypedStmt> {
    let mut map = HashMap::new();
    map.insert(target, rep.clone());
    remap_stmts(stmts, &map)
}

fn expr_reads_reassigned_var(e: &TypedExpr, stmts: &[TypedStmt]) -> bool {
    match &e.kind {
        TypedExprKind::Var(id) => is_var_reassigned_in_stmts(stmts, *id),
        TypedExprKind::Index { target, index } => {
            expr_reads_reassigned_var(target, stmts) || expr_reads_reassigned_var(index, stmts)
        }
        TypedExprKind::Unary { expr, .. } => expr_reads_reassigned_var(expr, stmts),
        TypedExprKind::Binary { lhs, rhs, .. } => {
            expr_reads_reassigned_var(lhs, stmts) || expr_reads_reassigned_var(rhs, stmts)
        }
        TypedExprKind::Builtin { args, .. } | TypedExprKind::Call { args, .. } => {
            args.iter().any(|a| expr_reads_reassigned_var(a, stmts))
        }
        TypedExprKind::Fma { a, b, c, .. } => {
            expr_reads_reassigned_var(a, stmts)
                || expr_reads_reassigned_var(b, stmts)
                || expr_reads_reassigned_var(c, stmts)
        }
        _ => false,
    }
}

fn prop_for_locals_in_list(
    stmts: Vec<TypedStmt>,
    outer_uses: &HashMap<VarId, usize>,
    vars: &[VarInfo],
) -> Vec<TypedStmt> {
    stmts
        .into_iter()
        .map(|s| match s {
            TypedStmt::For {
                var,
                start,
                end,
                mut body,
            } => {
                body = prop_for_locals_in_list(body, outer_uses, vars);
                loop {
                    if body.len() < 2 {
                        break;
                    }
                    let can_prop = if let TypedStmt::Let { var: t, value }
                    | TypedStmt::Assign { var: t, value } = &body[0]
                    {
                        let tinfo = &vars[t.0 as usize];
                        let total_in_fn = outer_uses.get(t).copied().unwrap_or(0);
                        let uses_in_this_for = count_var_in_expr(&start, *t)
                            + count_var_in_expr(&end, *t)
                            + count_var_in_stmts(&body, *t);
                        tinfo.ty == Type::Num
                            && !tinfo.is_loop_var
                            && !mentions_var(value, *t)
                            && count_var_in_expr(&start, *t) == 0
                            && count_var_in_expr(&end, *t) == 0
                            && total_in_fn == uses_in_this_for
                            && !is_var_reassigned_in_stmts(&body[1..], *t)
                            && !expr_reads_reassigned_var(value, &body[1..])
                            && is_propagatable_rhs(value)
                            && !has_index_or_mut_hazard(value, &body[1..])
                            && (count_var_in_stmts(&body[1..], *t) <= 3 || expr_node_count(value) <= 3)
                    } else {
                        false
                    };
                    if !can_prop {
                        break;
                    }
                    if let TypedStmt::Let { var: t, value }
                    | TypedStmt::Assign { var: t, value } = body.remove(0)
                    {
                        body = subst_var_stmts(body, t, &value);
                    }
                }
                TypedStmt::For {
                    var,
                    start,
                    end,
                    body,
                }
            }
            TypedStmt::While { cond, body } => TypedStmt::While {
                cond,
                body: prop_for_locals_in_list(body, outer_uses, vars),
            },
            TypedStmt::If {
                cond,
                then_body,
                else_body,
            } => TypedStmt::If {
                cond,
                then_body: prop_for_locals_in_list(then_body, outer_uses, vars),
                else_body: prop_for_locals_in_list(else_body, outer_uses, vars),
            },
            other => other,
        })
        .collect()
}

fn collect_var_counts(stmts: &[TypedStmt], vars: &[VarInfo], out: &mut HashMap<VarId, usize>) {
    for v in vars {
        let c = count_var_in_stmts(stmts, v.id);
        if c > 0 {
            out.insert(v.id, c);
        }
    }
}

fn prop_for_locals(stmts: Vec<TypedStmt>, vars: &[VarInfo]) -> Vec<TypedStmt> {
    let mut counts = HashMap::new();
    collect_var_counts(&stmts, vars, &mut counts);
    let _ = subst_var_expr;
    prop_for_locals_in_list(stmts, &counts, vars)
}

// --- Alias analysis for Vec variables (swap-safe simultaneous alias tracking) ---

#[derive(Clone)]
struct AliasEnv {
    sym: Vec<usize>,
    next_sym: usize,
}

impl AliasEnv {
    fn new(n_vars: usize, vec_params: &[VarId]) -> Self {
        let mut sym: Vec<usize> = (0..n_vars).collect();
        if let Some((&first, rest)) = vec_params.split_first() {
            let p0 = sym[first.0 as usize];
            for &p in rest {
                sym[p.0 as usize] = p0;
            }
        }
        Self {
            sym,
            next_sym: n_vars,
        }
    }

    fn fresh(&mut self) -> usize {
        let id = self.next_sym;
        self.next_sym += 1;
        id
    }

    fn merge_syms(&mut self, keep: usize, drop: usize) {
        if keep != drop {
            for s in &mut self.sym {
                if *s == drop {
                    *s = keep;
                }
            }
        }
    }

    fn step_assign(&mut self, var: VarId, value: &TypedExpr) {
        if !value.ty.is_vec() {
            return;
        }
        let v = var.0 as usize;
        match &value.kind {
            TypedExprKind::Var(src) => self.sym[v] = self.sym[src.0 as usize],
            TypedExprKind::Call { args, .. } => {
                let mut merged: Option<usize> = None;
                for a in args {
                    if a.ty.is_vec() {
                        if let TypedExprKind::Var(av) = a.kind {
                            let s = self.sym[av.0 as usize];
                            match merged {
                                None => merged = Some(s),
                                Some(k) => self.merge_syms(k, s),
                            }
                        }
                    }
                }
                self.sym[v] = merged.unwrap_or_else(|| self.fresh());
            }
            _ => self.sym[v] = self.fresh(),
        }
    }

    fn join_from(&mut self, b1: &Self, b2: &Self) {
        let n = self.sym.len();
        self.next_sym = self.next_sym.max(b1.next_sym).max(b2.next_sym);
        let mut parent: Vec<usize> = (0..n).collect();
        fn find(p: &mut [usize], mut x: usize) -> usize {
            while p[x] != x {
                p[x] = p[p[x]];
                x = p[x];
            }
            x
        }
        let mut union = |a: usize, b: usize| {
            let ra = find(&mut parent, a);
            let rb = find(&mut parent, b);
            if ra != rb {
                parent[rb] = ra;
            }
        };
        for branch in [&b1.sym, &b2.sym] {
            let mut rep: HashMap<usize, usize> = HashMap::new();
            for (i, &s) in branch.iter().enumerate() {
                match rep.get(&s) {
                    Some(&first) => union(first, i),
                    None => {
                        rep.insert(s, i);
                    }
                }
            }
        }
        let mut map = HashMap::new();
        for i in 0..n {
            let r = find(&mut parent, i);
            let id = match map.get(&r) {
                Some(&id) => id,
                None => {
                    let id = self.fresh();
                    map.insert(r, id);
                    id
                }
            };
            self.sym[i] = id;
        }
    }

    fn merge_all_assigns(&mut self, stmts: &[TypedStmt]) {
        for s in stmts {
            match s {
                TypedStmt::Let { var, value } | TypedStmt::Assign { var, value }
                    if value.ty.is_vec() =>
                {
                    let v = var.0 as usize;
                    match &value.kind {
                        TypedExprKind::Var(src) => {
                            let a = self.sym[v];
                            let b = self.sym[src.0 as usize];
                            self.merge_syms(a, b);
                        }
                        TypedExprKind::Call { args, .. } => {
                            let a = self.sym[v];
                            for arg in args {
                                if arg.ty.is_vec() {
                                    if let TypedExprKind::Var(av) = arg.kind {
                                        let b = self.sym[av.0 as usize];
                                        self.merge_syms(a, b);
                                    }
                                }
                            }
                        }
                        _ => {}
                    }
                }
                TypedStmt::For { body, .. } | TypedStmt::While { body, .. } => {
                    self.merge_all_assigns(body);
                }
                TypedStmt::If {
                    then_body,
                    else_body,
                    ..
                } => {
                    self.merge_all_assigns(then_body);
                    self.merge_all_assigns(else_body);
                }
                _ => {}
            }
        }
    }
}

fn collect_vec_mods(
    stmts: &[TypedStmt],
    vars: &[VarInfo],
    in_cond: bool,
    lets: &mut HashSet<VarId>,
    mods: &mut Vec<VarId>,
    has_cond_mod: &mut bool,
) {
    for s in stmts {
        match s {
            TypedStmt::Let { var, value } if value.ty.is_vec() || vars[var.0 as usize].ty.is_vec() => {
                lets.insert(*var);
                if in_cond {
                    *has_cond_mod = true;
                } else if !mods.contains(var) {
                    mods.push(*var);
                }
            }
            TypedStmt::Assign { var, value } if value.ty.is_vec() || vars[var.0 as usize].ty.is_vec() => {
                if in_cond {
                    *has_cond_mod = true;
                } else if !mods.contains(var) {
                    mods.push(*var);
                }
            }
            TypedStmt::For { body, .. } | TypedStmt::While { body, .. } => {
                collect_vec_mods(body, vars, true, lets, mods, has_cond_mod);
            }
            TypedStmt::If {
                then_body,
                else_body,
                ..
            } => {
                collect_vec_mods(then_body, vars, true, lets, mods, has_cond_mod);
                collect_vec_mods(else_body, vars, true, lets, mods, has_cond_mod);
            }
            _ => {}
        }
    }
}

fn prepare_loop_alias_env(stmts: &[TypedStmt], vars: &[VarInfo], env: &mut AliasEnv) -> AliasEnv {
    let mut lets = HashSet::new();
    let mut mods = Vec::new();
    let mut has_cond_mod = false;
    collect_vec_mods(stmts, vars, false, &mut lets, &mut mods, &mut has_cond_mod);
    if !has_cond_mod && mods.is_empty() && lets.is_empty() {
        return env.clone();
    }
    let outer_mods: Vec<VarId> = mods.iter().copied().filter(|v| !lets.contains(v)).collect();
    if outer_mods.is_empty() && !has_cond_mod {
        return env.clone();
    }
    if !has_cond_mod {
        // Check if outer vec mutations preserve disjointness (e.g. double-buffer pointer swap).
        let start_fresh = env.next_sym;
        let mut sim = env.clone();
        for s in stmts {
            if let TypedStmt::Let { var, value } | TypedStmt::Assign { var, value } = s {
                sim.step_assign(*var, value);
            }
        }
        let m_set: HashSet<usize> = outer_mods.iter().map(|v| v.0 as usize).collect();
        let m_in_syms: HashSet<usize> = outer_mods.iter().map(|v| env.sym[v.0 as usize]).collect();
        let in_disjoint_from_unmod = vars.iter().all(|vi| {
            !vi.ty.is_vec()
                || m_set.contains(&(vi.id.0 as usize))
                || lets.contains(&vi.id)
                || !m_in_syms.contains(&env.sym[vi.id.0 as usize])
        });
        let in_pairwise_distinct = m_in_syms.len() == outer_mods.len();
        let mut out_syms = HashSet::new();
        let out_closed_and_distinct = outer_mods.iter().all(|v| {
            let s = sim.sym[v.0 as usize];
            out_syms.insert(s) && (s >= start_fresh || m_in_syms.contains(&s))
        });
        if in_disjoint_from_unmod && in_pairwise_distinct && out_closed_and_distinct {
            // Bijection/fresh invariant holds: inner body starts with `env`, post-loop outer_mods stay distinct.
            let body_env = env.clone();
            for v in outer_mods {
                env.sym[v.0 as usize] = env.fresh();
            }
            return body_env;
        }
    }
    env.merge_all_assigns(stmts);
    env.clone()
}

// --- Constant folding & algebraic identities ---

fn fold_stmts(stmts: Vec<TypedStmt>) -> Vec<TypedStmt> {
    let mut out = Vec::with_capacity(stmts.len());
    for stmt in stmts {
        match stmt {
            TypedStmt::Let { var, value } => out.push(TypedStmt::Let {
                var,
                value: fold_expr(value),
            }),
            TypedStmt::Assign { var, value } => out.push(TypedStmt::Assign {
                var,
                value: fold_expr(value),
            }),
            TypedStmt::IndexAssign { vec, index, value } => out.push(TypedStmt::IndexAssign {
                vec,
                index: fold_expr(index),
                value: fold_expr(value),
            }),
            TypedStmt::For {
                var,
                start,
                end,
                body,
            } => out.push(TypedStmt::For {
                var,
                start: fold_expr(start),
                end: fold_expr(end),
                body: fold_stmts(body),
            }),
            TypedStmt::While { cond, body } => out.push(TypedStmt::While {
                cond: fold_expr(cond),
                body: fold_stmts(body),
            }),
            TypedStmt::If {
                cond,
                then_body,
                else_body,
            } => {
                let cond = fold_expr(cond);
                if let TypedExprKind::Num(c) = cond.kind {
                    let chosen = if c == 0.0 || c.is_nan() {
                        else_body
                    } else {
                        then_body
                    };
                    out.extend(fold_stmts(chosen));
                } else {
                    out.push(TypedStmt::If {
                        cond,
                        then_body: fold_stmts(then_body),
                        else_body: fold_stmts(else_body),
                    });
                }
            }
            TypedStmt::Return(opt) => out.push(TypedStmt::Return(opt.map(fold_expr))),
            TypedStmt::VoidCall { func, args } => out.push(TypedStmt::VoidCall {
                func,
                args: args.into_iter().map(fold_expr).collect(),
            }),
            TypedStmt::Print(e) => out.push(TypedStmt::Print(fold_expr(e))),
            TypedStmt::Expr(e) => out.push(TypedStmt::Expr(fold_expr(e))),
            TypedStmt::MatmulInto {
                c,
                a,
                b,
                m,
                k,
                n,
                beta,
            } => out.push(TypedStmt::MatmulInto {
                c: fold_expr(c),
                a: fold_expr(a),
                b: fold_expr(b),
                m: fold_expr(m),
                k: fold_expr(k),
                n: fold_expr(n),
                beta: fold_expr(beta),
            }),
            TypedStmt::VecLoop(p) => out.push(TypedStmt::VecLoop(p)),
            TypedStmt::Break => out.push(TypedStmt::Break),
            TypedStmt::Continue => out.push(TypedStmt::Continue),
        }
    }
    out
}

fn vectorize_stmts_env(
    stmts: Vec<TypedStmt>,
    vars: &[VarInfo],
    outer_uses: &HashMap<VarId, usize>,
    env: &mut AliasEnv,
) -> Vec<TypedStmt> {
    let mut out: Vec<TypedStmt> = Vec::with_capacity(stmts.len());
    for stmt in stmts {
        match stmt {
            TypedStmt::Let { var, value } => {
                env.step_assign(var, &value);
                out.push(TypedStmt::Let { var, value });
            }
            TypedStmt::Assign { var, value } => {
                env.step_assign(var, &value);
                out.push(TypedStmt::Assign { var, value });
            }
            TypedStmt::For {
                var,
                start,
                end,
                body,
            } => {
                let mut body_env = prepare_loop_alias_env(&body, vars, env);
                let body = vectorize_stmts_env(body, vars, outer_uses, &mut body_env);
                if let Some(plan) = try_vectorize(var, &start, &end, &body, vars, outer_uses, &body_env.sym) {
                    if let Some(TypedStmt::VecLoop(prev)) = out.last() {
                        if let Some(fused) = fuse_vecloop_pair(prev.clone(), plan.clone(), &env.sym) {
                            *out.last_mut().unwrap() = TypedStmt::VecLoop(fused);
                            continue;
                        }
                    }
                    out.push(TypedStmt::VecLoop(plan));
                } else {
                    out.push(TypedStmt::For {
                        var,
                        start,
                        end,
                        body,
                    });
                }
            }
            TypedStmt::While { cond, body } => {
                let mut body_env = prepare_loop_alias_env(&body, vars, env);
                let body = vectorize_stmts_env(body, vars, outer_uses, &mut body_env);
                out.push(TypedStmt::While { cond, body });
            }
            TypedStmt::If {
                cond,
                then_body,
                else_body,
            } => {
                let mut then_env = env.clone();
                let mut else_env = env.clone();
                let then_body = vectorize_stmts_env(then_body, vars, outer_uses, &mut then_env);
                let else_body = vectorize_stmts_env(else_body, vars, outer_uses, &mut else_env);
                env.join_from(&then_env, &else_env);
                out.push(TypedStmt::If {
                    cond,
                    then_body,
                    else_body,
                });
            }
            other => out.push(other),
        }
    }
    out
}

fn contract_stmts(stmts: Vec<TypedStmt>) -> Vec<TypedStmt> {
    stmts.into_iter().map(contract_stmt).collect()
}

fn contract_stmt(stmt: TypedStmt) -> TypedStmt {
    match stmt {
        TypedStmt::Let { var, value } => TypedStmt::Let {
            var,
            value: mul2_to_add_expr(contract_expr(value)),
        },
        TypedStmt::Assign { var, value } => TypedStmt::Assign {
            var,
            value: mul2_to_add_expr(contract_expr(value)),
        },
        TypedStmt::IndexAssign { vec, index, value } => TypedStmt::IndexAssign {
            vec,
            index: mul2_to_add_expr(contract_expr(index)),
            value: mul2_to_add_expr(contract_expr(value)),
        },
        TypedStmt::For {
            var,
            start,
            end,
            body,
        } => TypedStmt::For {
            var,
            start: mul2_to_add_expr(contract_expr(start)),
            end: mul2_to_add_expr(contract_expr(end)),
            body: contract_stmts(body),
        },
        TypedStmt::While { cond, body } => TypedStmt::While {
            cond: mul2_to_add_expr(contract_expr(cond)),
            body: contract_stmts(body),
        },
        TypedStmt::If {
            cond,
            then_body,
            else_body,
        } => TypedStmt::If {
            cond: mul2_to_add_expr(contract_expr(cond)),
            then_body: contract_stmts(then_body),
            else_body: contract_stmts(else_body),
        },
        TypedStmt::Return(opt) => {
            TypedStmt::Return(opt.map(|e| mul2_to_add_expr(contract_expr(e))))
        }
        TypedStmt::VoidCall { func, args } => TypedStmt::VoidCall {
            func,
            args: args
                .into_iter()
                .map(|a| mul2_to_add_expr(contract_expr(a)))
                .collect(),
        },
        TypedStmt::Print(e) => TypedStmt::Print(mul2_to_add_expr(contract_expr(e))),
        TypedStmt::Expr(e) => TypedStmt::Expr(mul2_to_add_expr(contract_expr(e))),
        TypedStmt::MatmulInto {
            c,
            a,
            b,
            m,
            k,
            n,
            beta,
        } => {
            let opt = |e| mul2_to_add_expr(contract_expr(e));
            TypedStmt::MatmulInto {
                c: opt(c),
                a: opt(a),
                b: opt(b),
                m: opt(m),
                k: opt(k),
                n: opt(n),
                beta: opt(beta),
            }
        }
        TypedStmt::VecLoop(p) => TypedStmt::VecLoop(opt_plan(p)),
        TypedStmt::Break => TypedStmt::Break,
        TypedStmt::Continue => TypedStmt::Continue,
    }
}

fn opt_plan(mut plan: VecPlan) -> VecPlan {
    plan = cleanup_and_inline_single_temps(plan);
    plan.start = mul2_to_add_expr(contract_expr(plan.start));
    plan.end = mul2_to_add_expr(contract_expr(plan.end));
    for acc in &mut plan.accesses {
        acc.base = acc.base.take().map(|b| mul2_to_add_expr(contract_expr(b)));
    }
    plan.scalars = plan
        .scalars
        .into_iter()
        .map(|s| mul2_to_add_expr(contract_expr(s)))
        .collect();
    plan.temps = plan
        .temps
        .into_iter()
        .map(|t| mul2_to_add_vec(contract_vec_expr(t)))
        .collect();
    plan.kind = match plan.kind {
        VecLoopKind::Elementwise { stores } => VecLoopKind::Elementwise {
            stores: stores
                .into_iter()
                .map(|mut st| {
                    st.expr = mul2_to_add_vec(contract_vec_expr(st.expr));
                    st
                })
                .collect(),
        },
        VecLoopKind::ReduceSum { stores, acc, term } => VecLoopKind::ReduceSum {
            stores: stores
                .into_iter()
                .map(|mut st| {
                    st.expr = mul2_to_add_vec(contract_vec_expr(st.expr));
                    st
                })
                .collect(),
            acc,
            term: mul2_to_add_vec(contract_vec_expr(term)),
        },
    };
    plan
}

#[inline]
fn num_expr(v: f64) -> TypedExpr {
    TypedExpr {
        kind: TypedExprKind::Num(v),
        ty: Type::Num,
    }
}

fn is_pure_no_trap(e: &TypedExpr) -> bool {
    match &e.kind {
        TypedExprKind::Num(_) => true,
        TypedExprKind::Str(_) => false,
        TypedExprKind::Var(_) => e.ty != Type::Str,
        TypedExprKind::Unary { expr, .. } => is_pure_no_trap(expr),
        TypedExprKind::Binary { lhs, rhs, .. } => is_pure_no_trap(lhs) && is_pure_no_trap(rhs),
        TypedExprKind::Fma { a, b, c, .. } => {
            is_pure_no_trap(a) && is_pure_no_trap(b) && is_pure_no_trap(c)
        }
        TypedExprKind::Builtin { op, args } => {
            (matches!(
                op,
                Builtin::Sqrt
                    | Builtin::Abs
                    | Builtin::Min
                    | Builtin::Max
                    | Builtin::Sin
                    | Builtin::Cos
                    | Builtin::Exp
                    | Builtin::Log
                    | Builtin::Pow
                    | Builtin::Tanh
                    | Builtin::Floor
                    | Builtin::Fma
            ) && args.iter().all(is_pure_no_trap))
                || (*op == Builtin::Len
                    && args.len() == 1
                    && args[0].ty.is_vec()
                    && is_pure_no_trap(&args[0]))
        }
        TypedExprKind::Index { .. } | TypedExprKind::Call { .. } => false,
    }
}

fn is_cheap_pure(e: &TypedExpr) -> bool {
    matches!(e.kind, TypedExprKind::Num(_) | TypedExprKind::Var(_))
}

fn fold_expr(expr: TypedExpr) -> TypedExpr {
    let ty = expr.ty;
    let kind = match expr.kind {
        TypedExprKind::Unary { op, expr: inner } => {
            let inner = fold_expr(*inner);
            match (op, &inner.kind) {
                (UnOp::Neg, TypedExprKind::Num(c)) => return num_expr(-c),
                (UnOp::Neg, TypedExprKind::Unary { op: UnOp::Neg, expr: x }) => {
                    return (**x).clone()
                }
                // Never simplify `!!x -> x`: boolean normalization must preserve `0.0`/`1.0`.
                (UnOp::Not, TypedExprKind::Num(c)) => {
                    return num_expr(if *c == 0.0 || c.is_nan() { 1.0 } else { 0.0 });
                }
                _ => TypedExprKind::Unary {
                    op,
                    expr: Box::new(inner),
                },
            }
        }
        TypedExprKind::Binary { op, lhs, rhs } => {
            let lhs = fold_expr(*lhs);
            if op == BinOp::And {
                if let TypedExprKind::Num(a) = lhs.kind {
                    if a == 0.0 || a.is_nan() {
                        return num_expr(0.0);
                    }
                }
            } else if op == BinOp::Or {
                if let TypedExprKind::Num(a) = lhs.kind {
                    if a != 0.0 && !a.is_nan() {
                        return num_expr(1.0);
                    }
                }
            }
            let rhs = fold_expr(*rhs);
            if lhs.ty == Type::Str || rhs.ty == Type::Str {
                return TypedExpr {
                    kind: TypedExprKind::Binary {
                        op,
                        lhs: Box::new(lhs),
                        rhs: Box::new(rhs),
                    },
                    ty,
                };
            }
            if let (TypedExprKind::Num(a), TypedExprKind::Num(b)) = (&lhs.kind, &rhs.kind) {
                let res = match op {
                    BinOp::Add => a + b,
                    BinOp::Sub => a - b,
                    BinOp::Mul => a * b,
                    BinOp::Div => a / b,
                    BinOp::Mod => a % b,
                    BinOp::Eq => if a == b { 1.0 } else { 0.0 },
                    BinOp::Ne => if a != b { 1.0 } else { 0.0 },
                    BinOp::Lt => if a < b { 1.0 } else { 0.0 },
                    BinOp::Le => if a <= b { 1.0 } else { 0.0 },
                    BinOp::Gt => if a > b { 1.0 } else { 0.0 },
                    BinOp::Ge => if a >= b { 1.0 } else { 0.0 },
                    BinOp::And => {
                        if *a != 0.0 && !a.is_nan() && *b != 0.0 && !b.is_nan() {
                            1.0
                        } else {
                            0.0
                        }
                    }
                    BinOp::Or => {
                        if (*a != 0.0 && !a.is_nan()) || (*b != 0.0 && !b.is_nan()) {
                            1.0
                        } else {
                            0.0
                        }
                    }
                };
                return num_expr(res);
            }
            match op {
                BinOp::Add => {
                    if matches!(rhs.kind, TypedExprKind::Num(c) if c == 0.0) {
                        return lhs;
                    }
                    if matches!(lhs.kind, TypedExprKind::Num(c) if c == 0.0) {
                        return rhs;
                    }
                }
                BinOp::Sub => {
                    if matches!(rhs.kind, TypedExprKind::Num(c) if c == 0.0) {
                        return lhs;
                    }
                }
                BinOp::Mul => {
                    if matches!(rhs.kind, TypedExprKind::Num(c) if c == 1.0) {
                        return lhs;
                    }
                    if matches!(lhs.kind, TypedExprKind::Num(c) if c == 1.0) {
                        return rhs;
                    }
                    if matches!(rhs.kind, TypedExprKind::Num(c) if c == 0.0)
                        && is_pure_no_trap(&lhs)
                    {
                        return num_expr(0.0);
                    }
                    if matches!(lhs.kind, TypedExprKind::Num(c) if c == 0.0)
                        && is_pure_no_trap(&rhs)
                    {
                        return num_expr(0.0);
                    }
                }
                BinOp::Div => {
                    if matches!(rhs.kind, TypedExprKind::Num(c) if c == 1.0) {
                        return lhs;
                    }
                    if let TypedExprKind::Num(c) = rhs.kind {
                        let inv = 1.0 / c;
                        if c.is_finite() && c != 0.0 && inv.is_finite() {
                            return TypedExpr {
                                kind: TypedExprKind::Binary {
                                    op: BinOp::Mul,
                                    lhs: Box::new(lhs),
                                    rhs: Box::new(num_expr(inv)),
                                },
                                ty,
                            };
                        }
                    }
                }
                _ => {}
            }
            TypedExprKind::Binary {
                op,
                lhs: Box::new(lhs),
                rhs: Box::new(rhs),
            }
        }
        TypedExprKind::Index { target, index } => TypedExprKind::Index {
            target: Box::new(fold_expr(*target)),
            index: Box::new(fold_expr(*index)),
        },
        TypedExprKind::Builtin { op, args } => {
            let args: Vec<_> = args.into_iter().map(fold_expr).collect();
            match op {
                Builtin::Sqrt if args.len() == 1 => {
                    if let TypedExprKind::Num(c) = args[0].kind {
                        return num_expr(c.sqrt());
                    }
                }
                Builtin::Abs if args.len() == 1 => {
                    if let TypedExprKind::Num(c) = args[0].kind {
                        return num_expr(c.abs());
                    }
                }
                Builtin::Sin if args.len() == 1 => {
                    if let TypedExprKind::Num(c) = args[0].kind {
                        return num_expr(c.sin());
                    }
                }
                Builtin::Cos if args.len() == 1 => {
                    if let TypedExprKind::Num(c) = args[0].kind {
                        return num_expr(c.cos());
                    }
                }
                Builtin::Exp if args.len() == 1 => {
                    if let TypedExprKind::Num(c) = args[0].kind {
                        return num_expr(c.exp());
                    }
                }
                Builtin::Log if args.len() == 1 => {
                    if let TypedExprKind::Num(c) = args[0].kind {
                        return num_expr(c.ln());
                    }
                }
                Builtin::Pow if args.len() == 2 => {
                    if let (TypedExprKind::Num(a), TypedExprKind::Num(b)) =
                        (&args[0].kind, &args[1].kind)
                    {
                        return num_expr(a.powf(*b));
                    }
                    if matches!(args[1].kind, TypedExprKind::Num(b) if b == 2.0)
                        && is_cheap_pure(&args[0])
                    {
                        return TypedExpr {
                            kind: TypedExprKind::Binary {
                                op: BinOp::Mul,
                                lhs: Box::new(args[0].clone()),
                                rhs: Box::new(args[0].clone()),
                            },
                            ty,
                        };
                    }
                }
                Builtin::Tanh if args.len() == 1 => {
                    if let TypedExprKind::Num(c) = args[0].kind {
                        return num_expr(c.tanh());
                    }
                }
                Builtin::Floor if args.len() == 1 => {
                    if let TypedExprKind::Num(c) = args[0].kind {
                        return num_expr(c.floor());
                    }
                }
                Builtin::Min if args.len() == 2 => {
                    if let (TypedExprKind::Num(a), TypedExprKind::Num(b)) =
                        (&args[0].kind, &args[1].kind)
                    {
                        if !a.is_nan() && !b.is_nan() {
                            return num_expr(if a < b { *a } else { *b });
                        }
                    }
                }
                Builtin::Max if args.len() == 2 => {
                    if let (TypedExprKind::Num(a), TypedExprKind::Num(b)) =
                        (&args[0].kind, &args[1].kind)
                    {
                        if !a.is_nan() && !b.is_nan() {
                            return num_expr(if a > b { *a } else { *b });
                        }
                    }
                }
                _ => {}
            }
            TypedExprKind::Builtin { op, args }
        }
        TypedExprKind::Fma { op, a, b, c } => {
            let a = fold_expr(*a);
            let b = fold_expr(*b);
            let c = fold_expr(*c);
            if let (TypedExprKind::Num(x), TypedExprKind::Num(y), TypedExprKind::Num(z)) =
                (&a.kind, &b.kind, &c.kind)
            {
                let res = match op {
                    FmaOp::Fmadd => x.mul_add(*y, *z),
                    FmaOp::Fmsub => x.mul_add(*y, -*z),
                };
                return num_expr(res);
            }
            TypedExprKind::Fma {
                op,
                a: Box::new(a),
                b: Box::new(b),
                c: Box::new(c),
            }
        }
        TypedExprKind::Call { func, args } => TypedExprKind::Call {
            func,
            args: args.into_iter().map(fold_expr).collect(),
        },
        other => other,
    };
    TypedExpr { kind, ty }
}

fn contract_expr(expr: TypedExpr) -> TypedExpr {
    let ty = expr.ty;
    let kind = match expr.kind {
        TypedExprKind::Unary { op, expr: inner } => TypedExprKind::Unary {
            op,
            expr: Box::new(contract_expr(*inner)),
        },
        TypedExprKind::Index { target, index } => TypedExprKind::Index {
            target: Box::new(contract_expr(*target)),
            index: Box::new(contract_expr(*index)),
        },
        TypedExprKind::Builtin { op, args } => TypedExprKind::Builtin {
            op,
            args: args.into_iter().map(contract_expr).collect(),
        },
        TypedExprKind::Fma { op, a, b, c } => TypedExprKind::Fma {
            op,
            a: Box::new(contract_expr(*a)),
            b: Box::new(contract_expr(*b)),
            c: Box::new(contract_expr(*c)),
        },
        TypedExprKind::Call { func, args } => TypedExprKind::Call {
            func,
            args: args.into_iter().map(contract_expr).collect(),
        },
        TypedExprKind::Binary { op, lhs, rhs } => {
            let lhs = contract_expr(*lhs);
            let rhs = contract_expr(*rhs);
            match op {
                BinOp::Add if lhs.ty == Type::Num && rhs.ty == Type::Num => {
                    if let TypedExprKind::Binary {
                        op: BinOp::Mul,
                        lhs: a,
                        rhs: b,
                    } = lhs.kind
                    {
                        return TypedExpr {
                            kind: TypedExprKind::Fma {
                                op: FmaOp::Fmadd,
                                a,
                                b,
                                c: Box::new(rhs),
                            },
                            ty,
                        };
                    }
                    if let TypedExprKind::Binary {
                        op: BinOp::Mul,
                        lhs: a,
                        rhs: b,
                    } = rhs.kind
                    {
                        return TypedExpr {
                            kind: TypedExprKind::Fma {
                                op: FmaOp::Fmadd,
                                a,
                                b,
                                c: Box::new(lhs),
                            },
                            ty,
                        };
                    }
                    TypedExprKind::Binary {
                        op,
                        lhs: Box::new(lhs),
                        rhs: Box::new(rhs),
                    }
                }
                BinOp::Sub if lhs.ty == Type::Num && rhs.ty == Type::Num => {
                    if let TypedExprKind::Binary {
                        op: BinOp::Mul,
                        lhs: a,
                        rhs: b,
                    } = lhs.kind
                    {
                        return TypedExpr {
                            kind: TypedExprKind::Fma {
                                op: FmaOp::Fmsub,
                                a,
                                b,
                                c: Box::new(rhs),
                            },
                            ty,
                        };
                    }
                    TypedExprKind::Binary {
                        op,
                        lhs: Box::new(lhs),
                        rhs: Box::new(rhs),
                    }
                }
                _ => TypedExprKind::Binary {
                    op,
                    lhs: Box::new(lhs),
                    rhs: Box::new(rhs),
                },
            }
        }
        other => other,
    };
    TypedExpr { kind, ty }
}

fn mul2_to_add_expr(expr: TypedExpr) -> TypedExpr {
    let ty = expr.ty;
    let kind = match expr.kind {
        TypedExprKind::Unary { op, expr: inner } => TypedExprKind::Unary {
            op,
            expr: Box::new(mul2_to_add_expr(*inner)),
        },
        TypedExprKind::Index { target, index } => TypedExprKind::Index {
            target: Box::new(mul2_to_add_expr(*target)),
            index: Box::new(mul2_to_add_expr(*index)),
        },
        TypedExprKind::Builtin { op, args } => TypedExprKind::Builtin {
            op,
            args: args.into_iter().map(mul2_to_add_expr).collect(),
        },
        TypedExprKind::Fma { op, a, b, c } => TypedExprKind::Fma {
            op,
            a: Box::new(mul2_to_add_expr(*a)),
            b: Box::new(mul2_to_add_expr(*b)),
            c: Box::new(mul2_to_add_expr(*c)),
        },
        TypedExprKind::Call { func, args } => TypedExprKind::Call {
            func,
            args: args.into_iter().map(mul2_to_add_expr).collect(),
        },
        TypedExprKind::Binary {
            op: BinOp::Mul,
            lhs,
            rhs,
        } if lhs.ty == Type::Num && rhs.ty == Type::Num => {
            let lhs = mul2_to_add_expr(*lhs);
            let rhs = mul2_to_add_expr(*rhs);
            if matches!(rhs.kind, TypedExprKind::Num(c) if c == 2.0) && is_cheap_pure(&lhs) {
                TypedExprKind::Binary {
                    op: BinOp::Add,
                    lhs: Box::new(lhs.clone()),
                    rhs: Box::new(lhs),
                }
            } else if matches!(lhs.kind, TypedExprKind::Num(c) if c == 2.0) && is_cheap_pure(&rhs)
            {
                TypedExprKind::Binary {
                    op: BinOp::Add,
                    lhs: Box::new(rhs.clone()),
                    rhs: Box::new(rhs),
                }
            } else {
                TypedExprKind::Binary {
                    op: BinOp::Mul,
                    lhs: Box::new(lhs),
                    rhs: Box::new(rhs),
                }
            }
        }
        TypedExprKind::Binary { op, lhs, rhs } => TypedExprKind::Binary {
            op,
            lhs: Box::new(mul2_to_add_expr(*lhs)),
            rhs: Box::new(mul2_to_add_expr(*rhs)),
        },
        other => other,
    };
    TypedExpr { kind, ty }
}

fn contract_vec_expr(expr: VecExpr) -> VecExpr {
    match expr {
        VecExpr::Unary { op, expr } => VecExpr::Unary {
            op,
            expr: Box::new(contract_vec_expr(*expr)),
        },
        VecExpr::Builtin { op, args } => VecExpr::Builtin {
            op,
            args: args.into_iter().map(contract_vec_expr).collect(),
        },
        VecExpr::Fma { op, a, b, c } => VecExpr::Fma {
            op,
            a: Box::new(contract_vec_expr(*a)),
            b: Box::new(contract_vec_expr(*b)),
            c: Box::new(contract_vec_expr(*c)),
        },
        VecExpr::Binary { op, lhs, rhs } => {
            let lhs = contract_vec_expr(*lhs);
            let rhs = contract_vec_expr(*rhs);
            match op {
                BinOp::Add => {
                    if let VecExpr::Binary {
                        op: BinOp::Mul,
                        lhs: a,
                        rhs: b,
                    } = lhs
                    {
                        return VecExpr::Fma {
                            op: FmaOp::Fmadd,
                            a,
                            b,
                            c: Box::new(rhs),
                        };
                    }
                    if let VecExpr::Binary {
                        op: BinOp::Mul,
                        lhs: a,
                        rhs: b,
                    } = rhs
                    {
                        return VecExpr::Fma {
                            op: FmaOp::Fmadd,
                            a,
                            b,
                            c: Box::new(lhs),
                        };
                    }
                    VecExpr::Binary {
                        op,
                        lhs: Box::new(lhs),
                        rhs: Box::new(rhs),
                    }
                }
                BinOp::Sub => {
                    if let VecExpr::Binary {
                        op: BinOp::Mul,
                        lhs: a,
                        rhs: b,
                    } = lhs
                    {
                        return VecExpr::Fma {
                            op: FmaOp::Fmsub,
                            a,
                            b,
                            c: Box::new(rhs),
                        };
                    }
                    VecExpr::Binary {
                        op,
                        lhs: Box::new(lhs),
                        rhs: Box::new(rhs),
                    }
                }
                _ => VecExpr::Binary {
                    op,
                    lhs: Box::new(lhs),
                    rhs: Box::new(rhs),
                },
            }
        }
        other => other,
    }
}

fn mul2_to_add_vec(expr: VecExpr) -> VecExpr {
    match expr {
        VecExpr::Unary { op, expr } => VecExpr::Unary {
            op,
            expr: Box::new(mul2_to_add_vec(*expr)),
        },
        VecExpr::Builtin { op, args } => VecExpr::Builtin {
            op,
            args: args.into_iter().map(mul2_to_add_vec).collect(),
        },
        VecExpr::Fma { op, a, b, c } => VecExpr::Fma {
            op,
            a: Box::new(mul2_to_add_vec(*a)),
            b: Box::new(mul2_to_add_vec(*b)),
            c: Box::new(mul2_to_add_vec(*c)),
        },
        VecExpr::Binary {
            op: BinOp::Mul,
            lhs,
            rhs,
        } => {
            let lhs = mul2_to_add_vec(*lhs);
            let rhs = mul2_to_add_vec(*rhs);
            let is_leaf = |e: &VecExpr| {
                matches!(
                    e,
                    VecExpr::Const(_) | VecExpr::VecElem(_) | VecExpr::Scalar(_) | VecExpr::Temp(_)
                )
            };
            if matches!(rhs, VecExpr::Const(c) if c == 2.0) && is_leaf(&lhs) {
                VecExpr::Binary {
                    op: BinOp::Add,
                    lhs: Box::new(lhs.clone()),
                    rhs: Box::new(lhs),
                }
            } else if matches!(lhs, VecExpr::Const(c) if c == 2.0) && is_leaf(&rhs) {
                VecExpr::Binary {
                    op: BinOp::Add,
                    lhs: Box::new(rhs.clone()),
                    rhs: Box::new(rhs),
                }
            } else {
                VecExpr::Binary {
                    op: BinOp::Mul,
                    lhs: Box::new(lhs),
                    rhs: Box::new(rhs),
                }
            }
        }
        VecExpr::Binary { op, lhs, rhs } => VecExpr::Binary {
            op,
            lhs: Box::new(mul2_to_add_vec(*lhs)),
            rhs: Box::new(mul2_to_add_vec(*rhs)),
        },
        other => other,
    }
}

// --- Auto-vectorization with offset `base + i` and aliasing safety ---

fn mentions_var(e: &TypedExpr, target: VarId) -> bool {
    match &e.kind {
        TypedExprKind::Num(_) | TypedExprKind::Str(_) => false,
        TypedExprKind::Var(id) => *id == target,
        TypedExprKind::Index { target: t, index } => {
            mentions_var(t, target) || mentions_var(index, target)
        }
        TypedExprKind::Unary { expr, .. } => mentions_var(expr, target),
        TypedExprKind::Binary { lhs, rhs, .. } => {
            mentions_var(lhs, target) || mentions_var(rhs, target)
        }
        TypedExprKind::Builtin { args, .. } | TypedExprKind::Call { args, .. } => {
            args.iter().any(|a| mentions_var(a, target))
        }
        TypedExprKind::Fma { a, b, c, .. } => {
            mentions_var(a, target) || mentions_var(b, target) || mentions_var(c, target)
        }
    }
}

fn is_valid_scalar(e: &TypedExpr, loop_var: VarId, forbidden_var: Option<VarId>) -> bool {
    if e.ty != Type::Num {
        return false;
    }
    match &e.kind {
        TypedExprKind::Num(_) => true,
        TypedExprKind::Str(_) => false,
        TypedExprKind::Var(id) => *id != loop_var && forbidden_var != Some(*id),
        TypedExprKind::Index { .. } | TypedExprKind::Call { .. } => false,
        TypedExprKind::Unary { expr, .. } => is_valid_scalar(expr, loop_var, forbidden_var),
        TypedExprKind::Binary { lhs, rhs, .. } => {
            is_valid_scalar(lhs, loop_var, forbidden_var)
                && is_valid_scalar(rhs, loop_var, forbidden_var)
        }
        TypedExprKind::Fma { a, b, c, .. } => {
            is_valid_scalar(a, loop_var, forbidden_var)
                && is_valid_scalar(b, loop_var, forbidden_var)
                && is_valid_scalar(c, loop_var, forbidden_var)
        }
        TypedExprKind::Builtin { op, args } => match op {
            Builtin::Len => {
                args.len() == 1
                    && args[0].ty.is_vec()
                    && matches!(args[0].kind, TypedExprKind::Var(_))
            }
            Builtin::Sqrt
            | Builtin::Abs
            | Builtin::Min
            | Builtin::Max
            | Builtin::Sin
            | Builtin::Cos
            | Builtin::Exp
            | Builtin::Log
            | Builtin::Pow
            | Builtin::Tanh
            | Builtin::Floor
            | Builtin::Fma => args
                .iter()
                .all(|a| is_valid_scalar(a, loop_var, forbidden_var)),
            Builtin::Vec
            | Builtin::Vec32
            | Builtin::Dot
            | Builtin::Sum
            | Builtin::Matmul
            | Builtin::Matmul32
            | Builtin::MatmulInto
            | Builtin::Transpose
            | Builtin::Argmax
            | Builtin::Rand
            | Builtin::Randn
            | Builtin::Rand32
            | Builtin::Randn32
            | Builtin::Clock
            | Builtin::Print => false,
        },
    }
}

fn expr_eq(a: &TypedExpr, b: &TypedExpr) -> bool {
    if a.ty != b.ty {
        return false;
    }
    match (&a.kind, &b.kind) {
        (TypedExprKind::Num(x), TypedExprKind::Num(y)) => x.to_bits() == y.to_bits(),
        (TypedExprKind::Var(x), TypedExprKind::Var(y)) => x == y,
        (
            TypedExprKind::Unary { op: op1, expr: e1 },
            TypedExprKind::Unary { op: op2, expr: e2 },
        ) => op1 == op2 && expr_eq(e1, e2),
        (
            TypedExprKind::Binary {
                op: op1,
                lhs: l1,
                rhs: r1,
            },
            TypedExprKind::Binary {
                op: op2,
                lhs: l2,
                rhs: r2,
            },
        ) => op1 == op2 && expr_eq(l1, l2) && expr_eq(r1, r2),
        (
            TypedExprKind::Builtin { op: op1, args: a1 },
            TypedExprKind::Builtin { op: op2, args: a2 },
        ) => {
            !matches!(
                op1,
                Builtin::Rand | Builtin::Randn | Builtin::Rand32 | Builtin::Randn32
            ) && op1 == op2
                && a1.len() == a2.len()
                && a1.iter().zip(a2).all(|(x, y)| expr_eq(x, y))
        }
        (
            TypedExprKind::Fma {
                op: op1,
                a: a1,
                b: b1,
                c: c1,
            },
            TypedExprKind::Fma {
                op: op2,
                a: a2,
                b: b2,
                c: c2,
            },
        ) => op1 == op2 && expr_eq(a1, a2) && expr_eq(b1, b2) && expr_eq(c1, c2),
        _ => false,
    }
}

fn opt_expr_eq(a: &Option<TypedExpr>, b: &Option<TypedExpr>) -> bool {
    match (a, b) {
        (None, None) => true,
        (Some(x), Some(y)) => expr_eq(x, y),
        _ => false,
    }
}

fn match_offset_index(
    index: &TypedExpr,
    loop_var: VarId,
    forbidden_var: Option<VarId>,
) -> Option<Option<TypedExpr>> {
    match &index.kind {
        TypedExprKind::Var(id) if *id == loop_var => Some(None),
        TypedExprKind::Binary {
            op: BinOp::Add,
            lhs,
            rhs,
        } => {
            if matches!(lhs.kind, TypedExprKind::Var(id) if id == loop_var)
                && is_valid_scalar(rhs, loop_var, forbidden_var)
            {
                if matches!(rhs.kind, TypedExprKind::Num(c) if c == 0.0) {
                    Some(None)
                } else {
                    Some(Some((**rhs).clone()))
                }
            } else if matches!(rhs.kind, TypedExprKind::Var(id) if id == loop_var)
                && is_valid_scalar(lhs, loop_var, forbidden_var)
            {
                if matches!(lhs.kind, TypedExprKind::Num(c) if c == 0.0) {
                    Some(None)
                } else {
                    Some(Some((**lhs).clone()))
                }
            } else {
                None
            }
        }
        TypedExprKind::Binary {
            op: BinOp::Sub,
            lhs,
            rhs,
        } if matches!(lhs.kind, TypedExprKind::Var(id) if id == loop_var)
            && is_valid_scalar(rhs, loop_var, forbidden_var) =>
        {
            if matches!(rhs.kind, TypedExprKind::Num(c) if c == 0.0) {
                Some(None)
            } else {
                Some(Some(fold_expr(TypedExpr {
                    kind: TypedExprKind::Unary {
                        op: UnOp::Neg,
                        expr: rhs.clone(),
                    },
                    ty: Type::Num,
                })))
            }
        }
        _ => None,
    }
}

fn mentions_any(e: &TypedExpr, set: &HashSet<VarId>) -> bool {
    set.iter().any(|&v| mentions_var(e, v))
}

fn stmt_mentions_var(s: &TypedStmt, target: VarId) -> bool {
    match s {
        TypedStmt::Let { var, value } | TypedStmt::Assign { var, value } => {
            *var == target || mentions_var(value, target)
        }
        TypedStmt::IndexAssign { vec, index, value } => {
            *vec == target || mentions_var(index, target) || mentions_var(value, target)
        }
        _ => count_var_in_stmts(std::slice::from_ref(s), target) > 0,
    }
}

struct PlanBuilder {
    loop_var: VarId,
    forbidden: HashSet<VarId>,
    temp_map: HashMap<VarId, usize>,
    temps: Vec<VecExpr>,
    accesses: Vec<VecAccess>,
    scalars: Vec<TypedExpr>,
    store_fwd: HashMap<usize, usize>,
    stores: Vec<VecStore>,
    writes: Vec<(VarId, Option<TypedExpr>, usize)>,
    reads: Vec<(VarId, Option<TypedExpr>, usize)>,
}

impl PlanBuilder {
    fn intern_access(&mut self, vec: VarId, base: Option<TypedExpr>) -> usize {
        if let Some(idx) = self
            .accesses
            .iter()
            .position(|a| a.vec == vec && opt_expr_eq(&a.base, &base))
        {
            idx
        } else {
            self.accesses.push(VecAccess { vec, base });
            self.accesses.len() - 1
        }
    }

    fn intern_scalar(&mut self, e: &TypedExpr) -> usize {
        if let Some(idx) = self.scalars.iter().position(|s| expr_eq(s, e)) {
            idx
        } else {
            self.scalars.push(e.clone());
            self.scalars.len() - 1
        }
    }

    fn lower(&mut self, e: &TypedExpr, stmt_idx: usize) -> Option<VecExpr> {
        if e.ty != Type::Num {
            return None;
        }
        if let TypedExprKind::Num(c) = e.kind {
            return Some(VecExpr::Const(c));
        }
        if let TypedExprKind::Var(id) = e.kind {
            if let Some(&tid) = self.temp_map.get(&id) {
                return Some(VecExpr::Temp(tid));
            }
            if id == self.loop_var || self.forbidden.contains(&id) {
                return None;
            }
        }
        if let TypedExprKind::Index { target, index } = &e.kind {
            if let TypedExprKind::Var(vec_id) = target.kind {
                if let Some(base) = match_offset_index(index, self.loop_var, None) {
                    if let Some(b) = &base {
                        if mentions_any(b, &self.forbidden) {
                            return None;
                        }
                    }
                    let acc_idx = self.intern_access(vec_id, base.clone());
                    self.reads.push((vec_id, base, stmt_idx));
                    if let Some(&tid) = self.store_fwd.get(&acc_idx) {
                        return Some(VecExpr::Temp(tid));
                    }
                    return Some(VecExpr::VecElem(acc_idx));
                }
            }
            return None;
        }
        if !mentions_var(e, self.loop_var) && !mentions_any(e, &self.forbidden) {
            if is_valid_scalar(e, self.loop_var, None) {
                return Some(VecExpr::Scalar(self.intern_scalar(e)));
            }
            return None;
        }
        match &e.kind {
            TypedExprKind::Unary { op: UnOp::Neg, expr } => Some(VecExpr::Unary {
                op: UnOp::Neg,
                expr: Box::new(self.lower(expr, stmt_idx)?),
            }),
            TypedExprKind::Binary { op, lhs, rhs } => {
                if !matches!(
                    op,
                    BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Div | BinOp::Mod
                ) {
                    return None;
                }
                Some(VecExpr::Binary {
                    op: *op,
                    lhs: Box::new(self.lower(lhs, stmt_idx)?),
                    rhs: Box::new(self.lower(rhs, stmt_idx)?),
                })
            }
            TypedExprKind::Builtin { op, args } => {
                let vop = match op {
                    Builtin::Sqrt if args.len() == 1 => VecBuiltin::Sqrt,
                    Builtin::Abs if args.len() == 1 => VecBuiltin::Abs,
                    Builtin::Min if args.len() == 2 => VecBuiltin::Min,
                    Builtin::Max if args.len() == 2 => VecBuiltin::Max,
                    Builtin::Sin if args.len() == 1 => VecBuiltin::Sin,
                    Builtin::Cos if args.len() == 1 => VecBuiltin::Cos,
                    Builtin::Exp if args.len() == 1 => VecBuiltin::Exp,
                    Builtin::Log if args.len() == 1 => VecBuiltin::Log,
                    Builtin::Pow if args.len() == 2 => VecBuiltin::Pow,
                    Builtin::Tanh if args.len() == 1 => VecBuiltin::Tanh,
                    Builtin::Floor if args.len() == 1 => VecBuiltin::Floor,
                    _ => return None,
                };
                let mut vargs = Vec::with_capacity(args.len());
                for a in args {
                    vargs.push(self.lower(a, stmt_idx)?);
                }
                Some(VecExpr::Builtin {
                    op: vop,
                    args: vargs,
                })
            }
            TypedExprKind::Fma { op, a, b, c } => Some(VecExpr::Fma {
                op: *op,
                a: Box::new(self.lower(a, stmt_idx)?),
                b: Box::new(self.lower(b, stmt_idx)?),
                c: Box::new(self.lower(c, stmt_idx)?),
            }),
            _ => None,
        }
    }
}

fn peel_reduce_sum(expr: &TypedExpr, acc: VarId) -> Option<TypedExpr> {
    if !mentions_var(expr, acc) {
        return None;
    }
    match &expr.kind {
        TypedExprKind::Binary {
            op: BinOp::Add,
            lhs,
            rhs,
        } => {
            if matches!(lhs.kind, TypedExprKind::Var(id) if id == acc) && !mentions_var(rhs, acc) {
                return Some((**rhs).clone());
            }
            if matches!(rhs.kind, TypedExprKind::Var(id) if id == acc) && !mentions_var(lhs, acc) {
                return Some((**lhs).clone());
            }
            if mentions_var(lhs, acc) && !mentions_var(rhs, acc) {
                let inner = peel_reduce_sum(lhs, acc)?;
                return Some(TypedExpr {
                    kind: TypedExprKind::Binary {
                        op: BinOp::Add,
                        lhs: Box::new(inner),
                        rhs: rhs.clone(),
                    },
                    ty: Type::Num,
                });
            }
            if mentions_var(rhs, acc) && !mentions_var(lhs, acc) {
                let inner = peel_reduce_sum(rhs, acc)?;
                return Some(TypedExpr {
                    kind: TypedExprKind::Binary {
                        op: BinOp::Add,
                        lhs: lhs.clone(),
                        rhs: Box::new(inner),
                    },
                    ty: Type::Num,
                });
            }
            None
        }
        TypedExprKind::Binary {
            op: BinOp::Sub,
            lhs,
            rhs,
        } => {
            if matches!(lhs.kind, TypedExprKind::Var(id) if id == acc) && !mentions_var(rhs, acc) {
                return Some(TypedExpr {
                    kind: TypedExprKind::Unary {
                        op: UnOp::Neg,
                        expr: rhs.clone(),
                    },
                    ty: Type::Num,
                });
            }
            None
        }
        TypedExprKind::Fma {
            op: FmaOp::Fmadd,
            a,
            b,
            c,
        } if !mentions_var(a, acc) && !mentions_var(b, acc) => {
            let prod = TypedExpr {
                kind: TypedExprKind::Binary {
                    op: BinOp::Mul,
                    lhs: a.clone(),
                    rhs: b.clone(),
                },
                ty: Type::Num,
            };
            if matches!(c.kind, TypedExprKind::Var(id) if id == acc) {
                Some(prod)
            } else {
                let inner = peel_reduce_sum(c, acc)?;
                Some(TypedExpr {
                    kind: TypedExprKind::Binary {
                        op: BinOp::Add,
                        lhs: Box::new(prod),
                        rhs: Box::new(inner),
                    },
                    ty: Type::Num,
                })
            }
        }
        _ => None,
    }
}

fn count_temp_in_vec_expr(e: &VecExpr, target: usize) -> usize {
    match e {
        VecExpr::Temp(id) => usize::from(*id == target),
        VecExpr::Unary { expr, .. } => count_temp_in_vec_expr(expr, target),
        VecExpr::Binary { lhs, rhs, .. } => {
            count_temp_in_vec_expr(lhs, target) + count_temp_in_vec_expr(rhs, target)
        }
        VecExpr::Builtin { args, .. } => args.iter().map(|a| count_temp_in_vec_expr(a, target)).sum(),
        VecExpr::Fma { a, b, c, .. } => {
            count_temp_in_vec_expr(a, target)
                + count_temp_in_vec_expr(b, target)
                + count_temp_in_vec_expr(c, target)
        }
        VecExpr::Const(_) | VecExpr::VecElem(_) | VecExpr::Scalar(_) => 0,
    }
}

fn subst_temp_in_vec_expr(e: VecExpr, target: usize, rep: &VecExpr) -> VecExpr {
    match e {
        VecExpr::Temp(id) if id == target => rep.clone(),
        VecExpr::Unary { op, expr } => VecExpr::Unary {
            op,
            expr: Box::new(subst_temp_in_vec_expr(*expr, target, rep)),
        },
        VecExpr::Binary { op, lhs, rhs } => VecExpr::Binary {
            op,
            lhs: Box::new(subst_temp_in_vec_expr(*lhs, target, rep)),
            rhs: Box::new(subst_temp_in_vec_expr(*rhs, target, rep)),
        },
        VecExpr::Builtin { op, args } => VecExpr::Builtin {
            op,
            args: args
                .into_iter()
                .map(|a| subst_temp_in_vec_expr(a, target, rep))
                .collect(),
        },
        VecExpr::Fma { op, a, b, c } => VecExpr::Fma {
            op,
            a: Box::new(subst_temp_in_vec_expr(*a, target, rep)),
            b: Box::new(subst_temp_in_vec_expr(*b, target, rep)),
            c: Box::new(subst_temp_in_vec_expr(*c, target, rep)),
        },
        other => other,
    }
}

fn remap_temp_in_vec_expr(e: VecExpr, map: &[Option<usize>]) -> VecExpr {
    match e {
        VecExpr::Temp(id) => VecExpr::Temp(map[id].expect("live temp must remap")),
        VecExpr::Unary { op, expr } => VecExpr::Unary {
            op,
            expr: Box::new(remap_temp_in_vec_expr(*expr, map)),
        },
        VecExpr::Binary { op, lhs, rhs } => VecExpr::Binary {
            op,
            lhs: Box::new(remap_temp_in_vec_expr(*lhs, map)),
            rhs: Box::new(remap_temp_in_vec_expr(*rhs, map)),
        },
        VecExpr::Builtin { op, args } => VecExpr::Builtin {
            op,
            args: args
                .into_iter()
                .map(|a| remap_temp_in_vec_expr(a, map))
                .collect(),
        },
        VecExpr::Fma { op, a, b, c } => VecExpr::Fma {
            op,
            a: Box::new(remap_temp_in_vec_expr(*a, map)),
            b: Box::new(remap_temp_in_vec_expr(*b, map)),
            c: Box::new(remap_temp_in_vec_expr(*c, map)),
        },
        other => other,
    }
}

fn cleanup_and_inline_single_temps(mut plan: VecPlan) -> VecPlan {
    let n = plan.temps.len();
    if n == 0 {
        return plan;
    }
    let mut alive = vec![true; n];
    for k in (0..n).rev() {
        let mut uses = 0usize;
        for j in (k + 1)..n {
            if alive[j] {
                uses += count_temp_in_vec_expr(&plan.temps[j], k);
            }
        }
        match &plan.kind {
            VecLoopKind::Elementwise { stores } => {
                for st in stores {
                    uses += count_temp_in_vec_expr(&st.expr, k);
                }
            }
            VecLoopKind::ReduceSum { stores, term, .. } => {
                for st in stores {
                    uses += count_temp_in_vec_expr(&st.expr, k);
                }
                uses += count_temp_in_vec_expr(term, k);
            }
        }
        if uses == 0 {
            alive[k] = false;
        } else if uses == 1 {
            alive[k] = false;
            let rep = plan.temps[k].clone();
            for j in (k + 1)..n {
                if alive[j] {
                    let t = std::mem::replace(&mut plan.temps[j], VecExpr::Const(0.0));
                    plan.temps[j] = subst_temp_in_vec_expr(t, k, &rep);
                }
            }
            match &mut plan.kind {
                VecLoopKind::Elementwise { stores } => {
                    for st in stores {
                        let e = std::mem::replace(&mut st.expr, VecExpr::Const(0.0));
                        st.expr = subst_temp_in_vec_expr(e, k, &rep);
                    }
                }
                VecLoopKind::ReduceSum { stores, term, .. } => {
                    for st in stores {
                        let e = std::mem::replace(&mut st.expr, VecExpr::Const(0.0));
                        st.expr = subst_temp_in_vec_expr(e, k, &rep);
                    }
                    let t = std::mem::replace(term, VecExpr::Const(0.0));
                    *term = subst_temp_in_vec_expr(t, k, &rep);
                }
            }
        }
    }

    let mut map = vec![None; n];
    let mut new_temps = Vec::new();
    for (old, t) in plan.temps.into_iter().enumerate() {
        if alive[old] {
            let nt = remap_temp_in_vec_expr(t, &map);
            map[old] = Some(new_temps.len());
            new_temps.push(nt);
        }
    }
    plan.temps = new_temps;
    match &mut plan.kind {
        VecLoopKind::Elementwise { stores } => {
            for st in stores {
                let e = std::mem::replace(&mut st.expr, VecExpr::Const(0.0));
                st.expr = remap_temp_in_vec_expr(e, &map);
            }
        }
        VecLoopKind::ReduceSum { stores, term, .. } => {
            for st in stores {
                let e = std::mem::replace(&mut st.expr, VecExpr::Const(0.0));
                st.expr = remap_temp_in_vec_expr(e, &map);
            }
            let t = std::mem::replace(term, VecExpr::Const(0.0));
            *term = remap_temp_in_vec_expr(t, &map);
        }
    }
    plan
}

fn try_vectorize(
    loop_var: VarId,
    start: &TypedExpr,
    end: &TypedExpr,
    body: &[TypedStmt],
    vars: &[VarInfo],
    outer_uses: &HashMap<VarId, usize>,
    sym: &[usize],
) -> Option<VecPlan> {
    if body.is_empty() {
        return None;
    }
    for s in body {
        if !matches!(
            s,
            TypedStmt::Let { .. } | TypedStmt::Assign { .. } | TypedStmt::IndexAssign { .. }
        ) {
            return None;
        }
    }
    if !is_valid_scalar(start, loop_var, None) || !is_valid_scalar(end, loop_var, None) {
        return None;
    }

    // Identify optional single ReduceSum accumulator (must not appear in any other stmt).
    let mut reduce: Option<(usize, VarId, TypedExpr)> = None;
    for (idx, s) in body.iter().enumerate() {
        if let TypedStmt::Assign { var, value } = s {
            if let Some(term_ir) = peel_reduce_sum(value, *var) {
                let vi = vars.get(var.0 as usize)?;
                let isolated = *var != loop_var
                    && vi.ty == Type::Num
                    && !vi.is_loop_var
                    && !mentions_var(start, *var)
                    && !mentions_var(end, *var)
                    && body
                        .iter()
                        .enumerate()
                        .all(|(j, other)| j == idx || !stmt_mentions_var(other, *var));
                if isolated {
                    if reduce.is_some() {
                        return None;
                    }
                    reduce = Some((idx, *var, term_ir));
                }
            }
        }
    }

    let mut written_scalars = HashSet::new();
    for (idx, s) in body.iter().enumerate() {
        if let TypedStmt::Let { var, .. } | TypedStmt::Assign { var, .. } = s {
            if reduce.as_ref().is_some_and(|r| r.0 == idx) {
                continue;
            }
            let vi = vars.get(var.0 as usize)?;
            if *var == loop_var || vi.ty != Type::Num || vi.is_loop_var {
                return None;
            }
            if mentions_var(start, *var) || mentions_var(end, *var) {
                return None;
            }
            let in_this_for = count_var_in_expr(start, *var)
                + count_var_in_expr(end, *var)
                + count_var_in_stmts(body, *var);
            let total_in_fn = outer_uses.get(var).copied().unwrap_or(0);
            if total_in_fn != in_this_for {
                return None;
            }
            written_scalars.insert(*var);
        }
    }

    let mut forbidden = written_scalars;
    if let Some((_, acc, _)) = &reduce {
        forbidden.insert(*acc);
    }

    let mut b = PlanBuilder {
        loop_var,
        forbidden,
        temp_map: HashMap::new(),
        temps: Vec::new(),
        accesses: Vec::new(),
        scalars: Vec::new(),
        store_fwd: HashMap::new(),
        stores: Vec::new(),
        writes: Vec::new(),
        reads: Vec::new(),
    };

    let mut reduce_term: Option<VecExpr> = None;
    for (stmt_idx, stmt) in body.iter().enumerate() {
        if let Some((r_idx, _, ref term_ir)) = reduce {
            if stmt_idx == r_idx {
                reduce_term = Some(b.lower(term_ir, stmt_idx)?);
                continue;
            }
        }
        match stmt {
            TypedStmt::Let { var, value } | TypedStmt::Assign { var, value } => {
                let ve = b.lower(value, stmt_idx)?;
                let tid = b.temps.len();
                b.temps.push(ve);
                b.temp_map.insert(*var, tid);
            }
            TypedStmt::IndexAssign { vec, index, value } => {
                let dst_base = match_offset_index(index, loop_var, None)?;
                if let Some(base) = &dst_base {
                    if mentions_any(base, &b.forbidden) {
                        return None;
                    }
                }
                let rhs = b.lower(value, stmt_idx)?;
                let acc_idx = b.intern_access(*vec, dst_base.clone());
                b.writes.push((*vec, dst_base, stmt_idx));
                let tid = match rhs {
                    VecExpr::Temp(id) => id,
                    other => {
                        let id = b.temps.len();
                        b.temps.push(other);
                        id
                    }
                };
                b.store_fwd.insert(acc_idx, tid);
                if let Some(prev_st) = b.stores.iter_mut().find(|st| st.access == acc_idx) {
                    prev_st.expr = VecExpr::Temp(tid);
                } else {
                    b.stores.push(VecStore {
                        access: acc_idx,
                        expr: VecExpr::Temp(tid),
                    });
                }
            }
            _ => return None,
        }
    }

    // Require uniform Vec vs Vec32 precision across all vector accesses.
    let is_f32 = if let Some(first) = b.accesses.first() {
        let first_ty = vars.get(first.vec.0 as usize)?.ty;
        if !first_ty.is_vec() {
            return None;
        }
        for acc in &b.accesses[1..] {
            if vars.get(acc.vec.0 as usize)?.ty != first_ty {
                return None;
            }
        }
        first_ty == Type::Vec32
    } else {
        false
    };

    // Alias checks for all writes against reads & writes.
    for (w_vec, w_base, w_stmt) in &b.writes {
        let ws = sym[w_vec.0 as usize];
        for (r_vec, r_base, r_stmt) in &b.reads {
            if sym[r_vec.0 as usize] == ws {
                if !opt_expr_eq(w_base, r_base) {
                    return None;
                }
                if r_vec != w_vec && r_stmt > w_stmt {
                    return None;
                }
            }
        }
        for (w2_vec, w2_base, _) in &b.writes {
            if sym[w2_vec.0 as usize] == ws {
                if !opt_expr_eq(w_base, w2_base) {
                    return None;
                }
                if w2_vec != w_vec {
                    return None;
                }
            }
        }
    }

    let kind = if let Some((_, acc, _)) = reduce {
        VecLoopKind::ReduceSum {
            stores: b.stores,
            acc,
            term: reduce_term?,
        }
    } else {
        if b.stores.is_empty() {
            return None;
        }
        VecLoopKind::Elementwise { stores: b.stores }
    };

    Some(cleanup_and_inline_single_temps(VecPlan {
        start: start.clone(),
        end: end.clone(),
        accesses: b.accesses,
        scalars: b.scalars,
        temps: b.temps,
        kind,
        is_f32,
    }))
}

fn remap_next_vecexpr(
    e: VecExpr,
    acc_remap: &[usize],
    sc_remap: &[usize],
    temp_base: usize,
    prev_store_fwd: &HashMap<usize, usize>,
) -> VecExpr {
    match e {
        VecExpr::VecElem(i) => {
            let ga = acc_remap[i];
            if let Some(&tid) = prev_store_fwd.get(&ga) {
                VecExpr::Temp(tid)
            } else {
                VecExpr::VecElem(ga)
            }
        }
        VecExpr::Scalar(i) => VecExpr::Scalar(sc_remap[i]),
        VecExpr::Temp(i) => VecExpr::Temp(temp_base + i),
        VecExpr::Unary { op, expr } => VecExpr::Unary {
            op,
            expr: Box::new(remap_next_vecexpr(
                *expr,
                acc_remap,
                sc_remap,
                temp_base,
                prev_store_fwd,
            )),
        },
        VecExpr::Binary { op, lhs, rhs } => VecExpr::Binary {
            op,
            lhs: Box::new(remap_next_vecexpr(
                *lhs,
                acc_remap,
                sc_remap,
                temp_base,
                prev_store_fwd,
            )),
            rhs: Box::new(remap_next_vecexpr(
                *rhs,
                acc_remap,
                sc_remap,
                temp_base,
                prev_store_fwd,
            )),
        },
        VecExpr::Builtin { op, args } => VecExpr::Builtin {
            op,
            args: args
                .into_iter()
                .map(|a| remap_next_vecexpr(a, acc_remap, sc_remap, temp_base, prev_store_fwd))
                .collect(),
        },
        VecExpr::Fma { op, a, b, c } => VecExpr::Fma {
            op,
            a: Box::new(remap_next_vecexpr(
                *a,
                acc_remap,
                sc_remap,
                temp_base,
                prev_store_fwd,
            )),
            b: Box::new(remap_next_vecexpr(
                *b,
                acc_remap,
                sc_remap,
                temp_base,
                prev_store_fwd,
            )),
            c: Box::new(remap_next_vecexpr(
                *c,
                acc_remap,
                sc_remap,
                temp_base,
                prev_store_fwd,
            )),
        },
        VecExpr::Const(c) => VecExpr::Const(c),
    }
}

fn fuse_vecloop_pair(prev: VecPlan, next: VecPlan, sym: &[usize]) -> Option<VecPlan> {
    if prev.is_f32 != next.is_f32
        || !expr_eq(&prev.start, &next.start)
        || !expr_eq(&prev.end, &next.end)
    {
        return None;
    }
    let prev_stores = match prev.kind {
        VecLoopKind::Elementwise { stores } => stores,
        VecLoopKind::ReduceSum { .. } => return None,
    };
    let (next_stores, next_reduce) = match next.kind {
        VecLoopKind::Elementwise { stores } => (stores, None),
        VecLoopKind::ReduceSum { stores, acc, term } => (stores, Some((acc, term))),
    };

    for ps_st in &prev_stores {
        let pa = &prev.accesses[ps_st.access];
        let psym = sym[pa.vec.0 as usize];
        for na in &next.accesses {
            if sym[na.vec.0 as usize] == psym
                && (!opt_expr_eq(&pa.base, &na.base) || pa.vec != na.vec)
            {
                return None;
            }
        }
    }
    for n_st in &next_stores {
        let na = &next.accesses[n_st.access];
        let nsym = sym[na.vec.0 as usize];
        for pa in &prev.accesses {
            if sym[pa.vec.0 as usize] == nsym
                && (!opt_expr_eq(&na.base, &pa.base) || na.vec != pa.vec)
            {
                return None;
            }
        }
    }

    let mut accesses = prev.accesses;
    let mut acc_remap = Vec::with_capacity(next.accesses.len());
    for na in next.accesses {
        if let Some(pos) = accesses
            .iter()
            .position(|a| a.vec == na.vec && opt_expr_eq(&a.base, &na.base))
        {
            acc_remap.push(pos);
        } else {
            acc_remap.push(accesses.len());
            accesses.push(na);
        }
    }

    let mut scalars = prev.scalars;
    let mut sc_remap = Vec::with_capacity(next.scalars.len());
    for ns in next.scalars {
        if let Some(pos) = scalars.iter().position(|s| expr_eq(s, &ns)) {
            sc_remap.push(pos);
        } else {
            sc_remap.push(scalars.len());
            scalars.push(ns);
        }
    }

    let mut temps = prev.temps;
    let mut stores = Vec::with_capacity(prev_stores.len() + next_stores.len());
    let mut prev_store_fwd = HashMap::new();
    for pst in prev_stores {
        let tid = match pst.expr {
            VecExpr::Temp(id) => id,
            other => {
                let id = temps.len();
                temps.push(other);
                id
            }
        };
        prev_store_fwd.insert(pst.access, tid);
        stores.push(VecStore {
            access: pst.access,
            expr: VecExpr::Temp(tid),
        });
    }

    let temp_base = temps.len();
    for nt in next.temps {
        temps.push(remap_next_vecexpr(
            nt,
            &acc_remap,
            &sc_remap,
            temp_base,
            &prev_store_fwd,
        ));
    }

    for nst in next_stores {
        let ga = acc_remap[nst.access];
        let expr = remap_next_vecexpr(
            nst.expr,
            &acc_remap,
            &sc_remap,
            temp_base,
            &prev_store_fwd,
        );
        if let Some(existing) = stores.iter_mut().find(|s| s.access == ga) {
            existing.expr = expr;
        } else {
            stores.push(VecStore { access: ga, expr });
        }
    }

    let kind = if let Some((acc, term)) = next_reduce {
        let term = remap_next_vecexpr(term, &acc_remap, &sc_remap, temp_base, &prev_store_fwd);
        VecLoopKind::ReduceSum { stores, acc, term }
    } else {
        VecLoopKind::Elementwise { stores }
    };

    Some(cleanup_and_inline_single_temps(VecPlan {
        start: prev.start,
        end: prev.end,
        accesses,
        scalars,
        temps,
        kind,
        is_f32: prev.is_f32,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn var(id: u32, ty: Type, is_loop_var: bool) -> VarInfo {
        VarInfo {
            id: VarId(id),
            ty,
            is_loop_var,
        }
    }

    fn vexpr(id: u32, ty: Type) -> TypedExpr {
        TypedExpr {
            kind: TypedExprKind::Var(VarId(id)),
            ty,
        }
    }

    fn bin(op: BinOp, l: TypedExpr, r: TypedExpr) -> TypedExpr {
        TypedExpr {
            kind: TypedExprKind::Binary {
                op,
                lhs: Box::new(l),
                rhs: Box::new(r),
            },
            ty: Type::Num,
        }
    }

    fn idx_expr(vec_id: u32, index: TypedExpr) -> TypedExpr {
        TypedExpr {
            kind: TypedExprKind::Index {
                target: Box::new(vexpr(vec_id, Type::Vec)),
                index: Box::new(index),
            },
            ty: Type::Num,
        }
    }

    #[test]
    fn fold_identities_fma_and_trig_const() {
        let vars = vec![var(0, Type::Num, false)];
        let e = bin(
            BinOp::Add,
            bin(
                BinOp::Mul,
                bin(BinOp::Div, vexpr(0, Type::Num), num_expr(4.0)),
                bin(BinOp::Add, num_expr(2.0), num_expr(3.0)),
            ),
            bin(BinOp::Mul, vexpr(0, Type::Num), num_expr(0.0)),
        );
        let prog = TypedProgram {
            fns: vec![],
            vars,
            stmts: vec![TypedStmt::Assign {
                var: VarId(0),
                value: e,
            }],
        };
        let opt = optimize(prog);
        match &opt.stmts[0] {
            TypedStmt::Assign { value, .. } => match &value.kind {
                TypedExprKind::Binary {
                    op: BinOp::Mul,
                    rhs,
                    ..
                } => assert!(matches!(rhs.kind, TypedExprKind::Num(c) if c == 5.0)),
                other => panic!("unexpected: {other:?}"),
            },
            other => panic!("unexpected: {other:?}"),
        }

        // sin(0.0) -> 0.0, exp(0.0) -> 1.0, !!x preserves normalized boolean
        let prog_trig = TypedProgram {
            fns: vec![],
            vars: vec![var(0, Type::Num, false)],
            stmts: vec![
                TypedStmt::Assign {
                    var: VarId(0),
                    value: bin(
                        BinOp::Add,
                        TypedExpr {
                            kind: TypedExprKind::Builtin {
                                op: Builtin::Sin,
                                args: vec![num_expr(0.0)],
                            },
                            ty: Type::Num,
                        },
                        TypedExpr {
                            kind: TypedExprKind::Builtin {
                                op: Builtin::Exp,
                                args: vec![num_expr(0.0)],
                            },
                            ty: Type::Num,
                        },
                    ),
                },
                TypedStmt::Assign {
                    var: VarId(0),
                    value: TypedExpr {
                        kind: TypedExprKind::Unary {
                            op: UnOp::Not,
                            expr: Box::new(TypedExpr {
                                kind: TypedExprKind::Unary {
                                    op: UnOp::Not,
                                    expr: Box::new(vexpr(0, Type::Num)),
                                },
                                ty: Type::Num,
                            }),
                        },
                        ty: Type::Num,
                    },
                },
            ],
        };
        let opt_t = optimize(prog_trig);
        assert!(matches!(
            opt_t.stmts[0],
            TypedStmt::Assign {
                value: TypedExpr {
                    kind: TypedExprKind::Num(c),
                    ..
                },
                ..
            } if c == 1.0
        ));
        assert!(matches!(
            opt_t.stmts[1],
            TypedStmt::Assign {
                value: TypedExpr {
                    kind: TypedExprKind::Unary { op: UnOp::Not, .. },
                    ..
                },
                ..
            }
        ));
    }

    #[test]
    fn vectorize_offset_loop_and_reject_aliased_diff_offset() {
        // for i in 2..10 { c[base + i] = a[i] + b[i + 1] } -> VecLoop!
        let vars = vec![
            var(0, Type::Vec, false), // c
            var(1, Type::Vec, false), // a
            var(2, Type::Vec, false), // b
            var(3, Type::Vec, false), // alias_c
            var(4, Type::Num, false), // base
            var(5, Type::Num, true),  // i
        ];
        let offset_loop = TypedStmt::For {
            var: VarId(5),
            start: num_expr(2.0),
            end: num_expr(10.0),
            body: vec![TypedStmt::IndexAssign {
                vec: VarId(0),
                index: bin(BinOp::Add, vexpr(4, Type::Num), vexpr(5, Type::Num)),
                value: bin(
                    BinOp::Add,
                    idx_expr(1, vexpr(5, Type::Num)),
                    idx_expr(2, bin(BinOp::Add, vexpr(5, Type::Num), num_expr(1.0))),
                ),
            }],
        };
        // let alias_c = c; for i in 0..8 { c[i] = alias_c[i + 1] } -> MUST NOT vectorize!
        let alias_assign = TypedStmt::Assign {
            var: VarId(3),
            value: vexpr(0, Type::Vec),
        };
        let hazard_loop = TypedStmt::For {
            var: VarId(5),
            start: num_expr(0.0),
            end: num_expr(8.0),
            body: vec![TypedStmt::IndexAssign {
                vec: VarId(0),
                index: vexpr(5, Type::Num),
                value: idx_expr(3, bin(BinOp::Add, vexpr(5, Type::Num), num_expr(1.0))),
            }],
        };
        let opt = optimize(TypedProgram {
            fns: vec![],
            vars,
            stmts: vec![alias_assign, offset_loop, hazard_loop],
        });
        match &opt.stmts[1] {
            TypedStmt::VecLoop(plan) => {
                assert_eq!(plan.accesses.len(), 3);
                if let VecLoopKind::Elementwise { stores } = &plan.kind {
                    assert!(plan.accesses[stores[0].access].base.is_some());
                } else {
                    panic!("expected Elementwise");
                }
                assert_eq!(
                    plan.accesses.iter().filter(|a| a.base.is_some()).count(),
                    2
                );
            }
            other => panic!("expected offset VecLoop, got {other:?}"),
        }
        assert!(matches!(opt.stmts[2], TypedStmt::For { .. }));
    }

    #[test]
    fn inline_math_fn_inside_for_vectorizes_and_keeps_non_math_fn_uninlined() {
        let f_step = TypedFn {
            params: vec![VarId(0), VarId(1), VarId(2)],
            vars: vec![
                var(0, Type::Num, false),
                var(1, Type::Num, false),
                var(2, Type::Num, false),
                var(3, Type::Num, false),
            ],
            ret_ty: Some(Type::Num),
            body: vec![
                TypedStmt::Assign {
                    var: VarId(3),
                    value: bin(BinOp::Mul, vexpr(0, Type::Num), vexpr(1, Type::Num)),
                },
                TypedStmt::Return(Some(bin(
                    BinOp::Add,
                    vexpr(3, Type::Num),
                    vexpr(2, Type::Num),
                ))),
            ],
        };
        let f_slow = TypedFn {
            params: vec![VarId(0)],
            vars: vec![var(0, Type::Str, false)],
            ret_ty: Some(Type::Str),
            body: vec![TypedStmt::Return(Some(TypedExpr {
                kind: TypedExprKind::Binary {
                    op: BinOp::Add,
                    lhs: Box::new(vexpr(0, Type::Str)),
                    rhs: Box::new(TypedExpr {
                        kind: TypedExprKind::Str("!".into()),
                        ty: Type::Str,
                    }),
                },
                ty: Type::Str,
            }))],
        };

        let prog = TypedProgram {
            fns: vec![f_step, f_slow],
            vars: vec![
                var(0, Type::Vec, false),
                var(1, Type::Vec, false),
                var(2, Type::Num, true),
                var(3, Type::Str, false),
            ],
            stmts: vec![
                TypedStmt::For {
                    var: VarId(2),
                    start: num_expr(0.0),
                    end: num_expr(100.0),
                    body: vec![TypedStmt::IndexAssign {
                        vec: VarId(0),
                        index: vexpr(2, Type::Num),
                        value: TypedExpr {
                            kind: TypedExprKind::Call {
                                func: FnId(0),
                                args: vec![
                                    num_expr(0.5),
                                    idx_expr(1, vexpr(2, Type::Num)),
                                    idx_expr(0, vexpr(2, Type::Num)),
                                ],
                            },
                            ty: Type::Num,
                        },
                    }],
                },
                TypedStmt::Assign {
                    var: VarId(3),
                    value: TypedExpr {
                        kind: TypedExprKind::Call {
                            func: FnId(1),
                            args: vec![TypedExpr {
                                kind: TypedExprKind::Str("hi".into()),
                                ty: Type::Str,
                            }],
                        },
                        ty: Type::Str,
                    },
                },
            ],
        };
        let opt = optimize(prog);
        match &opt.stmts[0] {
            TypedStmt::VecLoop(VecPlan {
                kind: VecLoopKind::Elementwise { stores },
                ..
            }) => {
                assert_eq!(stores.len(), 1);
                assert!(matches!(
                    stores[0].expr,
                    VecExpr::Fma {
                        op: FmaOp::Fmadd,
                        ..
                    }
                ));
            }
            other => panic!("expected Elementwise Fma, got {other:?}"),
        }
        assert!(matches!(
            opt.stmts[1],
            TypedStmt::Assign {
                value: TypedExpr {
                    kind: TypedExprKind::Call {
                        func: FnId(1),
                        ..
                    },
                    ..
                },
                ..
            }
        ));
    }

    #[test]
    fn review_fixes_nested_ret_scalar_mut_param_alias_and_inline_vecloop() {
        let nested_fn = TypedFn {
            params: vec![VarId(0)],
            ret_ty: Some(Type::Num),
            vars: vec![var(0, Type::Num, false)],
            body: vec![
                TypedStmt::If {
                    cond: bin(BinOp::Gt, vexpr(0, Type::Num), num_expr(0.0)),
                    then_body: vec![TypedStmt::If {
                        cond: bin(BinOp::Gt, vexpr(0, Type::Num), num_expr(1.0)),
                        then_body: vec![TypedStmt::Return(Some(num_expr(10.0)))],
                        else_body: vec![],
                    }],
                    else_body: vec![],
                },
                TypedStmt::Return(Some(num_expr(20.0))),
            ],
        };
        let shift_fn = TypedFn {
            params: vec![VarId(0), VarId(1), VarId(2)],
            ret_ty: None,
            vars: vec![
                var(0, Type::Vec, false),
                var(1, Type::Vec, false),
                var(2, Type::Num, false),
                var(3, Type::Num, true),
            ],
            body: vec![
                TypedStmt::For {
                    var: VarId(3),
                    start: num_expr(0.0),
                    end: vexpr(2, Type::Num),
                    body: vec![TypedStmt::IndexAssign {
                        vec: VarId(0),
                        index: bin(BinOp::Add, vexpr(3, Type::Num), num_expr(1.0)),
                        value: idx_expr(1, vexpr(3, Type::Num)),
                    }],
                },
                TypedStmt::Print(num_expr(1.0)),
            ],
        };
        let helper_fn = TypedFn {
            params: vec![VarId(0), VarId(1)],
            ret_ty: None,
            vars: vec![
                var(0, Type::Vec, false),
                var(1, Type::Num, false),
                var(2, Type::Num, true),
            ],
            body: vec![TypedStmt::For {
                var: VarId(2),
                start: num_expr(0.0),
                end: vexpr(1, Type::Num),
                body: vec![TypedStmt::IndexAssign {
                    vec: VarId(0),
                    index: vexpr(2, Type::Num),
                    value: bin(BinOp::Add, idx_expr(0, vexpr(2, Type::Num)), num_expr(1.0)),
                }],
            }],
        };
        let caller_fn = TypedFn {
            params: vec![VarId(0), VarId(1), VarId(2)],
            ret_ty: None,
            vars: vec![
                var(0, Type::Vec, false),
                var(1, Type::Vec, false),
                var(2, Type::Num, false),
            ],
            body: vec![
                TypedStmt::VoidCall {
                    func: FnId(2),
                    args: vec![vexpr(1, Type::Vec), vexpr(2, Type::Num)],
                },
                TypedStmt::Print(num_expr(2.0)),
            ],
        };
        let prog_vars = vec![
            var(0, Type::Vec, false),
            var(1, Type::Num, false),
            var(2, Type::Num, false),
            var(3, Type::Num, true),
            var(4, Type::Num, false),
        ];
        let main_stmts = vec![
            TypedStmt::Assign {
                var: VarId(4),
                value: TypedExpr {
                    kind: TypedExprKind::Call {
                        func: FnId(0),
                        args: vec![num_expr(2.0)],
                    },
                    ty: Type::Num,
                },
            },
            TypedStmt::For {
                var: VarId(3),
                start: num_expr(0.0),
                end: num_expr(4.0),
                body: vec![
                    TypedStmt::Assign {
                        var: VarId(2),
                        value: bin(BinOp::Add, vexpr(1, Type::Num), num_expr(10.0)),
                    },
                    TypedStmt::Assign {
                        var: VarId(1),
                        value: bin(BinOp::Add, vexpr(1, Type::Num), num_expr(1.0)),
                    },
                    TypedStmt::IndexAssign {
                        vec: VarId(0),
                        index: vexpr(3, Type::Num),
                        value: vexpr(2, Type::Num),
                    },
                ],
            },
        ];
        let opt = optimize(TypedProgram {
            fns: vec![nested_fn, shift_fn, helper_fn, caller_fn],
            vars: prog_vars,
            stmts: main_stmts,
        });
        assert!(matches!(
            opt.stmts[0],
            TypedStmt::Assign {
                value: TypedExpr {
                    kind: TypedExprKind::Call { func: FnId(0), .. },
                    ..
                },
                ..
            }
        ));
        assert!(matches!(&opt.stmts[1], TypedStmt::For { body, .. } if body.len() == 3));
        assert!(matches!(opt.fns[1].body[0], TypedStmt::For { .. }));
        match &opt.fns[3].body[0] {
            TypedStmt::VecLoop(plan) => assert_eq!(plan.accesses[0].vec, VarId(1)),
            other => panic!("expected VecLoop for inlined helper in caller_fn, got {other:?}"),
        }
    }

    #[test]
    fn vec32_vectorizes_with_is_f32_and_rejects_mixed_precision() {
        let vars = vec![
            var(0, Type::Vec32, false),
            var(1, Type::Vec32, false),
            var(2, Type::Vec, false),
            var(3, Type::Num, true),
            var(4, Type::Num, false),
        ];
        let stmts = vec![
            TypedStmt::For {
                var: VarId(3),
                start: num_expr(0.0),
                end: num_expr(64.0),
                body: vec![
                    TypedStmt::Let {
                        var: VarId(4),
                        value: TypedExpr {
                            kind: TypedExprKind::Index {
                                target: Box::new(vexpr(1, Type::Vec32)),
                                index: Box::new(vexpr(3, Type::Num)),
                            },
                            ty: Type::Num,
                        },
                    },
                    TypedStmt::IndexAssign {
                        vec: VarId(0),
                        index: vexpr(3, Type::Num),
                        value: bin(BinOp::Add, vexpr(4, Type::Num), num_expr(1.0)),
                    },
                ],
            },
            TypedStmt::For {
                var: VarId(3),
                start: num_expr(0.0),
                end: num_expr(64.0),
                body: vec![TypedStmt::IndexAssign {
                    vec: VarId(0),
                    index: vexpr(3, Type::Num),
                    value: idx_expr(2, vexpr(3, Type::Num)),
                }],
            },
        ];
        let opt = optimize(TypedProgram {
            fns: vec![],
            vars,
            stmts,
        });
        assert!(matches!(opt.stmts[0], TypedStmt::VecLoop(VecPlan { is_f32: true, .. })));
        assert!(matches!(opt.stmts[1], TypedStmt::For { .. }));
    }

    #[test]
    fn fuse_elementwise_to_reduce_with_swap_alias_and_break_guard() {
        // Double-buffer swap + multi-stmt fusion + store-to-load Temp + break never vectorizes
        let vars = vec![
            var(0, Type::Vec, false), // a
            var(1, Type::Vec, false), // b
            var(2, Type::Vec, false), // tmp
            var(3, Type::Num, true),  // i
            var(4, Type::Num, true),  // step
            var(5, Type::Num, false), // acc
            var(6, Type::Num, false), // d
        ];
        let stmts = vec![
            TypedStmt::For {
                var: VarId(4),
                start: num_expr(0.0),
                end: num_expr(3.0),
                body: vec![
                    TypedStmt::For {
                        var: VarId(3),
                        start: num_expr(0.0),
                        end: num_expr(10.0),
                        body: vec![TypedStmt::IndexAssign {
                            vec: VarId(1),
                            index: vexpr(3, Type::Num),
                            value: bin(BinOp::Add, idx_expr(0, vexpr(3, Type::Num)), num_expr(1.0)),
                        }],
                    },
                    TypedStmt::Let { var: VarId(2), value: vexpr(0, Type::Vec) },
                    TypedStmt::Assign { var: VarId(0), value: vexpr(1, Type::Vec) },
                    TypedStmt::Assign { var: VarId(1), value: vexpr(2, Type::Vec) },
                ],
            },
            TypedStmt::For {
                var: VarId(3),
                start: num_expr(0.0),
                end: num_expr(10.0),
                body: vec![
                    TypedStmt::Let {
                        var: VarId(6),
                        value: bin(BinOp::Mul, idx_expr(0, vexpr(3, Type::Num)), num_expr(2.0)),
                    },
                    TypedStmt::IndexAssign {
                        vec: VarId(1),
                        index: vexpr(3, Type::Num),
                        value: vexpr(6, Type::Num),
                    },
                ],
            },
            TypedStmt::For {
                var: VarId(3),
                start: num_expr(0.0),
                end: num_expr(10.0),
                body: vec![TypedStmt::Assign {
                    var: VarId(5),
                    value: bin(BinOp::Add, vexpr(5, Type::Num), idx_expr(1, vexpr(3, Type::Num))),
                }],
            },
            TypedStmt::For {
                var: VarId(3),
                start: num_expr(0.0),
                end: num_expr(10.0),
                body: vec![
                    TypedStmt::IndexAssign {
                        vec: VarId(0),
                        index: vexpr(3, Type::Num),
                        value: num_expr(0.0),
                    },
                    TypedStmt::Break,
                ],
            },
        ];
        let opt = optimize(TypedProgram { fns: vec![], vars, stmts });
        assert!(matches!(
            &opt.stmts[0],
            TypedStmt::For { body, .. } if matches!(body[0], TypedStmt::VecLoop(_))
        ));
        match &opt.stmts[1] {
            TypedStmt::VecLoop(VecPlan {
                temps,
                kind: VecLoopKind::ReduceSum { stores, term, .. },
                ..
            }) => {
                assert_eq!(temps.len(), 1);
                assert_eq!(stores.len(), 1);
                assert!(matches!(term, VecExpr::Temp(0)));
            }
            other => panic!("expected fused ReduceSum, got {other:?}"),
        }
        assert!(matches!(opt.stmts[2], TypedStmt::For { .. }));
    }

    #[test]
    fn v5_prng_impure_and_matmul_into_inlining_and_folding() {
        let rand_call = TypedExpr {
            kind: TypedExprKind::Builtin {
                op: Builtin::Rand,
                args: vec![],
            },
            ty: Type::Num,
        };
        let helper_fn = TypedFn {
            params: vec![VarId(0), VarId(1), VarId(2), VarId(3)],
            vars: vec![
                var(0, Type::Vec32, false),
                var(1, Type::Vec32, false),
                var(2, Type::Vec32, false),
                var(3, Type::Num, false),
            ],
            ret_ty: None,
            body: vec![TypedStmt::MatmulInto {
                c: vexpr(0, Type::Vec32),
                a: vexpr(1, Type::Vec32),
                b: vexpr(2, Type::Vec32),
                m: vexpr(3, Type::Num),
                k: vexpr(3, Type::Num),
                n: vexpr(3, Type::Num),
                beta: bin(BinOp::Mul, num_expr(1.0), num_expr(1.0)),
            }],
        };
        let prog_vars = vec![
            var(0, Type::Num, false),   // r_sub = rand() - rand()
            var(1, Type::Num, false),   // r_mul0 = rand() * 0
            var(2, Type::Vec, false),   // a
            var(3, Type::Num, true),    // i
            var(4, Type::Vec32, false), // c32
            var(5, Type::Vec32, false), // a32
            var(6, Type::Vec32, false), // b32
        ];
        let stmts = vec![
            TypedStmt::Let {
                var: VarId(0),
                value: bin(BinOp::Sub, rand_call.clone(), rand_call.clone()),
            },
            TypedStmt::Let {
                var: VarId(1),
                value: bin(BinOp::Mul, rand_call.clone(), num_expr(0.0)),
            },
            TypedStmt::For {
                var: VarId(3),
                start: num_expr(0.0),
                end: num_expr(8.0),
                body: vec![TypedStmt::IndexAssign {
                    vec: VarId(2),
                    index: vexpr(3, Type::Num),
                    value: rand_call,
                }],
            },
            TypedStmt::VoidCall {
                func: FnId(0),
                args: vec![
                    vexpr(4, Type::Vec32),
                    vexpr(5, Type::Vec32),
                    vexpr(6, Type::Vec32),
                    num_expr(16.0),
                ],
            },
        ];
        let opt = optimize(TypedProgram {
            fns: vec![helper_fn],
            vars: prog_vars,
            stmts,
        });
        assert!(matches!(
            &opt.stmts[0],
            TypedStmt::Let {
                value: TypedExpr {
                    kind: TypedExprKind::Binary { op: BinOp::Sub, .. },
                    ..
                },
                ..
            }
        ));
        assert!(matches!(
            &opt.stmts[1],
            TypedStmt::Let {
                value: TypedExpr {
                    kind: TypedExprKind::Binary { op: BinOp::Mul, .. },
                    ..
                },
                ..
            }
        ));
        assert!(matches!(&opt.stmts[2], TypedStmt::For { .. }));
        match &opt.stmts[3] {
            TypedStmt::MatmulInto { c, a, b, m, beta, .. } => {
                assert!(matches!(c.kind, TypedExprKind::Var(VarId(4))));
                assert!(matches!(a.kind, TypedExprKind::Var(VarId(5))));
                assert!(matches!(b.kind, TypedExprKind::Var(VarId(6))));
                assert!(matches!(m.kind, TypedExprKind::Num(v) if v == 16.0));
                assert!(matches!(beta.kind, TypedExprKind::Num(v) if v == 1.0));
            }
            other => panic!("expected inlined folded MatmulInto, got {other:?}"),
        }
    }
}
