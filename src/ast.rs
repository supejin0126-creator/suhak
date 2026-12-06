//! Shared AST, TypedIR, AVX2/CUDA vectorization plan, and IR dumper for `suhak`.

use std::fmt::Write;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Matmul32Mode {
    #[default]
    Tf32Wmma,
    Fp16Wmma,
    StrictFp32,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct CompileOptions {
    pub trace_tier: bool,
    pub matmul32_mode: Matmul32Mode,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Span {
    pub line: u32,
    pub col: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Type {
    Num,
    Vec,
    Vec32,
    Str,
}

impl Type {
    pub fn is_vec(self) -> bool {
        matches!(self, Self::Vec | Self::Vec32)
    }

    pub fn is_managed(self) -> bool {
        matches!(self, Self::Vec | Self::Vec32 | Self::Str)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UnOp {
    Neg,
    Not,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BinOp {
    Add,
    Sub,
    Mul,
    Div,
    Mod,
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
    And,
    Or,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Builtin {
    Vec,
    Vec32,
    Sqrt,
    Abs,
    Min,
    Max,
    Sin,
    Cos,
    Exp,
    Log,
    Pow,
    Tanh,
    Floor,
    Fma,
    Dot,
    Sum,
    Matmul,
    Matmul32,
    MatmulInto,
    Transpose,
    Argmax,
    Rand,
    Randn,
    Rand32,
    Randn32,
    Len,
    Clock,
    Print,
}

impl Builtin {
    pub fn from_name(name: &str) -> Option<Self> {
        match name {
            "vec" => Some(Self::Vec),
            "vec32" => Some(Self::Vec32),
            "sqrt" => Some(Self::Sqrt),
            "abs" => Some(Self::Abs),
            "min" => Some(Self::Min),
            "max" => Some(Self::Max),
            "sin" => Some(Self::Sin),
            "cos" => Some(Self::Cos),
            "exp" => Some(Self::Exp),
            "log" => Some(Self::Log),
            "pow" => Some(Self::Pow),
            "tanh" => Some(Self::Tanh),
            "floor" => Some(Self::Floor),
            "fma" => Some(Self::Fma),
            "dot" => Some(Self::Dot),
            "sum" => Some(Self::Sum),
            "matmul" => Some(Self::Matmul),
            "matmul32" => Some(Self::Matmul32),
            "matmul_into" => Some(Self::MatmulInto),
            "transpose" => Some(Self::Transpose),
            "argmax" => Some(Self::Argmax),
            "rand" => Some(Self::Rand),
            "randn" => Some(Self::Randn),
            "rand32" => Some(Self::Rand32),
            "randn32" => Some(Self::Randn32),
            "len" => Some(Self::Len),
            "clock" => Some(Self::Clock),
            "print" => Some(Self::Print),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FmaOp {
    Fmadd, // a * b + c
    Fmsub, // a * b - c
}

// --- Surface AST (parser -> sema) ---

#[derive(Debug, Clone)]
pub struct FnDef {
    pub name: String,
    pub params: Vec<String>,
    pub body: Vec<Stmt>,
    pub span: Span,
}

#[derive(Debug, Clone)]
pub struct Program {
    pub fns: Vec<FnDef>,
    pub stmts: Vec<Stmt>,
}

#[derive(Debug, Clone)]
pub enum Stmt {
    Let {
        name: String,
        value: Expr,
    },
    Assign {
        name: String,
        value: Expr,
        span: Span,
    },
    IndexAssign {
        target: String,
        index: Expr,
        value: Expr,
        span: Span,
    },
    For {
        var: String,
        start: Expr,
        end: Expr,
        body: Vec<Stmt>,
    },
    While {
        cond: Expr,
        body: Vec<Stmt>,
    },
    If {
        cond: Expr,
        then_body: Vec<Stmt>,
        else_body: Vec<Stmt>,
    },
    Break {
        span: Span,
    },
    Continue {
        span: Span,
    },
    Return {
        value: Option<Expr>,
        span: Span,
    },
    Expr {
        expr: Expr,
        span: Span,
    },
}

#[derive(Debug, Clone)]
pub struct Expr {
    pub kind: ExprKind,
    pub span: Span,
}

#[derive(Debug, Clone)]
pub enum ExprKind {
    Num(f64),
    Str(String),
    Var(String),
    Index {
        target: Box<Expr>,
        index: Box<Expr>,
    },
    Unary {
        op: UnOp,
        expr: Box<Expr>,
    },
    Binary {
        op: BinOp,
        lhs: Box<Expr>,
        rhs: Box<Expr>,
    },
    Call {
        name: String,
        args: Vec<Expr>,
    },
}

// --- TypedIR (sema -> opt -> codegen) ---

/// Dense variable identifier indexing into `vars` of the enclosing function or main program.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct VarId(pub u32);

/// Variable metadata (`VarId(i)` indexes `vars` and its 8-byte stack slot).
#[derive(Debug, Clone)]
pub struct VarInfo {
    pub id: VarId,
    pub ty: Type,
    pub is_loop_var: bool,
}

/// Dense function identifier indexing into `TypedProgram::fns`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct FnId(pub u32);

#[derive(Debug, Clone)]
pub struct TypedFn {
    pub params: Vec<VarId>,
    pub vars: Vec<VarInfo>,
    pub ret_ty: Option<Type>,
    pub body: Vec<TypedStmt>,
}

#[derive(Debug, Clone)]
pub struct TypedProgram {
    pub fns: Vec<TypedFn>,
    pub vars: Vec<VarInfo>,
    pub stmts: Vec<TypedStmt>,
}

#[derive(Debug, Clone)]
pub enum TypedStmt {
    /// Lexical declaration scoped to its enclosing block (released on block exit if managed).
    Let {
        var: VarId,
        value: TypedExpr,
    },
    /// Reassignment to an already-declared variable (releases old value after evaluating RHS).
    Assign {
        var: VarId,
        value: TypedExpr,
    },
    IndexAssign {
        vec: VarId,
        index: TypedExpr,
        value: TypedExpr,
    },
    For {
        var: VarId,
        start: TypedExpr,
        end: TypedExpr,
        body: Vec<TypedStmt>,
    },
    While {
        cond: TypedExpr,
        body: Vec<TypedStmt>,
    },
    If {
        cond: TypedExpr,
        then_body: Vec<TypedStmt>,
        else_body: Vec<TypedStmt>,
    },
    Break,
    Continue,
    Return(Option<TypedExpr>),
    VoidCall {
        func: FnId,
        args: Vec<TypedExpr>,
    },
    Print(TypedExpr),
    Expr(TypedExpr),
    /// In-place `C = A * B + beta * C` (`C, A, B` all `Vec` or all `Vec32`).
    MatmulInto {
        c: TypedExpr,
        a: TypedExpr,
        b: TypedExpr,
        m: TypedExpr,
        k: TypedExpr,
        n: TypedExpr,
        beta: TypedExpr,
    },
    /// Auto-vectorized (optionally fused) `for i in start..end` pure-math loop produced by `opt`.
    VecLoop(VecPlan),
}

#[derive(Debug, Clone)]
pub struct TypedExpr {
    pub kind: TypedExprKind,
    pub ty: Type,
}

#[derive(Debug, Clone)]
pub enum TypedExprKind {
    Num(f64),
    Str(String),
    Var(VarId),
    Index {
        target: Box<TypedExpr>,
        index: Box<TypedExpr>,
    },
    Unary {
        op: UnOp,
        expr: Box<TypedExpr>,
    },
    Binary {
        op: BinOp,
        lhs: Box<TypedExpr>,
        rhs: Box<TypedExpr>,
    },
    /// Builtin calls (`fma` is lowered to `TypedExprKind::Fma`, `print` to `TypedStmt::Print`).
    Builtin {
        op: Builtin,
        args: Vec<TypedExpr>,
    },
    Fma {
        op: FmaOp,
        a: Box<TypedExpr>,
        b: Box<TypedExpr>,
        c: Box<TypedExpr>,
    },
    Call {
        func: FnId,
        args: Vec<TypedExpr>,
    },
}

/// Vector access `vec[base + i]` inside a `VecPlan` (effective start index = `start + base`).
#[derive(Debug, Clone)]
pub struct VecAccess {
    pub vec: VarId,
    pub base: Option<TypedExpr>,
}

/// Elementwise write target inside a `VecPlan`: `accesses[access][i] = expr`.
#[derive(Debug, Clone)]
pub struct VecStore {
    pub access: usize,
    pub expr: VecExpr,
}

/// Vectorized execution plan for pure-math `for i in start..end` loops (single or fused).
/// `accesses` lists unique `(vec, base)` accesses.
/// `scalars` lists pure loop-invariant `Num` expressions evaluated once after `end > start` check.
/// `temps` is a strict DAG (`Temp(j)` inside `temps[k]` requires `j < k`) computed once per lane.
/// `is_f32` is true when all `accesses` are `Type::Vec32`, false when all are `Type::Vec`.
#[derive(Debug, Clone)]
pub struct VecPlan {
    pub start: TypedExpr,
    pub end: TypedExpr,
    pub accesses: Vec<VecAccess>,
    pub scalars: Vec<TypedExpr>,
    pub temps: Vec<VecExpr>,
    pub kind: VecLoopKind,
    pub is_f32: bool,
}

#[derive(Debug, Clone)]
pub enum VecLoopKind {
    /// One or more elementwise writes `accesses[s.access][i] = s.expr`.
    Elementwise { stores: Vec<VecStore> },
    /// Zero or more elementwise writes plus scalar sum reduction `acc = acc + term`.
    ReduceSum {
        stores: Vec<VecStore>,
        acc: VarId,
        term: VecExpr,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VecBuiltin {
    Sqrt,
    Abs,
    Min,
    Max,
    Sin,
    Cos,
    Exp,
    Log,
    Pow,
    Tanh,
    Floor,
}

#[derive(Debug, Clone)]
pub enum VecExpr {
    Const(f64),
    /// Element `accesses[idx]` at loop step `i`.
    VecElem(usize),
    /// Broadcast of `plan.scalars[idx]`.
    Scalar(usize),
    /// Intermediate `plan.temps[idx]` computed once in register at loop step `i`.
    Temp(usize),
    Unary {
        op: UnOp, // Neg only in VecPlan
        expr: Box<VecExpr>,
    },
    Binary {
        op: BinOp, // Add, Sub, Mul, Div, Mod
        lhs: Box<VecExpr>,
        rhs: Box<VecExpr>,
    },
    Builtin {
        op: VecBuiltin,
        args: Vec<VecExpr>,
    },
    Fma {
        op: FmaOp,
        a: Box<VecExpr>,
        b: Box<VecExpr>,
        c: Box<VecExpr>,
    },
}

// --- Human-readable IR dump (`--dump-ir`) ---

pub fn dump_ir(prog: &TypedProgram) -> String {
    let mut out = String::new();
    for (i, f) in prog.fns.iter().enumerate() {
        let params: Vec<String> = f
            .params
            .iter()
            .map(|p| format!("v{}:{:?}", p.0, f.vars[p.0 as usize].ty))
            .collect();
        let ret = match f.ret_ty {
            Some(t) => format!("{t:?}"),
            None => "Void".into(),
        };
        let _ = writeln!(out, "fn f{i}({}) -> {ret} {{", params.join(", "));
        fmt_stmts(&mut out, &f.body, 1);
        let _ = writeln!(out, "}}");
    }
    let _ = writeln!(out, "fn main() {{");
    fmt_stmts(&mut out, &prog.stmts, 1);
    let _ = writeln!(out, "}}");
    out
}

fn fmt_stmts(out: &mut String, stmts: &[TypedStmt], indent: usize) {
    let pad = "  ".repeat(indent);
    for s in stmts {
        match s {
            TypedStmt::Let { var, value } => {
                let _ = writeln!(out, "{pad}let v{}:{:?} = {}", var.0, value.ty, fmt_expr(value));
            }
            TypedStmt::Assign { var, value } => {
                let _ = writeln!(out, "{pad}v{} = {}", var.0, fmt_expr(value));
            }
            TypedStmt::IndexAssign { vec, index, value } => {
                let _ = writeln!(
                    out,
                    "{pad}v{}[{}] = {}",
                    vec.0,
                    fmt_expr(index),
                    fmt_expr(value)
                );
            }
            TypedStmt::For {
                var,
                start,
                end,
                body,
            } => {
                let _ = writeln!(
                    out,
                    "{pad}for v{} in {}..{} {{",
                    var.0,
                    fmt_expr(start),
                    fmt_expr(end)
                );
                fmt_stmts(out, body, indent + 1);
                let _ = writeln!(out, "{pad}}}");
            }
            TypedStmt::While { cond, body } => {
                let _ = writeln!(out, "{pad}while {} {{", fmt_expr(cond));
                fmt_stmts(out, body, indent + 1);
                let _ = writeln!(out, "{pad}}}");
            }
            TypedStmt::If {
                cond,
                then_body,
                else_body,
            } => {
                let _ = writeln!(out, "{pad}if {} {{", fmt_expr(cond));
                fmt_stmts(out, then_body, indent + 1);
                if else_body.is_empty() {
                    let _ = writeln!(out, "{pad}}}");
                } else {
                    let _ = writeln!(out, "{pad}}} else {{");
                    fmt_stmts(out, else_body, indent + 1);
                    let _ = writeln!(out, "{pad}}}");
                }
            }
            TypedStmt::Break => {
                let _ = writeln!(out, "{pad}break");
            }
            TypedStmt::Continue => {
                let _ = writeln!(out, "{pad}continue");
            }
            TypedStmt::Return(Some(e)) => {
                let _ = writeln!(out, "{pad}return {}", fmt_expr(e));
            }
            TypedStmt::Return(None) => {
                let _ = writeln!(out, "{pad}return");
            }
            TypedStmt::VoidCall { func, args } => {
                let a: Vec<String> = args.iter().map(fmt_expr).collect();
                let _ = writeln!(out, "{pad}f{}({})", func.0, a.join(", "));
            }
            TypedStmt::Print(e) => {
                let _ = writeln!(out, "{pad}print({})", fmt_expr(e));
            }
            TypedStmt::Expr(e) => {
                let _ = writeln!(out, "{pad}{}", fmt_expr(e));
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
                let _ = writeln!(
                    out,
                    "{pad}matmul_into({}, {}, {}, {}, {}, {}, {})",
                    fmt_expr(c),
                    fmt_expr(a),
                    fmt_expr(b),
                    fmt_expr(m),
                    fmt_expr(k),
                    fmt_expr(n),
                    fmt_expr(beta)
                );
            }
            TypedStmt::VecLoop(plan) => {
                let prec = if plan.is_f32 { "f32" } else { "f64" };
                let accs: Vec<String> = plan
                    .accesses
                    .iter()
                    .enumerate()
                    .map(|(i, a)| match &a.base {
                        Some(b) => format!("a{i}=v{}[{}+i]", a.vec.0, fmt_expr(b)),
                        None => format!("a{i}=v{}[i]", a.vec.0),
                    })
                    .collect();
                let scs: Vec<String> = plan
                    .scalars
                    .iter()
                    .enumerate()
                    .map(|(i, e)| format!("s{i}={}", fmt_expr(e)))
                    .collect();
                let tmps: Vec<String> = plan
                    .temps
                    .iter()
                    .enumerate()
                    .map(|(i, e)| format!("t{i}={}", fmt_vexpr(e)))
                    .collect();
                let fmt_stores = |stores: &[VecStore]| -> String {
                    stores
                        .iter()
                        .map(|st| format!("a{} = {}", st.access, fmt_vexpr(&st.expr)))
                        .collect::<Vec<_>>()
                        .join("; ")
                };
                let body = match &plan.kind {
                    VecLoopKind::Elementwise { stores } => {
                        format!("Elementwise({})", fmt_stores(stores))
                    }
                    VecLoopKind::ReduceSum { stores, acc, term } => {
                        if stores.is_empty() {
                            format!("ReduceSum(v{} += {})", acc.0, fmt_vexpr(term))
                        } else {
                            format!(
                                "FusedReduce({}; v{} += {})",
                                fmt_stores(stores),
                                acc.0,
                                fmt_vexpr(term)
                            )
                        }
                    }
                };
                let _ = writeln!(
                    out,
                    "{pad}VecPlan<{prec}>({}..{}, vecs=[{}], scalars=[{}], temps=[{}]) {{ {body} }}",
                    fmt_expr(&plan.start),
                    fmt_expr(&plan.end),
                    accs.join(", "),
                    scs.join(", "),
                    tmps.join(", "),
                );
            }
        }
    }
}

fn fmt_expr(e: &TypedExpr) -> String {
    match &e.kind {
        TypedExprKind::Num(v) => format!("{v}"),
        TypedExprKind::Str(s) => format!("{s:?}"),
        TypedExprKind::Var(id) => format!("v{}", id.0),
        TypedExprKind::Index { target, index } => {
            format!("{}[{}]", fmt_expr(target), fmt_expr(index))
        }
        TypedExprKind::Unary { op: UnOp::Neg, expr } => format!("(-{})", fmt_expr(expr)),
        TypedExprKind::Unary { op: UnOp::Not, expr } => format!("(!{})", fmt_expr(expr)),
        TypedExprKind::Binary { op, lhs, rhs } => {
            format!("({} {op:?} {})", fmt_expr(lhs), fmt_expr(rhs))
        }
        TypedExprKind::Builtin { op, args } => {
            let a: Vec<String> = args.iter().map(fmt_expr).collect();
            format!("{op:?}({})", a.join(", "))
        }
        TypedExprKind::Fma { op, a, b, c } => {
            format!("{op:?}({}, {}, {})", fmt_expr(a), fmt_expr(b), fmt_expr(c))
        }
        TypedExprKind::Call { func, args } => {
            let a: Vec<String> = args.iter().map(fmt_expr).collect();
            format!("f{}({})", func.0, a.join(", "))
        }
    }
}

fn fmt_vexpr(e: &VecExpr) -> String {
    match e {
        VecExpr::Const(v) => format!("{v}"),
        VecExpr::VecElem(i) => format!("a{i}"),
        VecExpr::Scalar(i) => format!("s{i}"),
        VecExpr::Temp(i) => format!("t{i}"),
        VecExpr::Unary { op: UnOp::Neg, expr } => format!("(-{})", fmt_vexpr(expr)),
        VecExpr::Unary { op: UnOp::Not, expr } => format!("(!{})", fmt_vexpr(expr)),
        VecExpr::Binary { op, lhs, rhs } => {
            format!("({} {op:?} {})", fmt_vexpr(lhs), fmt_vexpr(rhs))
        }
        VecExpr::Builtin { op, args } => {
            let a: Vec<String> = args.iter().map(fmt_vexpr).collect();
            format!("{op:?}({})", a.join(", "))
        }
        VecExpr::Fma { op, a, b, c } => {
            format!("{op:?}({}, {}, {})", fmt_vexpr(a), fmt_vexpr(b), fmt_vexpr(c))
        }
    }
}
