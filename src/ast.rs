//! Shared AST, TypedIR, and AVX2/CUDA vectorization plan for `suhak`.

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Span {
    pub line: u32,
    pub col: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Type {
    Num,
    Vec,
    Str,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UnOp {
    Neg,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BinOp {
    Add,
    Sub,
    Mul,
    Div,
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Builtin {
    Vec,
    Sqrt,
    Abs,
    Min,
    Max,
    Sin,
    Cos,
    Exp,
    Log,
    Fma,
    Dot,
    Sum,
    Matmul,
    Len,
    Clock,
    Print,
}

impl Builtin {
    pub fn from_name(name: &str) -> Option<Self> {
        match name {
            "vec" => Some(Self::Vec),
            "sqrt" => Some(Self::Sqrt),
            "abs" => Some(Self::Abs),
            "min" => Some(Self::Min),
            "max" => Some(Self::Max),
            "sin" => Some(Self::Sin),
            "cos" => Some(Self::Cos),
            "exp" => Some(Self::Exp),
            "log" => Some(Self::Log),
            "fma" => Some(Self::Fma),
            "dot" => Some(Self::Dot),
            "sum" => Some(Self::Sum),
            "matmul" => Some(Self::Matmul),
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
    Return(Option<TypedExpr>),
    VoidCall {
        func: FnId,
        args: Vec<TypedExpr>,
    },
    Print(TypedExpr),
    Expr(TypedExpr),
    /// Auto-vectorized `for i in start..end` pure-math loop produced by `opt`.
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

/// Vectorized execution plan for pure-math `for i in start..end` loops.
/// `accesses` lists unique `(vec, base)` accesses (for `Elementwise`, `accesses[0]` is `dst`).
/// `scalars` lists pure loop-invariant `Num` expressions evaluated once after `end > start` check.
#[derive(Debug, Clone)]
pub struct VecPlan {
    pub start: TypedExpr,
    pub end: TypedExpr,
    pub accesses: Vec<VecAccess>,
    pub scalars: Vec<TypedExpr>,
    pub kind: VecLoopKind,
}

#[derive(Debug, Clone)]
pub enum VecLoopKind {
    /// `accesses[0]` written with `expr`
    Elementwise { expr: VecExpr },
    /// `acc = acc + term`
    ReduceSum { acc: VarId, term: VecExpr },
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
}

#[derive(Debug, Clone)]
pub enum VecExpr {
    Const(f64),
    /// Element `accesses[idx]` at loop step `i`.
    VecElem(usize),
    /// Broadcast of `plan.scalars[idx]`.
    Scalar(usize),
    Unary {
        op: UnOp,
        expr: Box<VecExpr>,
    },
    Binary {
        op: BinOp, // Add, Sub, Mul, Div only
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
