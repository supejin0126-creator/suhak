use crate::ast::{BinOp, Expr, ExprKind, FnDef, Program, Span, Stmt, UnOp};
use crate::lexer::{self, Token, TokenKind};

pub fn parse(src: &str) -> Result<Program, String> {
    let tokens = lexer::tokenize(src)?;
    let mut parser = Parser {
        tokens,
        pos: 0,
        prev_line: 1,
    };
    let mut fns = Vec::new();
    let mut stmts = Vec::new();
    while !matches!(parser.peek_kind(), TokenKind::Eof) {
        while matches!(parser.peek_kind(), TokenKind::Semi) {
            parser.bump();
        }
        if matches!(parser.peek_kind(), TokenKind::Eof) {
            break;
        }
        if matches!(parser.peek_kind(), TokenKind::Fn) {
            fns.push(parser.parse_fn()?);
        } else {
            stmts.push(parser.parse_stmt()?);
        }
    }
    Ok(Program { fns, stmts })
}

struct Parser {
    tokens: Vec<Token>,
    pos: usize,
    prev_line: u32,
}

impl Parser {
    fn peek(&self) -> &Token {
        &self.tokens[self.pos]
    }

    fn peek_kind(&self) -> &TokenKind {
        &self.tokens[self.pos].kind
    }

    fn bump(&mut self) -> Token {
        let tok = self.tokens[self.pos].clone();
        self.prev_line = tok.span.line;
        if self.pos + 1 < self.tokens.len() {
            self.pos += 1;
        }
        tok
    }

    fn err(&self, span: Span, msg: &str) -> String {
        format!("{}:{}: {}", span.line, span.col, msg)
    }

    fn expect(&mut self, expected: TokenKind, label: &str) -> Result<Token, String> {
        if *self.peek_kind() == expected {
            Ok(self.bump())
        } else {
            let tok = self.peek();
            Err(self.err(tok.span, &format!("expected {label}")))
        }
    }

    fn expect_ident(&mut self, label: &str) -> Result<(String, Span), String> {
        let tok = self.peek().clone();
        if let TokenKind::Ident(name) = tok.kind {
            self.bump();
            Ok((name, tok.span))
        } else {
            Err(self.err(tok.span, &format!("expected {label}")))
        }
    }

    fn expect_stmt_end(&mut self) -> Result<(), String> {
        match self.peek_kind() {
            TokenKind::Semi => {
                self.bump();
                Ok(())
            }
            TokenKind::Eof | TokenKind::RBrace => Ok(()),
            _ if self.peek().span.line > self.prev_line => Ok(()),
            _ => {
                let tok = self.peek();
                Err(self.err(tok.span, "expected newline or ';' after statement"))
            }
        }
    }

    fn parse_fn(&mut self) -> Result<FnDef, String> {
        let tok = self.expect(TokenKind::Fn, "'fn'")?;
        let (name, _) = self.expect_ident("function name")?;
        let params = self.parse_paren_list(|p| Ok(p.expect_ident("parameter name")?.0))?;
        let body = self.parse_block()?;
        Ok(FnDef {
            name,
            params,
            body,
            span: tok.span,
        })
    }

    fn parse_paren_list<T>(
        &mut self,
        mut item: impl FnMut(&mut Self) -> Result<T, String>,
    ) -> Result<Vec<T>, String> {
        self.expect(TokenKind::LParen, "'('")?;
        let mut items = Vec::new();
        if !matches!(self.peek_kind(), TokenKind::RParen) {
            loop {
                items.push(item(self)?);
                if matches!(self.peek_kind(), TokenKind::Comma) {
                    self.bump();
                    if matches!(self.peek_kind(), TokenKind::RParen) {
                        break;
                    }
                } else {
                    break;
                }
            }
        }
        self.expect(TokenKind::RParen, "')'")?;
        Ok(items)
    }

    fn parse_stmt(&mut self) -> Result<Stmt, String> {
        let tok = self.peek().clone();
        match tok.kind {
            TokenKind::Fn => Err(self.err(tok.span, "functions can only be defined at top level")),
            TokenKind::Return => {
                self.bump();
                let at_end = matches!(
                    self.peek_kind(),
                    TokenKind::Semi | TokenKind::RBrace | TokenKind::Eof
                ) || self.peek().span.line > self.prev_line;
                let value = if at_end {
                    self.expect_stmt_end()?;
                    None
                } else {
                    let expr = self.parse_expr()?;
                    self.expect_stmt_end()?;
                    Some(expr)
                };
                Ok(Stmt::Return {
                    value,
                    span: tok.span,
                })
            }
            TokenKind::Let => {
                self.bump();
                let (name, _) = self.expect_ident("variable name")?;
                self.expect(TokenKind::Eq, "'='")?;
                let value = self.parse_expr()?;
                self.expect_stmt_end()?;
                Ok(Stmt::Let { name, value })
            }
            TokenKind::For => {
                self.bump();
                let (var, _) = self.expect_ident("loop variable")?;
                self.expect(TokenKind::In, "'in'")?;
                let start = self.parse_expr()?;
                self.expect(TokenKind::DotDot, "'..'")?;
                let end = self.parse_expr()?;
                let body = self.parse_block()?;
                Ok(Stmt::For {
                    var,
                    start,
                    end,
                    body,
                })
            }
            TokenKind::While => {
                self.bump();
                let cond = self.parse_expr()?;
                let body = self.parse_block()?;
                Ok(Stmt::While { cond, body })
            }
            TokenKind::If => self.parse_if(),
            TokenKind::Else => Err(self.err(tok.span, "unexpected 'else'")),
            TokenKind::Break => {
                self.bump();
                self.expect_stmt_end()?;
                Ok(Stmt::Break { span: tok.span })
            }
            TokenKind::Continue => {
                self.bump();
                self.expect_stmt_end()?;
                Ok(Stmt::Continue { span: tok.span })
            }
            _ => {
                let lhs = self.parse_expr()?;
                if matches!(self.peek_kind(), TokenKind::Eq) {
                    let eq = self.bump();
                    let value = self.parse_expr()?;
                    self.expect_stmt_end()?;
                    match lhs.kind {
                        ExprKind::Var(name) => Ok(Stmt::Assign {
                            name,
                            value,
                            span: lhs.span,
                        }),
                        ExprKind::Index { target, index } => match target.kind {
                            ExprKind::Var(target) => Ok(Stmt::IndexAssign {
                                target,
                                index: *index,
                                value,
                                span: lhs.span,
                            }),
                            _ => Err(self.err(eq.span, "invalid indexed assignment target")),
                        },
                        _ => Err(self.err(eq.span, "invalid assignment target")),
                    }
                } else {
                    self.expect_stmt_end()?;
                    Ok(Stmt::Expr {
                        span: lhs.span,
                        expr: lhs,
                    })
                }
            }
        }
    }

    fn parse_if(&mut self) -> Result<Stmt, String> {
        self.expect(TokenKind::If, "'if'")?;
        let cond = self.parse_expr()?;
        let then_body = self.parse_block()?;
        let else_body = if matches!(self.peek_kind(), TokenKind::Else) {
            self.bump();
            if matches!(self.peek_kind(), TokenKind::If) {
                vec![self.parse_if()?]
            } else {
                self.parse_block()?
            }
        } else {
            Vec::new()
        };
        Ok(Stmt::If {
            cond,
            then_body,
            else_body,
        })
    }

    fn parse_block(&mut self) -> Result<Vec<Stmt>, String> {
        self.expect(TokenKind::LBrace, "'{'")?;
        let mut stmts = Vec::new();
        while !matches!(self.peek_kind(), TokenKind::RBrace | TokenKind::Eof) {
            while matches!(self.peek_kind(), TokenKind::Semi) {
                self.bump();
            }
            if matches!(self.peek_kind(), TokenKind::RBrace | TokenKind::Eof) {
                break;
            }
            stmts.push(self.parse_stmt()?);
        }
        self.expect(TokenKind::RBrace, "'}'")?;
        Ok(stmts)
    }

    fn parse_expr(&mut self) -> Result<Expr, String> {
        self.parse_or()
    }

    fn parse_binop(
        &mut self,
        next: fn(&mut Self) -> Result<Expr, String>,
        match_op: fn(&TokenKind) -> Option<BinOp>,
    ) -> Result<Expr, String> {
        let mut lhs = next(self)?;
        while let Some(op) = match_op(self.peek_kind()) {
            self.bump();
            let rhs = next(self)?;
            let span = lhs.span;
            lhs = Expr {
                kind: ExprKind::Binary {
                    op,
                    lhs: Box::new(lhs),
                    rhs: Box::new(rhs),
                },
                span,
            };
        }
        Ok(lhs)
    }

    fn parse_or(&mut self) -> Result<Expr, String> {
        self.parse_binop(Self::parse_and, |k| match k {
            TokenKind::OrOr => Some(BinOp::Or),
            _ => None,
        })
    }

    fn parse_and(&mut self) -> Result<Expr, String> {
        self.parse_binop(Self::parse_eq, |k| match k {
            TokenKind::AndAnd => Some(BinOp::And),
            _ => None,
        })
    }

    fn parse_eq(&mut self) -> Result<Expr, String> {
        self.parse_binop(Self::parse_cmp, |k| match k {
            TokenKind::EqEq => Some(BinOp::Eq),
            TokenKind::BangEq => Some(BinOp::Ne),
            _ => None,
        })
    }

    fn parse_cmp(&mut self) -> Result<Expr, String> {
        self.parse_binop(Self::parse_add, |k| match k {
            TokenKind::Lt => Some(BinOp::Lt),
            TokenKind::LtEq => Some(BinOp::Le),
            TokenKind::Gt => Some(BinOp::Gt),
            TokenKind::GtEq => Some(BinOp::Ge),
            _ => None,
        })
    }

    fn parse_add(&mut self) -> Result<Expr, String> {
        self.parse_binop(Self::parse_mul, |k| match k {
            TokenKind::Plus => Some(BinOp::Add),
            TokenKind::Minus => Some(BinOp::Sub),
            _ => None,
        })
    }

    fn parse_mul(&mut self) -> Result<Expr, String> {
        self.parse_binop(Self::parse_unary, |k| match k {
            TokenKind::Star => Some(BinOp::Mul),
            TokenKind::Slash => Some(BinOp::Div),
            TokenKind::Percent => Some(BinOp::Mod),
            _ => None,
        })
    }

    fn parse_unary(&mut self) -> Result<Expr, String> {
        let op = match self.peek_kind() {
            TokenKind::Minus => Some(UnOp::Neg),
            TokenKind::Bang => Some(UnOp::Not),
            _ => None,
        };
        if let Some(op) = op {
            let tok = self.bump();
            let expr = self.parse_unary()?;
            return Ok(Expr {
                kind: ExprKind::Unary {
                    op,
                    expr: Box::new(expr),
                },
                span: tok.span,
            });
        }
        self.parse_postfix()
    }

    fn parse_postfix(&mut self) -> Result<Expr, String> {
        let mut expr = self.parse_primary()?;
        while matches!(self.peek_kind(), TokenKind::LBracket) {
            self.bump();
            let index = self.parse_expr()?;
            self.expect(TokenKind::RBracket, "']'")?;
            let span = expr.span;
            expr = Expr {
                kind: ExprKind::Index {
                    target: Box::new(expr),
                    index: Box::new(index),
                },
                span,
            };
        }
        Ok(expr)
    }

    fn parse_primary(&mut self) -> Result<Expr, String> {
        let tok = self.peek().clone();
        match tok.kind {
            TokenKind::Num(v) => {
                self.bump();
                Ok(Expr {
                    kind: ExprKind::Num(v),
                    span: tok.span,
                })
            }
            TokenKind::Str(s) => {
                self.bump();
                Ok(Expr {
                    kind: ExprKind::Str(s),
                    span: tok.span,
                })
            }
            TokenKind::Ident(name) => {
                self.bump();
                if matches!(self.peek_kind(), TokenKind::LParen) {
                    let args = self.parse_paren_list(Self::parse_expr)?;
                    Ok(Expr {
                        kind: ExprKind::Call { name, args },
                        span: tok.span,
                    })
                } else {
                    Ok(Expr {
                        kind: ExprKind::Var(name),
                        span: tok.span,
                    })
                }
            }
            TokenKind::LParen => {
                self.bump();
                let expr = self.parse_expr()?;
                self.expect(TokenKind::RParen, "')'")?;
                Ok(expr)
            }
            _ => Err(self.err(tok.span, "expected expression")),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn precedence_and_unary() {
        let p = parse("let x = -a[0] + 2 * 3 < 10 == 1").unwrap();
        assert_eq!(p.stmts.len(), 1);
        let Stmt::Let { value, .. } = &p.stmts[0] else {
            panic!("expected let");
        };
        let ExprKind::Binary { op: BinOp::Eq, lhs, .. } = &value.kind else {
            panic!("expected ==");
        };
        let ExprKind::Binary { op: BinOp::Lt, lhs, .. } = &lhs.kind else {
            panic!("expected <");
        };
        let ExprKind::Binary { op: BinOp::Add, lhs, rhs } = &lhs.kind else {
            panic!("expected +");
        };
        assert!(matches!(lhs.kind, ExprKind::Unary { op: UnOp::Neg, .. }));
        assert!(matches!(rhs.kind, ExprKind::Binary { op: BinOp::Mul, .. }));
    }

    #[test]
    fn error_reports_line_col() {
        let err = parse("let x = 1 let y = 2").unwrap_err();
        assert!(err.starts_with("1:11:"), "got {err}");
    }

    #[test]
    fn fn_and_bare_return() {
        let p = parse("fn f(a, b) {\n  if a < 0 { return }\n  return\n  let z = 1\n}\nlet x = f(1, 2)\n").unwrap();
        assert_eq!(p.fns.len(), 1);
        assert_eq!(p.fns[0].params, vec!["a", "b"]);
        assert!(matches!(p.fns[0].body[1], Stmt::Return { value: None, .. }));
        assert_eq!(p.stmts.len(), 1);
        assert!(parse("if 1 { fn inner() {} }").is_err());
    }

    #[test]
    fn v4_precedence_and_loop_ctrl() {
        // unary (!, -) > % > + > == > && > ||
        let p = parse("let x = !a % 2 + 1 == 0 && b || c\nwhile x { if b { break } else { continue } }\n").unwrap();
        let Stmt::Let { value, .. } = &p.stmts[0] else { panic!() };
        let ExprKind::Binary { op: BinOp::Or, lhs, .. } = &value.kind else { panic!() };
        let ExprKind::Binary { op: BinOp::And, lhs, .. } = &lhs.kind else { panic!() };
        let ExprKind::Binary { op: BinOp::Eq, lhs, .. } = &lhs.kind else { panic!() };
        let ExprKind::Binary { op: BinOp::Add, lhs, .. } = &lhs.kind else { panic!() };
        let ExprKind::Binary { op: BinOp::Mod, lhs, .. } = &lhs.kind else { panic!() };
        assert!(matches!(lhs.kind, ExprKind::Unary { op: UnOp::Not, .. }));
        assert!(matches!(p.stmts[1], Stmt::While { .. }));
    }
}
