use crate::ast::Span;

#[derive(Debug, Clone, PartialEq)]
pub enum TokenKind {
    Num(f64),
    Str(String),
    Ident(String),
    Let,
    Fn,
    Return,
    For,
    In,
    While,
    If,
    Else,
    Break,
    Continue,
    LParen,
    RParen,
    LBrace,
    RBrace,
    LBracket,
    RBracket,
    Comma,
    Semi,
    DotDot,
    Plus,
    Minus,
    Star,
    Slash,
    Percent,
    Bang,
    Eq,
    EqEq,
    BangEq,
    Lt,
    LtEq,
    Gt,
    GtEq,
    AndAnd,
    OrOr,
    Error,
    Eof,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Token {
    pub kind: TokenKind,
    pub span: Span,
}

#[cfg(test)]
pub fn tokenize(src: &str) -> Result<Vec<Token>, String> {
    let (tokens, errs) = tokenize_recover(src);
    if errs.is_empty() {
        Ok(tokens)
    } else {
        Err(errs.join("\n"))
    }
}

pub fn tokenize_recover(src: &str) -> (Vec<Token>, Vec<String>) {
    Lexer::new(src).tokenize()
}

struct Lexer<'a> {
    src: &'a str,
    pos: usize,
    line: u32,
    col: u32,
}

impl<'a> Lexer<'a> {
    fn new(src: &'a str) -> Self {
        Self {
            src,
            pos: 0,
            line: 1,
            col: 1,
        }
    }

    fn peek(&self) -> Option<char> {
        self.src[self.pos..].chars().next()
    }

    fn peek2(&self) -> Option<char> {
        let mut it = self.src[self.pos..].chars();
        it.next();
        it.next()
    }

    fn bump(&mut self) -> Option<char> {
        let ch = self.peek()?;
        self.pos += ch.len_utf8();
        if ch == '\n' {
            self.line += 1;
            self.col = 1;
        } else {
            self.col += 1;
        }
        Some(ch)
    }

    fn span(&self) -> Span {
        Span {
            line: self.line,
            col: self.col,
        }
    }

    fn err(&self, span: Span, msg: &str) -> String {
        format!("{}:{}: {}", span.line, span.col, msg)
    }

    fn tokenize(mut self) -> (Vec<Token>, Vec<String>) {
        let mut tokens = Vec::new();
        let mut errs = Vec::new();
        loop {
            self.skip_ws_and_comments();
            let span = self.span();
            let Some(ch) = self.peek() else {
                tokens.push(Token {
                    kind: TokenKind::Eof,
                    span,
                });
                return (tokens, errs);
            };
            let res = match ch {
                '0'..='9' => self.lex_number(span),
                '"' => self.lex_string(span),
                c if c.is_ascii_alphabetic() || c == '_' => Ok(self.lex_ident()),
                '(' => {
                    self.bump();
                    Ok(TokenKind::LParen)
                }
                ')' => {
                    self.bump();
                    Ok(TokenKind::RParen)
                }
                '{' => {
                    self.bump();
                    Ok(TokenKind::LBrace)
                }
                '}' => {
                    self.bump();
                    Ok(TokenKind::RBrace)
                }
                '[' => {
                    self.bump();
                    Ok(TokenKind::LBracket)
                }
                ']' => {
                    self.bump();
                    Ok(TokenKind::RBracket)
                }
                ',' => {
                    self.bump();
                    Ok(TokenKind::Comma)
                }
                ';' => {
                    self.bump();
                    Ok(TokenKind::Semi)
                }
                '+' => {
                    self.bump();
                    Ok(TokenKind::Plus)
                }
                '-' => {
                    self.bump();
                    Ok(TokenKind::Minus)
                }
                '*' => {
                    self.bump();
                    Ok(TokenKind::Star)
                }
                '/' => {
                    self.bump();
                    Ok(TokenKind::Slash)
                }
                '%' => {
                    self.bump();
                    Ok(TokenKind::Percent)
                }
                '.' => {
                    self.bump();
                    if self.peek() == Some('.') {
                        self.bump();
                        Ok(TokenKind::DotDot)
                    } else {
                        Err(self.err(span, "unexpected '.'"))
                    }
                }
                '=' => {
                    self.bump();
                    if self.peek() == Some('=') {
                        self.bump();
                        Ok(TokenKind::EqEq)
                    } else {
                        Ok(TokenKind::Eq)
                    }
                }
                '!' => {
                    self.bump();
                    if self.peek() == Some('=') {
                        self.bump();
                        Ok(TokenKind::BangEq)
                    } else {
                        Ok(TokenKind::Bang)
                    }
                }
                '&' => {
                    self.bump();
                    if self.peek() == Some('&') {
                        self.bump();
                        Ok(TokenKind::AndAnd)
                    } else {
                        Err(self.err(span, "unexpected '&' (use '&&')"))
                    }
                }
                '|' => {
                    self.bump();
                    if self.peek() == Some('|') {
                        self.bump();
                        Ok(TokenKind::OrOr)
                    } else {
                        Err(self.err(span, "unexpected '|' (use '||')"))
                    }
                }
                '<' => {
                    self.bump();
                    if self.peek() == Some('=') {
                        self.bump();
                        Ok(TokenKind::LtEq)
                    } else {
                        Ok(TokenKind::Lt)
                    }
                }
                '>' => {
                    self.bump();
                    if self.peek() == Some('=') {
                        self.bump();
                        Ok(TokenKind::GtEq)
                    } else {
                        Ok(TokenKind::Gt)
                    }
                }
                other => {
                    self.bump();
                    Err(self.err(span, &format!("unexpected character '{other}'")))
                }
            };
            let kind = match res {
                Ok(k) => k,
                Err(e) => {
                    errs.push(e);
                    TokenKind::Error
                }
            };
            tokens.push(Token { kind, span });
        }
    }

    fn skip_ws_and_comments(&mut self) {
        loop {
            while let Some(c) = self.peek() {
                if c.is_ascii_whitespace() {
                    self.bump();
                } else {
                    break;
                }
            }
            if self.peek() == Some('/') && self.peek2() == Some('/') {
                while let Some(c) = self.bump() {
                    if c == '\n' {
                        break;
                    }
                }
            } else {
                break;
            }
        }
    }

    fn lex_number(&mut self, span: Span) -> Result<TokenKind, String> {
        let start = self.pos;
        while self.peek().is_some_and(|c| c.is_ascii_digit()) {
            self.bump();
        }
        // Only consume '.' as decimal point when followed by a digit so `0..n` keeps `..`.
        if self.peek() == Some('.') && self.peek2().is_some_and(|c| c.is_ascii_digit()) {
            self.bump();
            while self.peek().is_some_and(|c| c.is_ascii_digit()) {
                self.bump();
            }
        }
        if matches!(self.peek(), Some('e' | 'E')) {
            self.bump();
            if matches!(self.peek(), Some('+' | '-')) {
                self.bump();
            }
            if !self.peek().is_some_and(|c| c.is_ascii_digit()) {
                return Err(self.err(span, "invalid number exponent"));
            }
            while self.peek().is_some_and(|c| c.is_ascii_digit()) {
                self.bump();
            }
        }
        if self
            .peek()
            .is_some_and(|c| c.is_ascii_alphabetic() || c == '_')
        {
            return Err(self.err(span, "invalid number literal"));
        }
        let val: f64 = self.src[start..self.pos]
            .parse()
            .map_err(|_| self.err(span, "invalid number literal"))?;
        Ok(TokenKind::Num(val))
    }

    fn lex_string(&mut self, span: Span) -> Result<TokenKind, String> {
        self.bump(); // opening '"'
        let mut out = String::new();
        loop {
            let cur_span = self.span();
            match self.bump() {
                None | Some('\n') | Some('\r') => {
                    return Err(self.err(span, "unterminated string literal"));
                }
                Some('"') => return Ok(TokenKind::Str(out)),
                Some('\\') => match self.bump() {
                    Some('n') => out.push('\n'),
                    Some('t') => out.push('\t'),
                    Some('r') => out.push('\r'),
                    Some('"') => out.push('"'),
                    Some('\\') => out.push('\\'),
                    Some(esc) => {
                        return Err(self.err(cur_span, &format!("unknown escape '\\{esc}'")));
                    }
                    None => return Err(self.err(span, "unterminated string literal")),
                },
                Some(ch) => out.push(ch),
            }
        }
    }

    fn lex_ident(&mut self) -> TokenKind {
        let start = self.pos;
        while self
            .peek()
            .is_some_and(|c| c.is_ascii_alphanumeric() || c == '_')
        {
            self.bump();
        }
        match &self.src[start..self.pos] {
            "let" => TokenKind::Let,
            "fn" => TokenKind::Fn,
            "return" => TokenKind::Return,
            "for" => TokenKind::For,
            "in" => TokenKind::In,
            "while" => TokenKind::While,
            "if" => TokenKind::If,
            "else" => TokenKind::Else,
            "break" => TokenKind::Break,
            "continue" => TokenKind::Continue,
            ident => TokenKind::Ident(ident.to_string()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lex_range_and_floats() {
        let toks = tokenize("for i in 0..10 { x = 1.5e-2 } // ok\n").unwrap();
        let kinds: Vec<_> = toks.into_iter().map(|t| t.kind).collect();
        assert_eq!(
            kinds,
            vec![
                TokenKind::For,
                TokenKind::Ident("i".into()),
                TokenKind::In,
                TokenKind::Num(0.0),
                TokenKind::DotDot,
                TokenKind::Num(10.0),
                TokenKind::LBrace,
                TokenKind::Ident("x".into()),
                TokenKind::Eq,
                TokenKind::Num(0.015),
                TokenKind::RBrace,
                TokenKind::Eof,
            ]
        );
    }

    #[test]
    fn lex_string_escapes() {
        let toks = tokenize(r#""a\nb\tc\"d\\e""#).unwrap();
        assert_eq!(toks[0].kind, TokenKind::Str("a\nb\tc\"d\\e".into()));
    }

    #[test]
    fn lex_v4_ops_and_keywords() {
        let toks = tokenize("break continue % ! != && ||").unwrap();
        let kinds: Vec<_> = toks.into_iter().map(|t| t.kind).collect();
        assert_eq!(
            kinds,
            vec![
                TokenKind::Break,
                TokenKind::Continue,
                TokenKind::Percent,
                TokenKind::Bang,
                TokenKind::BangEq,
                TokenKind::AndAnd,
                TokenKind::OrOr,
                TokenKind::Eof,
            ]
        );
        assert!(tokenize("a & b").is_err());
        assert!(tokenize("a | b").is_err());
    }
}
