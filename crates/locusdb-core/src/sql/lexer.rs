use crate::error::{LocusError, Result};

#[derive(Clone, Debug, PartialEq)]
pub enum TokenKind {
    Ident(String),
    String(String),
    Int(i64),
    Float(f64),
    Bool(bool),
    LParen,
    RParen,
    Comma,
    Star,
    Eq,
    Neq,
    Gt,
    Gte,
    Lt,
    Lte,
    LBracket,
    RBracket,
    // operators
    L2Op,     // <->
    CosineOp, // <=>
    DotOp,    // <#>
    Eof,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Token {
    pub kind: TokenKind,
    pub line: usize,
    pub col: usize,
}

pub fn lex(input: &str) -> Result<Vec<Token>> {
    let mut tokens = Vec::new();
    let chars: Vec<char> = input.chars().collect();
    let mut i = 0usize;
    let mut line = 1usize;
    let mut col = 1usize;

    while i < chars.len() {
        let c = chars[i];
        if c == '\n' {
            i += 1;
            line += 1;
            col = 1;
            continue;
        }
        if c.is_whitespace() {
            i += 1;
            col += 1;
            continue;
        }
        // line comment -- ...
        if c == '-' && i + 1 < chars.len() && chars[i + 1] == '-' {
            while i < chars.len() && chars[i] != '\n' {
                i += 1;
                col += 1;
            }
            continue;
        }

        let start_col = col;
        match c {
            '(' => {
                tokens.push(Token {
                    kind: TokenKind::LParen,
                    line,
                    col: start_col,
                });
                i += 1;
                col += 1;
            }
            ')' => {
                tokens.push(Token {
                    kind: TokenKind::RParen,
                    line,
                    col: start_col,
                });
                i += 1;
                col += 1;
            }
            ',' => {
                tokens.push(Token {
                    kind: TokenKind::Comma,
                    line,
                    col: start_col,
                });
                i += 1;
                col += 1;
            }
            '*' => {
                tokens.push(Token {
                    kind: TokenKind::Star,
                    line,
                    col: start_col,
                });
                i += 1;
                col += 1;
            }
            '[' => {
                tokens.push(Token {
                    kind: TokenKind::LBracket,
                    line,
                    col: start_col,
                });
                i += 1;
                col += 1;
            }
            ']' => {
                tokens.push(Token {
                    kind: TokenKind::RBracket,
                    line,
                    col: start_col,
                });
                i += 1;
                col += 1;
            }
            '=' => {
                tokens.push(Token {
                    kind: TokenKind::Eq,
                    line,
                    col: start_col,
                });
                i += 1;
                col += 1;
            }
            '!' => {
                if i + 1 < chars.len() && chars[i + 1] == '=' {
                    tokens.push(Token {
                        kind: TokenKind::Neq,
                        line,
                        col: start_col,
                    });
                    i += 2;
                    col += 2;
                } else {
                    return Err(LocusError::InvalidConfig(format!(
                        "unexpected '!' at {}:{}",
                        line, start_col
                    )));
                }
            }
            '>' => {
                if i + 1 < chars.len() && chars[i + 1] == '=' {
                    tokens.push(Token {
                        kind: TokenKind::Gte,
                        line,
                        col: start_col,
                    });
                    i += 2;
                    col += 2;
                } else {
                    tokens.push(Token {
                        kind: TokenKind::Gt,
                        line,
                        col: start_col,
                    });
                    i += 1;
                    col += 1;
                }
            }
            '<' => {
                if i + 2 < chars.len() && chars[i + 1] == '-' && chars[i + 2] == '>' {
                    tokens.push(Token {
                        kind: TokenKind::L2Op,
                        line,
                        col: start_col,
                    });
                    i += 3;
                    col += 3;
                } else if i + 2 < chars.len() && chars[i + 1] == '=' && chars[i + 2] == '>' {
                    tokens.push(Token {
                        kind: TokenKind::CosineOp,
                        line,
                        col: start_col,
                    });
                    i += 3;
                    col += 3;
                } else if i + 2 < chars.len() && chars[i + 1] == '#' && chars[i + 2] == '>' {
                    tokens.push(Token {
                        kind: TokenKind::DotOp,
                        line,
                        col: start_col,
                    });
                    i += 3;
                    col += 3;
                } else if i + 1 < chars.len() && chars[i + 1] == '=' {
                    tokens.push(Token {
                        kind: TokenKind::Lte,
                        line,
                        col: start_col,
                    });
                    i += 2;
                    col += 2;
                } else if i + 1 < chars.len() && chars[i + 1] == '>' {
                    tokens.push(Token {
                        kind: TokenKind::Neq,
                        line,
                        col: start_col,
                    });
                    i += 2;
                    col += 2;
                } else {
                    tokens.push(Token {
                        kind: TokenKind::Lt,
                        line,
                        col: start_col,
                    });
                    i += 1;
                    col += 1;
                }
            }
            '\'' => {
                i += 1;
                col += 1;
                let mut s = String::new();
                let mut closed = false;
                while i < chars.len() {
                    let ch = chars[i];
                    if ch == '\'' {
                        // escaped '' ?
                        if i + 1 < chars.len() && chars[i + 1] == '\'' {
                            s.push('\'');
                            i += 2;
                            col += 2;
                            continue;
                        }
                        i += 1;
                        col += 1;
                        closed = true;
                        break;
                    }
                    if ch == '\n' {
                        return Err(LocusError::InvalidConfig(format!(
                            "unterminated string at {}:{}",
                            line, start_col
                        )));
                    }
                    s.push(ch);
                    i += 1;
                    col += 1;
                }
                if !closed {
                    return Err(LocusError::InvalidConfig(format!(
                        "unterminated string at {}:{}",
                        line, start_col
                    )));
                }
                tokens.push(Token {
                    kind: TokenKind::String(s),
                    line,
                    col: start_col,
                });
            }
            _ if c.is_ascii_digit()
                || (c == '-' && i + 1 < chars.len() && chars[i + 1].is_ascii_digit()) =>
            {
                let start = i;
                let mut saw_dot = false;
                if c == '-' {
                    i += 1;
                    col += 1;
                }
                while i < chars.len() {
                    let ch = chars[i];
                    if ch.is_ascii_digit() {
                        i += 1;
                        col += 1;
                        continue;
                    }
                    if ch == '.' && !saw_dot {
                        // avoid consuming range-like '..' (not used) - but only if next is digit
                        if i + 1 < chars.len() && chars[i + 1].is_ascii_digit() {
                            saw_dot = true;
                            i += 1;
                            col += 1;
                            continue;
                        }
                    }
                    break;
                }
                let raw: String = chars[start..i].iter().collect();
                if saw_dot {
                    let v: f64 = raw.parse().map_err(|_| {
                        LocusError::InvalidConfig(format!(
                            "invalid float '{}' at {}:{}",
                            raw, line, start_col
                        ))
                    })?;
                    tokens.push(Token {
                        kind: TokenKind::Float(v),
                        line,
                        col: start_col,
                    });
                } else {
                    let v: i64 = raw.parse().map_err(|_| {
                        LocusError::InvalidConfig(format!(
                            "invalid integer '{}' at {}:{}",
                            raw, line, start_col
                        ))
                    })?;
                    tokens.push(Token {
                        kind: TokenKind::Int(v),
                        line,
                        col: start_col,
                    });
                }
            }
            _ if c.is_ascii_alphabetic() || c == '_' => {
                let start = i;
                while i < chars.len() && (chars[i].is_ascii_alphanumeric() || chars[i] == '_') {
                    i += 1;
                    col += 1;
                }
                let raw: String = chars[start..i].iter().collect();
                let upper = raw.to_ascii_uppercase();
                let kind = match upper.as_str() {
                    "TRUE" => TokenKind::Bool(true),
                    "FALSE" => TokenKind::Bool(false),
                    _ => TokenKind::Ident(raw),
                };
                tokens.push(Token {
                    kind,
                    line,
                    col: start_col,
                });
            }
            _ => {
                return Err(LocusError::InvalidConfig(format!(
                    "unexpected character '{}' at {}:{}",
                    c, line, start_col
                )));
            }
        }
    }
    tokens.push(Token {
        kind: TokenKind::Eof,
        line,
        col,
    });
    Ok(tokens)
}
