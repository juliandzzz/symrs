//! UTF-8 tokenization for the UFO declaration and formula grammar.

use super::{Module, Site, UfoImportError};

pub(super) struct Token<'s> {
    pub(super) kind: TokenKind<'s>,
    pub(super) site: Site,
}

pub(super) enum TokenKind<'s> {
    Identifier(&'s str),
    Number(&'s str),
    Text(String),
    Punctuation(char),
    Power,
    Eol,
    Eof,
}

pub(super) struct Lexer<'s> {
    source: &'s str,
    offset: usize,
    site: Site,
}

impl<'s> Lexer<'s> {
    pub(super) fn new(module: Module, source: &'s str) -> Self {
        Self {
            source: source.strip_prefix('\u{feff}').unwrap_or(source),
            offset: 0,
            site: Site {
                module,
                line: 1,
                column: 1,
            },
        }
    }

    pub(super) fn tokens(mut self) -> Result<Vec<Token<'s>>, UfoImportError> {
        let mut tokens = Vec::new();
        while let Some(c) = self.peek() {
            let site = self.site;
            let start = self.offset;
            let token = match c {
                ' ' | '\t' | '\x0c' => {
                    self.take();
                    continue;
                }
                '#' => {
                    self.consume_while(|c| !matches!(c, '\r' | '\n'));
                    continue;
                }
                '\n' | '\r' => {
                    self.take();
                    TokenKind::Eol
                }
                '\\' if matches!(self.following(), Some('\r' | '\n')) => {
                    self.take();
                    self.take();
                    continue;
                }
                'r' | 'R' | 'u' | 'U' if matches!(self.following(), Some('\'' | '"')) => {
                    self.take();
                    TokenKind::Text(self.string(site, matches!(c, 'r' | 'R'))?)
                }
                '\'' | '"' => TokenKind::Text(self.string(site, false)?),
                '0'..='9' => TokenKind::Number(self.number()),
                '.' if self.following().is_some_and(|c| c.is_ascii_digit()) => {
                    TokenKind::Number(self.number())
                }
                '_' | 'a'..='z' | 'A'..='Z' => {
                    self.consume_while(|c| c == '_' || c.is_ascii_alphanumeric());
                    TokenKind::Identifier(&self.source[start..self.offset])
                }
                '*' if self.following() == Some('*') => {
                    self.take();
                    self.take();
                    TokenKind::Power
                }
                '(' | ')' | '[' | ']' | '{' | '}' | ',' | ':' | '.' | '=' | '+' | '-' | '*'
                | '/' => {
                    self.take();
                    TokenKind::Punctuation(c)
                }
                _ => return Err(site.error(format!("unexpected character {c:?} in UFO data"))),
            };
            tokens.push(Token { kind: token, site });
        }
        tokens.push(Token {
            kind: TokenKind::Eof,
            site: self.site,
        });
        Ok(tokens)
    }

    fn number(&mut self) -> &'s str {
        let start = self.offset;
        self.consume_while(|c| c.is_ascii_digit());
        if self.peek() == Some('.') {
            self.take();
            self.consume_while(|c| c.is_ascii_digit());
        }
        if matches!(self.peek(), Some('e' | 'E')) {
            self.take();
            if matches!(self.peek(), Some('+' | '-')) {
                self.take();
            }
            self.consume_while(|c| c.is_ascii_digit());
        }
        &self.source[start..self.offset]
    }

    fn string(&mut self, site: Site, raw: bool) -> Result<String, UfoImportError> {
        let quote = self.take().expect("string opener");
        let triple = self.peek() == Some(quote) && self.following() == Some(quote);
        if triple {
            self.take();
            self.take();
        }
        let mut result = String::new();
        while let Some(c) = self.take() {
            match c {
                c if c == quote => {
                    if !triple {
                        return Ok(result);
                    }
                    if self.peek() == Some(quote) && self.following() == Some(quote) {
                        self.take();
                        self.take();
                        return Ok(result);
                    }
                    result.push(c);
                }
                '\n' if !triple => return Err(site.error("unterminated quoted string")),
                '\\' => {
                    let next = self
                        .take()
                        .ok_or_else(|| site.error("unterminated string escape"))?;
                    if raw {
                        result.push('\\');
                        result.push(next);
                        continue;
                    }
                    self.escape(site, next, &mut result)?;
                }
                c => result.push(c),
            }
        }
        Err(site.error("unterminated quoted string"))
    }

    fn escape(
        &mut self,
        site: Site,
        escape: char,
        output: &mut String,
    ) -> Result<(), UfoImportError> {
        let decoded = match escape {
            '\n' => return Ok(()),
            '\\' | '\'' | '"' => escape,
            'n' => '\n',
            'r' => '\r',
            't' => '\t',
            'b' => '\x08',
            'a' => '\x07',
            'f' => '\x0c',
            'v' => '\x0b',
            'x' | 'u' | 'U' => {
                let count = match escape {
                    'x' => 2,
                    'u' => 4,
                    _ => 8,
                };
                let mut value = 0;
                for _ in 0..count {
                    let digit = self
                        .take()
                        .and_then(|c| c.to_digit(16))
                        .ok_or_else(|| site.error("invalid hexadecimal escape"))?;
                    value = value * 16 + digit;
                }
                char::from_u32(value).ok_or_else(|| site.error("invalid Unicode escape"))?
            }
            '0'..='7' => {
                let mut value = escape.to_digit(8).expect("octal digit");
                for _ in 0..2 {
                    let Some(digit) = self.peek().and_then(|c| c.to_digit(8)) else {
                        break;
                    };
                    self.take();
                    value = value * 8 + digit;
                }
                char::from_u32(value).expect("three octal digits")
            }
            'N' => return Err(site.error("named Unicode escapes are not supported")),
            c => {
                output.push('\\');
                c
            }
        };
        output.push(decoded);
        Ok(())
    }

    fn take(&mut self) -> Option<char> {
        let c = self.peek()?;
        self.offset += c.len_utf8();
        if c == '\r' && self.peek() == Some('\n') {
            self.offset += 1;
        }
        if matches!(c, '\r' | '\n') {
            self.site.line += 1;
            self.site.column = 1;
            Some('\n')
        } else {
            self.site.column += 1;
            Some(c)
        }
    }

    fn peek(&self) -> Option<char> {
        self.source[self.offset..].chars().next()
    }

    fn following(&self) -> Option<char> {
        self.source[self.offset..].chars().nth(1)
    }

    fn consume_while(&mut self, predicate: impl Fn(char) -> bool) {
        while self.peek().is_some_and(&predicate) {
            self.take();
        }
    }
}
