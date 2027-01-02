use std::{collections::BTreeMap, fmt::Write as _};

use super::{ExchangeError, MAX_EXCHANGE_BYTES};

#[derive(Debug)]
pub(super) enum Value<'a> {
    Object(BTreeMap<String, Value<'a>>),
    Array(Vec<Value<'a>>),
    Text(String),
    Number(&'a str),
    Bool(bool),
    Null,
}

pub(super) fn parse(text: &str) -> Result<Value<'_>, ExchangeError> {
    if text.len() > MAX_EXCHANGE_BYTES {
        return Err(ExchangeError::Limit("document bytes"));
    }
    let mut parser = Parser {
        input: text,
        remaining: text,
        values: 0,
    };
    let value = parser.value(1)?;
    parser.space();
    if !parser.remaining.is_empty() {
        return Err(parser.error("unexpected content after JSON value"));
    }
    Ok(value)
}

pub(super) fn write_string(out: &mut String, text: &str) {
    out.push('"');
    for ch in text.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\0'..='\u{1f}' => {
                write!(out, "\\u{:04x}", u32::from(ch)).expect("writing to String cannot fail")
            }
            _ => out.push(ch),
        }
    }
    out.push('"');
}

struct Parser<'a> {
    input: &'a str,
    remaining: &'a str,
    values: usize,
}

impl<'a> Parser<'a> {
    fn value(&mut self, depth: usize) -> Result<Value<'a>, ExchangeError> {
        if depth > 32 {
            return Err(ExchangeError::Limit("JSON depth"));
        }
        self.values += 1;
        if self.values > 32_768 {
            return Err(ExchangeError::Limit("JSON values"));
        }
        self.space();
        match self.peek() {
            Some(b'{') => self.object(depth),
            Some(b'[') => self.array(depth),
            Some(b'"') => self.string().map(Value::Text),
            Some(b'-' | b'0'..=b'9') => self.number().map(Value::Number),
            _ if self.take("true") => Ok(Value::Bool(true)),
            _ if self.take("false") => Ok(Value::Bool(false)),
            _ if self.take("null") => Ok(Value::Null),
            _ => Err(self.error("expected JSON value")),
        }
    }

    fn object(&mut self, depth: usize) -> Result<Value<'a>, ExchangeError> {
        self.take("{");
        self.space();
        let mut object = BTreeMap::new();
        if !self.take("}") {
            loop {
                self.space();
                let key = self.string()?;
                self.space();
                if !self.take(":") {
                    return Err(self.error("expected : after object key"));
                }
                if object.insert(key, self.value(depth + 1)?).is_some() {
                    return Err(self.error("duplicate JSON property"));
                }
                self.space();
                if self.take("}") {
                    break;
                }
                if !self.take(",") {
                    return Err(self.error("expected , or } in object"));
                }
            }
        }
        Ok(Value::Object(object))
    }

    fn array(&mut self, depth: usize) -> Result<Value<'a>, ExchangeError> {
        self.take("[");
        self.space();
        let mut array = Vec::new();
        if !self.take("]") {
            loop {
                array.push(self.value(depth + 1)?);
                self.space();
                if self.take("]") {
                    break;
                }
                if !self.take(",") {
                    return Err(self.error("expected , or ] in array"));
                }
            }
        }
        Ok(Value::Array(array))
    }

    fn string(&mut self) -> Result<String, ExchangeError> {
        if !self.take("\"") {
            return Err(self.error("expected JSON string"));
        }
        let mut out = String::new();
        loop {
            let end = self
                .remaining
                .find(|ch: char| matches!(ch, '"' | '\\' | '\0'..='\u{1f}'))
                .ok_or_else(|| self.error("unclosed JSON string"))?;
            let (literal, rest) = self.remaining.split_at(end);
            out.push_str(literal);
            self.remaining = rest;
            if self.take("\"") {
                return Ok(out);
            }
            if !self.take("\\") {
                return Err(self.error("unescaped control character in JSON string"));
            }
            out.push(self.escape()?);
        }
    }

    fn escape(&mut self) -> Result<char, ExchangeError> {
        let ch = self
            .remaining
            .chars()
            .next()
            .ok_or_else(|| self.error("incomplete JSON escape"))?;
        self.remaining = &self.remaining[ch.len_utf8()..];
        match ch {
            '"' | '\\' | '/' => Ok(ch),
            'b' => Ok('\u{8}'),
            'f' => Ok('\u{c}'),
            'n' => Ok('\n'),
            'r' => Ok('\r'),
            't' => Ok('\t'),
            'u' => self.unicode(),
            _ => Err(self.error("invalid JSON escape")),
        }
    }

    fn unicode(&mut self) -> Result<char, ExchangeError> {
        let first = self.hex_word()?;
        let code = if (0xd800..=0xdbff).contains(&first) {
            if !self.take("\\u") {
                return Err(self.error("unpaired high surrogate"));
            }
            let second = self.hex_word()?;
            if !(0xdc00..=0xdfff).contains(&second) {
                return Err(self.error("invalid low surrogate"));
            }
            0x10000 + ((first - 0xd800) << 10) + (second - 0xdc00)
        } else {
            first
        };
        char::from_u32(code).ok_or_else(|| self.error("invalid Unicode scalar"))
    }

    fn hex_word(&mut self) -> Result<u32, ExchangeError> {
        let hex = self
            .remaining
            .get(..4)
            .filter(|text| text.bytes().all(|b| b.is_ascii_hexdigit()))
            .ok_or_else(|| self.error("expected four hexadecimal digits"))?;
        self.remaining = &self.remaining[4..];
        u32::from_str_radix(hex, 16).map_err(|_| self.error("invalid Unicode escape"))
    }

    fn number(&mut self) -> Result<&'a str, ExchangeError> {
        let start = self.remaining;
        self.take("-");
        if !self.take("0") {
            self.digits()?;
        }
        if self.take(".") {
            self.digits()?;
        }
        if self.take("e") || self.take("E") {
            if !self.take("-") {
                self.take("+");
            }
            self.digits()?;
        }
        Ok(&start[..start.len() - self.remaining.len()])
    }

    fn digits(&mut self) -> Result<(), ExchangeError> {
        let start = self.remaining;
        self.remaining = start.trim_start_matches(|ch: char| ch.is_ascii_digit());
        if self.remaining == start {
            return Err(self.error("expected decimal digits"));
        }
        Ok(())
    }

    fn space(&mut self) {
        self.remaining = self.remaining.trim_start_matches([' ', '\n', '\r', '\t']);
    }

    fn peek(&self) -> Option<u8> {
        self.remaining.as_bytes().first().copied()
    }

    fn take(&mut self, text: &str) -> bool {
        if let Some(remaining) = self.remaining.strip_prefix(text) {
            self.remaining = remaining;
            true
        } else {
            false
        }
    }

    fn error(&self, reason: &'static str) -> ExchangeError {
        ExchangeError::Json {
            offset: self.input.len() - self.remaining.len(),
            reason,
        }
    }
}
