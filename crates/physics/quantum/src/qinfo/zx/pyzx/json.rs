//! Small dependency-free JSON reader that leaves number tokens exact.

use std::collections::BTreeMap;

pub(super) type SyntaxError = (usize, &'static str);

pub(super) enum Json<'a> {
    Object(BTreeMap<String, Json<'a>>),
    Array(Vec<Json<'a>>),
    String(String),
    Number(&'a str),
    Bool(bool),
    Null,
}

pub(super) fn parse(source: &str) -> Result<Json<'_>, SyntaxError> {
    JsonParser::parse(source)
}

const MAX_JSON_DEPTH: usize = 64;

struct JsonParser<'a> {
    source: &'a str,
    pos: usize,
}

impl<'a> JsonParser<'a> {
    fn parse(source: &'a str) -> Result<Json<'a>, SyntaxError> {
        let mut parser = Self { source, pos: 0 };
        let result = parser.value(0)?;
        if parser.peek().is_some() {
            return Err(parser.error("unexpected trailing input"));
        }
        Ok(result)
    }

    fn value(&mut self, depth: usize) -> Result<Json<'a>, SyntaxError> {
        if depth > MAX_JSON_DEPTH {
            return Err(self.error("nesting limit exceeded"));
        }
        match self.peek() {
            Some(b'{') => {
                let mut object = BTreeMap::new();
                self.sequence(b'}', |parser| {
                    let key = parser.string()?;
                    parser.expect(b':')?;
                    let value = parser.value(depth + 1)?;
                    if object.insert(key, value).is_some() {
                        return Err(parser.error("duplicate object key"));
                    }
                    Ok(())
                })?;
                Ok(Json::Object(object))
            }
            Some(b'[') => {
                let mut array = Vec::new();
                self.sequence(b']', |parser| {
                    array.push(parser.value(depth + 1)?);
                    Ok(())
                })?;
                Ok(Json::Array(array))
            }
            Some(b'"') => Ok(Json::String(self.string()?)),
            Some(b'-' | b'0'..=b'9') => Ok(Json::Number(self.number()?)),
            Some(b't') => {
                self.literal("true")?;
                Ok(Json::Bool(true))
            }
            Some(b'f') => {
                self.literal("false")?;
                Ok(Json::Bool(false))
            }
            Some(b'n') => {
                self.literal("null")?;
                Ok(Json::Null)
            }
            _ => Err(self.error("expected JSON value")),
        }
    }

    fn sequence(
        &mut self,
        end: u8,
        mut item: impl FnMut(&mut Self) -> Result<(), SyntaxError>,
    ) -> Result<(), SyntaxError> {
        self.pos += 1;
        if self.take(end) {
            return Ok(());
        }
        loop {
            item(self)?;
            if self.take(end) {
                return Ok(());
            }
            self.expect(b',')?;
        }
    }

    fn string(&mut self) -> Result<String, SyntaxError> {
        self.expect(b'"')?;
        let mut text = String::new();
        let mut start = self.pos;
        // Quotes and backslashes are ASCII, so both slice endpoints are UTF-8 boundaries.
        while let Some(&byte) = self.source.as_bytes().get(self.pos) {
            match byte {
                b'"' => {
                    text.push_str(&self.source[start..self.pos]);
                    self.pos += 1;
                    return Ok(text);
                }
                b'\\' => {
                    text.push_str(&self.source[start..self.pos]);
                    self.pos += 1;
                    text.push(self.escape()?);
                    start = self.pos;
                }
                0..=31 => return Err(self.error("unescaped control character in string")),
                _ => self.pos += 1,
            }
        }
        Err(self.error("unterminated string"))
    }

    fn escape(&mut self) -> Result<char, SyntaxError> {
        let value = match self.source.as_bytes().get(self.pos) {
            Some(&byte @ (b'"' | b'\\' | b'/')) => char::from(byte),
            Some(b'b') => '\u{0008}',
            Some(b'f') => '\u{000c}',
            Some(b'n') => '\n',
            Some(b'r') => '\r',
            Some(b't') => '\t',
            Some(b'u') => {
                self.pos += 1;
                let first = self.hex_quad()?;
                let code = if (0xd800..=0xdbff).contains(&first) {
                    self.literal("\\u")?;
                    let second = self.hex_quad()?;
                    if !(0xdc00..=0xdfff).contains(&second) {
                        return Err(self.error("invalid Unicode surrogate pair"));
                    }
                    0x10000 + ((first - 0xd800) << 10) + (second - 0xdc00)
                } else {
                    first
                };
                return char::from_u32(code).ok_or_else(|| self.error("invalid Unicode escape"));
            }
            _ => return Err(self.error("invalid string escape")),
        };
        self.pos += 1;
        Ok(value)
    }

    fn hex_quad(&mut self) -> Result<u32, SyntaxError> {
        let mut value = 0;
        for _ in 0..4 {
            let digit = self
                .source
                .as_bytes()
                .get(self.pos)
                .and_then(|byte| char::from(*byte).to_digit(16));
            value = (value << 4)
                + digit.ok_or_else(|| self.error("expected four hexadecimal digits"))?;
            self.pos += 1;
        }
        Ok(value)
    }

    fn number(&mut self) -> Result<&'a str, SyntaxError> {
        let start = self.pos;
        if self.source.as_bytes().get(self.pos) == Some(&b'-') {
            self.pos += 1;
        }
        let first = self.digit()?;
        if first != b'0' {
            self.digits();
        }
        if self.source.as_bytes().get(self.pos) == Some(&b'.') {
            self.pos += 1;
            self.digit()?;
            self.digits();
        }
        if matches!(self.source.as_bytes().get(self.pos), Some(b'e' | b'E')) {
            self.pos += 1;
            if matches!(self.source.as_bytes().get(self.pos), Some(b'-' | b'+')) {
                self.pos += 1;
            }
            self.digit()?;
            self.digits();
        }
        Ok(&self.source[start..self.pos])
    }

    fn digit(&mut self) -> Result<u8, SyntaxError> {
        let digit = self
            .source
            .as_bytes()
            .get(self.pos)
            .copied()
            .filter(u8::is_ascii_digit)
            .ok_or_else(|| self.error("expected a decimal digit"))?;
        self.pos += 1;
        Ok(digit)
    }

    fn digits(&mut self) {
        while self
            .source
            .as_bytes()
            .get(self.pos)
            .is_some_and(u8::is_ascii_digit)
        {
            self.pos += 1;
        }
    }

    fn literal(&mut self, literal: &str) -> Result<(), SyntaxError> {
        if self.source[self.pos..].starts_with(literal) {
            self.pos += literal.len();
            Ok(())
        } else {
            Err(self.error("unexpected token"))
        }
    }

    fn peek(&mut self) -> Option<u8> {
        while let Some(byte) = self.source.as_bytes().get(self.pos) {
            if !matches!(byte, b' ' | b'\r' | b'\n' | b'\t') {
                return Some(*byte);
            }
            self.pos += 1;
        }
        None
    }

    fn expect(&mut self, byte: u8) -> Result<(), SyntaxError> {
        if self.take(byte) {
            Ok(())
        } else {
            Err(self.error("unexpected delimiter"))
        }
    }

    fn take(&mut self, byte: u8) -> bool {
        if self.peek() == Some(byte) {
            self.pos += 1;
            true
        } else {
            false
        }
    }

    fn error(&self, reason: &'static str) -> SyntaxError {
        (self.pos, reason)
    }
}
