//! Compact RFC 8259 interchange with exact number tokens and sorted object keys.
//! Parsing rejects duplicate keys and strings that cannot be represented in UTF-8.
//! This is not a floating-point canonicalization scheme: `1.0` and `1` stay distinct.

use std::collections::{BTreeMap, btree_map};
use std::fmt::{self, Write};
use std::str::Chars;
use std::{mem, slice};

use symrs_core::check_cancelled;

mod codec;

use JsonError::Invalid;
pub use codec::JsonCodec;

/// An owned JSON tree. Match containers by reference: destruction drains them iteratively.
pub enum Json {
    Null,
    Bool(bool),
    Number(String),
    String(String),
    Array(Vec<Json>),
    Object(BTreeMap<String, Json>),
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, thiserror::Error)]
pub enum JsonError {
    #[error("invalid JSON: {0}")]
    Invalid(&'static str),
    #[error(transparent)]
    Cancelled(#[from] symrs_core::Cancelled),
}

impl Json {
    /// Read one JSON text, including any surrounding RFC 8259 whitespace.
    pub fn parse(text: &str) -> Result<Self, JsonError> {
        let mut input = Input(text.chars());
        let mut stack = Vec::new();
        'value: loop {
            check_cancelled()?;
            input.whitespace()?;
            let mut value = if input.take('[') {
                input.whitespace()?;
                if !input.take(']') {
                    stack.push(Frame::Array(Vec::new()));
                    continue;
                }
                Self::Array(Vec::new())
            } else if input.take('{') {
                input.whitespace()?;
                if !input.take('}') {
                    stack.push(Frame::Object(BTreeMap::new(), input.key()?));
                    continue;
                }
                Self::Object(BTreeMap::new())
            } else {
                input.scalar()?
            };

            while let Some(frame) = stack.pop() {
                check_cancelled()?;
                input.whitespace()?;
                match frame {
                    Frame::Array(mut values) => {
                        values.push(value);
                        if input.take(',') {
                            stack.push(Frame::Array(values));
                            continue 'value;
                        }
                        input.expect(']')?;
                        value = Self::Array(values);
                    }
                    Frame::Object(mut map, key) => {
                        if map.insert(key, value).is_some() {
                            return Err(Invalid("duplicate key"));
                        }
                        if input.take(',') {
                            input.whitespace()?;
                            stack.push(Frame::Object(map, input.key()?));
                            continue 'value;
                        }
                        input.expect('}')?;
                        value = Self::Object(map);
                    }
                }
            }
            input.whitespace()?;
            if !input.0.as_str().is_empty() {
                return Err(Invalid("trailing input"));
            }
            return Ok(value);
        }
    }

    /// Emit compact UTF-8, preserving valid number tokens and sorting keys by scalar value.
    pub fn stringify(&self) -> Result<String, JsonError> {
        let mut output = String::new();
        let mut after_value = false;
        for event in self.events() {
            check_cancelled()?;
            if after_value && !matches!(event, Event::EndArray | Event::EndObject) {
                output.push(',');
            }
            after_value = !matches!(event, Event::Array | Event::Object | Event::Key(_));
            match event {
                Event::Null => output.push_str("null"),
                Event::Bool(b) => output.push_str(if b { "true" } else { "false" }),
                Event::Number(text) => {
                    validate_number(text)?;
                    output.push_str(text);
                }
                Event::String(text) => quote(&mut output, text)?,
                Event::Key(key) => {
                    quote(&mut output, key)?;
                    output.push(':');
                }
                Event::Array => output.push('['),
                Event::Object => output.push('{'),
                Event::EndArray => output.push(']'),
                Event::EndObject => output.push('}'),
            }
        }
        Ok(output)
    }

    /// Construct a record from a fixed schema. Panics if field names repeat.
    #[must_use]
    pub fn object<const N: usize>(fields: [(&str, Self); N]) -> Self {
        let map = BTreeMap::from(fields.map(|(key, value)| (key.to_owned(), value)));
        assert_eq!(map.len(), N, "duplicate JSON schema key");
        Self::Object(map)
    }

    /// Borrow the exact set of fields in schema order, rejecting extras and omissions.
    pub fn fields<const N: usize>(&self, keys: [&str; N]) -> Result<[&Self; N], JsonError> {
        let Self::Object(map) = self else {
            return Err(JsonError::Invalid("expected object"));
        };
        if map.len() != N {
            return Err(JsonError::Invalid("wrong field count"));
        }
        let mut fields = [self; N];
        for (i, key) in keys.iter().enumerate() {
            if keys[..i].contains(key) {
                return Err(JsonError::Invalid("duplicate schema key"));
            }
            fields[i] = map.get(*key).ok_or(JsonError::Invalid("missing field"))?;
        }
        Ok(fields)
    }

    pub fn as_str(&self) -> Result<&str, JsonError> {
        match self {
            Self::String(text) => Ok(text),
            _ => Err(JsonError::Invalid("expected string")),
        }
    }

    pub fn as_array(&self) -> Result<&[Self], JsonError> {
        match self {
            Self::Array(values) => Ok(values),
            _ => Err(JsonError::Invalid("expected array")),
        }
    }

    fn events(&self) -> impl Iterator<Item = Event<'_>> {
        let mut stack = vec![Cursor::Value(self)];
        std::iter::from_fn(move || {
            let value = match stack.pop()? {
                Cursor::Value(value) => value,
                Cursor::Array(mut values) => {
                    let Some(value) = values.next() else {
                        return Some(Event::EndArray);
                    };
                    stack.push(Cursor::Array(values));
                    value
                }
                Cursor::Object(mut fields) => {
                    let Some((key, value)) = fields.next() else {
                        return Some(Event::EndObject);
                    };
                    stack.push(Cursor::Object(fields));
                    stack.push(Cursor::Value(value));
                    return Some(Event::Key(key));
                }
            };
            Some(match value {
                Self::Null => Event::Null,
                Self::Bool(b) => Event::Bool(*b),
                Self::Number(text) => Event::Number(text),
                Self::String(text) => Event::String(text),
                Self::Array(values) => {
                    stack.push(Cursor::Array(values.iter()));
                    Event::Array
                }
                Self::Object(fields) => {
                    stack.push(Cursor::Object(fields.iter()));
                    Event::Object
                }
            })
        })
    }
}

impl Clone for Json {
    fn clone(&self) -> Self {
        let mut parents = Vec::new();
        let mut keys = Vec::new();
        for event in self.events() {
            let value = match event {
                Event::Null => Self::Null,
                Event::Bool(b) => Self::Bool(b),
                Event::Number(text) => Self::Number(text.to_owned()),
                Event::String(text) => Self::String(text.to_owned()),
                Event::Array => {
                    parents.push(Self::Array(Vec::new()));
                    continue;
                }
                Event::Object => {
                    parents.push(Self::Object(BTreeMap::new()));
                    continue;
                }
                Event::Key(key) => {
                    keys.push(key.to_owned());
                    continue;
                }
                Event::EndArray | Event::EndObject => parents.pop().expect("open container"),
            };
            match parents.last_mut() {
                None => return value,
                Some(Self::Array(values)) => values.push(value),
                Some(Self::Object(fields)) => {
                    fields.insert(keys.pop().expect("key before object value"), value);
                }
                _ => unreachable!("only containers have children"),
            }
        }
        unreachable!("every tree has a root")
    }
}

impl PartialEq for Json {
    fn eq(&self, other: &Self) -> bool {
        self.events().eq(other.events())
    }
}

impl Eq for Json {}

impl fmt::Debug for Json {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_list().entries(self.events()).finish()
    }
}

impl Drop for Json {
    fn drop(&mut self) {
        fn drain(value: &mut Json, pending: &mut Vec<Json>) {
            match value {
                Json::Array(values) => pending.append(values),
                Json::Object(fields) => pending.extend(mem::take(fields).into_values()),
                _ => {}
            }
        }

        let mut pending = Vec::new();
        drain(self, &mut pending);
        while let Some(mut value) = pending.pop() {
            drain(&mut value, &mut pending);
        }
    }
}

enum Cursor<'a> {
    Value(&'a Json),
    Array(slice::Iter<'a, Json>),
    Object(btree_map::Iter<'a, String, Json>),
}

#[derive(Debug, PartialEq)]
enum Event<'a> {
    Null,
    Bool(bool),
    Number(&'a str),
    String(&'a str),
    Key(&'a str),
    Array,
    Object,
    EndArray,
    EndObject,
}

fn quote(output: &mut String, text: &str) -> Result<(), JsonError> {
    output.push('"');
    for ch in text.chars() {
        check_cancelled()?;
        match ch {
            '"' => output.push_str("\\\""),
            '\\' => output.push_str("\\\\"),
            '\x08' => output.push_str("\\b"),
            '\x0c' => output.push_str("\\f"),
            '\n' => output.push_str("\\n"),
            '\r' => output.push_str("\\r"),
            '\t' => output.push_str("\\t"),
            '\x00'..='\x1f' => write!(output, "\\u{:04x}", u32::from(ch)).expect("write to string"),
            _ => output.push(ch),
        }
    }
    output.push('"');
    Ok(())
}

// Each open, nonempty container waits for exactly one value.
enum Frame {
    Array(Vec<Json>),
    Object(BTreeMap<String, Json>, String),
}

struct Input<'a>(Chars<'a>);

impl<'a> Input<'a> {
    fn scalar(&mut self) -> Result<Json, JsonError> {
        match self.0.as_str().as_bytes().first() {
            Some(b'"') => self.string().map(Json::String),
            Some(b'-' | b'0'..=b'9') => Ok(Json::Number(self.number()?.to_owned())),
            Some(b't') => self.literal("true", Json::Bool(true)),
            Some(b'f') => self.literal("false", Json::Bool(false)),
            Some(b'n') => self.literal("null", Json::Null),
            _ => Err(Invalid("expected value")),
        }
    }

    fn literal(&mut self, word: &str, value: Json) -> Result<Json, JsonError> {
        self.0 = self
            .0
            .as_str()
            .strip_prefix(word)
            .ok_or(Invalid("invalid literal"))?
            .chars();
        Ok(value)
    }

    fn key(&mut self) -> Result<String, JsonError> {
        let key = self.string()?;
        self.whitespace()?;
        self.expect(':')?;
        Ok(key)
    }

    fn string(&mut self) -> Result<String, JsonError> {
        self.expect('"')?;
        let mut text = String::new();
        while let Some(ch) = self.0.next() {
            check_cancelled()?;
            match ch {
                '"' => return Ok(text),
                '\\' => text.push(self.escape()?),
                '\x00'..='\x1f' => return Err(Invalid("unescaped control character")),
                _ => text.push(ch),
            }
        }
        Err(Invalid("unterminated string"))
    }

    fn escape(&mut self) -> Result<char, JsonError> {
        Ok(match self.0.next() {
            Some(ch @ ('"' | '\\' | '/')) => ch,
            Some('b') => '\x08',
            Some('f') => '\x0c',
            Some('n') => '\n',
            Some('r') => '\r',
            Some('t') => '\t',
            Some('u') => {
                let first = self.hex_quad()?;
                if (0xd800..=0xdbff).contains(&first) {
                    self.expect('\\')?;
                    self.expect('u')?;
                    let second = self.hex_quad()?;
                    char::decode_utf16([first, second])
                        .next()
                        .unwrap()
                        .map_err(|_| Invalid("invalid surrogate pair"))?
                } else {
                    char::from_u32(u32::from(first)).ok_or(Invalid("unpaired surrogate"))?
                }
            }
            _ => return Err(Invalid("invalid string escape")),
        })
    }

    fn hex_quad(&mut self) -> Result<u16, JsonError> {
        let mut value = 0;
        for _ in 0..4 {
            let digit = self
                .0
                .next()
                .and_then(|c| c.to_digit(16))
                .ok_or(Invalid("expected four hexadecimal digits"))?;
            value = (value << 4) | digit as u16;
        }
        Ok(value)
    }

    fn number(&mut self) -> Result<&'a str, JsonError> {
        let start = self.0.as_str();
        self.take('-');
        if !self.take('0') {
            self.digits()?;
        }
        if self.take('.') {
            self.digits()?;
        }
        if self.take('e') || self.take('E') {
            if !self.take('-') {
                self.take('+');
            }
            self.digits()?;
        }
        Ok(&start[..start.len() - self.0.as_str().len()])
    }

    fn digits(&mut self) -> Result<(), JsonError> {
        let start = self.0.as_str().len();
        while self.0.as_str().starts_with(|c: char| c.is_ascii_digit()) {
            check_cancelled()?;
            self.0.next();
        }
        if self.0.as_str().len() == start {
            return Err(Invalid("expected digit"));
        }
        Ok(())
    }

    fn whitespace(&mut self) -> Result<(), JsonError> {
        while self.0.as_str().starts_with([' ', '\t', '\n', '\r']) {
            check_cancelled()?;
            self.0.next();
        }
        Ok(())
    }

    fn expect(&mut self, ch: char) -> Result<(), JsonError> {
        self.take(ch)
            .then_some(())
            .ok_or(Invalid("expected delimiter"))
    }

    fn take(&mut self, ch: char) -> bool {
        if self.0.as_str().starts_with(ch) {
            self.0.next();
            return true;
        }
        false
    }
}

fn validate_number(text: &str) -> Result<(), JsonError> {
    if Input(text.chars()).number()?.len() != text.len() {
        return Err(Invalid("invalid number"));
    }
    Ok(())
}

#[cfg(test)]
mod tests;
