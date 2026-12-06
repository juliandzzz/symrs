use super::ExchangeError;

mod element;
pub(super) use element::Element;

const MAX_DEPTH: usize = 32;
const MAX_ELEMENTS: usize = 16_384;

pub(super) fn parse(text: &str) -> Result<Element, ExchangeError> {
    if text.len() > super::MAX_EXCHANGE_BYTES {
        return Err(ExchangeError::Limit("document bytes"));
    }
    let mut parser = Parser {
        input: text,
        remaining: text,
        elements: 0,
    };
    if let Some((offset, _)) = text.char_indices().find(|&(_, ch)| !is_xml_char(ch)) {
        return Err(ExchangeError::Xml {
            offset,
            reason: "invalid XML 1.0 character",
        });
    }
    parser.take("﻿");
    if parser.take("<?xml") {
        parser.declaration()?;
    }
    parser.layout()?;
    let root = parser.element(1)?;
    parser.layout()?;
    if !parser.remaining.is_empty() {
        return Err(parser.error("unexpected content after root"));
    }
    Ok(root)
}

struct Parser<'a> {
    input: &'a str,
    remaining: &'a str,
    elements: usize,
}

impl<'a> Parser<'a> {
    fn declaration(&mut self) -> Result<(), ExchangeError> {
        let fields = self.attributes(&["?>"], true)?;
        self.take("?>");
        let mut fields = fields
            .iter()
            .map(|(k, v)| (k.as_str(), v.as_str()))
            .peekable();
        if fields.next() != Some(("version", "1.0")) {
            return Err(self.error("expected XML version 1.0"));
        }
        if let Some(("encoding", _)) = fields.peek()
            && !fields
                .next()
                .is_some_and(|(_, value)| value.eq_ignore_ascii_case("UTF-8"))
        {
            return Err(self.error("only UTF-8 XML is supported"));
        }
        if fields
            .next()
            .is_some_and(|field| !matches!(field, ("standalone", "yes" | "no")))
            || fields.next().is_some()
        {
            return Err(self.error("unsupported XML declaration"));
        }
        Ok(())
    }

    fn layout(&mut self) -> Result<(), ExchangeError> {
        loop {
            self.skip_space();
            if !self.take("<!--") {
                return Ok(());
            }
            self.comment()?;
        }
    }

    fn element(&mut self, depth: usize) -> Result<Element, ExchangeError> {
        if depth > MAX_DEPTH {
            return Err(ExchangeError::Limit("XML element depth"));
        }
        self.elements += 1;
        if self.elements > MAX_ELEMENTS {
            return Err(ExchangeError::Limit("XML elements"));
        }
        if !self.take("<") {
            return Err(self.error("expected an element"));
        }
        if self.remaining.starts_with(['!', '?']) {
            return Err(self.error(
                "DOCTYPE, entity declarations and processing instructions are not supported",
            ));
        }
        let name = self.name()?;
        let attributes = self.attributes(&["/>", ">"], false)?;
        let mut element = Element {
            attributes,
            ..Element::container(name, Vec::new())
        };
        if self.take("/>") {
            return Ok(element);
        }
        self.take(">");
        loop {
            if self.take("</") {
                if self.name()? != name {
                    return Err(self.error("mismatched end tag"));
                }
                self.skip_space();
                if !self.take(">") {
                    return Err(self.error("malformed end tag"));
                }
                break;
            }
            if self.take("<!--") {
                self.comment()?;
            } else if self.take("<![CDATA[") {
                let raw = self.until("]]>", "unclosed CDATA section")?;
                element.text.push_str(&normalize(raw, false));
            } else if self.remaining.starts_with('<') {
                element.children.push(self.element(depth + 1)?);
            } else {
                let end = self
                    .remaining
                    .find('<')
                    .ok_or_else(|| self.error("unclosed element"))?;
                let (raw, remaining) = self.remaining.split_at(end);
                if raw.contains("]]>") {
                    return Err(self.error("invalid CDATA terminator in text"));
                }
                element
                    .text
                    .push_str(&decode(raw, false).map_err(|reason| self.error(reason))?);
                self.remaining = remaining;
            }
        }
        if !element.children.is_empty() {
            if !element.text.trim_matches(is_space).is_empty() {
                return Err(self.error("mixed element and text content is not supported"));
            }
            element.text.clear();
        }
        Ok(element)
    }

    fn attributes(
        &mut self,
        ends: &[&str],
        declaration: bool,
    ) -> Result<Vec<(String, String)>, ExchangeError> {
        let mut attributes = Vec::<(String, String)>::new();
        loop {
            let separated = self.skip_space();
            if ends.iter().any(|end| self.remaining.starts_with(end)) {
                return Ok(attributes);
            }
            if !separated {
                return Err(self.error("expected whitespace before attribute"));
            }
            if attributes.len() == 32 {
                return Err(ExchangeError::Limit("XML attributes per element"));
            }
            let name = self.name()?;
            if attributes.iter().any(|(key, _)| key == name) {
                return Err(self.error("duplicate attribute"));
            }
            self.skip_space();
            if !self.take("=") {
                return Err(self.error("expected = after attribute name"));
            }
            self.skip_space();
            let quote = if self.take("\"") {
                "\""
            } else if self.take("'") {
                "'"
            } else {
                return Err(self.error("expected quoted attribute value"));
            };
            let raw = self.until(quote, "unclosed attribute value")?;
            if raw.contains('<') {
                return Err(self.error("unescaped < in attribute value"));
            }
            let value = if declaration {
                if raw.contains('&') {
                    return Err(self.error("entity reference in XML declaration"));
                }
                raw.to_owned()
            } else {
                decode(raw, true).map_err(|reason| self.error(reason))?
            };
            attributes.push((name.to_owned(), value));
        }
    }

    fn name(&mut self) -> Result<&'a str, ExchangeError> {
        let initial = |ch: char| ch.is_ascii_alphabetic() || matches!(ch, '_' | ':');
        if !self.remaining.starts_with(initial) {
            return Err(self.error("invalid XML name"));
        }
        let tail = |ch: char| initial(ch) || ch.is_ascii_digit() || matches!(ch, '-' | '.');
        let end = self
            .remaining
            .find(|ch| !tail(ch))
            .unwrap_or(self.remaining.len());
        let (name, remaining) = self.remaining.split_at(end);
        self.remaining = remaining;
        Ok(name)
    }

    fn comment(&mut self) -> Result<(), ExchangeError> {
        let body = self.until("-->", "unclosed XML comment")?;
        if body.contains("--") || body.ends_with('-') {
            return Err(self.error("invalid XML comment"));
        }
        Ok(())
    }

    fn until(&mut self, end: &str, reason: &'static str) -> Result<&'a str, ExchangeError> {
        let (body, remaining) = self
            .remaining
            .split_once(end)
            .ok_or_else(|| self.error(reason))?;
        self.remaining = remaining;
        Ok(body)
    }

    fn skip_space(&mut self) -> bool {
        let before = self.remaining.len();
        self.remaining = self.remaining.trim_start_matches(is_space);
        self.remaining.len() != before
    }

    fn take(&mut self, prefix: &str) -> bool {
        if let Some(remaining) = self.remaining.strip_prefix(prefix) {
            self.remaining = remaining;
            true
        } else {
            false
        }
    }

    fn error(&self, reason: &'static str) -> ExchangeError {
        ExchangeError::Xml {
            offset: self.input.len() - self.remaining.len(),
            reason,
        }
    }
}

fn decode(raw: &str, attribute: bool) -> Result<String, &'static str> {
    let text = normalize(raw, attribute);
    if !text.contains('&') {
        return Ok(text);
    }
    let mut out = String::with_capacity(text.len());
    let mut remaining = text.as_str();
    while let Some((head, tail)) = remaining.split_once('&') {
        out.push_str(head);
        let (entity, tail) = tail.split_once(';').ok_or("unclosed entity reference")?;
        let ch = match entity {
            "amp" => '&',
            "lt" => '<',
            "gt" => '>',
            "quot" => '"',
            "apos" => '\'',
            _ if entity.starts_with("#x") => character(&entity[2..], 16)?,
            _ if entity.starts_with('#') => character(&entity[1..], 10)?,
            _ => return Err("only predefined XML entities and numeric references are supported"),
        };
        out.push(ch);
        remaining = tail;
    }
    out.push_str(remaining);
    Ok(out)
}

fn character(digits: &str, radix: u32) -> Result<char, &'static str> {
    if !digits.bytes().all(|b| {
        if radix == 10 {
            b.is_ascii_digit()
        } else {
            b.is_ascii_hexdigit()
        }
    }) {
        return Err("invalid character reference");
    }
    u32::from_str_radix(digits, radix)
        .ok()
        .and_then(char::from_u32)
        .filter(|&ch| is_xml_char(ch))
        .ok_or("invalid character reference")
}

fn normalize(raw: &str, attribute: bool) -> String {
    let text = raw.replace("\r\n", "\n").replace('\r', "\n");
    if attribute {
        text.replace(['\n', '\t'], " ")
    } else {
        text
    }
}

fn is_space(ch: char) -> bool {
    matches!(ch, ' ' | '\r' | '\n' | '\t')
}
pub(super) fn is_xml_char(ch: char) -> bool {
    matches!(ch, '\t' | '\n' | '\r' | ' '..='\u{d7ff}' | '\u{e000}'..='\u{fffd}' | '\u{10000}'..='\u{10ffff}')
}
