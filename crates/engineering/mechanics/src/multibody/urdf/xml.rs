//! A non-validating XML 1.0 reader for the UTF-8 URDF subset; no DTDs or entity declarations.

use std::{borrow::Cow, collections::BTreeMap};

pub(super) struct Element<'a> {
    tag: &'a str,
    offset: usize,
    attributes: BTreeMap<&'a str, Cow<'a, str>>,
    children: Vec<Self>,
    has_text: bool,
}

pub(super) struct XmlError {
    pub(super) offset: usize,
    pub(super) reason: &'static str,
}

pub(super) fn document(source: &str) -> Result<Element<'_>, XmlError> {
    if let Some((offset, _)) = source.char_indices().find(|&(_, ch)| !xml_char(ch)) {
        return Err(XmlError {
            offset,
            reason: "invalid XML character",
        });
    }
    let mut reader = Reader { source, offset: 0 };
    reader.consume("﻿");
    if reader.rest().starts_with("<?xml") {
        reader.declaration()?;
    }
    reader.skip_misc()?;
    let root = reader.element(0)?;
    reader.skip_misc()?;
    if !reader.rest().is_empty() {
        return Err(reader.error("unexpected content after the root element"));
    }
    Ok(root)
}

impl Element<'_> {
    pub(super) fn tag(&self) -> &str {
        self.tag
    }
    pub(super) fn offset(&self) -> usize {
        self.offset
    }
    pub(super) fn attribute(&self, name: &str) -> Option<&str> {
        self.attributes.get(name).map(AsRef::as_ref)
    }
    pub(super) fn children(&self) -> &[Self] {
        &self.children
    }
    pub(super) fn has_text(&self) -> bool {
        self.has_text
    }
    pub(super) fn attribute_names(&self) -> impl Iterator<Item = &str> + '_ {
        self.attributes.keys().copied()
    }
}

struct Reader<'a> {
    source: &'a str,
    offset: usize,
}

impl<'a> Reader<'a> {
    fn declaration(&mut self) -> Result<(), XmlError> {
        self.require("<?xml")?;
        if !self.skip_space() {
            return Err(self.error("expected whitespace after XML declaration target"));
        }
        let (key, value) = self.assignment()?;
        if (key, value) != ("version", "1.0") {
            return Err(self.error("expected XML version 1.0"));
        }
        let mut space = self.skip_space();
        if space && self.rest().starts_with("encoding") {
            let (key, value) = self.assignment()?;
            if key != "encoding" || !value.eq_ignore_ascii_case("UTF-8") {
                return Err(self.error("expected UTF-8 XML encoding"));
            }
            space = self.skip_space();
        }
        if space && self.rest().starts_with("standalone") {
            let (key, value) = self.assignment()?;
            if key != "standalone" || !matches!(value, "yes" | "no") {
                return Err(self.error("expected standalone yes or no"));
            }
            self.skip_space();
        }
        self.require("?>")
    }

    fn element(&mut self, depth: usize) -> Result<Element<'a>, XmlError> {
        if depth == 128 {
            return Err(self.error("XML element nesting exceeds 128 levels"));
        }
        let offset = self.offset;
        self.require("<")?;
        let tag = self.name()?;
        let mut element = Element {
            tag,
            offset,
            attributes: BTreeMap::new(),
            children: Vec::new(),
            has_text: false,
        };
        loop {
            let separated = self.skip_space();
            if self.consume("/>") {
                return Ok(element);
            }
            if self.consume(">") {
                break;
            }
            if !separated {
                return Err(self.error("expected whitespace before XML attribute"));
            }
            let (key, raw) = self.assignment()?;
            let value = decode(raw, true).map_err(|reason| self.error(reason))?;
            if element.attributes.insert(key, value).is_some() {
                return Err(self.error("duplicate XML attribute"));
            }
        }
        loop {
            if self.consume("</") {
                if self.name()? != tag {
                    return Err(self.error("mismatched XML end tag"));
                }
                self.skip_space();
                self.require(">")?;
                return Ok(element);
            }
            if self.rest().starts_with("<!--") {
                self.comment()?;
            } else if self.rest().starts_with('<') {
                element.children.push(self.element(depth + 1)?);
            } else {
                let raw = self.until('<', "missing XML end tag")?;
                if raw.contains("]]>") {
                    return Err(self.error("unexpected CDATA terminator in XML text"));
                }
                let text = decode(raw, false).map_err(|reason| self.error(reason))?;
                element.has_text |= !text.chars().all(xml_space);
            }
        }
    }

    fn assignment(&mut self) -> Result<(&'a str, &'a str), XmlError> {
        let key = self.name()?;
        self.skip_space();
        self.require("=")?;
        self.skip_space();
        let quote = match self.rest().as_bytes().first() {
            Some(b'"') => '"',
            Some(b'\'') => '\'',
            _ => return Err(self.error("expected a quoted XML attribute")),
        };
        self.offset += 1;
        let value = self.until(quote, "unterminated XML attribute")?;
        self.offset += 1;
        if value.contains('<') {
            return Err(self.error("unescaped < in XML attribute"));
        }
        Ok((key, value))
    }

    fn name(&mut self) -> Result<&'a str, XmlError> {
        let source = self.rest();
        let mut chars = source.chars();
        let Some(first) = chars.next().filter(|&ch| name_start(ch)) else {
            return Err(self.error(
                "expected a name; DTDs, CDATA and processing instructions are unsupported",
            ));
        };
        let len = first.len_utf8()
            + chars
                .take_while(|&ch| name_char(ch))
                .map(char::len_utf8)
                .sum::<usize>();
        self.offset += len;
        Ok(&source[..len])
    }

    fn skip_misc(&mut self) -> Result<(), XmlError> {
        self.skip_space();
        while self.rest().starts_with("<!--") {
            self.comment()?;
            self.skip_space();
        }
        Ok(())
    }

    fn comment(&mut self) -> Result<(), XmlError> {
        self.require("<!--")?;
        let tail = self.rest();
        let end = tail
            .find("-->")
            .ok_or_else(|| self.error("unterminated XML comment"))?;
        if tail[..end].contains("--") || tail[..end].ends_with('-') {
            return Err(self.error("invalid -- within XML comment"));
        }
        self.offset += end + 3;
        Ok(())
    }

    fn skip_space(&mut self) -> bool {
        let count = self.rest().len() - self.rest().trim_start_matches(xml_space).len();
        self.offset += count;
        count != 0
    }

    fn until(&mut self, delimiter: char, problem: &'static str) -> Result<&'a str, XmlError> {
        let rest = self.rest();
        let len = rest.find(delimiter).ok_or_else(|| self.error(problem))?;
        self.offset += len;
        Ok(&rest[..len])
    }

    fn require(&mut self, text: &'static str) -> Result<(), XmlError> {
        if self.consume(text) {
            Ok(())
        } else {
            Err(self.error(text))
        }
    }

    fn consume(&mut self, text: &str) -> bool {
        if self.rest().starts_with(text) {
            self.offset += text.len();
            true
        } else {
            false
        }
    }

    fn error(&self, reason: &'static str) -> XmlError {
        XmlError {
            offset: self.offset,
            reason,
        }
    }

    fn rest(&self) -> &'a str {
        &self.source[self.offset..]
    }
}

fn decode(raw: &str, attribute: bool) -> Result<Cow<'_, str>, &'static str> {
    if !raw.contains('&') && !(attribute && raw.contains(['\r', '\n', '\t'])) {
        return Ok(Cow::Borrowed(raw));
    }
    let mut decoded = String::new();
    let mut tail = raw;
    while let Some((prefix, reference)) = tail.split_once('&') {
        push_literal(&mut decoded, prefix, attribute);
        let (key, rest) = reference
            .split_once(';')
            .ok_or("unterminated XML reference")?;
        decoded.push(match key {
            "lt" => '<',
            "gt" => '>',
            "amp" => '&',
            "quot" => '"',
            "apos" => '\'',
            key if key.starts_with("#x") => character_reference(&key[2..], 16)?,
            key if key.starts_with('#') => character_reference(&key[1..], 10)?,
            _ => return Err("unknown XML entity"),
        });
        tail = rest;
    }
    push_literal(&mut decoded, tail, attribute);
    Ok(Cow::Owned(decoded))
}

fn push_literal(output: &mut String, text: &str, attribute: bool) {
    if attribute {
        let mut chars = text.chars().peekable();
        while let Some(ch) = chars.next() {
            if ch == '\r' && chars.peek() == Some(&'\n') {
                chars.next();
            }
            output.push(if xml_space(ch) { ' ' } else { ch });
        }
    } else {
        output.push_str(text);
    }
}

fn character_reference(digits: &str, radix: u32) -> Result<char, &'static str> {
    if digits.is_empty() || !digits.chars().all(|ch| ch.is_digit(radix)) {
        return Err("invalid XML character reference");
    }
    u32::from_str_radix(digits, radix)
        .ok()
        .and_then(char::from_u32)
        .filter(|&ch| xml_char(ch))
        .ok_or("invalid XML character reference")
}

fn xml_char(ch: char) -> bool {
    matches!(ch as u32, 0x9 | 0xa | 0xd | 0x20..=0xd7ff | 0xe000..=0xfffd | 0x10000..=0x10ffff)
}

fn xml_space(ch: char) -> bool {
    matches!(ch, ' ' | '\t' | '\n' | '\r')
}

// XML 1.0 NameStartChar and NameChar productions.
fn name_start(ch: char) -> bool {
    ch.is_ascii_alphabetic()
        || matches!(ch, ':' | '_')
        || matches!(ch as u32,
        0xc0..=0xd6 | 0xd8..=0xf6 | 0xf8..=0x2ff | 0x370..=0x37d | 0x37f..=0x1fff
        | 0x200c..=0x200d | 0x2070..=0x218f | 0x2c00..=0x2fef | 0x3001..=0xd7ff
        | 0xf900..=0xfdcf | 0xfdf0..=0xfffd | 0x10000..=0xeffff)
}

fn name_char(ch: char) -> bool {
    name_start(ch)
        || ch.is_ascii_digit()
        || matches!(ch, '-' | '.')
        || matches!(ch as u32, 0xb7 | 0x300..=0x36f | 0x203f..=0x2040)
}
