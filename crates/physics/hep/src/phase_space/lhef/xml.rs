//! The XML 1.0 lexical subset needed by LHEF, with no DTD or external entities.

use std::borrow::Cow;

use super::LhefError;

pub(super) enum Token<'a> {
    Start(Start<'a>),
    End(&'a str),
    Text(Cow<'a, str>),
    Cdata(Cow<'a, str>),
}

pub(super) struct Start<'a> {
    pub(super) name: &'a str,
    pub(super) empty: bool,
    attributes: Attributes<'a>,
}

impl Start<'_> {
    pub(super) fn attribute(&self, name: &str) -> Option<&str> {
        self.attributes
            .iter()
            .find(|(key, _)| *key == name)
            .map(|(_, value)| value.as_ref())
    }
}

pub(super) struct Xml<'a> {
    rest: &'a str,
    len: usize,
}

impl<'a> Xml<'a> {
    pub(super) fn new(text: &'a str) -> Result<Self, LhefError> {
        if let Some((byte, _)) = text.char_indices().find(|&(_, ch)| !is_xml_char(ch)) {
            return Err(LhefError::Xml {
                byte,
                message: "invalid XML 1.0 character",
            });
        }
        Ok(Self {
            rest: text.strip_prefix('﻿').unwrap_or(text),
            len: text.len(),
        })
    }

    pub(super) fn declaration(&mut self) -> Result<(), LhefError> {
        let Some(after) = self.rest.strip_prefix("<?xml") else {
            return Ok(());
        };
        if !after.starts_with(is_space) {
            return Err(self.error("invalid XML declaration"));
        }
        self.rest = after;
        let attributes = self.attributes(&["?>"], false)?;
        self.rest = &self.rest[2..];
        let mut pairs = attributes
            .iter()
            .map(|(key, value)| (*key, value.as_ref()))
            .peekable();
        if pairs.next() != Some(("version", "1.0")) {
            return Err(self.error("expected XML version 1.0"));
        }
        if let Some(("encoding", encoding)) = pairs.next_if(|(key, _)| *key == "encoding")
            && !encoding.eq_ignore_ascii_case("UTF-8")
        {
            return Err(self.error("only UTF-8 XML is supported"));
        }
        pairs.next_if(|pair| matches!(pair, ("standalone", "yes" | "no")));
        if pairs.next().is_some() {
            return Err(self.error("invalid XML declaration attributes"));
        }
        Ok(())
    }

    pub(super) fn next_in_layout(&mut self) -> Result<Option<Token<'a>>, LhefError> {
        loop {
            match self.next()? {
                Some(Token::Text(Cow::Borrowed(text))) if text.chars().all(is_space) => {}
                other => return Ok(other),
            }
        }
    }

    pub(super) fn next(&mut self) -> Result<Option<Token<'a>>, LhefError> {
        while let Some(comment) = self.rest.strip_prefix("<!--") {
            self.rest = comment;
            let body = self.until("-->", "unterminated XML comment")?;
            if body.contains("--") || body.ends_with('-') {
                return Err(self.error("invalid double hyphen in XML comment"));
            }
        }
        if self.rest.is_empty() {
            return Ok(None);
        }
        if let Some(after) = self.rest.strip_prefix("<![CDATA[") {
            self.rest = after;
            return self
                .until("]]>", "unterminated CDATA section")
                .map(|text| Some(Token::Cdata(Cow::Borrowed(text))));
        }
        if self.rest.starts_with('<') {
            if self.rest.starts_with("<!") || self.rest.starts_with("<?") {
                return Err(self.error("unsupported XML declaration or processing instruction"));
            }
            if self.take("</") {
                let name = self.name()?;
                self.skip_space();
                if !self.take(">") {
                    return Err(self.error("invalid XML closing tag"));
                }
                return Ok(Some(Token::End(name)));
            }
            self.rest = &self.rest[1..];
            let name = self.name()?;
            let attributes = self.attributes(&["/>", ">"], true)?;
            let empty = self.take("/>");
            if !empty {
                self.rest = &self.rest[1..];
            }
            return Ok(Some(Token::Start(Start {
                name,
                empty,
                attributes,
            })));
        }
        let length = self.rest.find('<').unwrap_or(self.rest.len());
        let (text, rest) = self.rest.split_at(length);
        if text.contains("]]>") {
            return Err(self.error("CDATA terminator outside CDATA"));
        }
        let decoded = decode_entities(text).map_err(|message| self.error(message))?;
        self.rest = rest;
        Ok(Some(Token::Text(decoded)))
    }

    pub(super) fn error(&self, message: &'static str) -> LhefError {
        LhefError::Xml {
            byte: self.len - self.rest.len(),
            message,
        }
    }

    fn attributes(
        &mut self,
        terminators: &[&str],
        entities: bool,
    ) -> Result<Attributes<'a>, LhefError> {
        let mut attributes = Vec::new();
        loop {
            let separated = self.skip_space();
            if terminators
                .iter()
                .any(|marker| self.rest.starts_with(marker))
            {
                return Ok(attributes);
            }
            if !separated {
                return Err(
                    self.error("expected whitespace before XML attribute or a tag terminator")
                );
            }
            let name = self.name()?;
            if attributes.iter().any(|&(key, _)| key == name) {
                return Err(self.error("duplicate XML attribute"));
            }
            self.skip_space();
            if !self.take("=") {
                return Err(self.error("expected '=' after XML attribute name"));
            }
            self.skip_space();
            let quote = match self.rest.as_bytes().first() {
                Some(b'"') => "\"",
                Some(b'\'') => "'",
                _ => return Err(self.error("XML attribute values must be quoted")),
            };
            self.rest = &self.rest[1..];
            let value = self.until(quote, "unterminated XML attribute value")?;
            if value.contains('<') || (!entities && value.contains('&')) {
                return Err(self.error("invalid character in XML attribute value"));
            }
            let value = decode_entities(value).map_err(|message| self.error(message))?;
            attributes.push((name, value));
        }
    }

    fn name(&mut self) -> Result<&'a str, LhefError> {
        if !self.rest.starts_with(is_name_start) {
            return Err(self.error("expected XML name"));
        }
        let end = self
            .rest
            .find(|ch| !is_name_char(ch))
            .unwrap_or(self.rest.len());
        let (name, rest) = self.rest.split_at(end);
        self.rest = rest;
        Ok(name)
    }

    fn until(&mut self, delimiter: &str, message: &'static str) -> Result<&'a str, LhefError> {
        let (body, after) = self
            .rest
            .split_once(delimiter)
            .ok_or_else(|| self.error(message))?;
        self.rest = after;
        Ok(body)
    }

    fn take(&mut self, prefix: &str) -> bool {
        if let Some(rest) = self.rest.strip_prefix(prefix) {
            self.rest = rest;
            true
        } else {
            false
        }
    }

    fn skip_space(&mut self) -> bool {
        let rest = self.rest.trim_start_matches(is_space);
        let consumed = rest.len() != self.rest.len();
        self.rest = rest;
        consumed
    }
}

type Attributes<'a> = Vec<(&'a str, Cow<'a, str>)>;

fn decode_entities(mut text: &str) -> Result<Cow<'_, str>, &'static str> {
    if !text.contains('&') {
        return Ok(Cow::Borrowed(text));
    }
    let mut decoded = String::new();
    while let Some((plain, reference)) = text.split_once('&') {
        decoded.push_str(plain);
        let (entity, suffix) = reference
            .split_once(';')
            .ok_or("unterminated XML reference")?;
        decoded.push(match entity {
            "amp" => '&',
            "lt" => '<',
            "gt" => '>',
            "apos" => '\'',
            "quot" => '"',
            _ if entity.starts_with("#x") => character_reference(&entity[2..], 16)?,
            _ if entity.starts_with('#') => character_reference(&entity[1..], 10)?,
            _ => return Err("unknown XML entity"),
        });
        text = suffix;
    }
    decoded.push_str(text);
    Ok(Cow::Owned(decoded))
}

fn character_reference(digits: &str, radix: u32) -> Result<char, &'static str> {
    if digits.starts_with('+') {
        return Err("invalid XML character reference");
    }
    u32::from_str_radix(digits, radix)
        .ok()
        .and_then(char::from_u32)
        .filter(|&ch| is_xml_char(ch))
        .ok_or("invalid XML character reference")
}

pub(super) fn is_space(ch: char) -> bool {
    matches!(ch, ' ' | '\t' | '\n' | '\r')
}

fn is_xml_char(ch: char) -> bool {
    matches!(ch, '\t' | '\n' | '\r' | ' '..='\u{d7ff}' | '\u{e000}'..='\u{fffd}' | '\u{10000}'..='\u{10ffff}')
}

fn is_name_start(ch: char) -> bool {
    matches!(ch,
        ':' | '_' | 'A'..='Z' | 'a'..='z' | '\u{c0}'..='\u{d6}' | '\u{d8}'..='\u{f6}' | '\u{f8}'..='\u{2ff}'
        | '\u{370}'..='\u{37d}' | '\u{37f}'..='\u{1fff}' | '\u{200c}'..='\u{200d}' | '\u{2070}'..='\u{218f}'
        | '\u{2c00}'..='\u{2fef}' | '\u{3001}'..='\u{d7ff}' | '\u{f900}'..='\u{fdcf}' | '\u{fdf0}'..='\u{fffd}' | '\u{10000}'..='\u{effff}',
    )
}

fn is_name_char(ch: char) -> bool {
    is_name_start(ch)
        || matches!(ch, '-' | '.' | '0'..='9' | '\u{b7}' | '\u{300}'..='\u{36f}' | '\u{203f}'..='\u{2040}')
}
