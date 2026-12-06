use std::fmt::Write as _;

use super::{ExchangeError, is_space};

#[derive(Debug, Clone, PartialEq, Eq)]
pub(in super::super) struct Element {
    pub(in super::super) name: String,
    pub(in super::super) attributes: Vec<(String, String)>,
    pub(in super::super) children: Vec<Self>,
    pub(super) text: String,
}

impl Element {
    pub(in super::super) fn container(name: &str, children: Vec<Self>) -> Self {
        Self {
            name: name.into(),
            attributes: Vec::new(),
            children,
            text: String::new(),
        }
    }

    pub(in super::super) fn leaf(name: &str, text: impl Into<String>) -> Self {
        Self {
            text: text.into(),
            ..Self::container(name, Vec::new())
        }
    }

    pub(in super::super) fn optional(&self, name: &str) -> Result<Option<&Self>, ExchangeError> {
        let mut matches = self.children.iter().filter(|child| child.name == name);
        let first = matches.next();
        if matches.next().is_some() {
            return Err(ExchangeError::Schema(format!(
                "duplicate <{name}> in <{}>",
                self.name
            )));
        }
        Ok(first)
    }

    pub(in super::super) fn require(&self, name: &str) -> Result<&Self, ExchangeError> {
        self.optional(name)?
            .ok_or_else(|| ExchangeError::Schema(format!("missing <{name}> in <{}>", self.name)))
    }

    pub(in super::super) fn raw_scalar(&self) -> Result<&str, ExchangeError> {
        if !self.children.is_empty() || !self.attributes.is_empty() {
            return Err(ExchangeError::Schema(format!(
                "expected a plain scalar in <{}>",
                self.name
            )));
        }
        Ok(&self.text)
    }

    pub(in super::super) fn scalar(&self) -> Result<&str, ExchangeError> {
        Ok(self.raw_scalar()?.trim_matches(is_space))
    }

    pub(in super::super) fn only_children(&self, names: &[&str]) -> Result<(), ExchangeError> {
        if !self.text.trim_matches(is_space).is_empty() {
            return Err(ExchangeError::Schema(format!(
                "unexpected text in <{}>",
                self.name
            )));
        }
        for child in &self.children {
            if !names.contains(&child.name.as_str()) {
                return Err(ExchangeError::Schema(format!(
                    "unexpected <{}> in <{}>",
                    child.name, self.name
                )));
            }
        }
        Ok(())
    }

    pub(in super::super) fn no_attributes(&self) -> Result<(), ExchangeError> {
        if self.attributes.is_empty() {
            Ok(())
        } else {
            Err(ExchangeError::Schema(format!(
                "unexpected attributes on <{}>",
                self.name
            )))
        }
    }

    pub(in super::super) fn document(&self) -> String {
        let mut output = String::new();
        self.write(&mut output);
        output
    }

    fn write(&self, out: &mut String) {
        write!(out, "<{}", self.name).expect("writing to String cannot fail");
        for (name, value) in &self.attributes {
            write!(out, " {name}=\"").expect("writing to String cannot fail");
            escape(value, out, true);
            out.push('"');
        }
        out.push('>');
        escape(&self.text, out, false);
        for child in &self.children {
            child.write(out);
        }
        write!(out, "</{}>", self.name).expect("writing to String cannot fail");
    }
}

fn escape(value: &str, output: &mut String, attribute: bool) {
    for ch in value.chars() {
        match ch {
            '&' => output.push_str("&amp;"),
            '<' => output.push_str("&lt;"),
            '>' => output.push_str("&gt;"),
            '"' if attribute => output.push_str("&quot;"),
            '\r' => output.push_str("&#13;"),
            '\n' if attribute => output.push_str("&#10;"),
            '\t' if attribute => output.push_str("&#9;"),
            _ => output.push(ch),
        }
    }
}
