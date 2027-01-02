//! JSON value tree and deterministic pretty-printer.

use std::fmt::Write as _;

#[derive(Debug)]
pub(super) enum JsonValue {
    Null,
    Bool(bool),
    Number(String),
    String(String),
    Array(Vec<JsonValue>),
    Object(Vec<(String, JsonValue)>),
}

impl JsonValue {
    pub(super) fn object(fields: impl IntoIterator<Item = (&'static str, JsonValue)>) -> Self {
        Self::Object(
            fields
                .into_iter()
                .map(|(key, value)| (key.to_owned(), value))
                .collect(),
        )
    }
}

pub(super) fn write_json_value(value: &JsonValue, indent: usize, output: &mut String) {
    match value {
        JsonValue::Null => output.push_str("null"),
        JsonValue::Bool(flag) => output.push_str(if *flag { "true" } else { "false" }),
        JsonValue::Number(number) => output.push_str(number),
        JsonValue::String(text) => write_json_string(text, output),
        JsonValue::Array(items) => {
            if items.is_empty() {
                output.push_str("[]");
                return;
            }
            output.push_str("[\n");
            for (index, item) in items.iter().enumerate() {
                write_indent(output, indent + 1);
                write_json_value(item, indent + 1, output);
                if index + 1 < items.len() {
                    output.push(',');
                }
                output.push('\n');
            }
            write_indent(output, indent);
            output.push(']');
        }
        JsonValue::Object(fields) => {
            if fields.is_empty() {
                output.push_str("{}");
                return;
            }
            output.push_str("{\n");
            for (index, (key, field_value)) in fields.iter().enumerate() {
                write_indent(output, indent + 1);
                write_json_string(key, output);
                output.push_str(": ");
                write_json_value(field_value, indent + 1, output);
                if index + 1 < fields.len() {
                    output.push(',');
                }
                output.push('\n');
            }
            write_indent(output, indent);
            output.push('}');
        }
    }
}

pub(super) fn write_indent(output: &mut String, indent: usize) {
    for _ in 0..indent {
        output.push_str("  ");
    }
}

pub(super) fn write_json_string(text: &str, output: &mut String) {
    output.push('"');
    for character in text.chars() {
        match character {
            '"' => output.push_str("\\\""),
            '\\' => output.push_str("\\\\"),
            '\u{0008}' => output.push_str("\\b"),
            '\u{000C}' => output.push_str("\\f"),
            '\n' => output.push_str("\\n"),
            '\r' => output.push_str("\\r"),
            '\t' => output.push_str("\\t"),
            '\u{0000}'..='\u{001F}' => {
                write!(output, "\\u{:04x}", u32::from(character))
                    .expect("writing to a String cannot fail");
            }
            _ => output.push(character),
        }
    }
    output.push('"');
}

// ---------------------------------------------------------------------------
// Encoding
// ---------------------------------------------------------------------------
