//! Compact JSON subtrees share IDs; string contents also share the symbol table.

use super::graph::{ARRAY, ATOM, Dictionary, Node, OBJECT, STRING, Value};
use super::{
    Result,
    StreamError::{self, Capacity, Invalid},
};
use crate::io::json::{Json, JsonError};
use symrs_core::check_cancelled;

impl Dictionary {
    pub fn json(&mut self, text: &str) -> Result<usize> {
        let doc = Json::parse(text)?;
        if doc.stringify()? != text {
            return Err(Invalid("noncanonical JSON"));
        }
        enum Visit<'a> {
            Value(&'a Json),
            Key(&'a str),
            Finish(u8, usize),
        }
        let mut pending = vec![Visit::Value(&doc)];
        let mut outputs = Vec::new();
        while let Some(task) = pending.pop() {
            check_cancelled()?;
            let id = match task {
                Visit::Value(Json::Array(items)) => {
                    pending.push(Visit::Finish(ARRAY, outputs.len()));
                    pending.extend(items.iter().rev().map(Visit::Value));
                    continue;
                }
                Visit::Value(Json::Object(fields)) => {
                    pending.push(Visit::Finish(OBJECT, outputs.len()));
                    for (key, value) in fields.iter().rev() {
                        pending.push(Visit::Value(value));
                        pending.push(Visit::Key(key));
                    }
                    continue;
                }
                Visit::Value(Json::String(s)) => self.string(s)?,
                Visit::Key(key) => self.string(key)?,
                Visit::Value(atom) => self.intern(Node {
                    tag: ATOM,
                    children: Vec::new(),
                    data: atom.stringify()?.into_bytes(),
                })?,
                Visit::Finish(tag, start) => self.intern(Node {
                    tag,
                    children: outputs.split_off(start),
                    data: Vec::new(),
                })?,
            };
            outputs.push(id);
        }
        Ok(outputs[0])
    }

    fn string(&mut self, text: &str) -> Result<usize> {
        let id = self.name(text)?;
        self.intern(Node {
            tag: STRING,
            children: vec![id],
            data: Vec::new(),
        })
    }

    pub fn render_json(&self, values: &[Value], root: usize, limit: usize) -> Result<String> {
        let size = values[root].json_bytes()?;
        if size > limit {
            return Err(Capacity);
        }
        let mut output = String::new();
        output.try_reserve_exact(size).map_err(|_| Capacity)?;
        let mut pending = vec![(root, 0)];
        while let Some((id, i)) = pending.pop() {
            check_cancelled()?;
            let node = self.node(id);
            match node.tag {
                ATOM => output.push_str(node.text()?),
                STRING => output.push_str(
                    &Json::String(self.node(node.children[0]).text()?.to_owned()).stringify()?,
                ),
                ARRAY | OBJECT => {
                    let object = node.tag == OBJECT;
                    if i == 0 {
                        output.push(if object { '{' } else { '[' });
                    }
                    if let Some(&child) = node.children.get(i) {
                        if i != 0 {
                            output.push(if object && i % 2 == 1 { ':' } else { ',' });
                        }
                        pending.push((id, i + 1));
                        pending.push((child, 0));
                    } else {
                        output.push(if object { '}' } else { ']' });
                    }
                }
                _ => return Err(Invalid("not a JSON node")),
            }
        }
        Ok(output)
    }
}

impl Value {
    pub fn read_json(node: &Node, values: &[Self]) -> Result<Self> {
        let ids = &node.children;
        let bytes = match node.tag {
            ATOM => {
                let text = node.text()?;
                let atom = Json::parse(text)?;
                if !matches!(atom, Json::Null | Json::Bool(_) | Json::Number(_))
                    || atom.stringify()? != text
                {
                    return Err(Invalid("invalid JSON atom"));
                }
                text.len()
            }
            STRING => {
                let [id] = ids.as_slice() else {
                    return Err(Invalid("invalid string"));
                };
                let name = values[*id].name()?.clone();
                let bytes = Json::String(name.name().to_owned()).stringify()?.len();
                return Ok(Self::Json {
                    bytes,
                    key: Some(name),
                });
            }
            OBJECT | ARRAY => {
                if node.tag == OBJECT && !ids.len().is_multiple_of(2) {
                    return Err(Invalid("incomplete JSON field"));
                }
                let mut previous = None;
                let mut size = 2usize
                    .checked_add(ids.len().saturating_sub(1))
                    .ok_or(Capacity)?;
                for (i, &id) in ids.iter().enumerate() {
                    check_cancelled()?;
                    if node.tag == OBJECT && i % 2 == 0 {
                        let Self::Json { key: Some(key), .. } = &values[id] else {
                            return Err(Invalid("invalid JSON key"));
                        };
                        if previous.is_some_and(|p| p >= key) {
                            return Err(Invalid("unordered JSON keys"));
                        }
                        previous = Some(key);
                    }
                    size = size.checked_add(values[id].json_bytes()?).ok_or(Capacity)?;
                }
                size
            }
            _ => return Err(Invalid("not a JSON node")),
        };
        Ok(Self::Json { bytes, key: None })
    }

    fn json_bytes(&self) -> Result<usize> {
        match self {
            Self::Json { bytes, .. } => Ok(*bytes),
            _ => Err(Invalid("expected JSON")),
        }
    }
}

impl From<JsonError> for StreamError {
    fn from(error: JsonError) -> Self {
        match error {
            JsonError::Cancelled(e) => Self::Cancelled(e),
            JsonError::Invalid(reason) => Invalid(reason),
        }
    }
}
