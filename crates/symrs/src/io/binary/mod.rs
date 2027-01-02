//! `SYMS` v1: a stream of individually checksummed, dictionary-dependent frames.
//! Use one encoder and one decoder per ordered stream. Failed operations do not
//! advance either dictionary. Start a fresh pair for a new independent stream.
//! CRC-32 detects corruption and accidental stream mismatches, not forgery.
//!
//! Each frame is `SYMS`, version and kind (u16 LE), previous frame CRC (u32 LE,
//! initially zero), payload size (u64 LE), payload, then IEEE CRC-32 (u32 LE)
//! of every preceding byte of this frame. Kinds 1, 2 and 3 denote expression,
//! polynomial and canonical JSON. The payload starts with the root ID followed
//! by new definitions in left-to-right DFS postorder. IDs start at zero and
//! are implicit. Each definition is a tag byte, child count, child IDs, byte
//! count and bytes. Counts and IDs use minimal unsigned LEB128. Only backwards
//! edges are legal; repeated nodes use the existing ID, never a new definition.

mod frame;
mod graph;
mod json;
mod symbolic;

#[cfg(test)]
mod tests;

use symrs_algebra::Polynomial;
use symrs_core::{Cancelled, Expr, Symbol};

use self::frame::Kind;
use self::graph::{
    ARRAY, ATOM, Dictionary, FUNCTION, NAME, NONZERO, Node, OBJECT, POLYNOMIAL, POW, PREDICATE,
    RATIONAL, RATIONAL_POW, STRING, TERM, Value,
};
use StreamError::Invalid;

/// Failure of one stream operation. The same stream can be retried.
#[derive(Debug, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum StreamError {
    #[error(transparent)]
    Cancelled(#[from] Cancelled),
    #[error("unsupported SYMS version {0}")]
    Version(u16),
    #[error("unexpected SYMS value kind")]
    Kind,
    #[error("SYMS frame checksum mismatch")]
    Checksum,
    #[error("SYMS frame does not follow the preceding frame")]
    History,
    #[error("SYMS length or allocation overflow")]
    Capacity,
    #[error("invalid SYMS value: {0}")]
    Invalid(&'static str),
}

type Result<T> = std::result::Result<T, StreamError>;

/// Counts of committed frames and distinct definitions, including name records.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StreamStats {
    pub frames: usize,
    pub nodes: usize,
    /// Distinct UTF-8 names shared by symbolic values and JSON strings.
    pub symbols: usize,
}

/// Stateful encoder. Equal subgraphs need not share allocation identity.
#[derive(Default)]
pub struct StreamEncoder {
    dictionary: Dictionary,
}

/// Stateful decoder. Supply exactly one frame per call, in transmission order.
#[derive(Default)]
pub struct StreamDecoder {
    dictionary: Dictionary,
    values: Vec<Value>,
    json_limit: Option<usize>,
}

impl StreamEncoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    #[must_use]
    pub fn stats(&self) -> StreamStats {
        self.dictionary.stats()
    }

    /// Encode exact structure, including all domain conditions.
    pub fn encode_expr(&mut self, value: &Expr) -> Result<Vec<u8>> {
        self.encode(Kind::Expr, |dict| dict.expression(value))
    }

    /// Intern the ambient ring's names, terms and sparse polynomial root.
    pub fn encode_polynomial(&mut self, value: &Polynomial) -> Result<Vec<u8>> {
        self.encode(Kind::Polynomial, |dict| dict.polynomial(value))
    }

    /// Intern a compact, canonical JSON document and its subtrees.
    pub fn encode_json(&mut self, text: &str) -> Result<Vec<u8>> {
        self.encode(Kind::Json, |dict| dict.json(text))
    }

    fn encode(
        &mut self,
        kind: Kind,
        build: impl FnOnce(&mut Dictionary) -> Result<usize>,
    ) -> Result<Vec<u8>> {
        self.dictionary.transaction(|dict, start, previous| {
            let root = build(dict)?;
            let (bytes, checksum) = frame::write(kind, previous, root, dict.since(start))?;
            Ok((bytes, checksum))
        })
    }
}

impl StreamDecoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    #[must_use]
    pub fn stats(&self) -> StreamStats {
        self.dictionary.stats()
    }

    /// Reject JSON expansions over `bytes` before allocating the output.
    /// No limit is imposed by default. Set one for untrusted compressed data.
    #[must_use]
    pub fn with_max_json_bytes(mut self, bytes: usize) -> Self {
        self.json_limit = Some(bytes);
        self
    }

    /// Restore a DAG. Repeated references share the same kernel node.
    pub fn decode_expr(&mut self, bytes: &[u8]) -> Result<Expr> {
        self.decode(bytes, Kind::Expr, |_, values, root| values[root].expr())
    }

    /// Restore a polynomial without projecting away any unused variables.
    pub fn decode_polynomial(&mut self, bytes: &[u8]) -> Result<Polynomial> {
        self.decode(bytes, Kind::Polynomial, |_, values, root| {
            values[root].polynomial()
        })
    }

    /// Validate a domain schema before committing the canonical JSON graph.
    /// The callback does not run until framing and graph validation succeed.
    pub fn decode_json_with<T>(
        &mut self,
        bytes: &[u8],
        validate: impl FnOnce(&str) -> Result<T>,
    ) -> Result<T> {
        let limit = self.json_limit.unwrap_or(usize::MAX);
        self.decode(bytes, Kind::Json, |dict, values, root| {
            let text = dict.render_json(values, root, limit)?;
            validate(&text)
        })
    }

    fn decode<T>(
        &mut self,
        bytes: &[u8],
        kind: Kind,
        select: impl FnOnce(&Dictionary, &[Value], usize) -> Result<T>,
    ) -> Result<T> {
        let values = &mut self.values;
        let result = self.dictionary.transaction(|dict, start, previous| {
            let (root, checksum) = frame::read(bytes, kind, previous, dict)?;
            dict.validate_order(start, root)?;
            for node in dict.since(start) {
                symrs_core::check_cancelled()?;
                values.push(Value::read(node, values)?);
            }
            Ok((select(dict, values, root)?, checksum))
        });
        values.truncate(self.dictionary.stats().nodes);
        result
    }
}

impl Value {
    fn read(node: &Node, values: &[Self]) -> Result<Self> {
        if !node.data.is_empty()
            && !matches!(node.tag, NAME | RATIONAL | POW | RATIONAL_POW | TERM | ATOM)
        {
            return Err(Invalid("unexpected node data"));
        }
        if !node.children.is_empty() && matches!(node.tag, NAME | TERM | ATOM) {
            return Err(Invalid("unexpected leaf edges"));
        }
        match node.tag {
            NAME => Ok(Self::Name(Symbol::new(node.text()?))),
            RATIONAL..=FUNCTION => Self::read_expression(node, values),
            NONZERO | PREDICATE => Self::read_guard(node, values),
            TERM => Self::read_term(&node.data),
            POLYNOMIAL => Self::read_polynomial(node, values),
            ATOM | ARRAY | OBJECT | STRING => Self::read_json(node, values),
            _ => Err(Invalid("unknown definition tag")),
        }
    }
}
