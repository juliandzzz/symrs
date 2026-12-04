//! Deterministic parsing, pretty-printing, and versioned serialization for Expr.
//!
//! The standard grammar uses exact integer/rational literals and explicit
//! multiplication. The Mathematica mode adds bracketed applications, contexts,
//! implicit products, exact decimal literals, and general power syntax.

use thiserror::Error;

use crate::ExprError;

mod mathematica;
pub(crate) use mathematica::EllipticParameterHead;
mod mathml;
mod parser;
mod printer;
mod text;

pub use mathml::to_mathml;

pub use parser::{
    ParseMode, deserialize_expr, deserialize_expr_with_limits, parse_expr, parse_expr_with_limits,
    parse_expr_with_mode, parse_mathematica,
};
pub use printer::{
    pretty_expr, pretty_expr_with_limits, serialize_expr, serialize_expr_with_limits,
};
pub use text::{FormatOptions, format_expr, to_mathematica};

/// The maximum numeric-base exponent accepted by default when parsing powers.
pub const DEFAULT_EXPR_IO_MAX_NUMERIC_POWER_EXPONENT: u32 = 64;

/// Default limits for parsing, formatting, and serialization at data boundaries.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ExprIoLimits {
    /// Maximum UTF-8 input or output size.
    pub max_bytes: usize,
    /// Maximum expression and guard nodes processed.
    pub max_nodes: usize,
    /// Maximum recursive expression nesting.
    pub max_depth: usize,
    /// Maximum UTF-8 bytes in a symbol, function, or predicate name.
    pub max_string_bytes: usize,
    /// Maximum decimal digits in an integer literal.
    pub max_integer_digits: usize,
    /// Maximum u32 exponent evaluated for a nontrivial exact rational base.
    pub max_numeric_power_exponent: u32,
}

impl Default for ExprIoLimits {
    fn default() -> Self {
        Self {
            max_bytes: 1_048_576,
            max_nodes: 100_000,
            max_depth: 256,
            max_string_bytes: 65_536,
            max_integer_digits: 4096,
            max_numeric_power_exponent: DEFAULT_EXPR_IO_MAX_NUMERIC_POWER_EXPONENT,
        }
    }
}

/// A resource bound exceeded by expression input or output.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum ExprIoResource {
    /// Input text exceeded its byte limit.
    InputBytes,
    /// Printed or serialized output exceeded its byte limit.
    OutputBytes,
    /// Too many expressions or guards were processed.
    Nodes,
    /// Expression nesting exceeded its limit.
    Depth,
    /// A name exceeded its UTF-8 byte limit.
    StringBytes,
    /// An integer literal exceeded its decimal digit limit.
    IntegerDigits,
    /// A numeric-base power exceeded its configured exponent limit.
    NumericPowerExponent,
}

/// An error while parsing, printing, or serializing an expression.
#[derive(Clone, Debug, Error, Eq, PartialEq)]
#[non_exhaustive]
pub enum ExprIoError {
    /// The input is malformed at the reported UTF-8 byte offset.
    #[error("invalid expression syntax at byte {offset}")]
    InvalidSyntax { offset: usize },
    /// A serialized expression uses an unsupported version.
    #[error("unsupported expression serialization version")]
    UnsupportedVersion,
    /// The serialized input describes a non-canonical or lossy expression tree.
    #[error("serialized expression is not canonical")]
    NonCanonicalSerialization,
    /// A resource limit was exceeded.
    #[error("expression I/O resource limit exceeded: {resource:?} (limit {limit})")]
    ResourceLimit {
        /// The bound that was reached.
        resource: ExprIoResource,
        /// The configured maximum.
        limit: usize,
    },
    /// A parsed exact expression violates a constructor invariant.
    #[error(transparent)]
    Expression(#[from] ExprError),
}

fn check_input_size(input: &str, limits: ExprIoLimits) -> Result<(), ExprIoError> {
    if input.len() > limits.max_bytes {
        return Err(ExprIoError::ResourceLimit {
            resource: ExprIoResource::InputBytes,
            limit: limits.max_bytes,
        });
    }
    Ok(())
}

#[derive(Clone, Copy)]
struct Budget {
    limits: ExprIoLimits,
    nodes: usize,
    depth: usize,
}

impl Budget {
    fn new(limits: ExprIoLimits) -> Self {
        Self {
            limits,
            nodes: 0,
            depth: 0,
        }
    }

    fn bump_node(&mut self) -> Result<(), ExprIoError> {
        if self.nodes >= self.limits.max_nodes {
            return Err(ExprIoError::ResourceLimit {
                resource: ExprIoResource::Nodes,
                limit: self.limits.max_nodes,
            });
        }
        self.nodes += 1;
        Ok(())
    }

    fn enter(&mut self) -> Result<(), ExprIoError> {
        if self.depth >= self.limits.max_depth {
            return Err(ExprIoError::ResourceLimit {
                resource: ExprIoResource::Depth,
                limit: self.limits.max_depth,
            });
        }
        self.depth += 1;
        Ok(())
    }

    fn leave(&mut self) {
        self.depth -= 1;
    }

    fn check_string(&self, value: &str) -> Result<(), ExprIoError> {
        if value.len() > self.limits.max_string_bytes {
            return Err(ExprIoError::ResourceLimit {
                resource: ExprIoResource::StringBytes,
                limit: self.limits.max_string_bytes,
            });
        }
        Ok(())
    }

    fn check_integer_digits(&self, digits: usize) -> Result<(), ExprIoError> {
        if digits > self.limits.max_integer_digits {
            return Err(ExprIoError::ResourceLimit {
                resource: ExprIoResource::IntegerDigits,
                limit: self.limits.max_integer_digits,
            });
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests;
