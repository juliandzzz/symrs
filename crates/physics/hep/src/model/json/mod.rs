//! Exact JSON codec for particle models.
//!
//! The document layout is stable and human-readable: a model object with
//! `name`, `particles`, and `vertices`; particles and vertices are structured
//! objects with fixed field order. Expressions use explicit tagged objects
//! (`rational`, `symbol`, `add`, `mul`, `pow`, `rational_pow`, `function`) and
//! carry their own domain conditions (`non_zero`, `predicate`).
//!
//! The parser accepts strict JSON only (no comments, trailing commas,
//! duplicate keys, or trailing data). Missing, unknown, or mistyped fields
//! are rejected with a JSON-path diagnostic; expressions are rebuilt through
//! the canonical `symrs-core` constructors, so equivalent spellings decode to
//! the same model and re-encoding is deterministic.

mod parser;
mod schema;
#[cfg(test)]
mod tests;
mod value;

use super::{Model, ModelError};

use self::parser::parse_document;
use self::schema::{ModelDocument, decode_model_document, model_to_json_value};
use self::value::write_json_value;

impl Model {
    /// Serializes this model as deterministic, pretty-printed JSON.
    pub fn to_json(&self) -> String {
        let mut output = String::new();
        write_json_value(
            &model_to_json_value(&self.name, &self.particles, &self.vertices),
            0,
            &mut output,
        );
        output.push('\n');
        output
    }

    /// Parses a model document. Syntax and schema errors are reported as
    /// [`ModelError::Json`]; equivalent non-canonical expressions (for
    /// example an unreduced rational or an integer power of one) are
    /// normalized to their canonical `symrs-core` form. Physical validation
    /// errors are returned unchanged from [`Model::new`].
    pub fn from_json(source: &str) -> Result<Self, ModelError> {
        let document = parse_document(source).map_err(ModelError::Json)?;
        let ModelDocument {
            name,
            particles,
            vertices,
        } = decode_model_document(&document)?;
        Model::new(name, particles, vertices)
    }
}
