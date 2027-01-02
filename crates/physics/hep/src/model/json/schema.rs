//! Model schema encoding and decoding over the JSON value tree.

use std::str::FromStr;

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::Zero;
use symrs_core::{DomainCondition, Expr, ExprView};

use crate::model::{
    ColorRepresentation, InteractionVertex, ModelError, Particle, Spin, Statistics,
};

use super::value::JsonValue;

pub(super) fn model_to_json_value(
    name: &str,
    particles: &[Particle],
    vertices: &[InteractionVertex],
) -> JsonValue {
    JsonValue::object([
        ("name", JsonValue::String(name.to_owned())),
        (
            "particles",
            JsonValue::Array(particles.iter().map(particle_to_json_value).collect()),
        ),
        (
            "vertices",
            JsonValue::Array(vertices.iter().map(vertex_to_json_value).collect()),
        ),
    ])
}

fn particle_to_json_value(particle: &Particle) -> JsonValue {
    JsonValue::object([
        ("name", JsonValue::String(particle.name.clone())),
        ("anti_name", JsonValue::String(particle.anti_name.clone())),
        ("pdg", JsonValue::Number(particle.pdg.to_string())),
        (
            "spin",
            JsonValue::String(spin_tag(particle.spin).to_owned()),
        ),
        (
            "statistics",
            JsonValue::String(statistics_tag(particle.statistics).to_owned()),
        ),
        (
            "color",
            JsonValue::String(color_tag(particle.color).to_owned()),
        ),
        ("mass", expr_to_json_value(&particle.mass)),
        (
            "propagator_numerator",
            expr_to_json_value(&particle.propagator_numerator),
        ),
        (
            "propagator_denominator",
            expr_to_json_value(&particle.propagator_denominator),
        ),
    ])
}

fn vertex_to_json_value(vertex: &InteractionVertex) -> JsonValue {
    JsonValue::object([
        (
            "particles",
            JsonValue::Array(
                vertex
                    .particles
                    .iter()
                    .map(|name| JsonValue::String(name.clone()))
                    .collect(),
            ),
        ),
        ("coupling", expr_to_json_value(&vertex.coupling)),
        ("lorentz_factor", expr_to_json_value(&vertex.lorentz_factor)),
        ("color_factor", expr_to_json_value(&vertex.color_factor)),
    ])
}

pub(super) fn expr_to_json_value(expr: &Expr) -> JsonValue {
    let mut fields: Vec<(&'static str, JsonValue)> = Vec::with_capacity(4);
    match expr.view() {
        ExprView::Rational(value) => {
            fields.push(("kind", JsonValue::String("rational".to_owned())));
            fields.push(("num", JsonValue::String(value.numer().to_string())));
            fields.push(("den", JsonValue::String(value.denom().to_string())));
        }
        ExprView::Symbol(symbol) => {
            fields.push(("kind", JsonValue::String("symbol".to_owned())));
            fields.push(("name", JsonValue::String(symbol.name().to_owned())));
        }
        ExprView::Add(terms) => {
            fields.push(("kind", JsonValue::String("add".to_owned())));
            fields.push((
                "terms",
                JsonValue::Array(terms.iter().map(expr_to_json_value).collect()),
            ));
        }
        ExprView::Mul(factors) => {
            fields.push(("kind", JsonValue::String("mul".to_owned())));
            fields.push((
                "factors",
                JsonValue::Array(factors.iter().map(expr_to_json_value).collect()),
            ));
        }
        ExprView::Pow { base, exponent } => {
            fields.push(("kind", JsonValue::String("pow".to_owned())));
            fields.push(("base", expr_to_json_value(base)));
            fields.push(("exponent", JsonValue::String(exponent.to_string())));
        }
        ExprView::RationalPow { base, exponent } => {
            fields.push(("kind", JsonValue::String("rational_pow".to_owned())));
            fields.push(("base", expr_to_json_value(base)));
            fields.push(("exponent", rational_to_json_value(exponent)));
        }
        ExprView::Function { function, args } => {
            fields.push(("kind", JsonValue::String("function".to_owned())));
            fields.push(("name", JsonValue::String(function.name().to_owned())));
            fields.push((
                "args",
                JsonValue::Array(args.iter().map(expr_to_json_value).collect()),
            ));
        }
    }
    let conditions = own_conditions(expr);
    if !conditions.is_empty() {
        fields.push((
            "conditions",
            JsonValue::Array(conditions.iter().map(condition_to_json_value).collect()),
        ));
    }
    JsonValue::object(fields)
}

fn rational_to_json_value(value: &BigRational) -> JsonValue {
    JsonValue::object([
        ("num", JsonValue::String(value.numer().to_string())),
        ("den", JsonValue::String(value.denom().to_string())),
    ])
}

/// Returns the conditions introduced at this node rather than inherited from
/// its operands. Reconstructing the node from its operands re-derives the
/// inherited subset, so only this residue needs to be stored.
fn own_conditions(expr: &Expr) -> Vec<DomainCondition> {
    let mut own = expr.domain_conditions().to_vec();
    for child in expr.children() {
        for condition in child.domain_conditions() {
            if let Some(index) = own.iter().position(|existing| existing == condition) {
                own.remove(index);
            }
        }
    }
    own
}

fn condition_to_json_value(condition: &DomainCondition) -> JsonValue {
    match condition {
        DomainCondition::NonZero(value) => JsonValue::object([
            ("kind", JsonValue::String("non_zero".to_owned())),
            ("expr", expr_to_json_value(value)),
        ]),
        DomainCondition::Predicate { name, args } => JsonValue::object([
            ("kind", JsonValue::String("predicate".to_owned())),
            ("name", JsonValue::String(name.to_string())),
            (
                "args",
                JsonValue::Array(args.iter().map(expr_to_json_value).collect()),
            ),
        ]),
    }
}

fn spin_tag(spin: Spin) -> &'static str {
    match spin {
        Spin::Scalar => "scalar",
        Spin::Fermion => "fermion",
        Spin::Vector => "vector",
    }
}

fn statistics_tag(statistics: Statistics) -> &'static str {
    match statistics {
        Statistics::Boson => "boson",
        Statistics::Fermion => "fermion",
    }
}

fn color_tag(color: ColorRepresentation) -> &'static str {
    match color {
        ColorRepresentation::Singlet => "singlet",
        ColorRepresentation::Fundamental => "fundamental",
        ColorRepresentation::AntiFundamental => "anti_fundamental",
        ColorRepresentation::Adjoint => "adjoint",
    }
}

fn json_error(path: &str, message: impl std::fmt::Display) -> ModelError {
    ModelError::Json(format!("{path}: {message}"))
}

fn as_object<'v>(
    value: &'v JsonValue,
    path: &str,
) -> Result<&'v [(String, JsonValue)], ModelError> {
    match value {
        JsonValue::Object(fields) => Ok(fields),
        _ => Err(json_error(path, "expected an object")),
    }
}

fn field<'v>(
    fields: &'v [(String, JsonValue)],
    name: &str,
    path: &str,
) -> Result<&'v JsonValue, ModelError> {
    fields
        .iter()
        .find(|(key, _)| key == name)
        .map(|(_, value)| value)
        .ok_or_else(|| json_error(&format!("{path}.{name}"), "missing field"))
}

fn check_fields(
    fields: &[(String, JsonValue)],
    allowed: &[&str],
    path: &str,
) -> Result<(), ModelError> {
    for (key, _) in fields {
        if !allowed.contains(&key.as_str()) {
            return Err(json_error(&format!("{path}.{key}"), "unknown field"));
        }
    }
    Ok(())
}

fn as_string<'v>(value: &'v JsonValue, path: &str) -> Result<&'v str, ModelError> {
    match value {
        JsonValue::String(text) => Ok(text),
        _ => Err(json_error(path, "expected a string")),
    }
}

fn as_array<'v>(value: &'v JsonValue, path: &str) -> Result<&'v [JsonValue], ModelError> {
    match value {
        JsonValue::Array(items) => Ok(items),
        _ => Err(json_error(path, "expected an array")),
    }
}

/// Schema fields decoded from JSON, before physical validation by [`Model::new`].
pub(super) struct ModelDocument {
    pub(super) name: String,
    pub(super) particles: Vec<Particle>,
    pub(super) vertices: Vec<InteractionVertex>,
}

pub(super) fn decode_model_document(value: &JsonValue) -> Result<ModelDocument, ModelError> {
    let fields = as_object(value, "$")?;
    check_fields(fields, &["name", "particles", "vertices"], "$")?;
    let name = as_string(field(fields, "name", "$")?, "$.name")?.to_owned();
    let particles = as_array(field(fields, "particles", "$")?, "$.particles")?
        .iter()
        .enumerate()
        .map(|(index, particle)| decode_particle(particle, &format!("$.particles[{index}]")))
        .collect::<Result<Vec<_>, _>>()?;
    let vertices = as_array(field(fields, "vertices", "$")?, "$.vertices")?
        .iter()
        .enumerate()
        .map(|(index, vertex)| decode_vertex(vertex, &format!("$.vertices[{index}]")))
        .collect::<Result<Vec<_>, _>>()?;
    Ok(ModelDocument {
        name,
        particles,
        vertices,
    })
}

fn decode_particle(value: &JsonValue, path: &str) -> Result<Particle, ModelError> {
    let fields = as_object(value, path)?;
    check_fields(
        fields,
        &[
            "name",
            "anti_name",
            "pdg",
            "spin",
            "statistics",
            "color",
            "mass",
            "propagator_numerator",
            "propagator_denominator",
        ],
        path,
    )?;
    Ok(Particle {
        name: as_string(field(fields, "name", path)?, &format!("{path}.name"))?.to_owned(),
        anti_name: as_string(
            field(fields, "anti_name", path)?,
            &format!("{path}.anti_name"),
        )?
        .to_owned(),
        pdg: as_i32(field(fields, "pdg", path)?, &format!("{path}.pdg"))?,
        spin: decode_spin(field(fields, "spin", path)?, &format!("{path}.spin"))?,
        statistics: decode_statistics(
            field(fields, "statistics", path)?,
            &format!("{path}.statistics"),
        )?,
        color: decode_color(field(fields, "color", path)?, &format!("{path}.color"))?,
        mass: decode_expr(field(fields, "mass", path)?, &format!("{path}.mass"))?,
        propagator_numerator: decode_expr(
            field(fields, "propagator_numerator", path)?,
            &format!("{path}.propagator_numerator"),
        )?,
        propagator_denominator: decode_expr(
            field(fields, "propagator_denominator", path)?,
            &format!("{path}.propagator_denominator"),
        )?,
    })
}

fn decode_vertex(value: &JsonValue, path: &str) -> Result<InteractionVertex, ModelError> {
    let fields = as_object(value, path)?;
    check_fields(
        fields,
        &["particles", "coupling", "lorentz_factor", "color_factor"],
        path,
    )?;
    let particles = as_array(
        field(fields, "particles", path)?,
        &format!("{path}.particles"),
    )?
    .iter()
    .enumerate()
    .map(|(index, particle)| {
        as_string(particle, &format!("{path}.particles[{index}]")).map(str::to_owned)
    })
    .collect::<Result<Vec<_>, _>>()?;
    Ok(InteractionVertex {
        particles,
        coupling: decode_expr(
            field(fields, "coupling", path)?,
            &format!("{path}.coupling"),
        )?,
        lorentz_factor: decode_expr(
            field(fields, "lorentz_factor", path)?,
            &format!("{path}.lorentz_factor"),
        )?,
        color_factor: decode_expr(
            field(fields, "color_factor", path)?,
            &format!("{path}.color_factor"),
        )?,
    })
}

pub(super) fn decode_expr(value: &JsonValue, path: &str) -> Result<Expr, ModelError> {
    let fields = as_object(value, path)?;
    let kind = as_string(field(fields, "kind", path)?, &format!("{path}.kind"))?;
    let expr = match kind {
        "rational" => {
            check_fields(fields, &["kind", "num", "den", "conditions"], path)?;
            let numerator = decode_bigint(field(fields, "num", path)?, &format!("{path}.num"))?;
            let denominator = decode_bigint(field(fields, "den", path)?, &format!("{path}.den"))?;
            let value = rational_from_parts(numerator, denominator, path)?;
            Expr::from_rational(value).map_err(|error| json_error(path, error))?
        }
        "symbol" => {
            check_fields(fields, &["kind", "name", "conditions"], path)?;
            Expr::symbol(as_string(
                field(fields, "name", path)?,
                &format!("{path}.name"),
            )?)
        }
        "add" => {
            check_fields(fields, &["kind", "terms", "conditions"], path)?;
            let terms = decode_expr_array(field(fields, "terms", path)?, &format!("{path}.terms"))?;
            Expr::add(terms)
        }
        "mul" => {
            check_fields(fields, &["kind", "factors", "conditions"], path)?;
            let factors =
                decode_expr_array(field(fields, "factors", path)?, &format!("{path}.factors"))?;
            Expr::mul(factors)
        }
        "pow" => {
            check_fields(fields, &["kind", "base", "exponent", "conditions"], path)?;
            let base = decode_expr(field(fields, "base", path)?, &format!("{path}.base"))?;
            let exponent = decode_bigint(
                field(fields, "exponent", path)?,
                &format!("{path}.exponent"),
            )?;
            Expr::pow(base, exponent).map_err(|error| json_error(path, error))?
        }
        "rational_pow" => {
            check_fields(fields, &["kind", "base", "exponent", "conditions"], path)?;
            let base = decode_expr(field(fields, "base", path)?, &format!("{path}.base"))?;
            let exponent = decode_rational(
                field(fields, "exponent", path)?,
                &format!("{path}.exponent"),
            )?;
            Expr::pow_rational(base, exponent).map_err(|error| json_error(path, error))?
        }
        "function" => {
            check_fields(fields, &["kind", "name", "args", "conditions"], path)?;
            let name = as_string(field(fields, "name", path)?, &format!("{path}.name"))?;
            let args = decode_expr_array(field(fields, "args", path)?, &format!("{path}.args"))?;
            Expr::apply(name, args)
        }
        other => {
            return Err(json_error(
                path,
                format!(
                    "unknown expression kind {other:?}; expected rational, symbol, add, mul, pow, rational_pow, or function"
                ),
            ));
        }
    };
    match fields.iter().find(|(key, _)| key == "conditions") {
        Some((_, conditions)) => {
            let conditions = decode_conditions(conditions, &format!("{path}.conditions"))?;
            if conditions.is_empty() {
                Ok(expr)
            } else {
                Ok(expr.with_conditions(conditions))
            }
        }
        None => Ok(expr),
    }
}

fn decode_expr_array(value: &JsonValue, path: &str) -> Result<Vec<Expr>, ModelError> {
    as_array(value, path)?
        .iter()
        .enumerate()
        .map(|(index, item)| decode_expr(item, &format!("{path}[{index}]")))
        .collect()
}

fn decode_conditions(value: &JsonValue, path: &str) -> Result<Vec<DomainCondition>, ModelError> {
    as_array(value, path)?
        .iter()
        .enumerate()
        .map(|(index, item)| decode_condition(item, &format!("{path}[{index}]")))
        .collect()
}

fn decode_condition(value: &JsonValue, path: &str) -> Result<DomainCondition, ModelError> {
    let fields = as_object(value, path)?;
    let kind = as_string(field(fields, "kind", path)?, &format!("{path}.kind"))?;
    match kind {
        "non_zero" => {
            check_fields(fields, &["kind", "expr"], path)?;
            let inner = decode_expr(field(fields, "expr", path)?, &format!("{path}.expr"))?;
            Ok(DomainCondition::NonZero(inner))
        }
        "predicate" => {
            check_fields(fields, &["kind", "name", "args"], path)?;
            let name = as_string(field(fields, "name", path)?, &format!("{path}.name"))?;
            let args = decode_expr_array(field(fields, "args", path)?, &format!("{path}.args"))?;
            Ok(DomainCondition::predicate(name, args))
        }
        other => Err(json_error(
            path,
            format!("unknown condition kind {other:?}; expected non_zero or predicate"),
        )),
    }
}

fn decode_bigint(value: &JsonValue, path: &str) -> Result<BigInt, ModelError> {
    let text = as_string(value, path)?;
    BigInt::from_str(text).map_err(|_| json_error(path, format!("invalid integer {text:?}")))
}

fn decode_rational(value: &JsonValue, path: &str) -> Result<BigRational, ModelError> {
    let fields = as_object(value, path)?;
    check_fields(fields, &["num", "den"], path)?;
    let numerator = decode_bigint(field(fields, "num", path)?, &format!("{path}.num"))?;
    let denominator = decode_bigint(field(fields, "den", path)?, &format!("{path}.den"))?;
    rational_from_parts(numerator, denominator, path)
}

fn rational_from_parts(
    numerator: BigInt,
    denominator: BigInt,
    path: &str,
) -> Result<BigRational, ModelError> {
    if denominator.is_zero() {
        return Err(json_error(path, "rational denominator must be nonzero"));
    }
    Ok(BigRational::new(numerator, denominator))
}

fn as_i32(value: &JsonValue, path: &str) -> Result<i32, ModelError> {
    match value {
        JsonValue::Number(text) => text
            .parse::<i32>()
            .map_err(|_| json_error(path, format!("expected a 32-bit integer, found {text:?}"))),
        _ => Err(json_error(path, "expected a number")),
    }
}

fn decode_spin(value: &JsonValue, path: &str) -> Result<Spin, ModelError> {
    match as_string(value, path)? {
        "scalar" => Ok(Spin::Scalar),
        "fermion" => Ok(Spin::Fermion),
        "vector" => Ok(Spin::Vector),
        other => Err(json_error(
            path,
            format!("unknown spin {other:?}; expected scalar, fermion, or vector"),
        )),
    }
}

fn decode_statistics(value: &JsonValue, path: &str) -> Result<Statistics, ModelError> {
    match as_string(value, path)? {
        "boson" => Ok(Statistics::Boson),
        "fermion" => Ok(Statistics::Fermion),
        other => Err(json_error(
            path,
            format!("unknown statistics {other:?}; expected boson or fermion"),
        )),
    }
}

fn decode_color(value: &JsonValue, path: &str) -> Result<ColorRepresentation, ModelError> {
    match as_string(value, path)? {
        "singlet" => Ok(ColorRepresentation::Singlet),
        "fundamental" => Ok(ColorRepresentation::Fundamental),
        "anti_fundamental" => Ok(ColorRepresentation::AntiFundamental),
        "adjoint" => Ok(ColorRepresentation::Adjoint),
        other => Err(json_error(
            path,
            format!(
                "unknown color representation {other:?}; expected singlet, fundamental, anti_fundamental, or adjoint"
            ),
        )),
    }
}
