use std::{collections::BTreeMap, fmt::Write as _, str::FromStr};

use crate::lattice::{irreps::LatticeInterpolator, wick::WickField};

use super::{CorrelatorSample, CorrelatorSeries, ExchangeError, ExchangeOperator, LatticeExchange};
use super::{
    json::{self, Value, write_string},
    profile::{encode_index, parse_index},
};

const SCHEMA: &str = "symrs.lattice.exchange/1";

/// Read portable JSON with `schema: "symrs.lattice.exchange/1"`.
///
/// # Errors
/// Rejects malformed JSON, unknown properties or versions, and invalid domain data.
pub fn parse_exchange_json(text: &str) -> Result<LatticeExchange, ExchangeError> {
    let mut root = Object::read(json::parse(text)?)?;
    if string(root.take("schema")?)? != SCHEMA {
        return Err(invalid("unsupported portable JSON schema"));
    }
    let operators = list(root.take("operators")?, operator)?;
    let correlators = list(root.take("correlators")?, correlator)?;
    root.finish()?;
    LatticeExchange::new(operators, correlators)
}

/// Write portable JSON. This is not a native Grid/GPT file.
///
/// # Errors
/// Rejects documents whose encoded size exceeds the exchange limit.
pub fn write_exchange_json(data: &LatticeExchange) -> Result<String, ExchangeError> {
    let mut out = String::new();
    out.push_str(r#"{"schema":"#);
    write_string(&mut out, SCHEMA);
    out.push_str(r#", "operators":"#);
    write_list(&mut out, data.operators(), write_operator);
    out.push_str(r#", "correlators":"#);
    write_list(&mut out, data.correlators(), write_correlator);
    out.push('}');
    if out.len() > super::MAX_EXCHANGE_BYTES {
        return Err(ExchangeError::Limit("document bytes"));
    }
    Ok(out)
}

fn operator(value: Value<'_>) -> Result<ExchangeOperator, ExchangeError> {
    let mut object = Object::read(value)?;
    let id = string(object.take("id")?)?;
    let momentum = list(object.take("momentum")?, number::<i64>)?
        .try_into()
        .map_err(|_| invalid("momentum must contain exactly three integers"))?;
    let interpolate = object
        .0
        .remove("interpolator")
        .map(interpolator)
        .transpose()?;
    let fields = object
        .0
        .remove("fields")
        .map(|v| list(v, field))
        .transpose()?;
    object.finish()?;
    ExchangeOperator::new(id, momentum, interpolate, fields)
}

fn interpolator(value: Value<'_>) -> Result<LatticeInterpolator, ExchangeError> {
    let mut object = Object::read(value)?;
    let spin = number(object.take("twice_spin")?)?;
    let parity = number(object.take("parity")?)?;
    let derivatives = number(object.take("derivatives")?)?;
    object.finish()?;
    Ok(LatticeInterpolator::new(spin, parity, derivatives)?)
}

fn field(value: Value<'_>) -> Result<WickField, ExchangeError> {
    let mut object = Object::read(value)?;
    let flavor = string(object.take("flavor")?)?;
    let site = string(object.take("site")?)?;
    let spin = parse_index(&string(object.take("spin")?)?)?;
    let color = parse_index(&string(object.take("color")?)?)?;
    let Value::Bool(barred) = object.take("barred")? else {
        return Err(invalid("barred must be a Boolean"));
    };
    let vertex = string(object.take("vertex")?)?;
    object.finish()?;
    Ok(WickField::new(flavor, site, spin, color, barred, vertex)?)
}

fn correlator(value: Value<'_>) -> Result<CorrelatorSeries, ExchangeError> {
    let mut object = Object::read(value)?;
    let source = string(object.take("source")?)?;
    let sink = string(object.take("sink")?)?;
    let samples = list(object.take("samples")?, sample)?;
    object.finish()?;
    CorrelatorSeries::new(source, sink, samples)
}

fn sample(value: Value<'_>) -> Result<CorrelatorSample, ExchangeError> {
    let Value::Array(values) = value else {
        return Err(invalid("expected a sample array"));
    };
    let [t, re, im] = values
        .try_into()
        .map_err(|_| invalid("expected sample [time, real, imag]"))?;
    Ok(CorrelatorSample {
        time: number(t)?,
        real: number(re)?,
        imag: number(im)?,
    })
}

fn write_operator(out: &mut String, op: &ExchangeOperator) {
    out.push_str(r#"{"id":"#);
    write_string(out, op.id());
    let [x, y, z] = op.momentum();
    write!(out, r#", "momentum":[{x},{y},{z}]"#).expect("writing to String cannot fail");
    if let Some(interp) = op.interpolator() {
        write!(
            out,
            r#", "interpolator":{{"twice_spin":{}, "parity":{}, "derivatives":{}}}"#,
            interp.twice_spin(),
            interp.parity(),
            interp.derivatives()
        )
        .expect("writing to String cannot fail");
    }
    if let Some(fields) = op.fields() {
        out.push_str(r#", "fields":"#);
        write_list(out, fields, write_field);
    }
    out.push('}');
}

fn write_field(out: &mut String, field: &WickField) {
    let spin = encode_index(field.spin());
    let color = encode_index(field.color());
    write!(out, r#"{{"barred":{}"#, field.barred()).expect("writing to String cannot fail");
    for (name, value) in [
        ("flavor", field.flavor().as_ref()),
        ("site", field.site().as_ref()),
        ("spin", &spin),
        ("color", &color),
        ("vertex", field.vertex().as_ref()),
    ] {
        write!(out, r#", "{name}":"#).expect("writing to String cannot fail");
        write_string(out, value);
    }
    out.push('}');
}

fn write_correlator(out: &mut String, series: &CorrelatorSeries) {
    out.push_str(r#"{"source":"#);
    write_string(out, series.source());
    out.push_str(r#", "sink":"#);
    write_string(out, series.sink());
    out.push_str(r#", "samples":"#);
    write_list(out, series.samples(), |out, s| {
        write!(out, "[{},{:?},{:?}]", s.time, s.real, s.imag)
            .expect("writing to String cannot fail");
    });
    out.push('}');
}

fn write_list<T>(out: &mut String, values: &[T], write_item: impl Fn(&mut String, &T)) {
    out.push('[');
    for (index, item) in values.iter().enumerate() {
        if index != 0 {
            out.push(',');
        }
        write_item(out, item);
    }
    out.push(']');
}

struct Object<'a>(BTreeMap<String, Value<'a>>);

impl<'a> Object<'a> {
    fn read(value: Value<'a>) -> Result<Self, ExchangeError> {
        if let Value::Object(object) = value {
            Ok(Self(object))
        } else {
            Err(invalid("expected JSON object"))
        }
    }
    fn take(&mut self, field: &str) -> Result<Value<'a>, ExchangeError> {
        self.0
            .remove(field)
            .ok_or_else(|| ExchangeError::Schema(format!("missing JSON property {field}")))
    }
    fn finish(self) -> Result<(), ExchangeError> {
        if let Some((name, _)) = self.0.first_key_value() {
            Err(ExchangeError::Schema(format!(
                "unknown JSON property {name}"
            )))
        } else {
            Ok(())
        }
    }
}

fn number<T: FromStr>(value: Value<'_>) -> Result<T, ExchangeError> {
    if let Value::Number(raw) = value {
        raw.parse()
            .map_err(|_| invalid("numeric value outside the supported range or type"))
    } else {
        Err(invalid("expected JSON number"))
    }
}

fn string(value: Value<'_>) -> Result<String, ExchangeError> {
    if let Value::Text(value) = value {
        Ok(value)
    } else {
        Err(invalid("expected JSON string"))
    }
}

fn list<'a, T>(
    value: Value<'a>,
    parse: impl Fn(Value<'a>) -> Result<T, ExchangeError>,
) -> Result<Vec<T>, ExchangeError> {
    if let Value::Array(values) = value {
        values.into_iter().map(parse).collect()
    } else {
        Err(invalid("expected JSON array"))
    }
}

fn invalid(message: &str) -> ExchangeError {
    ExchangeError::Schema(message.into())
}
