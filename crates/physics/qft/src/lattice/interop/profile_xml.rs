use crate::lattice::{irreps::LatticeInterpolator, wick::WickField};

use super::{CorrelatorSample, CorrelatorSeries, ExchangeError, ExchangeOperator, LatticeExchange};
use super::{
    metadata::number,
    profile::{encode_index, parse_index},
    xml::{self, Element},
};

/// Read portable XML with root `<latticeExchange version="1">`.
///
/// # Errors
/// Rejects malformed XML, unknown elements or versions, and invalid domain data.
pub fn parse_exchange_xml(text: &str) -> Result<LatticeExchange, ExchangeError> {
    let root = xml::parse(text)?;
    if root.name != "latticeExchange"
        || !matches!(root.attributes.as_slice(), [(key, value)] if key == "version" && value == "1")
    {
        return Err(ExchangeError::Schema(
            r#"expected <latticeExchange version="1">"#.into(),
        ));
    }
    root.only_children(&["operators", "correlators"])?;
    let operators = list(root.require("operators")?, "operator", operator)?;
    let correlators = list(root.require("correlators")?, "correlator", correlator)?;
    LatticeExchange::new(operators, correlators)
}

/// Write portable XML. This is not a native HadSpec Redstar file.
///
/// # Errors
/// Rejects documents whose encoded size exceeds the exchange limit.
pub fn write_exchange_xml(data: &LatticeExchange) -> Result<String, ExchangeError> {
    let mut root = Element::container(
        "latticeExchange",
        vec![
            Element::container(
                "operators",
                data.operators().iter().map(write_operator).collect(),
            ),
            Element::container(
                "correlators",
                data.correlators().iter().map(write_correlator).collect(),
            ),
        ],
    );
    root.attributes.push(("version".into(), "1".into()));
    let output = root.document();
    if output.len() > super::MAX_EXCHANGE_BYTES {
        return Err(ExchangeError::Limit("document bytes"));
    }
    Ok(output)
}

fn operator(element: &Element) -> Result<ExchangeOperator, ExchangeError> {
    check(element, &["id", "momentum", "interpolator", "fields"])?;
    let id = element.require("id")?.raw_scalar()?.into();
    let momentum = list(element.require("momentum")?, "p", number::<i64>)?
        .try_into()
        .map_err(|_| {
            ExchangeError::Schema("momentum must contain exactly three integers".into())
        })?;
    let interpolate = element
        .optional("interpolator")?
        .map(interpolator)
        .transpose()?;
    let fields = element
        .optional("fields")?
        .map(|e| list(e, "field", field))
        .transpose()?;
    ExchangeOperator::new(id, momentum, interpolate, fields)
}

fn interpolator(element: &Element) -> Result<LatticeInterpolator, ExchangeError> {
    check(element, &["twice_spin", "parity", "derivatives"])?;
    Ok(LatticeInterpolator::new(
        number(element.require("twice_spin")?)?,
        number(element.require("parity")?)?,
        number(element.require("derivatives")?)?,
    )?)
}

fn field(element: &Element) -> Result<WickField, ExchangeError> {
    check(
        element,
        &["flavor", "site", "spin", "color", "barred", "vertex"],
    )?;
    Ok(WickField::new(
        element.require("flavor")?.raw_scalar()?,
        element.require("site")?.raw_scalar()?,
        parse_index(element.require("spin")?.raw_scalar()?)?,
        parse_index(element.require("color")?.raw_scalar()?)?,
        number(element.require("barred")?)?,
        element.require("vertex")?.raw_scalar()?,
    )?)
}

fn correlator(element: &Element) -> Result<CorrelatorSeries, ExchangeError> {
    check(element, &["source", "sink", "samples"])?;
    let source = element.require("source")?.raw_scalar()?.into();
    let sink = element.require("sink")?.raw_scalar()?.into();
    let samples = list(element.require("samples")?, "sample", sample)?;
    CorrelatorSeries::new(source, sink, samples)
}

fn sample(element: &Element) -> Result<CorrelatorSample, ExchangeError> {
    check(element, &["t", "re", "im"])?;
    Ok(CorrelatorSample {
        time: number(element.require("t")?)?,
        real: number(element.require("re")?)?,
        imag: number(element.require("im")?)?,
    })
}

fn write_operator(op: &ExchangeOperator) -> Element {
    let mut children = vec![
        Element::leaf("id", op.id()),
        Element::container(
            "momentum",
            op.momentum()
                .into_iter()
                .map(|p| Element::leaf("p", p.to_string()))
                .collect(),
        ),
    ];
    if let Some(interp) = op.interpolator() {
        children.push(Element::container(
            "interpolator",
            vec![
                Element::leaf("twice_spin", interp.twice_spin().to_string()),
                Element::leaf("parity", interp.parity().to_string()),
                Element::leaf("derivatives", interp.derivatives().to_string()),
            ],
        ));
    }
    if let Some(fields) = op.fields() {
        children.push(Element::container(
            "fields",
            fields.iter().map(write_field).collect(),
        ));
    }
    Element::container("operator", children)
}

fn write_field(field: &WickField) -> Element {
    Element::container(
        "field",
        vec![
            Element::leaf("flavor", field.flavor().as_ref()),
            Element::leaf("site", field.site().as_ref()),
            Element::leaf("spin", encode_index(field.spin())),
            Element::leaf("color", encode_index(field.color())),
            Element::leaf("barred", field.barred().to_string()),
            Element::leaf("vertex", field.vertex().as_ref()),
        ],
    )
}

fn write_correlator(series: &CorrelatorSeries) -> Element {
    Element::container(
        "correlator",
        vec![
            Element::leaf("source", series.source()),
            Element::leaf("sink", series.sink()),
            Element::container(
                "samples",
                series
                    .samples()
                    .iter()
                    .map(|s| {
                        Element::container(
                            "sample",
                            vec![
                                Element::leaf("t", s.time.to_string()),
                                Element::leaf("re", format!("{:?}", s.real)),
                                Element::leaf("im", format!("{:?}", s.imag)),
                            ],
                        )
                    })
                    .collect(),
            ),
        ],
    )
}

fn check(element: &Element, children: &[&str]) -> Result<(), ExchangeError> {
    element.no_attributes()?;
    element.only_children(children)
}

fn list<T>(
    element: &Element,
    item: &str,
    parse: impl Fn(&Element) -> Result<T, ExchangeError>,
) -> Result<Vec<T>, ExchangeError> {
    check(element, &[item])?;
    element.children.iter().map(parse).collect()
}
