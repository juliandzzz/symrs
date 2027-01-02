use std::collections::BTreeSet;

use symrs_core::Expr;

use super::{ExchangeError, xml};
use crate::lattice::{
    irreps::LatticeInterpolator,
    wick::{WickField, WickIndex, WickMonomial, WickOperator},
};

const MAX_LABEL_BYTES: usize = 128;
const MAX_OPERATORS: usize = 256;
const MAX_CORRELATORS: usize = 256;
const MAX_SAMPLES: usize = 2_048;
const MAX_FIELDS: usize = 512;

/// Version-one portable operator/correlator exchange for conversion scripts targeting
/// Grid/GPT (JSON) and HadSpec Redstar (XML). Neither codec reads their native files.
/// Operator IDs are unique, and each ordered pair resolves to at most one two-point series.
#[derive(Debug, Clone, PartialEq)]
pub struct LatticeExchange {
    operators: Vec<ExchangeOperator>,
    correlators: Vec<CorrelatorSeries>,
}

impl LatticeExchange {
    /// Assemble a document, preserving operator and correlator order.
    ///
    /// # Errors
    /// Rejects duplicate or missing operator IDs, duplicate source/sink pairs and size overflow.
    pub fn new(
        operators: Vec<ExchangeOperator>,
        correlators: Vec<CorrelatorSeries>,
    ) -> Result<Self, ExchangeError> {
        if operators.len() > MAX_OPERATORS || correlators.len() > MAX_CORRELATORS {
            return Err(ExchangeError::Limit(
                "portable operator or correlator count",
            ));
        }
        let mut ids = BTreeSet::new();
        let mut fields = 0;
        for operator in &operators {
            if !ids.insert(operator.id()) {
                return Err(ExchangeError::Schema(format!(
                    "duplicate operator ID {:?}",
                    operator.id()
                )));
            }
            fields += operator.fields().map_or(0, <[WickField]>::len);
        }
        if fields > MAX_FIELDS {
            return Err(ExchangeError::Limit("total portable Wick fields"));
        }
        let mut pairs = BTreeSet::new();
        let mut samples = 0;
        for series in &correlators {
            for id in [series.source(), series.sink()] {
                if !ids.contains(id) {
                    return Err(ExchangeError::Schema(format!(
                        "unknown correlator operator ID {id:?}"
                    )));
                }
            }
            if !pairs.insert((series.source(), series.sink())) {
                return Err(ExchangeError::Schema(
                    "duplicate source/sink correlator pair".into(),
                ));
            }
            samples += series.samples().len();
        }
        if samples > MAX_SAMPLES {
            return Err(ExchangeError::Limit("total correlator samples"));
        }
        Ok(Self {
            operators,
            correlators,
        })
    }

    pub fn operators(&self) -> &[ExchangeOperator] {
        &self.operators
    }
    pub fn correlators(&self) -> &[CorrelatorSeries] {
        &self.correlators
    }
}

/// Named operator with independent integer momentum and optional exact cubic and Wick data.
#[derive(Debug, Clone)]
pub struct ExchangeOperator {
    id: String,
    momentum: [i64; 3],
    interpolator: Option<LatticeInterpolator>,
    wick: Option<WickOperator>,
}

impl PartialEq for ExchangeOperator {
    fn eq(&self, other: &Self) -> bool {
        self.id == other.id
            && self.momentum == other.momentum
            && self.interpolator == other.interpolator
            && self.fields() == other.fields()
    }
}

impl Eq for ExchangeOperator {}

impl ExchangeOperator {
    /// Construct a descriptor. `None` fields means unspecified, not the identity.
    /// `Some(vec![])` denotes an empty Wick word, i.e. the identity.
    ///
    /// # Errors
    /// Rejects nonportable labels and field counts exceeding the Wick engine limit.
    pub fn new(
        id: String,
        momentum: [i64; 3],
        interpolator: Option<LatticeInterpolator>,
        fields: Option<Vec<WickField>>,
    ) -> Result<Self, ExchangeError> {
        validate_id(&id)?;
        let wick = fields
            .map(|fields| -> Result<_, ExchangeError> {
                validate_fields(&fields)?;
                let word = WickMonomial::new(Expr::integer(1), fields, Vec::new())?;
                Ok(WickOperator::new(vec![word])?)
            })
            .transpose()?;
        Ok(Self {
            id,
            momentum,
            interpolator,
            wick,
        })
    }

    /// Preserve the field word of a single unit-coefficient, tensor-free Wick monomial.
    /// Momentum and cubic metadata are supplied independently; neither is inferred.
    ///
    /// # Errors
    /// Rejects every other Wick operator, or labels outside the portable subset.
    pub fn from_wick(
        id: String,
        momentum: [i64; 3],
        interpolator: Option<LatticeInterpolator>,
        operator: &WickOperator,
    ) -> Result<Self, ExchangeError> {
        if let [term] = operator.terms()
            && term.coefficient() == &Expr::integer(1)
            && term.tensors().is_empty()
        {
            validate_id(&id)?;
            validate_fields(term.fields())?;
            return Ok(Self {
                id,
                momentum,
                interpolator,
                wick: Some(operator.clone()),
            });
        }
        Err(ExchangeError::Schema(
            "portable Wick operators require one unit-coefficient tensor-free monomial".into(),
        ))
    }

    /// Rebuild the stored Wick word without changing field order or index labels.
    ///
    /// # Errors
    /// Rejects an operator with no recorded fields.
    pub fn to_wick(&self) -> Result<WickOperator, ExchangeError> {
        self.wick
            .clone()
            .ok_or_else(|| ExchangeError::Schema("operator lacks Wick fields".into()))
    }

    pub fn id(&self) -> &str {
        &self.id
    }
    pub fn momentum(&self) -> [i64; 3] {
        self.momentum
    }
    pub fn interpolator(&self) -> Option<LatticeInterpolator> {
        self.interpolator
    }
    pub fn fields(&self) -> Option<&[WickField]> {
        // Only a single monomial can be put in this field.
        self.wick
            .as_ref()
            .map(|operator| operator.terms()[0].fields())
    }
}

/// One complex time-series sample, in lattice time units with binary64 components.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CorrelatorSample {
    pub time: u32,
    pub real: f64,
    pub imag: f64,
}

/// A two-point correlator indexed by ordered source and sink operator IDs.
#[derive(Debug, Clone, PartialEq)]
pub struct CorrelatorSeries {
    source: String,
    sink: String,
    samples: Vec<CorrelatorSample>,
}

impl CorrelatorSeries {
    /// Construct a series with distinct increasing time coordinates.
    ///
    /// # Errors
    /// Rejects nonportable IDs, empty or oversized series, unordered times and nonfinite values.
    pub fn new(
        source: String,
        sink: String,
        samples: Vec<CorrelatorSample>,
    ) -> Result<Self, ExchangeError> {
        validate_id(&source)?;
        validate_id(&sink)?;
        if samples.len() > MAX_SAMPLES {
            return Err(ExchangeError::Limit("correlator samples"));
        }
        if samples.is_empty() || samples.windows(2).any(|p| p[0].time >= p[1].time) {
            return Err(ExchangeError::Schema(
                "correlator samples must be nonempty and strictly increasing in time".into(),
            ));
        }
        if samples
            .iter()
            .any(|sample| !sample.real.is_finite() || !sample.imag.is_finite())
        {
            return Err(ExchangeError::Schema(
                "correlator values must be finite".into(),
            ));
        }
        Ok(Self {
            source,
            sink,
            samples,
        })
    }

    pub fn source(&self) -> &str {
        &self.source
    }
    pub fn sink(&self) -> &str {
        &self.sink
    }
    pub fn samples(&self) -> &[CorrelatorSample] {
        &self.samples
    }
}

pub(super) fn parse_index(value: &str) -> Result<WickIndex, ExchangeError> {
    match value.split_once(':') {
        Some(("fixed", value)) => value
            .parse()
            .map(WickIndex::Fixed)
            .map_err(|_| ExchangeError::Schema("invalid fixed Wick index".into())),
        Some(("free", value)) => Ok(WickIndex::free(value)),
        Some(("dummy", value)) => Ok(WickIndex::dummy(value)),
        _ => Err(ExchangeError::Schema(
            "expected a fixed:, free: or dummy: Wick index".into(),
        )),
    }
}

pub(super) fn encode_index(index: &WickIndex) -> String {
    match index {
        WickIndex::Fixed(value) => format!("fixed:{value}"),
        WickIndex::Free(name) => format!("free:{name}"),
        WickIndex::Dummy(name) => format!("dummy:{name}"),
    }
}

fn validate_fields(fields: &[WickField]) -> Result<(), ExchangeError> {
    for field in fields {
        for label in [field.flavor(), field.site(), field.vertex()] {
            validate_label(label)?;
        }
        for index in [field.spin(), field.color()] {
            match index {
                WickIndex::Free(name) | WickIndex::Dummy(name) => validate_label(name)?,
                WickIndex::Fixed(_) => {}
            }
        }
    }
    Ok(())
}

fn validate_id(id: &str) -> Result<(), ExchangeError> {
    if id.is_empty()
        || !id
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'.' | b':'))
    {
        return Err(ExchangeError::Schema(
            "operator ID must contain only ASCII letters, digits, _, -, . or :".into(),
        ));
    }
    validate_label(id)
}

fn validate_label(label: &str) -> Result<(), ExchangeError> {
    if label.len() > MAX_LABEL_BYTES {
        return Err(ExchangeError::Limit("portable label bytes"));
    }
    if !label.chars().all(xml::is_xml_char) {
        return Err(ExchangeError::Schema(
            "label contains an invalid XML character".into(),
        ));
    }
    Ok(())
}
