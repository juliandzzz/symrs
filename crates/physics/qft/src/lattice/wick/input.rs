//! Ordered Grassmann words and their commuting tensor coefficients.

use std::sync::Arc;

use symrs_core::Expr;

use super::WickError;

/// A component number, a named external index, or a locally summed index.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum WickIndex<Name = Arc<str>> {
    Fixed(u32),
    Free(Arc<str>),
    Dummy(Name),
}

impl WickIndex {
    pub fn free(name: impl Into<Arc<str>>) -> Self {
        Self::Free(name.into())
    }

    pub fn dummy(name: impl Into<Arc<str>>) -> Self {
        Self::Dummy(name.into())
    }

    /// Check that a symbolic index carries a nonempty printable label.
    pub fn validate(&self) -> Result<(), WickError> {
        match self {
            Self::Free(name) | Self::Dummy(name) => validate_label("index", name),
            Self::Fixed(_) => Ok(()),
        }
    }
}

/// Spin and color are distinct index spaces even when their labels coincide.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum IndexSpace {
    Spin,
    Color,
}

/// A quark or antiquark with a symbolic space-time site and a graph vertex label.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WickField {
    flavor: Arc<str>,
    site: Arc<str>,
    spin: WickIndex,
    color: WickIndex,
    barred: bool,
    vertex: Arc<str>,
}

impl WickField {
    pub fn new(
        flavor: impl Into<Arc<str>>,
        site: impl Into<Arc<str>>,
        spin: WickIndex,
        color: WickIndex,
        barred: bool,
        vertex: impl Into<Arc<str>>,
    ) -> Result<Self, WickError> {
        let field = Self {
            flavor: flavor.into(),
            site: site.into(),
            spin,
            color,
            barred,
            vertex: vertex.into(),
        };
        validate_label("flavor", field.flavor())?;
        validate_label("site", field.site())?;
        validate_label("vertex", field.vertex())?;
        field.spin.validate()?;
        field.color.validate()?;
        Ok(field)
    }

    pub fn flavor(&self) -> &Arc<str> {
        &self.flavor
    }
    pub fn site(&self) -> &Arc<str> {
        &self.site
    }
    pub fn spin(&self) -> &WickIndex {
        &self.spin
    }
    pub fn color(&self) -> &WickIndex {
        &self.color
    }
    pub fn barred(&self) -> bool {
        self.barred
    }
    pub fn vertex(&self) -> &Arc<str> {
        &self.vertex
    }
}

/// A commuting Kronecker delta, rank-three color epsilon (ε₀₁₂ = 1), or formal spin matrix.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub enum WickTensor<I = WickIndex> {
    Delta(IndexSpace, [I; 2]),
    Epsilon([I; 3]),
    SpinMatrix(Arc<str>, [I; 2]),
}

impl WickTensor {
    /// Validate labels and the range of fixed SU(3) epsilon components.
    pub fn validate(&self) -> Result<(), WickError> {
        match self {
            Self::Delta(_, indices) => indices.iter().try_for_each(WickIndex::validate),
            Self::SpinMatrix(name, indices) => {
                validate_label("spin matrix", name)?;
                indices.iter().try_for_each(WickIndex::validate)
            }
            Self::Epsilon(indices) => indices.iter().try_for_each(|index| match index {
                WickIndex::Fixed(value) if *value >= 3 => Err(WickError::EpsilonComponent(*value)),
                _ => index.validate(),
            }),
        }
    }
}

/// One scalar-weighted Grassmann word. Fields retain input order; tensors commute.
#[derive(Debug, Clone)]
pub struct WickMonomial {
    coefficient: Expr,
    fields: Vec<WickField>,
    tensors: Vec<WickTensor>,
}

impl WickMonomial {
    pub fn new(
        coefficient: Expr,
        fields: Vec<WickField>,
        tensors: Vec<WickTensor>,
    ) -> Result<Self, WickError> {
        super::check_term_size(fields.len(), tensors.len())?;
        tensors.iter().try_for_each(WickTensor::validate)?;
        Ok(Self {
            coefficient,
            fields,
            tensors,
        })
    }

    pub fn coefficient(&self) -> &Expr {
        &self.coefficient
    }
    pub fn fields(&self) -> &[WickField] {
        &self.fields
    }
    pub fn tensors(&self) -> &[WickTensor] {
        &self.tensors
    }
}

/// A finite sum of interpolating-operator monomials with commuting exact coefficients.
#[derive(Debug, Clone)]
pub struct WickOperator {
    terms: Vec<WickMonomial>,
}

impl WickOperator {
    pub fn new(terms: Vec<WickMonomial>) -> Result<Self, WickError> {
        super::check_product_size(terms.len(), 1)?;
        Ok(Self { terms })
    }

    pub fn terms(&self) -> &[WickMonomial] {
        &self.terms
    }
}

pub(super) fn validate_label(kind: &'static str, label: &str) -> Result<(), WickError> {
    if label.trim().is_empty() || label.chars().any(char::is_control) {
        Err(WickError::InvalidLabel(kind))
    } else {
        Ok(())
    }
}
