//! Generic ring semantics (`TruthValue`, `AlgebraError`) and trait hierarchy.
//!
//! Follows FLINT `gr` three-valued logic and domain-vs-unable failure separation,
//! paired with separated `RingBase` / `RingStore` handles.

mod enclosure;
mod exact;
#[cfg(test)]
mod tests;

pub use enclosure::{ComplexBallRing, RealBallRing};
pub use exact::{IntegerRing, RationalRing};

use std::{cmp::Ordering, ops::Deref};

use crate::{ball::RealBall, high_precision::BinaryPrecision};
use symrs_core::Cancelled;
use thiserror::Error;

/// Three-valued logic for exact and certified-ball predicates.
///
/// Unlike FLINT's C `truth_t` where `T_TRUE == 0`, this Rust enum enforces
/// explicit pattern matching and cannot be conflated with booleans.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum TruthValue {
    /// Proven mathematically true.
    True,
    /// Proven mathematically false.
    False,
    /// Not decided within current precision, tower depth, or work budget.
    Unknown,
}

impl TruthValue {
    #[must_use]
    pub const fn is_true(self) -> bool {
        matches!(self, Self::True)
    }

    #[must_use]
    pub const fn is_false(self) -> bool {
        matches!(self, Self::False)
    }

    #[must_use]
    pub const fn is_unknown(self) -> bool {
        matches!(self, Self::Unknown)
    }

    #[must_use]
    pub const fn not(self) -> Self {
        match self {
            Self::True => Self::False,
            Self::False => Self::True,
            Self::Unknown => Self::Unknown,
        }
    }

    #[must_use]
    pub const fn and(self, other: Self) -> Self {
        match (self, other) {
            (Self::False, _) | (_, Self::False) => Self::False,
            (Self::True, Self::True) => Self::True,
            _ => Self::Unknown,
        }
    }

    #[must_use]
    pub const fn or(self, other: Self) -> Self {
        match (self, other) {
            (Self::True, _) | (_, Self::True) => Self::True,
            (Self::False, Self::False) => Self::False,
            _ => Self::Unknown,
        }
    }

    #[must_use]
    pub const fn to_option(self) -> Option<bool> {
        match self {
            Self::True => Some(true),
            Self::False => Some(false),
            Self::Unknown => None,
        }
    }
}

impl From<bool> for TruthValue {
    fn from(value: bool) -> Self {
        if value { Self::True } else { Self::False }
    }
}

/// Structured failure distinguishing mathematical non-existence from
/// algorithmic/precision inability.
#[derive(Clone, Debug, Eq, Error, PartialEq)]
#[non_exhaustive]
pub enum AlgebraError {
    #[error(transparent)]
    Cancelled(#[from] Cancelled),
    /// Operation is mathematically undefined on the given operand(s) in this ring.
    #[error("domain error: {0}")]
    Domain(&'static str),
    /// Operation could not be completed or certified under current precision/budget.
    #[error("unable to decide or compute: {0}")]
    Unable(&'static str),
}

pub type AlgebraResult<T> = std::result::Result<T, AlgebraError>;

/// Arithmetic in one fixed context. Operands must belong to this context
/// (in particular, residues are canonical and number fields match).
/// Ball operations enclose the mathematical result; overlap is not equality.
pub trait RingBase {
    type Element: Clone;

    /// The canonical homomorphism from signed machine integers into the ring.
    fn map_i64(&self, n: i64) -> Self::Element;

    fn zero(&self) -> Self::Element {
        self.map_i64(0)
    }

    fn one(&self) -> Self::Element {
        self.map_i64(1)
    }

    fn add(&self, x: &Self::Element, y: &Self::Element) -> Self::Element;
    fn sub(&self, x: &Self::Element, y: &Self::Element) -> Self::Element;
    fn mul(&self, x: &Self::Element, y: &Self::Element) -> Self::Element;
    fn neg(&self, x: &Self::Element) -> Self::Element;

    /// Mathematical equality, not identity of representations or contexts.
    fn eq(&self, x: &Self::Element, y: &Self::Element) -> TruthValue;

    fn is_zero(&self, x: &Self::Element) -> TruthValue {
        self.eq(x, &self.zero())
    }

    /// Exact division in this ring, or an enclosure for inexact rings.
    /// An excluded quotient is `Domain`; an undecided precondition is `Unable`.
    fn try_div(&self, x: &Self::Element, y: &Self::Element) -> AlgebraResult<Self::Element>;

    fn try_inv(&self, x: &Self::Element) -> AlgebraResult<Self::Element> {
        self.try_div(&self.one(), x)
    }
}

/// A borrowed or shared ring handle. `Deref` delegates the full set of
/// operations, including any extra capabilities, without dynamic dispatch.
///
/// ```
/// use symrs_algebra::generic_ring::{IntegerRing, RingBase, RingStore};
/// fn two<S: RingStore>(s: S) -> <S::Base as RingBase>::Element {
///     s.add(&s.one(), &s.one())
/// }
/// assert_eq!(two(&IntegerRing), two(std::sync::Arc::new(IntegerRing)));
/// ```
pub trait RingStore: Deref<Target = Self::Base> {
    type Base: RingBase + ?Sized;

    fn ring(&self) -> &Self::Base {
        self
    }
}

impl<S: Deref> RingStore for S
where
    S::Target: RingBase,
{
    type Base = S::Target;
}

/// A canonical, reversible change of context. An embedding into a larger
/// field or a quotient map is not an isomorphism. Runtime parameters matter.
pub trait CanIsoFromTo<Other: RingBase>: RingBase + Sized {
    fn try_iso_from(&self, source: &Other, value: &Other::Element) -> AlgebraResult<Self::Element>;

    fn try_iso_to(&self, target: &Other, value: &Self::Element) -> AlgebraResult<Other::Element>;
}

/// Finite fields of machine-word characteristic; cardinality is p^degree.
pub trait FiniteField: RingBase {
    fn characteristic(&self) -> u64;
    fn extension_degree(&self) -> u32;
}

/// The order is mathematical; an interval comparison may be undecidable.
pub trait OrderedRing: RingBase {
    fn try_cmp(&self, x: &Self::Element, y: &Self::Element) -> AlgebraResult<Ordering>;
}

/// Certified enclosure in a real embedding, at the requested binary precision.
pub trait RealEmbedding: RingBase {
    fn embed_real(&self, x: &Self::Element, precision: BinaryPrecision) -> AlgebraResult<RealBall>;
}

/// Draw from a ring-specific distribution using caller-supplied uniform words.
pub trait SampleableRing: RingBase {
    fn sample(&self, next: impl FnMut() -> u64) -> AlgebraResult<Self::Element>;
}

/// A remainder is zero or strictly smaller than the divisor in Euclidean norm.
pub trait EuclideanRing: RingBase {
    fn div_rem(
        &self,
        x: &Self::Element,
        y: &Self::Element,
    ) -> AlgebraResult<(Self::Element, Self::Element)>;
}
