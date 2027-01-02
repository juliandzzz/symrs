//! Shared math-layer domain predicate names.
//!
//! Kept in a leaf module so calculus and special-function modules share
//! predicate identifiers without introducing circular module dependencies.

/// The result of principal Log must have imaginary part in (-π, π].
pub const LOG_RANGE: &str = "symrs::math::principal_log_range";

/// The result of principal sqrt has positive real part or is on the nonnegative imaginary axis.
pub const SQRT_RANGE: &str = "symrs::math::principal_sqrt_range";

/// A finite W_k(z) requires k = 0 or z != 0.
pub const LAMBERT_BRANCH: &str = "symrs::math::finite_lambert_branch";

/// Conditional specialization of an otherwise degenerate equation.
pub const ZERO_VALUE: &str = "symrs::math::zero_value";

/// Domain predicate on a radical expression whose reality is unresolved.
pub const REAL_VALUE_PREDICATE: &str = "symrs::math::real_value";

/// Name of the Math-owned predicate used for real logarithm domains.
///
/// A condition with this name and the single argument u means that u is
/// defined and strictly positive as a real value. It is a requirement, not a
/// proof: this API does not discharge the predicate for general expressions.
pub const REAL_POSITIVE_DOMAIN_PREDICATE: &str = "symrs::math::real_positive";

/// The square matrix described by `[order, row, column, value, ...]` must be
/// nonsingular. Triples use zero-based row-major indices; omitted entries are zero.
pub const MATRIX_NONSINGULAR_DOMAIN_PREDICATE: &str = "symrs::math::matrix_nonsingular";

/// Opaque domain predicate requiring every lower pFq parameter to avoid
/// non-positive integers.
pub const HYPERGEOMETRIC_LOWER_PARAMETERS_DOMAIN_PREDICATE: &str =
    "symrs::math::hypergeometric_lower_parameters_regular";

/// Requires nonnegative integer order and a strictly positive real argument.
pub const REAL_POLYGAMMA_DOMAIN_PREDICATE: &str = "symrs::math::real_polygamma_domain";

/// Principal real ProductLog source domain: x >= -1/e.
pub const REAL_PRODUCT_LOG_DOMAIN_PREDICATE: &str = "symrs::math::real_product_log_domain";

/// Open principal ProductLog branch required for its derivative: x > -1/e.
pub const REAL_PRODUCT_LOG_DERIVATIVE_DOMAIN_PREDICATE: &str =
    "symrs::math::real_product_log_derivative_domain";

/// Predicate name used for symbol assumption declarations `(symbol, code)`.
pub const SYMBOL_ASSUMPTION_DOMAIN_PREDICATE: &str = "symrs.symbol_assumption";

/// Canonical symbol assumption flag kinds encoded by [`SYMBOL_ASSUMPTION_DOMAIN_PREDICATE`].
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum SymbolAssumptionKind {
    Real,
    Positive,
    Negative,
    NonNegative,
    NonPositive,
    NonZero,
    Integer,
}

impl SymbolAssumptionKind {
    /// Canonical lowercase flag name.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Real => "real",
            Self::Positive => "positive",
            Self::Negative => "negative",
            Self::NonNegative => "nonnegative",
            Self::NonPositive => "nonpositive",
            Self::NonZero => "nonzero",
            Self::Integer => "integer",
        }
    }

    /// Parses a canonical lowercase flag name.
    #[must_use]
    pub fn parse(name: &str) -> Option<Self> {
        match name {
            "real" => Some(Self::Real),
            "positive" => Some(Self::Positive),
            "negative" => Some(Self::Negative),
            "nonnegative" => Some(Self::NonNegative),
            "nonpositive" => Some(Self::NonPositive),
            "nonzero" => Some(Self::NonZero),
            "integer" => Some(Self::Integer),
            _ => None,
        }
    }

    /// Encodes `(self, truth)` as the exact integer code in `0..=13`.
    #[must_use]
    pub const fn encode(self, truth: bool) -> usize {
        let index = match self {
            Self::Real => 0,
            Self::Positive => 1,
            Self::Negative => 2,
            Self::NonNegative => 3,
            Self::NonPositive => 4,
            Self::NonZero => 5,
            Self::Integer => 6,
        };
        2 * index + truth as usize
    }
}

/// Decodes a canonical symbol assumption code in `0..=13` into `(kind, truth)`.
#[must_use]
pub const fn decode_symbol_assumption_code(code: usize) -> Option<(SymbolAssumptionKind, bool)> {
    let kind = match code / 2 {
        0 => SymbolAssumptionKind::Real,
        1 => SymbolAssumptionKind::Positive,
        2 => SymbolAssumptionKind::Negative,
        3 => SymbolAssumptionKind::NonNegative,
        4 => SymbolAssumptionKind::NonPositive,
        5 => SymbolAssumptionKind::NonZero,
        6 => SymbolAssumptionKind::Integer,
        _ => return None,
    };
    Some((kind, code % 2 == 1))
}
