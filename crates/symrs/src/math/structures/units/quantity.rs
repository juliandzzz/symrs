//! Multiplicative units and quantities stored in coherent SI.

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{Signed, Zero};
use thiserror::Error;

use super::{Dimension, DimensionError};
use crate::math::{PredicateDecision, is_exact_positive};
use crate::{Expr, ExprError, ExprView};

/// A named multiplicative unit with an exact scale relative to the SI basis.
///
/// Offsets are not represented: the scale must be provably positive.
#[derive(Clone, Debug, Eq, Hash, PartialEq)]
pub struct Unit {
    symbol: Box<str>,
    dimension: Dimension,
    scale: Expr,
}

/// Errors from unit definitions and dimension-safe scalar arithmetic.
#[derive(Clone, Debug, Error, Eq, PartialEq)]
pub enum UnitError {
    /// A unit scale is zero, negative, or has a zero denominator.
    #[error("unit scale must be provably positive")]
    InvalidScale,
    /// An operation requires equal dimensions but received different vectors.
    #[error("incompatible dimensions {left:?} and {right:?}")]
    IncompatibleDimensions {
        /// The left-hand or quantity dimension.
        left: Dimension,
        /// The right-hand or requested-unit dimension.
        right: Dimension,
    },
    /// Exact dimension arithmetic exceeded the supported exponent range.
    #[error(transparent)]
    Dimension(#[from] DimensionError),
    /// The scalar expression rejected an operation as undefined.
    #[error(transparent)]
    Expression(#[from] ExprError),
}

impl Unit {
    /// Creates a named unit with an exact positive rational scale relative to SI.
    ///
    /// For example, a kilometre has length dimension and scale 1000/1, while
    /// a centimetre has length dimension and scale 1/100. The ratio is
    /// normalized exactly; callers can pass ordinary integer types without
    /// depending on a particular rational-number representation.
    ///
    /// # Errors
    /// Returns UnitError::InvalidScale for a nonpositive scale or zero denominator.
    pub fn new(
        symbol: impl AsRef<str>,
        dimension: Dimension,
        scale_numerator: impl Into<BigInt>,
        scale_denominator: impl Into<BigInt>,
    ) -> Result<Self, UnitError> {
        let scale_denominator = scale_denominator.into();
        if scale_denominator.is_zero() {
            return Err(UnitError::InvalidScale);
        }
        let scale = BigRational::new(scale_numerator.into(), scale_denominator);
        if !scale.is_positive() {
            return Err(UnitError::InvalidScale);
        }
        Ok(Self {
            symbol: symbol.as_ref().into(),
            dimension,
            scale: Expr::from_normalized_rational(scale),
        })
    }

    /// Constructs a unit with a provably positive exact expression scale,
    /// e.g. `Pi/180` for degrees relative to radians.
    pub fn from_expr(
        symbol: impl AsRef<str>,
        dimension: Dimension,
        scale: Expr,
    ) -> Result<Self, UnitError> {
        if is_exact_positive(&scale) != PredicateDecision::True {
            return Err(UnitError::InvalidScale);
        }
        Ok(Self {
            symbol: symbol.as_ref().into(),
            dimension,
            scale,
        })
    }

    /// Exact conversion factor into coherent SI.
    pub fn scale(&self) -> &Expr {
        &self.scale
    }

    /// Returns the unit's display symbol.
    pub fn symbol(&self) -> &str {
        &self.symbol
    }

    /// Returns the unit's SI-base dimension vector.
    pub const fn dimension(&self) -> Dimension {
        self.dimension
    }
}

/// An exact scalar expression paired with its physical dimension.
///
/// The stored scalar is always in the coherent SI basis. Construction from a
/// Unit scales its value into SI; conversion back to a unit is exact.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Quantity {
    si_value: Expr,
    dimension: Dimension,
}

impl Quantity {
    /// Creates a quantity from a value expressed in unit.
    pub fn from_unit(value: Expr, unit: &Unit) -> Self {
        let scale = unit.scale.clone();
        Self {
            si_value: Expr::mul([value, scale]),
            dimension: unit.dimension,
        }
    }

    /// Creates a quantity whose value is already expressed in coherent SI units.
    pub fn from_si(value: Expr, dimension: Dimension) -> Self {
        Self {
            si_value: value,
            dimension,
        }
    }

    /// Returns the canonical SI scalar expression.
    pub fn si_value(&self) -> &Expr {
        &self.si_value
    }

    /// Returns this quantity's physical dimension.
    pub const fn dimension(&self) -> Dimension {
        self.dimension
    }

    /// Expresses the quantity's scalar value in a compatible unit.
    ///
    /// # Errors
    /// Returns UnitError::IncompatibleDimensions when the unit dimension differs.
    pub fn in_unit(&self, unit: &Unit) -> Result<Expr, UnitError> {
        if self.dimension != unit.dimension {
            return Err(UnitError::IncompatibleDimensions {
                left: self.dimension,
                right: unit.dimension,
            });
        }
        let inverse_scale = scale_power(&unit.scale, &(-1).into())?;
        Ok(Expr::mul([self.si_value.clone(), inverse_scale]))
    }

    /// Adds two quantities with identical physical dimensions.
    ///
    /// The result remains in the same canonical SI representation.
    ///
    /// # Errors
    /// Returns UnitError::IncompatibleDimensions when dimensions differ.
    pub fn add(&self, other: &Self) -> Result<Self, UnitError> {
        self.require_same_dimension(other)?;
        Ok(Self::from_si(
            Expr::add([self.si_value.clone(), other.si_value.clone()]),
            self.dimension,
        ))
    }

    /// Subtracts two quantities with identical physical dimensions.
    ///
    /// The result remains in the same canonical SI representation.
    ///
    /// # Errors
    /// Returns UnitError::IncompatibleDimensions when dimensions differ.
    pub fn subtract(&self, other: &Self) -> Result<Self, UnitError> {
        self.require_same_dimension(other)?;
        let negative_other = Expr::mul([Expr::integer(-1), other.si_value.clone()]);
        Ok(Self::from_si(
            Expr::add([self.si_value.clone(), negative_other]),
            self.dimension,
        ))
    }

    /// Multiplies quantities, adding their dimension exponents.
    ///
    /// # Errors
    /// Returns UnitError::Dimension if an exponent overflows i32.
    pub fn multiply(&self, other: &Self) -> Result<Self, UnitError> {
        let dimension = self.dimension.checked_add(other.dimension)?;
        Ok(Self::from_si(
            Expr::mul([self.si_value.clone(), other.si_value.clone()]),
            dimension,
        ))
    }

    /// Divides quantities, subtracting their dimension exponents.
    ///
    /// Symbolic denominator restrictions are preserved by the scalar Expr
    /// constructor.
    ///
    /// # Errors
    /// Returns a dimension overflow or the scalar expression's undefined-zero-power error.
    pub fn divide(&self, other: &Self) -> Result<Self, UnitError> {
        let dimension = self.dimension.checked_sub(other.dimension)?;
        let inverse = Expr::pow(other.si_value.clone(), -1)?;
        Ok(Self::from_si(
            Expr::mul([self.si_value.clone(), inverse]),
            dimension,
        ))
    }

    /// Raises the quantity to an exact integer power.
    ///
    /// # Errors
    /// Returns a dimension overflow or the scalar expression's undefined-power error.
    pub fn pow_integer(&self, exponent: i32) -> Result<Self, UnitError> {
        let dimension = self.dimension.checked_scale(exponent)?;
        let value = Expr::pow(self.si_value.clone(), exponent)?;
        Ok(Self::from_si(value, dimension))
    }

    /// Raises the scalar and its dimension to the same exact rational power.
    pub fn pow_rational(&self, exponent: BigRational) -> Result<Self, UnitError> {
        let value = Expr::pow_rational(self.si_value.clone(), exponent.clone())?;
        Ok(Self::from_si(value, self.dimension.checked_pow(&exponent)?))
    }

    /// Applies real sine to a dimensionless quantity.
    ///
    /// Angles use the conventional dimensionless-radian interpretation.
    ///
    /// # Errors
    /// Returns UnitError::IncompatibleDimensions for a dimensioned argument.
    pub fn sin(&self) -> Result<Self, UnitError> {
        self.apply_entire_dimensionless("sin")
    }

    /// Applies real cosine to a dimensionless quantity.
    ///
    /// Angles use the conventional dimensionless-radian interpretation.
    ///
    /// # Errors
    /// Returns UnitError::IncompatibleDimensions for a dimensioned argument.
    pub fn cos(&self) -> Result<Self, UnitError> {
        self.apply_entire_dimensionless("cos")
    }

    /// Applies the real exponential to a dimensionless quantity.
    ///
    /// # Errors
    /// Returns UnitError::IncompatibleDimensions for a dimensioned argument.
    pub fn exp(&self) -> Result<Self, UnitError> {
        self.apply_entire_dimensionless("exp")
    }

    fn require_same_dimension(&self, other: &Self) -> Result<(), UnitError> {
        if self.dimension != other.dimension {
            return Err(UnitError::IncompatibleDimensions {
                left: self.dimension,
                right: other.dimension,
            });
        }
        Ok(())
    }

    fn apply_entire_dimensionless(&self, function: &str) -> Result<Self, UnitError> {
        let dimensionless = Dimension::dimensionless();
        if self.dimension != dimensionless {
            return Err(UnitError::IncompatibleDimensions {
                left: self.dimension,
                right: dimensionless,
            });
        }
        Ok(Self::from_si(
            Expr::apply(function, [self.si_value.clone()]),
            dimensionless,
        ))
    }
}

// Integer powers distribute over products. Doing this only on scale factors
// lets Expr::mul collect matching powers without expanding the physical model.
pub(super) fn scale_power(scale: &Expr, power: &BigInt) -> Result<Expr, ExprError> {
    let factors = match scale.view() {
        ExprView::Mul(factors) => factors,
        _ => std::slice::from_ref(scale),
    };
    let powers = factors
        .iter()
        .map(|factor| match factor.view() {
            ExprView::Pow { base, exponent } => Expr::pow(base.clone(), exponent * power),
            _ => Expr::pow(factor.clone(), power.clone()),
        })
        .collect::<Result<Vec<_>, _>>()?;
    Ok(Expr::mul(powers).with_conditions(scale.domain_conditions().iter().cloned()))
}
