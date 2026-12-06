//! Exact unit conversions and integer physical dimensions for scalar expressions.
//!
//! Unit values are scaled into a coherent SI basis on construction. Arithmetic
//! keeps those canonical values and rejects addition across different dimensions.

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{Signed, Zero};
use thiserror::Error;

use crate::{Expr, ExprError};

/// The seven SI base dimensions, in the order used by Dimension::new.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub enum BaseDimension {
    /// Length, measured canonically in metres.
    Length,
    /// Mass, measured canonically in kilograms.
    Mass,
    /// Time, measured canonically in seconds.
    Time,
    /// Electric current, measured canonically in amperes.
    ElectricCurrent,
    /// Thermodynamic temperature, measured canonically in kelvins.
    Temperature,
    /// Amount of substance, measured canonically in moles.
    AmountOfSubstance,
    /// Luminous intensity, measured canonically in candelas.
    LuminousIntensity,
}

impl BaseDimension {
    const fn index(self) -> usize {
        match self {
            Self::Length => 0,
            Self::Mass => 1,
            Self::Time => 2,
            Self::ElectricCurrent => 3,
            Self::Temperature => 4,
            Self::AmountOfSubstance => 5,
            Self::LuminousIntensity => 6,
        }
    }
}

/// An exact vector of seven integer SI-base exponents.
///
/// Components are ordered as length, mass, time, electric current,
/// thermodynamic temperature, amount of substance, and luminous intensity.
/// Each exponent is an exact i32; operations that leave this range fail
/// explicitly instead of wrapping.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct Dimension([i32; 7]);

/// Errors from exact dimension-vector arithmetic.
#[derive(Clone, Copy, Debug, Error, Eq, PartialEq)]
pub enum DimensionError {
    /// A component exponent exceeded the supported i32 range.
    #[error("dimension exponent overflowed the supported i32 range")]
    ExponentOverflow,
}

impl Dimension {
    /// Creates a dimension from its seven base exponents.
    ///
    /// The array order is length, mass, time, electric current, thermodynamic
    /// temperature, amount of substance, and luminous intensity.
    pub const fn new(exponents: [i32; 7]) -> Self {
        Self(exponents)
    }

    /// Returns the dimensionless vector [0; 7].
    pub const fn dimensionless() -> Self {
        Self([0; 7])
    }

    /// Returns the unit vector for one SI base dimension.
    pub const fn base(base: BaseDimension) -> Self {
        let mut exponents = [0; 7];
        exponents[base.index()] = 1;
        Self(exponents)
    }

    /// Returns this vector's exponents in SI base-dimension order.
    pub const fn exponents(self) -> [i32; 7] {
        self.0
    }

    /// Returns the exponent for one SI base dimension.
    pub const fn exponent(self, base: BaseDimension) -> i32 {
        self.0[base.index()]
    }

    /// Adds the exponents of two dimensions, as for multiplication.
    ///
    /// # Errors
    /// Returns DimensionError::ExponentOverflow if any component exceeds i32.
    pub fn checked_add(self, other: Self) -> Result<Self, DimensionError> {
        let mut exponents = [0; 7];
        for ((result, left), right) in exponents.iter_mut().zip(self.0).zip(other.0) {
            *result = left
                .checked_add(right)
                .ok_or(DimensionError::ExponentOverflow)?;
        }
        Ok(Self(exponents))
    }

    /// Subtracts the exponents of another dimension, as for division.
    ///
    /// # Errors
    /// Returns DimensionError::ExponentOverflow if any component exceeds i32.
    pub fn checked_sub(self, other: Self) -> Result<Self, DimensionError> {
        let mut exponents = [0; 7];
        for ((result, left), right) in exponents.iter_mut().zip(self.0).zip(other.0) {
            *result = left
                .checked_sub(right)
                .ok_or(DimensionError::ExponentOverflow)?;
        }
        Ok(Self(exponents))
    }

    /// Multiplies every exponent by an exact integer power.
    ///
    /// # Errors
    /// Returns DimensionError::ExponentOverflow if any component exceeds i32.
    pub fn checked_scale(self, factor: i32) -> Result<Self, DimensionError> {
        let mut exponents = [0; 7];
        for (result, value) in exponents.iter_mut().zip(self.0) {
            *result = value
                .checked_mul(factor)
                .ok_or(DimensionError::ExponentOverflow)?;
        }
        Ok(Self(exponents))
    }
}

/// A named multiplicative unit with an exact scale relative to the SI basis.
///
/// Offsets are not represented: the scale must be a positive rational number.
#[derive(Clone, Debug, Eq, Hash, PartialEq)]
pub struct Unit {
    symbol: Box<str>,
    dimension: Dimension,
    scale: BigRational,
}

/// Errors from unit definitions and dimension-safe scalar arithmetic.
#[derive(Clone, Debug, Error, Eq, PartialEq)]
pub enum UnitError {
    /// A unit scale is zero, negative, or has a zero denominator.
    #[error("unit scale must be a positive rational number")]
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
            scale,
        })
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
        let scale = Expr::from_normalized_rational(unit.scale.clone());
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
        let inverse_scale = Expr::from_normalized_rational(unit.scale.recip());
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

    /// Multiplies quantities, adding their integer dimension exponents.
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

    /// Divides quantities, subtracting their integer dimension exponents.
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
    /// Rational powers are deliberately unsupported.
    ///
    /// # Errors
    /// Returns a dimension overflow or the scalar expression's undefined-power error.
    pub fn pow_integer(&self, exponent: i32) -> Result<Self, UnitError> {
        let dimension = self.dimension.checked_scale(exponent)?;
        let value = Expr::pow(self.si_value.clone(), exponent)?;
        Ok(Self::from_si(value, dimension))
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

#[cfg(test)]
mod tests {
    use super::{BaseDimension, Dimension, DimensionError, Quantity, Unit, UnitError};
    use crate::{DomainCondition, Expr};

    fn unit(symbol: &str, dimension: Dimension, numerator: i64, denominator: i64) -> Unit {
        Unit::new(symbol, dimension, numerator, denominator).expect("test unit should be valid")
    }

    fn length_unit(symbol: &str, numerator: i64, denominator: i64) -> Unit {
        unit(
            symbol,
            Dimension::base(BaseDimension::Length),
            numerator,
            denominator,
        )
    }

    #[test]
    fn dimensions_use_exact_seven_component_integer_vectors() {
        let length = Dimension::base(BaseDimension::Length);
        let time = Dimension::base(BaseDimension::Time);
        let velocity = length.checked_sub(time).expect("small exponents fit");

        assert_eq!(velocity.exponents(), [1, 0, -1, 0, 0, 0, 0]);
        assert_eq!(velocity.exponent(BaseDimension::Length), 1);
        assert_eq!(velocity.exponent(BaseDimension::Time), -1);
        assert_eq!(
            Dimension::dimensionless().exponents(),
            [0, 0, 0, 0, 0, 0, 0]
        );
        assert_eq!(Dimension::new([1, 0, -1, 0, 0, 0, 0]), velocity);
    }

    #[test]
    fn exact_conversion_roundtrips_and_rejects_incompatible_dimensions() {
        let meter = length_unit("m", 1, 1);
        let kilometer = length_unit("km", 1_000, 1);
        let centimeter = length_unit("cm", 1, 100);
        let seconds = unit("s", Dimension::base(BaseDimension::Time), 1, 1);
        let distance = Quantity::from_unit(
            Expr::rational(7, 3).expect("nonzero denominator"),
            &kilometer,
        );

        assert_eq!(
            distance.in_unit(&meter),
            Ok(Expr::rational(7_000, 3).expect("nonzero denominator"))
        );
        let metres = distance.in_unit(&meter).expect("compatible dimensions");
        let roundtrip = Quantity::from_unit(metres, &meter);
        assert_eq!(
            roundtrip.in_unit(&kilometer),
            Ok(Expr::rational(7, 3).expect("nonzero denominator"))
        );
        let one_and_a_half_metres =
            Quantity::from_unit(Expr::rational(3, 2).expect("nonzero denominator"), &meter);
        assert_eq!(
            one_and_a_half_metres.in_unit(&centimeter),
            Ok(Expr::integer(150))
        );
        assert!(matches!(
            distance.in_unit(&seconds),
            Err(UnitError::IncompatibleDimensions { .. })
        ));
    }

    #[test]
    fn mixed_units_add_and_subtract_in_canonical_si() {
        let meter = length_unit("m", 1, 1);
        let kilometer = length_unit("km", 1_000, 1);
        let one_kilometer = Quantity::from_unit(Expr::integer(1), &kilometer);
        let five_hundred_metres = Quantity::from_unit(Expr::integer(500), &meter);

        let sum = one_kilometer
            .add(&five_hundred_metres)
            .expect("both quantities have length dimension");
        let difference = one_kilometer
            .subtract(&five_hundred_metres)
            .expect("both quantities have length dimension");

        assert_eq!(
            sum.in_unit(&kilometer),
            Ok(Expr::rational(3, 2).expect("nonzero denominator"))
        );
        assert_eq!(difference.in_unit(&meter), Ok(Expr::integer(500)));
    }

    #[test]
    fn multiplication_division_and_integer_powers_transform_dimensions() {
        let meter = length_unit("m", 1, 1);
        let second = unit("s", Dimension::base(BaseDimension::Time), 1, 1);
        let one_meter = Quantity::from_unit(Expr::integer(1), &meter);
        let two_seconds = Quantity::from_unit(Expr::integer(2), &second);
        let speed = one_meter
            .divide(&two_seconds)
            .expect("denominator is nonzero");
        let speed_unit = unit(
            "m/s",
            Dimension::base(BaseDimension::Length)
                .checked_sub(Dimension::base(BaseDimension::Time))
                .expect("small exponents fit"),
            1,
            1,
        );

        assert_eq!(speed.dimension(), speed_unit.dimension());
        assert_eq!(
            speed.in_unit(&speed_unit),
            Ok(Expr::rational(1, 2).expect("nonzero denominator"))
        );
        assert_eq!(
            one_meter
                .multiply(&one_meter)
                .expect("small dimensions fit")
                .dimension()
                .exponents(),
            [2, 0, 0, 0, 0, 0, 0]
        );
        assert_eq!(
            one_meter
                .pow_integer(-2)
                .expect("small dimensions fit")
                .dimension()
                .exponents(),
            [-2, 0, 0, 0, 0, 0, 0]
        );
    }

    #[test]
    fn invalid_sums_and_dimensionless_functions_are_typed() {
        let meter = length_unit("m", 1, 1);
        let second = unit("s", Dimension::base(BaseDimension::Time), 1, 1);
        let distance = Quantity::from_unit(Expr::integer(1), &meter);
        let duration = Quantity::from_unit(Expr::integer(1), &second);
        let dimensionless = Quantity::from_si(Expr::symbol("x"), Dimension::dimensionless());

        assert!(matches!(
            distance.add(&duration),
            Err(UnitError::IncompatibleDimensions { .. })
        ));
        assert!(matches!(
            distance.sin(),
            Err(UnitError::IncompatibleDimensions { .. })
        ));
        assert_eq!(
            dimensionless
                .sin()
                .expect("dimensionless argument")
                .dimension(),
            Dimension::dimensionless()
        );
        assert_eq!(
            dimensionless
                .cos()
                .expect("dimensionless argument")
                .dimension(),
            Dimension::dimensionless()
        );
        assert_eq!(
            dimensionless
                .exp()
                .expect("dimensionless argument")
                .dimension(),
            Dimension::dimensionless()
        );
    }

    #[test]
    fn unit_scales_and_exponent_arithmetic_reject_invalid_values_exactly() {
        let length = Dimension::base(BaseDimension::Length);
        assert_eq!(
            Unit::new("zero", length, 0, 1),
            Err(UnitError::InvalidScale)
        );
        assert_eq!(
            Unit::new("negative", length, -1, 1),
            Err(UnitError::InvalidScale)
        );
        assert_eq!(
            Unit::new("zero-denominator", length, 1, 0),
            Err(UnitError::InvalidScale)
        );
        let maximal = Dimension::new([i32::MAX, 0, 0, 0, 0, 0, 0]);
        assert_eq!(
            maximal.checked_add(length),
            Err(DimensionError::ExponentOverflow)
        );
        assert_eq!(
            Dimension::new([i32::MIN, 0, 0, 0, 0, 0, 0]).checked_scale(-1),
            Err(DimensionError::ExponentOverflow)
        );
    }

    #[test]
    fn division_preserves_symbolic_nonzero_conditions() {
        let dimensionless = Dimension::dimensionless();
        let numerator = Quantity::from_si(Expr::integer(1), dimensionless);
        let denominator = Quantity::from_si(Expr::symbol("x"), dimensionless);

        let quotient = numerator
            .divide(&denominator)
            .expect("symbolic division is represented with a guard");
        assert!(
            quotient
                .si_value()
                .domain_conditions()
                .contains(&DomainCondition::NonZero(Expr::symbol("x")))
        );
    }
}
