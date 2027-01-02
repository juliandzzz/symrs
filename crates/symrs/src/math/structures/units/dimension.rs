//! Exact rational dimension vectors. Integer-only SI vectors stay inline.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Mutex;

use num_rational::BigRational;
use num_traits::{One, ToPrimitive, Zero};
use thiserror::Error;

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

/// A product of SI and user-defined bases raised to exact rational powers.
///
/// To keep `Copy` and const SI construction, each distinct non-inline vector
/// is interned for the lifetime of the process. Inference uses owned working
/// vectors and interns only the dimensions it returns.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct Dimension {
    integers: [i32; 7],
    extended: Option<&'static Extension>,
}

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
        Self {
            integers: exponents,
            extended: None,
        }
    }

    /// Returns the dimensionless vector [0; 7].
    pub const fn dimensionless() -> Self {
        Self::new([0; 7])
    }

    /// Returns the unit vector for one SI base dimension.
    pub const fn base(base: BaseDimension) -> Self {
        let mut exponents = [0; 7];
        exponents[base.index()] = 1;
        Self {
            integers: exponents,
            extended: None,
        }
    }

    /// Constructs a vector with exact rational SI exponents.
    pub fn from_rational(exponents: [BigRational; 7]) -> Self {
        Powers {
            si: exponents,
            custom: BTreeMap::new(),
        }
        .into_dimension()
    }

    /// Creates an independent named base, distinct even from SI names.
    pub fn custom(name: impl Into<String>) -> Self {
        let mut powers = Powers::default();
        powers.custom.insert(name.into(), BigRational::one());
        powers.into_dimension()
    }

    /// SI projection for integer dimensions. Use `rational_exponents` for roots.
    ///
    /// # Panics
    /// Panics if any SI exponent is not representable as an `i32`.
    pub const fn exponents(self) -> [i32; 7] {
        if let Some(extra) = self.extended {
            assert!(
                extra.overrides == 0,
                "use rational_exponents for non-i32 powers"
            );
        }
        self.integers
    }

    /// Returns one SI exponent. Panics if it cannot be represented as an `i32`.
    pub const fn exponent(self, base: BaseDimension) -> i32 {
        if let Some(extra) = self.extended {
            assert!(
                extra.overrides & (1 << base.index()) == 0,
                "use rational_exponents for non-i32 powers"
            );
        }
        self.integers[base.index()]
    }

    /// Returns all seven SI exponents, independent of custom bases.
    pub fn rational_exponents(self) -> [BigRational; 7] {
        match self.extended {
            Some(extra) => extra.powers.si.clone(),
            None => self.integers.map(|n| BigRational::from_integer(n.into())),
        }
    }

    /// Nonzero powers of named bases, in lexicographic order.
    pub fn custom_exponents(self) -> BTreeMap<String, BigRational> {
        self.extended
            .map(|extra| extra.powers.custom.clone())
            .unwrap_or_default()
    }

    /// Raises the dimension to an exact rational power without rounding.
    pub fn checked_pow(self, factor: &BigRational) -> Result<Self, DimensionError> {
        let mut powers = Powers::from(self);
        powers.scale(factor);
        Ok(powers.into_dimension())
    }

    /// Adds the exponents of two dimensions, as for multiplication.
    ///
    /// # Errors
    /// Returns DimensionError::ExponentOverflow on overflow of inline SI vectors.
    pub fn checked_add(self, other: Self) -> Result<Self, DimensionError> {
        if self.extended.is_some() || other.extended.is_some() {
            let mut powers = Powers::from(self);
            powers.accumulate(&Powers::from(other), &BigRational::one());
            return Ok(powers.into_dimension());
        }
        let mut exponents = [0; 7];
        for ((result, left), right) in exponents.iter_mut().zip(self.integers).zip(other.integers) {
            *result = left
                .checked_add(right)
                .ok_or(DimensionError::ExponentOverflow)?;
        }
        Ok(Self::new(exponents))
    }

    /// Subtracts the exponents of another dimension, as for division.
    ///
    /// # Errors
    /// Returns DimensionError::ExponentOverflow on overflow of inline SI vectors.
    pub fn checked_sub(self, other: Self) -> Result<Self, DimensionError> {
        if self.extended.is_some() || other.extended.is_some() {
            let mut powers = Powers::from(self);
            powers.accumulate(&Powers::from(other), &-BigRational::one());
            return Ok(powers.into_dimension());
        }
        let mut exponents = [0; 7];
        for ((result, left), right) in exponents.iter_mut().zip(self.integers).zip(other.integers) {
            *result = left
                .checked_sub(right)
                .ok_or(DimensionError::ExponentOverflow)?;
        }
        Ok(Self::new(exponents))
    }

    /// Multiplies every exponent by an exact integer power.
    ///
    /// # Errors
    /// Returns DimensionError::ExponentOverflow on overflow of inline SI vectors.
    pub fn checked_scale(self, factor: i32) -> Result<Self, DimensionError> {
        if self.extended.is_some() {
            return self.checked_pow(&BigRational::from_integer(factor.into()));
        }
        let mut exponents = [0; 7];
        for (result, value) in exponents.iter_mut().zip(self.integers) {
            *result = value
                .checked_mul(factor)
                .ok_or(DimensionError::ExponentOverflow)?;
        }
        Ok(Self::new(exponents))
    }
}

#[derive(Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
struct Extension {
    overrides: u8,
    powers: Powers,
}

#[derive(Clone, Debug, Default, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub(super) struct Powers {
    si: [BigRational; 7],
    custom: BTreeMap<String, BigRational>,
}

impl From<Dimension> for Powers {
    fn from(dimension: Dimension) -> Self {
        Self {
            si: dimension.rational_exponents(),
            custom: dimension.custom_exponents(),
        }
    }
}

impl Powers {
    pub(super) fn accumulate(&mut self, other: &Self, factor: &BigRational) {
        for (lhs, rhs) in self.si.iter_mut().zip(&other.si) {
            if !rhs.is_zero() {
                *lhs += rhs * factor;
            }
        }
        accumulate(&mut self.custom, &other.custom, factor);
    }

    pub(super) fn scale(&mut self, factor: &BigRational) {
        if factor.is_zero() {
            *self = Self::default();
            return;
        }
        for exponent in self.si.iter_mut().chain(self.custom.values_mut()) {
            *exponent *= factor;
        }
    }

    pub(super) fn into_dimension(self) -> Dimension {
        let mut overrides = 0;
        let integers = std::array::from_fn(|i| {
            let value = &self.si[i];
            if value.is_integer()
                && let Some(n) = value.numer().to_i32()
            {
                return n;
            }
            overrides |= 1 << i;
            0
        });
        if overrides == 0 && self.custom.is_empty() {
            return Dimension::new(integers);
        }
        static INTERNED: Mutex<BTreeSet<&Extension>> = Mutex::new(BTreeSet::new());
        let key = Extension {
            overrides,
            powers: self,
        };
        let mut pool = INTERNED
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let value = if let Some(&known) = pool.get(&key) {
            known
        } else {
            let entry: &Extension = Box::leak(Box::new(key));
            pool.insert(entry);
            entry
        };
        Dimension {
            integers,
            extended: Some(value),
        }
    }
}

pub(super) fn accumulate(
    lhs: &mut BTreeMap<String, BigRational>,
    rhs: &BTreeMap<String, BigRational>,
    factor: &BigRational,
) {
    for (name, value) in rhs {
        let entry = lhs.entry(name.clone()).or_default();
        *entry += value * factor;
        if entry.is_zero() {
            lhs.remove(name);
        }
    }
}
