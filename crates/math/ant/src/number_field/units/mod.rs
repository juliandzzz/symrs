//! Exact Dirichlet ranks, roots of unity and rank-one unit generators.

mod cubic;
mod quadratic;

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{Signed, Zero};
use symrs_algebra::extension::{AlgebraicRoot, ExtensionError};
use symrs_algebra::high_precision::{
    BinaryPrecision, HighPrecisionReal, MAX_BINARY_PRECISION_BITS, MAX_NUMERIC_RATIONAL_BITS,
};

use super::{NumberField, NumberFieldElement};
use crate::{AntError, Result};

pub(super) use cubic::{CubicBounds, coordinates_in_box};
pub(super) use quadratic::{element as quadratic_element, fundamental_unit as quadratic_unit};

/// Bounds the candidate enumeration for a certified fundamental unit.
#[derive(Clone, Copy, Debug)]
pub struct UnitGroupLimits {
    max_candidates: usize,
}

impl UnitGroupLimits {
    /// Caps the number of norm candidates tested.
    #[must_use]
    pub const fn with_max_candidates(mut self, limit: usize) -> Self {
        self.max_candidates = limit;
        self
    }
}

impl Default for UnitGroupLimits {
    fn default() -> Self {
        Self {
            max_candidates: 250_000,
        }
    }
}

/// The torsion subgroup and an exact basis for the free part of the unit group.
#[derive(Clone, Debug)]
pub struct UnitGroup {
    torsion_generator: NumberFieldElement,
    torsion_order: usize,
    fundamental_unit: Option<NumberFieldElement>,
}

impl UnitGroup {
    /// A generator of the cyclic roots-of-unity subgroup.
    #[must_use]
    pub const fn torsion_generator(&self) -> &NumberFieldElement {
        &self.torsion_generator
    }

    /// The number of roots of unity in the field.
    #[must_use]
    pub const fn torsion_order(&self) -> usize {
        self.torsion_order
    }

    /// Basis of the unit group modulo roots of unity.
    #[must_use]
    pub fn fundamental_units(&self) -> &[NumberFieldElement] {
        self.fundamental_unit.as_slice()
    }

    /// The rank of the free part.
    #[must_use]
    pub fn rank(&self) -> usize {
        usize::from(self.fundamental_unit.is_some())
    }

    /// Numerically approximates the regulator at the requested binary precision.
    /// For rank one this is `ln(σ(ε))` at the real embedding used to choose
    /// the fundamental unit `ε`. The result is not an interval or a
    /// correctly rounded certificate. In rank zero it is exactly one.
    pub fn regulator_approx(&self, precision: BinaryPrecision) -> Result<HighPrecisionReal> {
        match &self.fundamental_unit {
            None => Ok(HighPrecisionReal::one(precision)),
            Some(unit) => regulator_log(unit, precision),
        }
    }
}

/// The Dirichlet unit rank, independent of whether generators can be computed.
#[must_use]
pub fn unit_rank(field: &NumberField) -> usize {
    let (real, complex_pairs) = field.signature();
    real + complex_pairs - 1
}

/// Computes the exact unit group with default limits.
pub fn unit_group(field: &NumberField) -> Result<UnitGroup> {
    unit_group_with_limits(field, UnitGroupLimits::default())
}

/// Computes the exact unit group over Q, quadratic fields, and cubic fields
/// of signature `(1, 1)`. A rank-one generator is the least unit greater
/// than one at the selected real embedding (the larger root for quadratics).
/// Returns [`AntError::Unsupported`] for other fields, or
/// [`AntError::ResourceLimit`] without a partial result on budget exhaustion.
pub fn unit_group_with_limits(field: &NumberField, limits: UnitGroupLimits) -> Result<UnitGroup> {
    let (real, complex_pairs) = field.signature();
    let fundamental_unit = match (real, complex_pairs) {
        (1, 0) | (0, 1) => None,
        (2, 0) => Some(quadratic_unit(field, limits)?.1),
        (1, 1) => Some(CubicBounds::new(field).fundamental_unit(field, limits)?),
        _ => return Err(AntError::Unsupported("unit generators for this signature")),
    };

    let (torsion_order, torsion_generator) = match (real, field.discriminant()) {
        (0, d) if *d == BigInt::from(-3) => (6, quadratic_element(field, &1.into(), &1.into())?),
        (0, d) if *d == BigInt::from(-4) => (4, quadratic_element(field, &0.into(), &1.into())?),
        _ => (
            2,
            field.element(vec![BigRational::from_integer((-1).into())])?,
        ),
    };
    Ok(UnitGroup {
        torsion_generator,
        torsion_order,
        fundamental_unit,
    })
}

fn regulator_log(
    unit: &NumberFieldElement,
    precision: BinaryPrecision,
) -> Result<HighPrecisionReal> {
    let field = unit.field();
    let coefficients = unit.coefficients();
    let index = field.signature().0 - 1;
    let mut root = AlgebraicRoot::new(
        field
            .polynomial()
            .iter()
            .cloned()
            .map(BigRational::from_integer),
        index,
    )
    .map_err(|error| match error {
        ExtensionError::ResourceLimit => AntError::ResourceLimit("regulator real-root isolation"),
        _ => AntError::Arithmetic("failed to isolate the regulator real embedding"),
    })?;
    let working = BinaryPrecision::new((precision.bits() + 16).min(MAX_BINARY_PRECISION_BITS))?;
    let (left, right) = root.interval();
    let radius = left.abs().max(right.abs());
    // A derivative majorant on the isolating interval accounts for error
    // amplification when the unit is evaluated in the power basis.
    let slope =
        coefficients.iter().enumerate().skip(1).rev().fold(
            BigRational::zero(),
            |value, (degree, coefficient)| {
                value * &radius + coefficient.abs() * BigInt::from(degree)
            },
        );
    let bits = u64::from(working.bits()) + slope.to_integer().bits() + 1;
    if bits > MAX_NUMERIC_RATIONAL_BITS {
        return Err(AntError::ResourceLimit(
            "regulator root refinement precision",
        ));
    }
    let (left, right) = root.refine(bits.div_ceil(3) as u32);
    let midpoint = (left + right) / BigInt::from(2);
    let value = coefficients
        .iter()
        .rev()
        .fold(BigRational::zero(), |value, coefficient| {
            value * &midpoint + coefficient
        });
    let logarithm = HighPrecisionReal::from_rational(&value, working)?.ln()?;
    Ok(logarithm.with_precision(precision)?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use num_traits::One;

    fn field(coefficients: &[i64]) -> NumberField {
        NumberField::new(coefficients.iter().copied().map(BigInt::from).collect()).unwrap()
    }

    #[test]
    fn quadratic_norm_minus_one_units_use_the_maximal_order() {
        for (f, expected) in [
            (field(&[-5, 0, 1]), BigRational::new(1.into(), 2.into())),
            (field(&[-2, 0, 1]), BigRational::one()),
        ] {
            let group = unit_group(&f).unwrap();
            assert_eq!(group.rank(), 1);
            assert_eq!(group.torsion_order(), 2);
            assert_eq!(
                group.fundamental_units()[0].coefficients(),
                &[expected.clone(), expected]
            );
            assert_eq!(group.fundamental_units()[0].norm(), -BigRational::one());
        }
    }

    #[test]
    fn real_quadratic_unit_can_have_norm_positive_one() {
        let group = unit_group(&field(&[-3, 0, 1])).unwrap();
        let unit = &group.fundamental_units()[0];
        assert_eq!(
            unit.coefficients(),
            &[BigRational::from_integer(2.into()), BigRational::one()]
        );
        assert_eq!(unit.norm(), BigRational::one());
    }

    #[test]
    fn imaginary_quadratic_torsion_generators_have_exact_order() {
        for (f, order) in [
            (field(&[3, 0, 1]), 6),
            (field(&[1, 0, 1]), 4),
            (field(&[5, 0, 1]), 2),
        ] {
            let units = unit_group(&f).unwrap();
            assert_eq!(units.rank(), 0);
            assert_eq!(units.torsion_order(), order);
            let one = f.element(vec![BigRational::one()]).unwrap();
            let mut power = units.torsion_generator().clone();
            for _ in 1..order {
                assert_ne!(power.coefficients(), one.coefficients());
                power = power.mul(units.torsion_generator()).unwrap();
            }
            assert_eq!(power.coefficients(), one.coefficients());
        }
    }

    #[test]
    fn complex_cubic_fundamental_unit_and_work_limit() {
        let f = field(&[-2, 0, 0, 1]);
        assert_eq!(unit_rank(&f), 1);
        let group = unit_group(&f).unwrap();
        let unit = &group.fundamental_units()[0];
        assert_eq!(
            unit.coefficients(),
            &[BigRational::one(), BigRational::one(), BigRational::one()]
        );
        assert_eq!(unit.norm(), BigRational::one());
        let limited = unit_group_with_limits(&f, UnitGroupLimits::default().with_max_candidates(1));
        assert!(matches!(limited, Err(AntError::ResourceLimit(_))));
    }

    #[test]
    fn quadratic_continued_fraction_finds_large_fundamental_unit() {
        let f = field(&[-991, 0, 1]);
        let group = unit_group(&f).unwrap();
        let unit = &group.fundamental_units()[0];
        assert_eq!(
            unit.coefficients(),
            &[
                BigRational::from_integer(379_516_400_906_811_930_638_014_896_080_u128.into()),
                BigRational::from_integer(12_055_735_790_331_359_447_442_538_767_u128.into()),
            ]
        );
        assert_eq!(unit.norm(), BigRational::one());
    }

    #[test]
    fn quadratic_budget_counts_convergents() {
        let f = field(&[-5, 0, 1]);
        let group =
            unit_group_with_limits(&f, UnitGroupLimits::default().with_max_candidates(1)).unwrap();
        assert_eq!(group.rank(), 1);
    }

    #[test]
    fn non_pure_complex_cubic_fundamental_unit() {
        let f = field(&[-1, -1, 0, 1]);
        let group = unit_group(&f).unwrap();
        assert_eq!(
            group.fundamental_units()[0].coefficients(),
            f.generator().coefficients()
        );
    }

    #[test]
    fn complex_cubic_fundamental_unit_in_nonmaximal_power_basis() {
        let f = field(&[-4, 0, 0, 1]);
        assert_eq!(f.index(), &BigInt::from(2));
        let group = unit_group(&f).unwrap();
        assert_eq!(group.rank(), 1);
        assert_eq!(
            group.fundamental_units()[0].coefficients(),
            &[
                BigRational::one(),
                BigRational::one(),
                BigRational::new(1.into(), 2.into()),
            ]
        );
    }

    #[test]
    fn rank_zero_regulator_is_exactly_one() {
        let precision = BinaryPrecision::new(2).unwrap();
        for f in [field(&[0, 1]), field(&[1, 0, 1])] {
            let regulator = unit_group(&f).unwrap().regulator_approx(precision).unwrap();
            assert_eq!(regulator, HighPrecisionReal::one(precision));
        }
    }

    #[test]
    fn quadratic_regulator_has_more_than_machine_precision() {
        let precision = BinaryPrecision::new(128).unwrap();
        let regulator = unit_group(&field(&[-5, 0, 1]))
            .unwrap()
            .regulator_approx(precision)
            .unwrap();
        let expected = BigRational::new(
            "48121182505960344749775891342436842313518433438566"
                .parse()
                .unwrap(),
            BigInt::from(10).pow(50),
        );
        let error = (regulator.to_rational() - expected).abs();
        assert_eq!(regulator.precision(), precision);
        assert!(error < BigRational::new(BigInt::one(), BigInt::one() << 120));
    }

    #[test]
    fn complex_cubic_regulator_uses_its_unique_real_place() {
        let precision = BinaryPrecision::new(80).unwrap();
        let root = 2.0_f64.cbrt();
        let expected = (1.0 + root + root * root).ln();
        for f in [field(&[-2, 0, 0, 1]), field(&[-4, 0, 0, 1])] {
            let regulator = unit_group(&f).unwrap().regulator_approx(precision).unwrap();
            assert_eq!(regulator.precision(), precision);
            assert!((regulator.to_f64().unwrap() - expected).abs() < 1e-14);
        }
    }

    #[test]
    fn rank_is_available_when_the_generators_are_not() {
        let f = field(&[1, -3, 0, 1]);
        assert_eq!(unit_rank(&f), 2);
        assert!(matches!(unit_group(&f), Err(AntError::Unsupported(_))));
    }
}
