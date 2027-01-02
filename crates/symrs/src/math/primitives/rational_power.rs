use num_rational::BigRational;
use num_traits::{Signed, Zero};
use thiserror::Error;

use crate::{Expr, ExprError};

/// Domain requirement for a real rational-power head.
///
/// Its arguments are the real base and exact rational exponent. The predicate
/// records that the real value exists under the parity and zero conventions in
/// docs/semantics/RADICAL_SEMANTICS.md; it is a requirement, not a proof.
pub const REAL_RATIONAL_POWER_DOMAIN_PREDICATE: &str = "symrs::math::real_rational_power_domain";

/// Domain predicate requiring a defined, nonnegative real argument.
pub const REAL_NONNEGATIVE_DOMAIN_PREDICATE: &str = "symrs::math::real_nonnegative";

/// Errors raised while constructing a real rational power.
#[derive(Clone, Debug, Error, Eq, PartialEq)]
pub enum RationalPowerError {
    /// An exact negative base with even reduced denominator has no real value.
    #[error("a negative base with an even denominator has no real rational power")]
    NegativeBaseEvenDenominator,
    /// Zero raised to a nonpositive rational exponent is undefined.
    #[error("zero raised to a nonpositive rational exponent is undefined")]
    UndefinedZeroPower,
    /// An existing exact-expression constructor rejected an integer power.
    #[error(transparent)]
    Expression(#[from] ExprError),
}

/// Constructs an exact real rational power while preserving its real domain.
///
/// The exponent is a canonical BigRational, so denominator parity is evaluated
/// after reduction. Integer exponents reuse Expr::pow. Noninteger exponents
/// use Expr's native rational-power node and preserve its domain requirements.
/// Perfect rational roots fold exactly. A known invalid exact real base is
/// rejected instead of being reinterpreted on a complex branch.
///
/// The constructor does not flatten nested rational powers or combine
/// radicands. Opaque domain requirements are not proofs and cannot authorize
/// branch-sensitive rewrites.
///
/// # Errors
/// Returns NegativeBaseEvenDenominator for a known negative exact base with an
/// even reduced denominator, UndefinedZeroPower for zero to a nonpositive
/// exponent, or Expression if the existing integer-power constructor rejects
/// the request.
pub fn real_rational_power(base: Expr, exponent: BigRational) -> Result<Expr, RationalPowerError> {
    Expr::pow_rational(base, exponent).map_err(|error| match error {
        ExprError::UndefinedZeroPower => RationalPowerError::UndefinedZeroPower,
        ExprError::NegativeBaseEvenDenominator => RationalPowerError::NegativeBaseEvenDenominator,
        other => RationalPowerError::Expression(other),
    })
}

#[derive(Clone, Copy)]
/// Real-base restrictions imposed by a rational-power domain predicate.
pub(crate) enum RealPowerRequirement {
    Real,
    NonZero,
    NonNegative,
    Positive,
}

impl RealPowerRequirement {
    pub(crate) fn from_exponent(exponent: &BigRational) -> Self {
        let denominator_is_even = (exponent.denom() % 2u8).is_zero();
        if exponent.numer().is_zero() {
            Self::NonZero
        } else if denominator_is_even {
            if exponent.numer().is_negative() {
                Self::Positive
            } else {
                Self::NonNegative
            }
        } else if exponent.numer().is_negative() {
            Self::NonZero
        } else {
            Self::Real
        }
    }

    pub(crate) fn accepts_rational(self, base: &BigRational) -> bool {
        match self {
            Self::Real => true,
            Self::NonZero => !base.is_zero(),
            Self::NonNegative => !base.is_negative(),
            Self::Positive => base.is_positive(),
        }
    }
}

#[cfg(test)]
mod tests {
    use num_rational::BigRational;
    use num_traits::Zero;

    use crate::{DomainCondition, Expr, ExprView};

    use super::{
        REAL_NONNEGATIVE_DOMAIN_PREDICATE, REAL_RATIONAL_POWER_DOMAIN_PREDICATE,
        RationalPowerError, real_rational_power,
    };

    fn rational(numerator: i64, denominator: i64) -> BigRational {
        BigRational::new(numerator.into(), denominator.into())
    }

    #[test]
    fn integer_exponents_reuse_expr_power_and_its_guards() {
        assert_eq!(
            real_rational_power(Expr::integer(3), BigRational::from_integer(2.into()))
                .expect("integer power"),
            Expr::integer(9)
        );

        let x = Expr::symbol("x");
        let zero_power =
            real_rational_power(x.clone(), BigRational::zero()).expect("symbolic exponent zero");
        assert_eq!(zero_power, Expr::integer(1));
        let inverse = real_rational_power(x.clone(), BigRational::from_integer((-1).into()))
            .expect("symbolic inverse");
        assert_eq!(inverse.domain_conditions(), &[DomainCondition::NonZero(x)]);
    }

    #[test]
    fn reduced_noninteger_exponent_uses_native_exact_power() {
        let x = Expr::symbol("x");
        let powered = real_rational_power(x.clone(), rational(2, 6))
            .expect("symbolic power with reduced exponent");
        assert!(matches!(
            powered.view(),
            ExprView::RationalPow { base, exponent }
                if base == &x && exponent == &rational(1, 3)
        ));
        assert!(
            powered
                .domain_conditions()
                .contains(&DomainCondition::predicate(
                    REAL_RATIONAL_POWER_DOMAIN_PREDICATE,
                    [x, Expr::rational(1, 3).expect("reduced rational")],
                ))
        );
    }

    #[test]
    fn even_denominator_requires_nonnegative_base() {
        let x = Expr::symbol("x");
        let powered = real_rational_power(x.clone(), rational(1, 2))
            .expect("symbolic square root with a domain requirement");

        assert!(
            powered
                .domain_conditions()
                .contains(&DomainCondition::predicate(
                    REAL_NONNEGATIVE_DOMAIN_PREDICATE,
                    [x.clone()],
                ))
        );
        assert!(
            powered
                .domain_conditions()
                .contains(&DomainCondition::predicate(
                    REAL_RATIONAL_POWER_DOMAIN_PREDICATE,
                    [x, Expr::rational(1, 2).expect("rational exponent")],
                ))
        );
        assert!(
            !powered
                .domain_conditions()
                .iter()
                .any(|condition| matches!(condition, DomainCondition::NonZero(_)))
        );
    }

    #[test]
    fn negative_exponents_retain_nonzero_requirement() {
        let x = Expr::symbol("x");
        let odd_denominator = real_rational_power(x.clone(), rational(-1, 3))
            .expect("negative odd-denominator power");
        assert!(
            odd_denominator
                .domain_conditions()
                .contains(&DomainCondition::NonZero(x.clone()))
        );

        let even_denominator = real_rational_power(x.clone(), rational(-1, 2))
            .expect("negative even-denominator power");
        assert!(
            even_denominator
                .domain_conditions()
                .contains(&DomainCondition::NonZero(x.clone()))
        );
        assert!(
            even_denominator
                .domain_conditions()
                .contains(&DomainCondition::predicate(
                    REAL_NONNEGATIVE_DOMAIN_PREDICATE,
                    [x],
                ))
        );
    }

    #[test]
    fn known_negative_even_root_is_rejected() {
        assert_eq!(
            real_rational_power(Expr::integer(-8), rational(1, 2)),
            Err(RationalPowerError::NegativeBaseEvenDenominator)
        );
        assert_eq!(
            real_rational_power(Expr::integer(-8), rational(-1, 4)),
            Err(RationalPowerError::NegativeBaseEvenDenominator)
        );
    }

    #[test]
    fn zero_to_nonpositive_exponent_is_rejected() {
        for exponent in [BigRational::zero(), rational(-1, 3), rational(-1, 2)] {
            assert_eq!(
                real_rational_power(Expr::integer(0), exponent),
                Err(RationalPowerError::UndefinedZeroPower)
            );
        }
    }

    #[test]
    fn nested_rational_powers_are_not_flattened() {
        let x = Expr::symbol("x");
        let inner = real_rational_power(x, rational(2, 3)).expect("odd-denominator inner power");
        let outer = real_rational_power(inner.clone(), rational(1, 2))
            .expect("outer square root retains its domain");
        assert!(
            matches!(outer.view(), ExprView::RationalPow { base, exponent }
            if base == &inner && exponent == &rational(1, 2))
        );
        assert!(
            outer
                .domain_conditions()
                .contains(&DomainCondition::predicate(
                    REAL_NONNEGATIVE_DOMAIN_PREDICATE,
                    [inner],
                ))
        );
    }
}
