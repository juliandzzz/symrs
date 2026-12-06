//! Runtime principal complex branches for log, power, and square root.
//!
//! The Rubi DSL dispatches one-argument logarithms and powers outside its exact
//! fast paths through these constructors.

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Signed, ToPrimitive, Zero};
use thiserror::Error;

use crate::math::complex_exact::GaussianRational;
use crate::math::{RationalPowerError, real_rational_power};
use crate::{DomainCondition, Expr, ExprError, ExprView};

/// Domain predicate requiring an argument outside the principal-log cut
/// (-infinity, 0] in the complex plane.
pub const COMPLEX_LOG_BRANCH_PREDICATE: &str = "symrs::math::complex_principal_log_off_cut";
/// Domain predicate requiring an argument outside the principal-square-root
/// cut (-infinity, 0] in the complex plane.
pub const COMPLEX_SQRT_BRANCH_PREDICATE: &str = "symrs::math::complex_principal_sqrt_off_cut";
/// Domain predicate documenting an opaque principal complex power branch.
pub const COMPLEX_POWER_BRANCH_PREDICATE: &str = "symrs::math::complex_principal_power_branch";

const REAL_POSITIVE_PREDICATE: &str = "symrs::math::real_positive";
const REAL_NONNEGATIVE_PREDICATE: &str = "symrs::math::real_nonnegative";

/// Failures while constructing a conservative principal complex branch.
#[derive(Clone, Debug, Error, Eq, PartialEq)]
pub enum ComplexBranchError {
    /// The requested form is outside the exact and guarded operations here.
    #[error("unsupported complex branch operation: {0}")]
    Unsupported(&'static str),
    /// A branch operation is undefined because its argument is zero.
    #[error("division by zero in a principal complex branch")]
    DivisionByZero,
    /// A requested exact branch value is not represented by the supported exact forms.
    #[error("principal branch value is not exact in the supported forms: {0}")]
    NonExactBranch(&'static str),
    /// An exact expression constructor rejected the operation.
    #[error(transparent)]
    Expression(#[from] ExprError),
}

/// Constructs the principal complex logarithm without applying product rules.
///
/// Positive exact rationals use a real log head; negative exact rationals use
/// log(|x|) + I*Pi. Exact Gaussian-rational arguments are evaluated only when
/// their principal argument is one of the supported exact angles. All remaining
/// symbolic or unsupported-angle cases retain an opaque log head and carry a
/// condition excluding the principal branch cut.
pub fn principal_log(expression: Expr) -> Result<Expr, ComplexBranchError> {
    if let Some(value) = expression.as_rational() {
        return logarithm_of_rational(&expression, value);
    }
    if is_named_constant(&expression, "E") {
        return Ok(preserve_conditions(Expr::integer(1), &[&expression]));
    }

    if let Some(value) = exact_gaussian(&expression) {
        if value.is_zero() {
            return Err(ComplexBranchError::DivisionByZero);
        }
        if let Some(real) = value.as_rational() {
            return logarithm_of_rational(&expression, real);
        }
        let real = value.real_part();
        let imaginary = value.imaginary_part();
        if let Some(angle) = principal_angle_as_pi_multiple(real, imaginary) {
            let norm = value.norm_squared();
            let log_norm = positive_rational_log(&norm);
            let real_part = Expr::mul([rational_expr(&rational(1, 2)), log_norm]);
            let angle = Expr::mul([pi(), rational_expr(&angle)]);
            let imaginary_part = Expr::mul([imaginary_unit(), angle]);
            return Ok(preserve_conditions(
                Expr::add([real_part, imaginary_part]),
                &[&expression],
            ));
        }
    }

    let logarithm = Expr::apply("log", [expression.clone()]);
    if is_known_positive_real(&expression) {
        return Ok(preserve_conditions(logarithm, &[&expression]));
    }
    Ok(logarithm.with_domain_condition(DomainCondition::predicate(
        COMPLEX_LOG_BRANCH_PREDICATE,
        [expression.clone()],
    )))
}

/// Returns whether the expression is an exact non-real Gaussian rational.
pub fn is_exact_nonreal_gaussian(expression: &Expr) -> bool {
    exact_gaussian(expression).is_some_and(|value| !value.is_real())
}

/// Constructs the principal square root, folding only exact supported roots.
///
/// Nonnegative exact reals use the core exact rational-power constructor.
/// Negative exact reals become I*sqrt(|x|). A Gaussian rational whose square
/// root remains in Q(i) is returned exactly; other inputs retain an opaque,
/// branch-conditioned sqrt head.
pub fn principal_sqrt(expression: Expr) -> Result<Expr, ComplexBranchError> {
    let half = rational(1, 2);
    if let Some(value) = expression.as_rational() {
        if value.is_negative() {
            let magnitude = Expr::from_normalized_rational(-value.clone());
            let root = real_rational_power_with_branch_error(magnitude, half)?;
            return Ok(preserve_conditions(
                Expr::mul([imaginary_unit(), root]),
                &[&expression],
            ));
        }
        return real_rational_power_with_branch_error(expression.clone(), half)
            .map(|root| preserve_conditions(root, &[&expression]));
    }

    if is_known_nonnegative_real(&expression) {
        return real_rational_power_with_branch_error(expression.clone(), half)
            .map(|root| preserve_conditions(root, &[&expression]));
    }

    if let Some(value) = exact_gaussian(&expression)
        && !value.is_real()
        && let Some((root_real, root_imaginary)) =
            gaussian_square_root(value.real_part(), value.imaginary_part())
    {
        return Ok(preserve_conditions(
            gaussian_expression(&root_real, &root_imaginary),
            &[&expression],
        ));
    }

    Ok(
        Expr::apply("sqrt", [expression.clone()]).with_domain_condition(
            DomainCondition::predicate(COMPLEX_SQRT_BRANCH_PREDICATE, [expression]),
        ),
    )
}

/// Constructs the principal complex power without flattening nested powers.
///
/// Integer powers reuse Expr::pow; square roots use principal_sqrt. Exact
/// rational powers of positive real inputs use Expr::pow_rational. Negative
/// exact rationals use a root-of-unity phase for denominators 2, 3, 4, and 6;
/// other rational denominators stay opaque with an explicit branch condition.
/// General expressions use exp(exponent * principal_log(base)).
pub fn principal_power(base: Expr, exponent: Expr) -> Result<Expr, ComplexBranchError> {
    if let Some(value) = exponent.as_rational() {
        if value.denom().is_one() {
            let powered =
                Expr::pow(base.clone(), value.numer().clone()).map_err(map_expression_error)?;
            return Ok(preserve_conditions(powered, &[&base, &exponent]));
        }

        if value == &rational(1, 2) {
            let root = principal_sqrt(base.clone())?;
            return Ok(preserve_conditions(root, &[&base, &exponent]));
        }

        if let Some(real) = base.as_rational() {
            if real.is_negative() {
                if let Some(phase) = rational_power_phase(value) {
                    let magnitude = Expr::from_normalized_rational(-real.clone());
                    let magnitude_power =
                        real_rational_power_with_branch_error(magnitude, value.clone())?;
                    let powered = multiply_phase_and_magnitude(phase, magnitude_power);
                    return Ok(preserve_conditions(powered, &[&base, &exponent]));
                }
                return Ok(opaque_principal_power(&base, &exponent));
            }

            let powered = real_rational_power_with_branch_error(base.clone(), value.clone())?;
            return Ok(preserve_conditions(powered, &[&base, &exponent]));
        }

        if is_known_positive_real(&base) {
            let powered = real_rational_power_with_branch_error(base.clone(), value.clone())?;
            return Ok(preserve_conditions(powered, &[&base, &exponent]));
        }
    }

    let logarithm = principal_log(base.clone())?;
    let exponent_times_log = Expr::mul([exponent.clone(), logarithm]);
    let powered = Expr::apply("exp", [exponent_times_log]);
    Ok(preserve_conditions(powered, &[&base, &exponent]))
}

/// Constructs the real principal argument atan2(y, x) used by Rubi's
/// two-argument ArcTan[x, y] form, with the library's horizontal-first order.
/// Only exact rational real input pairs are reduced using quadrant-aware
/// offsets. Symbolic, inexact, and complex inputs remain opaque and carry the
/// nonzero-radius condition; no quadrant is guessed for them.
pub fn principal_real_arctan2(horizontal: Expr, vertical: Expr) -> Expr {
    let sources = [&horizontal, &vertical];
    if let (Some(horizontal_value), Some(vertical_value)) =
        (horizontal.as_rational(), vertical.as_rational())
    {
        let horizontal_value = horizontal_value.clone();
        let vertical_value = vertical_value.clone();
        if horizontal_value.is_zero() && vertical_value.is_zero() {
            let undefined = Expr::apply("ArcTan", [horizontal.clone(), vertical.clone()])
                .with_domain_condition(DomainCondition::NonZero(Expr::integer(0)));
            return preserve_conditions(undefined, &sources);
        }

        let angle = if horizontal_value.is_zero() {
            rational_pi_multiple(if vertical_value.is_positive() {
                rational(1, 2)
            } else {
                rational(-1, 2)
            })
        } else if vertical_value.is_zero() {
            if horizontal_value.is_positive() {
                Expr::integer(0)
            } else {
                pi()
            }
        } else {
            let ratio = &vertical_value / &horizontal_value;
            let principal_ratio_angle = if ratio == BigRational::one() {
                rational_pi_multiple(rational(1, 4))
            } else if ratio == -BigRational::one() {
                rational_pi_multiple(rational(-1, 4))
            } else {
                Expr::arctan(rational_expr(&ratio))
            };
            if horizontal_value.is_negative() {
                let branch_offset = if vertical_value.is_positive() {
                    pi()
                } else {
                    negate(pi())
                };
                Expr::add([principal_ratio_angle, branch_offset])
            } else {
                principal_ratio_angle
            }
        };
        return preserve_conditions(angle, &sources);
    }

    let radius_squared = Expr::add([
        Expr::pow(horizontal.clone(), BigInt::from(2))
            .expect("squaring the horizontal ArcTan argument is defined"),
        Expr::pow(vertical.clone(), BigInt::from(2))
            .expect("squaring the vertical ArcTan argument is defined"),
    ]);
    let phase = Expr::apply("ArcTan", [horizontal.clone(), vertical.clone()])
        .with_domain_condition(DomainCondition::NonZero(radius_squared));
    preserve_conditions(phase, &sources)
}

fn logarithm_of_rational(source: &Expr, value: &BigRational) -> Result<Expr, ComplexBranchError> {
    if value.is_zero() {
        return Err(ComplexBranchError::DivisionByZero);
    }
    if value.is_positive() {
        return Ok(preserve_conditions(positive_rational_log(value), &[source]));
    }

    let magnitude_log = positive_rational_log(&-value.clone());
    let logarithm = Expr::add([magnitude_log, Expr::mul([imaginary_unit(), pi()])]);
    Ok(preserve_conditions(logarithm, &[source]))
}

fn positive_rational_log(value: &BigRational) -> Expr {
    debug_assert!(value.is_positive());
    if value.is_one() {
        Expr::integer(0)
    } else {
        Expr::apply("log", [rational_expr(value)])
    }
}

fn principal_angle_as_pi_multiple(
    real: &BigRational,
    imaginary: &BigRational,
) -> Option<BigRational> {
    if imaginary.is_zero() {
        return Some(if real.is_positive() {
            BigRational::zero()
        } else {
            BigRational::one()
        });
    }
    if real.is_zero() {
        return Some(if imaginary.is_positive() {
            rational(1, 2)
        } else {
            rational(-1, 2)
        });
    }
    if real == imaginary && real.is_positive() {
        return Some(rational(1, 4));
    }
    None
}

fn gaussian_square_root(
    real: &BigRational,
    imaginary: &BigRational,
) -> Option<(BigRational, BigRational)> {
    let norm = real * real + imaginary * imaginary;
    let modulus = exact_rational_square_root(&norm)?;
    let two = BigRational::from_integer(BigInt::from(2));
    let real_square = (&modulus + real) / &two;
    let imaginary_square = (&modulus - real) / two;
    let root_real = exact_rational_square_root(&real_square)?;
    let root_imaginary = exact_rational_square_root(&imaginary_square)?;
    let signed_imaginary = if imaginary.is_negative() {
        -root_imaginary
    } else {
        root_imaginary
    };
    Some((root_real, signed_imaginary))
}

fn exact_rational_square_root(value: &BigRational) -> Option<BigRational> {
    if value.is_negative() {
        return None;
    }
    let numerator = exact_integer_square_root(value.numer())?;
    let denominator = exact_integer_square_root(value.denom())?;
    Some(BigRational::new(numerator, denominator))
}

fn exact_integer_square_root(value: &BigInt) -> Option<BigInt> {
    if value.is_negative() {
        return None;
    }
    if value.is_zero() {
        return Some(BigInt::zero());
    }

    let initial_bits = usize::try_from(value.bits().div_ceil(2)).ok()?;
    let mut root = BigInt::one() << initial_bits;
    loop {
        let next = (&root + value / &root) >> 1usize;
        if next >= root {
            break;
        }
        root = next;
    }
    ((&root * &root) == value.clone()).then_some(root)
}

fn gaussian_components(expression: &Expr) -> Option<(BigRational, BigRational)> {
    if let Some(value) = expression.as_rational() {
        return Some((value.clone(), BigRational::zero()));
    }
    if is_named_constant(expression, "I") {
        return Some((BigRational::zero(), BigRational::one()));
    }

    match expression.view() {
        ExprView::Add(terms) => {
            let mut real = BigRational::zero();
            let mut imaginary = BigRational::zero();
            for term in terms {
                let (term_real, term_imaginary) = gaussian_components(term)?;
                real += term_real;
                imaginary += term_imaginary;
            }
            Some((real, imaginary))
        }
        ExprView::Mul(factors) => {
            let mut coefficient = BigRational::one();
            let mut contains_i = false;
            for factor in factors {
                if let Some(value) = factor.as_rational() {
                    coefficient *= value;
                } else if is_named_constant(factor, "I") && !contains_i {
                    contains_i = true;
                } else {
                    return None;
                }
            }
            if contains_i {
                Some((BigRational::zero(), coefficient))
            } else {
                Some((coefficient, BigRational::zero()))
            }
        }
        _ => None,
    }
}

fn exact_gaussian(expression: &Expr) -> Option<GaussianRational> {
    let (real, imaginary) = gaussian_components(expression)?;
    GaussianRational::new(real, imaginary).ok()
}

fn gaussian_expression(real: &BigRational, imaginary: &BigRational) -> Expr {
    let mut terms = Vec::with_capacity(2);
    if !real.is_zero() {
        terms.push(rational_expr(real));
    }
    if !imaginary.is_zero() {
        terms.push(Expr::mul([rational_expr(imaginary), imaginary_unit()]));
    }
    Expr::add(terms)
}

fn rational_power_phase(exponent: &BigRational) -> Option<Expr> {
    let denominator = exponent.denom();
    let q = [2u32, 3, 4, 6]
        .into_iter()
        .find(|candidate| denominator == &BigInt::from(*candidate))?;
    let period = q * 2;
    let modulus = BigInt::from(period);
    let remainder = exponent.numer() % &modulus;
    let remainder = if remainder.is_negative() {
        remainder + &modulus
    } else {
        remainder
    };
    let numerator = remainder.to_u32()?;

    match q {
        2 => Some(match numerator {
            0 => Expr::integer(1),
            1 => imaginary_unit(),
            2 => Expr::integer(-1),
            3 => negate(imaginary_unit()),
            _ => unreachable!("remainder reduced modulo four"),
        }),
        3 => {
            let half = rational_expr(&rational(1, 2));
            let root_three_over_two = Expr::mul([half.clone(), square_root_integer(3)]);
            Some(match numerator {
                0 => Expr::integer(1),
                1 => complex_from_parts(half.clone(), root_three_over_two.clone()),
                2 => complex_from_parts(negate(half.clone()), root_three_over_two),
                3 => Expr::integer(-1),
                4 => complex_from_parts(
                    negate(half.clone()),
                    negate(Expr::mul([
                        rational_expr(&rational(1, 2)),
                        square_root_integer(3),
                    ])),
                ),
                5 => complex_from_parts(
                    half,
                    negate(Expr::mul([
                        rational_expr(&rational(1, 2)),
                        square_root_integer(3),
                    ])),
                ),
                _ => unreachable!("remainder reduced modulo six"),
            })
        }
        4 => {
            let root_two_over_two =
                Expr::mul([rational_expr(&rational(1, 2)), square_root_integer(2)]);
            Some(match numerator {
                0 => Expr::integer(1),
                1 => complex_from_parts(root_two_over_two.clone(), root_two_over_two.clone()),
                2 => imaginary_unit(),
                3 => complex_from_parts(negate(root_two_over_two.clone()), root_two_over_two),
                4 => Expr::integer(-1),
                5 => {
                    complex_from_parts(negate(root_two_over_two.clone()), negate(root_two_over_two))
                }
                6 => negate(imaginary_unit()),
                7 => complex_from_parts(root_two_over_two.clone(), negate(root_two_over_two)),
                _ => unreachable!("remainder reduced modulo eight"),
            })
        }
        6 => {
            let half = rational_expr(&rational(1, 2));
            let root_three_over_two =
                Expr::mul([rational_expr(&rational(1, 2)), square_root_integer(3)]);
            Some(match numerator {
                0 => Expr::integer(1),
                1 => complex_from_parts(root_three_over_two.clone(), half.clone()),
                2 => complex_from_parts(half.clone(), root_three_over_two.clone()),
                3 => imaginary_unit(),
                4 => complex_from_parts(negate(half.clone()), root_three_over_two),
                5 => complex_from_parts(negate(root_three_over_two.clone()), half.clone()),
                6 => Expr::integer(-1),
                7 => complex_from_parts(negate(root_three_over_two.clone()), negate(half.clone())),
                8 => complex_from_parts(negate(half.clone()), negate(root_three_over_two.clone())),
                9 => negate(imaginary_unit()),
                10 => complex_from_parts(half, negate(root_three_over_two)),
                11 => complex_from_parts(root_three_over_two, negate(half)),
                _ => unreachable!("remainder reduced modulo twelve"),
            })
        }
        _ => None,
    }
}

fn multiply_phase_and_magnitude(phase: Expr, magnitude: Expr) -> Expr {
    if let Some(coefficient) = magnitude.as_rational()
        && let ExprView::Add(terms) = phase.view()
    {
        return Expr::add(
            terms
                .iter()
                .cloned()
                .map(|term| Expr::mul([rational_expr(coefficient), term])),
        );
    }
    Expr::mul([phase, magnitude])
}

fn opaque_principal_power(base: &Expr, exponent: &Expr) -> Expr {
    Expr::apply("principal_power", [base.clone(), exponent.clone()]).with_domain_condition(
        DomainCondition::predicate(
            COMPLEX_POWER_BRANCH_PREDICATE,
            [base.clone(), exponent.clone()],
        ),
    )
}

fn is_known_positive_real(expression: &Expr) -> bool {
    expression
        .as_rational()
        .is_some_and(BigRational::is_positive)
        || is_named_constant(expression, "E")
        || is_named_constant(expression, "Pi")
        || has_unary_predicate(expression, REAL_POSITIVE_PREDICATE)
}

fn is_known_nonnegative_real(expression: &Expr) -> bool {
    expression
        .as_rational()
        .is_some_and(|value| !value.is_negative())
        || is_known_positive_real(expression)
        || has_unary_predicate(expression, REAL_NONNEGATIVE_PREDICATE)
}

fn has_unary_predicate(expression: &Expr, predicate: &str) -> bool {
    expression.domain_conditions().iter().any(|condition| {
        matches!(condition,
            DomainCondition::Predicate { name, args }
                if name.as_ref() == predicate && args.len() == 1 && args[0] == *expression)
    })
}

fn is_named_constant(expression: &Expr, name: &str) -> bool {
    matches!(expression.view(),
        ExprView::Function { function, args }
            if function.name() == name && args.is_empty())
}

fn preserve_conditions(mut result: Expr, sources: &[&Expr]) -> Expr {
    result = result.with_conditions(
        sources
            .iter()
            .flat_map(|source| source.domain_conditions().iter().cloned()),
    );
    result
}

fn map_expression_error(error: ExprError) -> ComplexBranchError {
    match error {
        ExprError::UndefinedZeroPower => ComplexBranchError::DivisionByZero,
        other => ComplexBranchError::Expression(other),
    }
}

fn real_rational_power_with_branch_error(
    base: Expr,
    exponent: BigRational,
) -> Result<Expr, ComplexBranchError> {
    real_rational_power(base, exponent).map_err(|error| match error {
        RationalPowerError::UndefinedZeroPower => ComplexBranchError::DivisionByZero,
        RationalPowerError::NegativeBaseEvenDenominator => {
            ComplexBranchError::NonExactBranch("real power has no value on this base")
        }
        RationalPowerError::Expression(error) => map_expression_error(error),
    })
}

fn complex_from_parts(real: Expr, imaginary: Expr) -> Expr {
    Expr::add([real, Expr::mul([imaginary_unit(), imaginary])])
}

fn rational_expr(value: &BigRational) -> Expr {
    Expr::from_normalized_rational(value.clone())
}

fn rational_pi_multiple(value: BigRational) -> Expr {
    Expr::mul([pi(), rational_expr(&value)])
}

fn rational(numerator: i64, denominator: i64) -> BigRational {
    BigRational::new(numerator.into(), denominator.into())
}

fn square_root_integer(value: i64) -> Expr {
    Expr::pow_rational(Expr::integer(value), rational(1, 2))
        .expect("positive integer square roots are defined")
}

fn imaginary_unit() -> Expr {
    Expr::exact_constant(crate::ExactConstant::ImaginaryUnit)
}

fn pi() -> Expr {
    Expr::exact_constant(crate::ExactConstant::Pi)
}

fn negate(expression: Expr) -> Expr {
    Expr::mul([Expr::integer(-1), expression])
}

#[cfg(test)]
mod tests {
    use super::*;

    fn i() -> Expr {
        imaginary_unit()
    }

    fn pi_over(numerator: i64, denominator: i64) -> Expr {
        Expr::mul([pi(), rational_expr(&rational(numerator, denominator))])
    }

    #[test]
    fn binary_arctan_constants_use_the_principal_quadrant() {
        let cases = [
            ((1, 0), Expr::integer(0)),
            ((-1, 0), pi()),
            ((0, 1), pi_over(1, 2)),
            ((0, -1), negate(pi_over(1, 2))),
            ((1, 1), pi_over(1, 4)),
            ((1, -1), negate(pi_over(1, 4))),
            ((-1, 1), pi_over(3, 4)),
            ((-1, -1), negate(pi_over(3, 4))),
            ((-1, 2), Expr::add([Expr::arctan(Expr::integer(-2)), pi()])),
            (
                (-1, -2),
                Expr::add([Expr::arctan(Expr::integer(2)), negate(pi())]),
            ),
        ];

        for ((horizontal, vertical), expected) in cases {
            assert_eq!(
                principal_real_arctan2(Expr::integer(horizontal), Expr::integer(vertical)),
                expected,
                "ArcTan[{horizontal}, {vertical}]"
            );
        }
    }

    #[test]
    fn symbolic_binary_arctan_is_opaque_off_the_undefined_origin() {
        let x = Expr::symbol("x");
        let y = Expr::symbol("y");
        let guard = DomainCondition::predicate("test::source_domain", [x.clone()]);
        let phase = principal_real_arctan2(x.clone(), y.clone());
        assert!(matches!(phase.view(),
            ExprView::Function { function, args }
                if function.name() == "ArcTan" && args == [x.clone(), y.clone()]));
        assert!(
            phase
                .domain_conditions()
                .contains(&DomainCondition::NonZero(Expr::add([
                    Expr::pow(x.clone(), BigInt::from(2)).expect("x square"),
                    Expr::pow(y.clone(), BigInt::from(2)).expect("y square"),
                ])))
        );
        let guarded_phase =
            principal_real_arctan2(x.with_domain_condition(guard.clone()), y.clone());
        assert!(guarded_phase.domain_conditions().contains(&guard));

        let origin = principal_real_arctan2(Expr::integer(0), Expr::integer(0));
        assert!(
            origin
                .domain_conditions()
                .contains(&DomainCondition::NonZero(Expr::integer(0)))
        );
    }

    #[test]
    fn inexact_and_complex_binary_arctan_inputs_are_never_quadrant_guessed() {
        let cases = [
            (Expr::apply("N", [Expr::integer(-1)]), Expr::integer(1)),
            (complex(-1, 1), Expr::integer(2)),
        ];
        for (horizontal, vertical) in cases {
            let radius_squared = Expr::add([
                Expr::pow(horizontal.clone(), BigInt::from(2)).expect("horizontal square"),
                Expr::pow(vertical.clone(), BigInt::from(2)).expect("vertical square"),
            ]);
            let phase = principal_real_arctan2(horizontal.clone(), vertical.clone());
            assert!(matches!(phase.view(),
                ExprView::Function { function, args }
                    if function.name() == "ArcTan" && args == [horizontal, vertical]));
            assert!(
                phase
                    .domain_conditions()
                    .contains(&DomainCondition::NonZero(radius_squared))
            );
        }
    }

    fn complex(real: i64, imaginary: i64) -> Expr {
        Expr::add([
            Expr::integer(real),
            Expr::mul([Expr::integer(imaginary), i()]),
        ])
    }

    fn has_predicate(expression: &Expr, predicate: &str) -> bool {
        expression.domain_conditions().iter().any(|condition| {
            matches!(condition,
                DomainCondition::Predicate { name, .. } if name.as_ref() == predicate)
        })
    }

    #[test]
    fn exact_principal_log_values_use_the_principal_angles() {
        assert_eq!(
            principal_log(Expr::integer(-1)).expect("log of -1"),
            Expr::mul([i(), pi()])
        );
        assert_eq!(
            principal_log(i()).expect("log of i"),
            Expr::mul([i(), pi_over(1, 2)])
        );
        assert_eq!(
            principal_log(Expr::exact_constant(crate::ExactConstant::EulerNumber))
                .expect("log of E"),
            Expr::integer(1)
        );
        assert_eq!(
            principal_log(complex(1, 1)).expect("log of diagonal Gaussian rational"),
            Expr::add([
                Expr::mul([
                    Expr::from_normalized_rational(rational(1, 2)),
                    Expr::apply("log", [Expr::integer(2)]),
                ]),
                Expr::mul([i(), pi_over(1, 4)]),
            ])
        );
    }

    #[test]
    fn exact_principal_square_roots_and_negative_cube_root() {
        assert_eq!(principal_sqrt(Expr::integer(-1)).expect("sqrt of -1"), i());
        assert_eq!(
            principal_sqrt(Expr::integer(4)).expect("sqrt of 4"),
            Expr::integer(2)
        );
        assert_eq!(
            principal_sqrt(complex(3, 4)).expect("Gaussian rational square root"),
            complex(2, 1)
        );
        let cube_root = principal_power(Expr::integer(-8), rational_expr(&rational(1, 3)))
            .expect("principal cube root of -8");
        assert_eq!(
            cube_root,
            Expr::add([Expr::integer(1), Expr::mul([i(), square_root_integer(3)])])
        );
    }

    #[test]
    fn supported_root_phases_are_principal_and_not_real_odd_roots() {
        let one_fourth = principal_power(
            Expr::integer(-1),
            Expr::from_normalized_rational(rational(1, 4)),
        )
        .expect("principal fourth root of -1");
        let root_two_over_two = Expr::mul([rational_expr(&rational(1, 2)), square_root_integer(2)]);
        assert_eq!(
            one_fourth,
            complex_from_parts(root_two_over_two.clone(), root_two_over_two)
        );

        let one_sixth = principal_power(
            Expr::integer(-1),
            Expr::from_normalized_rational(rational(1, 6)),
        )
        .expect("principal sixth root of -1");
        let root_three_over_two =
            Expr::mul([rational_expr(&rational(1, 2)), square_root_integer(3)]);
        assert_eq!(
            one_sixth,
            complex_from_parts(root_three_over_two, rational_expr(&rational(1, 2)))
        );

        let principal = principal_power(
            Expr::integer(-8),
            Expr::from_normalized_rational(rational(2, 3)),
        )
        .expect("principal two-thirds power");
        assert_eq!(
            principal,
            Expr::add([
                Expr::integer(-2),
                Expr::mul([Expr::integer(2), i(), square_root_integer(3)]),
            ])
        );
        let real_odd_root = real_rational_power(Expr::integer(-8), rational(1, 3))
            .expect("real odd root remains available through its own API");
        assert_eq!(real_odd_root, Expr::integer(-2));
        assert_ne!(principal, real_odd_root);
    }

    #[test]
    fn symbolic_log_is_guarded_and_does_not_expand_products() {
        let x = Expr::symbol("x");
        let y = Expr::symbol("y");
        let product = Expr::mul([x, y]);
        let logarithm = principal_log(product.clone()).expect("symbolic principal log");
        assert!(matches!(logarithm.view(),
            ExprView::Function { function, args }
                if function.name() == "log" && args.len() == 1 && args[0] == product));
        assert!(has_predicate(&logarithm, COMPLEX_LOG_BRANCH_PREDICATE));
    }

    #[test]
    fn opaque_branches_retain_conditions_and_nested_power_structure() {
        let x = Expr::symbol("x");
        let source_guard = DomainCondition::predicate("test::source_domain", [x.clone()]);
        let guarded_x = x.clone().with_domain_condition(source_guard.clone());
        let logarithm = principal_log(guarded_x.clone()).expect("guarded symbolic log");
        assert!(logarithm.domain_conditions().contains(&source_guard));
        assert!(has_predicate(&logarithm, COMPLEX_LOG_BRANCH_PREDICATE));

        let inner = principal_power(x, Expr::from_normalized_rational(rational(1, 3)))
            .expect("inner power");
        let outer = principal_power(
            inner.clone(),
            Expr::from_normalized_rational(rational(1, 2)),
        )
        .expect("outer square root");
        assert!(matches!(outer.view(),
            ExprView::Function { function, args }
                if function.name() == "sqrt" && args.len() == 1 && args[0] == inner));
        assert!(has_predicate(&outer, COMPLEX_SQRT_BRANCH_PREDICATE));
    }

    #[test]
    fn unsupported_negative_power_denominator_stays_opaque() {
        let powered = principal_power(
            Expr::integer(-2),
            Expr::from_normalized_rational(rational(1, 5)),
        )
        .expect("opaque principal fifth root");
        assert!(matches!(powered.view(),
            ExprView::Function { function, .. } if function.name() == "principal_power"));
        assert!(has_predicate(&powered, COMPLEX_POWER_BRANCH_PREDICATE));
    }

    #[test]
    fn zero_logarithm_and_zero_nonpositive_power_are_typed_errors() {
        assert_eq!(
            principal_log(Expr::integer(0)),
            Err(ComplexBranchError::DivisionByZero)
        );
        assert_eq!(
            principal_power(Expr::integer(0), Expr::integer(-1)),
            Err(ComplexBranchError::DivisionByZero)
        );
    }
}
