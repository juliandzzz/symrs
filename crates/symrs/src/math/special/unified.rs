//! Unified normalization over the crate's real Gamma, erf, zeta, and polylog APIs.
//!
//! This layer delegates to the existing constructors and adds the exact
//! positive even zeta values and the positive/negative half-integer Gamma
//! values by recurrence. It does not numerically
//! approximate values or continue functions into the complex plane.

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Signed, ToPrimitive};
use thiserror::Error;

use super::gamma::gamma;
use super::polylog::polylog;
use super::zeta::{exact_positive_even_zeta, zeta};
use crate::math::{GammaError, PolylogError, ZetaError, erf};
use crate::{DomainCondition, Expr, ExprError, ExprView};

/// Largest representable recurrence distance from Gamma(1/2).
pub const MAX_GAMMA_HALF_INTEGER_STEPS: u32 = u32::MAX;

/// Domain guard for the real Gamma reflection formula at symbolic arguments.
///
/// The predicate means that its argument is real and is not an integer.
pub const GAMMA_REFLECTION_DOMAIN_PREDICATE: &str = "symrs::math::gamma_reflection_real_noninteger";

/// Domain guard for the real Gamma duplication formula at symbolic arguments.
///
/// The predicate means that its argument is real and is not a nonpositive
/// half-integer, so all three Gamma terms in the duplication formula are
/// finite.
pub const GAMMA_DUPLICATION_DOMAIN_PREDICATE: &str = "symrs::math::gamma_duplication_real_domain";

/// A request normalized by normalize_special_function.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum SpecialFunctionRequest {
    /// Construct a real Gamma value, including supported half-integers.
    Gamma(Expr),
    /// Construct a real error-function value.
    Erf(Expr),
    /// Construct an integer-order Riemann zeta value.
    Zeta(i32),
    /// Construct a supported integer-order real polylogarithm value.
    Polylog { order: i32, argument: Expr },
}

/// Errors from unified normalization and guarded Gamma identities.
#[derive(Clone, Debug, Error, Eq, PartialEq)]
pub enum SpecialFunctionError {
    #[error(transparent)]
    Cancelled(#[from] crate::Cancelled),
    /// A half-integer Gamma recurrence distance does not fit the index.
    #[error(
        "exact gamma evaluation at half-integer {argument} needs {steps} recurrence steps, exceeding the limit {maximum}"
    )]
    GammaHalfIntegerLimit {
        /// Exact half-integer argument.
        argument: BigRational,
        /// Required distance from Gamma(1/2).
        steps: BigInt,
        /// Maximum supported recurrence distance.
        maximum: u32,
    },
    /// A symbolic identity needs a caller-supplied real-domain fact.
    #[error("the {identity} identity requires the explicit domain guard {predicate}")]
    MissingDomainGuard {
        /// Identity whose applicability is being requested.
        identity: &'static str,
        /// Required predicate name.
        predicate: &'static str,
    },
    /// An exact rational input is known to lie outside an identity's domain.
    #[error("the {identity} identity is undefined at exact argument {argument}")]
    IdentityOutsideDomain {
        /// Identity whose applicability was rejected.
        identity: &'static str,
        /// Exact rational argument outside the identity's domain.
        argument: BigRational,
    },
    /// An existing Gamma constructor rejected the request.
    #[error(transparent)]
    Gamma(#[from] GammaError),
    /// An existing zeta constructor rejected the request.
    #[error(transparent)]
    Zeta(#[from] ZetaError),
    /// An existing polylog constructor rejected the request.
    #[error(transparent)]
    Polylog(#[from] PolylogError),
    /// An exact expression constructor rejected a generated expression.
    #[error(transparent)]
    Expression(#[from] ExprError),
}

/// Normalizes a request using the crate's current real special-function APIs.
///
/// In addition to the base constructors, this folds half-integer Gamma and
/// positive even zeta values exactly.
/// This layer does not widen the constructors' supported domains or change
/// their other output semantics.
///
/// This is an exact symbolic constructor, not a numerical evaluator.
pub fn normalize_special_function(
    request: SpecialFunctionRequest,
) -> Result<Expr, SpecialFunctionError> {
    match request {
        SpecialFunctionRequest::Gamma(argument) => gamma_value(&argument),
        SpecialFunctionRequest::Erf(argument) => Ok(erf(argument)),
        SpecialFunctionRequest::Zeta(order) => zeta_value(order),
        SpecialFunctionRequest::Polylog { order, argument } => Ok(polylog(order, argument)?),
    }
}

/// Returns the right-hand side of Euler's Gamma reflection identity.
///
/// The result represents pi / sin(pi*z), equal to Gamma(z)*Gamma(1-z) for
/// real noninteger z. Exact rational inputs are checked directly. A symbolic
/// input must already carry GAMMA_REFLECTION_DOMAIN_PREDICATE; otherwise this
/// helper returns SpecialFunctionError::MissingDomainGuard. The reciprocal
/// also carries Expr's ordinary nonzero guard for sin(pi*z). No complex branch
/// or analytic-continuation claim is made.
pub fn gamma_reflection_rhs(argument: &Expr) -> Result<Expr, SpecialFunctionError> {
    require_identity_domain(
        argument,
        "gamma reflection",
        GAMMA_REFLECTION_DOMAIN_PREDICATE,
        rational_is_integer,
    )?;

    let pi = Expr::exact_constant(crate::ExactConstant::Pi);
    let sine = Expr::apply("sin", [Expr::mul([pi.clone(), argument.clone()])]);
    let reciprocal = Expr::pow(sine, -1)?;
    Ok(Expr::mul([pi, reciprocal]))
}

/// Returns the right-hand side of Legendre's Gamma duplication identity.
///
/// The result represents 2^(1-2*z) * sqrt(pi) * Gamma(2*z). It equals
/// Gamma(z)*Gamma(z+1/2) for real z outside the nonpositive half-integers.
/// Exact rational inputs are checked directly; a symbolic input must already
/// carry GAMMA_DUPLICATION_DOMAIN_PREDICATE. The square root is the positive
/// real root of positive pi; complex branches are not supported.
pub fn gamma_duplication_rhs(argument: &Expr) -> Result<Expr, SpecialFunctionError> {
    require_identity_domain(
        argument,
        "gamma duplication",
        GAMMA_DUPLICATION_DOMAIN_PREDICATE,
        rational_is_nonpositive_half_integer,
    )?;

    let twice_argument = Expr::mul([Expr::integer(2), argument.clone()]);
    let exponent = Expr::add([
        Expr::integer(1),
        Expr::mul([Expr::integer(-2), argument.clone()]),
    ]);
    let gamma_twice = gamma_value(&twice_argument)?;
    let power_of_two = real_power_of_two(exponent)?;
    Ok(Expr::mul([power_of_two, sqrt_pi(), gamma_twice]))
}

fn zeta_value(order: i32) -> Result<Expr, SpecialFunctionError> {
    if let Some(value) = exact_positive_even_zeta(order)? {
        return Ok(value);
    }
    Ok(zeta(order)?)
}

fn gamma_value(argument: &Expr) -> Result<Expr, SpecialFunctionError> {
    let Some(value) = argument.as_rational() else {
        return Ok(gamma(argument)?);
    };
    let Some(offset) = half_integer_offset(value) else {
        return Ok(gamma(argument)?);
    };

    let steps = offset.abs();
    let step_count = steps
        .to_u32()
        .ok_or_else(|| SpecialFunctionError::GammaHalfIntegerLimit {
            argument: value.clone(),
            steps,
            maximum: MAX_GAMMA_HALF_INTEGER_STEPS,
        })?;
    // The odd product and power of two are coprime. Form their ratio only once.
    let mut odd_product = BigInt::one();
    for index in 0..step_count {
        crate::check_cancelled()?;
        odd_product *= 2 * u64::from(index) + 1;
    }
    let two_power = BigInt::one() << step_count;
    let coefficient = if offset.is_negative() {
        let sign = if step_count.is_multiple_of(2) { 1 } else { -1 };
        BigRational::new(two_power * sign, odd_product)
    } else {
        BigRational::new(odd_product, two_power)
    };
    Ok(Expr::mul([Expr::from_rational(coefficient)?, sqrt_pi()])
        .with_conditions(argument.domain_conditions().iter().cloned()))
}

fn half_integer_offset(value: &BigRational) -> Option<BigInt> {
    (value.denom() == &BigInt::from(2)).then(|| (value.numer().clone() - BigInt::one()) / 2)
}

fn sqrt_pi() -> Expr {
    Expr::apply("sqrt", [Expr::exact_constant(crate::ExactConstant::Pi)])
}

fn real_power_of_two(exponent: Expr) -> Result<Expr, ExprError> {
    if let Some(value) = exponent.as_rational()
        && value.denom().is_one()
    {
        return Expr::pow(Expr::integer(2), value.numer().clone());
    }
    Ok(Expr::apply("pow", [Expr::integer(2), exponent]))
}

fn require_identity_domain(
    argument: &Expr,
    identity: &'static str,
    predicate: &'static str,
    is_outside: impl FnOnce(&BigRational) -> bool,
) -> Result<(), SpecialFunctionError> {
    if let Some(value) = argument.as_rational() {
        if is_outside(value) {
            return Err(SpecialFunctionError::IdentityOutsideDomain {
                identity,
                argument: value.clone(),
            });
        }
        return Ok(());
    }

    if has_predicate_for_value(argument, predicate) {
        Ok(())
    } else {
        Err(SpecialFunctionError::MissingDomainGuard {
            identity,
            predicate,
        })
    }
}

fn rational_is_integer(value: &BigRational) -> bool {
    value.denom().is_one()
}

fn rational_is_nonpositive_half_integer(value: &BigRational) -> bool {
    value <= &BigRational::from_integer(BigInt::from(0))
        && (value.denom().is_one() || value.denom() == &BigInt::from(2))
}

fn has_predicate_for_value(argument: &Expr, predicate: &str) -> bool {
    argument
        .domain_conditions()
        .iter()
        .any(|condition| match condition {
            DomainCondition::Predicate { name, args } => {
                name.as_ref() == predicate
                    && args.len() == 1
                    && same_expression_value(&args[0], argument)
            }
            _ => false,
        })
}

fn same_expression_value(left: &Expr, right: &Expr) -> bool {
    match (left.view(), right.view()) {
        (ExprView::Rational(left), ExprView::Rational(right)) => left == right,
        (ExprView::Symbol(left), ExprView::Symbol(right)) => left == right,
        (ExprView::Add(left), ExprView::Add(right))
        | (ExprView::Mul(left), ExprView::Mul(right)) => {
            left.len() == right.len()
                && left
                    .iter()
                    .zip(right)
                    .all(|(left, right)| same_expression_value(left, right))
        }
        (
            ExprView::Pow {
                base: left_base,
                exponent: left_exponent,
            },
            ExprView::Pow {
                base: right_base,
                exponent: right_exponent,
            },
        ) => left_exponent == right_exponent && same_expression_value(left_base, right_base),
        (
            ExprView::Function {
                function: left_function,
                args: left_args,
            },
            ExprView::Function {
                function: right_function,
                args: right_args,
            },
        ) => {
            left_function == right_function
                && left_args.len() == right_args.len()
                && left_args
                    .iter()
                    .zip(right_args)
                    .all(|(left, right)| same_expression_value(left, right))
        }
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use num_bigint::BigInt;
    use num_rational::BigRational;

    use super::{
        GAMMA_DUPLICATION_DOMAIN_PREDICATE, GAMMA_REFLECTION_DOMAIN_PREDICATE,
        MAX_GAMMA_HALF_INTEGER_STEPS, SpecialFunctionError, SpecialFunctionRequest,
        gamma_duplication_rhs, gamma_reflection_rhs, normalize_special_function, sqrt_pi,
    };
    use crate::math::{
        GammaError, PolylogError, REAL_ERF_DOMAIN_PREDICATE, REAL_GAMMA_DOMAIN_PREDICATE, ZetaError,
    };
    use crate::{DomainCondition, Expr, ExprView};

    fn rational(numerator: i64, denominator: i64) -> Expr {
        Expr::rational(numerator, denominator).expect("nonzero denominator")
    }

    fn rational_value(numerator: i64, denominator: i64) -> Expr {
        Expr::from_rational(BigRational::new(
            BigInt::from(numerator),
            BigInt::from(denominator),
        ))
        .expect("nonzero denominator")
    }

    fn guarded(argument: &Expr, predicate: &str) -> Expr {
        argument.with_domain_condition(DomainCondition::predicate(predicate, [argument.clone()]))
    }

    fn has_predicate(expression: &Expr, predicate: &str) -> bool {
        expression.domain_conditions().iter().any(|condition| {
            matches!(
                condition,
                DomainCondition::Predicate { name, .. } if name.as_ref() == predicate
            )
        })
    }

    #[test]
    fn gamma_value_table_covers_positive_and_negative_half_integers() {
        let cases = [(1, 2, 1, 1), (3, 2, 1, 2), (-1, 2, -2, 1), (-3, 2, 4, 3)];
        for (
            argument_numerator,
            argument_denominator,
            coefficient_numerator,
            coefficient_denominator,
        ) in cases
        {
            let actual = normalize_special_function(SpecialFunctionRequest::Gamma(rational(
                argument_numerator,
                argument_denominator,
            )))
            .expect("supported half-integer Gamma value");
            let expected = Expr::mul([
                rational_value(coefficient_numerator, coefficient_denominator),
                sqrt_pi(),
            ]);
            assert_eq!(actual, expected);
        }

        let condition = DomainCondition::predicate("test::half_integer", [Expr::symbol("x")]);
        let guarded_argument = rational(3, 2).with_domain_condition(condition.clone());
        let guarded_value =
            normalize_special_function(SpecialFunctionRequest::Gamma(guarded_argument))
                .expect("guarded half-integer Gamma value");
        assert!(guarded_value.domain_conditions().contains(&condition));
    }

    #[test]
    fn half_integer_gamma_recurrence_extends_in_both_directions() {
        for numerator in [1025, -1025] {
            let x = rational(numerator, 2);
            let current = super::gamma_value(&x).unwrap();
            let next = super::gamma_value(&rational(numerator + 2, 2)).unwrap();
            assert_eq!(next, Expr::mul([x, current]));
        }
    }

    #[test]
    fn gamma_integer_and_symbolic_requests_preserve_base_behavior_and_guards() {
        assert_eq!(
            normalize_special_function(SpecialFunctionRequest::Gamma(Expr::integer(5)))
                .expect("positive integer Gamma"),
            Expr::integer(24)
        );

        let symbolic = Expr::symbol("x");
        let value = normalize_special_function(SpecialFunctionRequest::Gamma(symbolic.clone()))
            .expect("symbolic Gamma");
        assert!(has_predicate(&value, REAL_GAMMA_DOMAIN_PREDICATE));

        assert!(matches!(
            normalize_special_function(SpecialFunctionRequest::Gamma(Expr::integer(0))),
            Err(SpecialFunctionError::Gamma(GammaError::Pole { .. }))
        ));
        assert!(matches!(
            normalize_special_function(SpecialFunctionRequest::Gamma(rational(
                2 * i64::from(MAX_GAMMA_HALF_INTEGER_STEPS) + 3,
                2,
            ))),
            Err(SpecialFunctionError::GammaHalfIntegerLimit { .. })
        ));
    }

    #[test]
    fn erf_delegation_preserves_zero_conditions_and_symbolic_real_guard() {
        let condition = DomainCondition::predicate("test::condition", [Expr::symbol("x")]);
        let zero = Expr::integer(0).with_domain_condition(condition.clone());
        let value =
            normalize_special_function(SpecialFunctionRequest::Erf(zero)).expect("erf zero");
        assert_eq!(value, Expr::integer(0).with_domain_condition(condition));

        let symbolic = Expr::symbol("t");
        let value = normalize_special_function(SpecialFunctionRequest::Erf(symbolic))
            .expect("symbolic erf");
        assert!(has_predicate(&value, REAL_ERF_DOMAIN_PREDICATE));
        assert!(matches!(
            normalize_special_function(SpecialFunctionRequest::Erf(Expr::integer(1)))
                .expect("unsupported exact erf remains named")
                .view(),
            ExprView::Function { function, .. } if function.name() == "erf"
        ));
    }

    #[test]
    fn zeta_delegation_keeps_integer_table_and_pole_errors() {
        assert_eq!(
            normalize_special_function(SpecialFunctionRequest::Zeta(-1)).expect("zeta(-1)"),
            rational(-1, 12)
        );
        assert!(matches!(
            normalize_special_function(SpecialFunctionRequest::Zeta(1)),
            Err(SpecialFunctionError::Zeta(ZetaError::PoleAtOne))
        ));
        assert_eq!(
            normalize_special_function(SpecialFunctionRequest::Zeta(2)).expect("zeta(2)"),
            Expr::mul([
                rational(1, 6),
                Expr::pow(Expr::exact_constant(crate::ExactConstant::Pi), 2).expect("Pi squared"),
            ])
        );
        assert!(matches!(
            normalize_special_function(SpecialFunctionRequest::Zeta(3))
                .expect("odd positive zeta remains named")
                .view(),
            ExprView::Function { function, .. } if function.name() == "zeta"
        ));
    }

    #[test]
    fn polylog_delegation_keeps_exact_values_domain_guards_and_errors() {
        assert_eq!(
            normalize_special_function(SpecialFunctionRequest::Polylog {
                order: 0,
                argument: rational(1, 2),
            })
            .expect("Li_0(1/2)"),
            Expr::integer(1)
        );
        assert!(matches!(
            normalize_special_function(SpecialFunctionRequest::Polylog {
                order: 1,
                argument: Expr::integer(-1),
            }),
            Err(SpecialFunctionError::Polylog(
                PolylogError::OutsideConvergenceDomain { order: 1 }
            ))
        ));

        let symbolic = Expr::symbol("x");
        let guarded_value = normalize_special_function(SpecialFunctionRequest::Polylog {
            order: 1,
            argument: symbolic,
        })
        .expect("symbolic Li_1");
        assert!(
            guarded_value
                .domain_conditions()
                .iter()
                .any(|condition| matches!(
                    condition,
                    DomainCondition::Predicate { name, .. }
                        if name.as_ref() == super::super::polylog::REAL_POLYLOG_ORDER_ONE_DOMAIN_PREDICATE
                ))
        );
        let higher_order = normalize_special_function(SpecialFunctionRequest::Polylog {
            order: 2,
            argument: rational(1, 2),
        })
        .expect("Li_2(1/2) exact identity");
        let pi_squared =
            Expr::pow(Expr::exact_constant(crate::ExactConstant::Pi), 2).expect("squaring pi");
        let log_two_squared =
            Expr::pow(Expr::apply("log", [Expr::integer(2)]), 2).expect("squaring log(2)");
        let expected_higher_order = Expr::add([
            Expr::mul([rational(1, 12), pi_squared]),
            Expr::mul([rational(-1, 2), log_two_squared]),
        ]);
        assert_eq!(higher_order, expected_higher_order);
        assert!(matches!(
            normalize_special_function(SpecialFunctionRequest::Polylog {
                order: 0,
                argument: Expr::integer(1),
            }),
            Err(SpecialFunctionError::Polylog(
                PolylogError::OutsideConvergenceDomain { order: 0 }
            ))
        ));
    }

    #[test]
    fn identities_use_the_exact_constant_and_check_gamma_before_the_power() {
        let half = rational(1, 2);
        let pi = Expr::exact_constant(crate::ExactConstant::Pi);
        let gamma =
            normalize_special_function(SpecialFunctionRequest::Gamma(half.clone())).unwrap();
        assert_eq!(gamma, Expr::apply("sqrt", [pi.clone()]));
        for value in [gamma_reflection_rhs(&half), gamma_duplication_rhs(&half)] {
            let value = value.unwrap();
            assert!(value.free_symbols_iter().next().is_none());
            assert!(value.subexprs().any(|node| node == &pi));
        }
        assert!(matches!(
            gamma_duplication_rhs(&Expr::integer(u32::MAX)),
            Err(SpecialFunctionError::Gamma(
                GammaError::ResourceLimit { .. }
            ))
        ));
    }

    #[test]
    fn gamma_reflection_requires_and_preserves_noninteger_domain_fact() {
        let z = Expr::symbol("z");
        assert_eq!(
            gamma_reflection_rhs(&z),
            Err(SpecialFunctionError::MissingDomainGuard {
                identity: "gamma reflection",
                predicate: GAMMA_REFLECTION_DOMAIN_PREDICATE,
            })
        );

        let guarded_z = guarded(&z, GAMMA_REFLECTION_DOMAIN_PREDICATE);
        let rhs = gamma_reflection_rhs(&guarded_z).expect("guarded reflection identity");
        assert!(has_predicate(&rhs, GAMMA_REFLECTION_DOMAIN_PREDICATE));
        assert!(
            rhs.domain_conditions()
                .iter()
                .any(|condition| matches!(condition, DomainCondition::NonZero(_)))
        );
        assert!(matches!(
            gamma_reflection_rhs(&Expr::integer(3)),
            Err(SpecialFunctionError::IdentityOutsideDomain {
                identity: "gamma reflection",
                ..
            })
        ));
        assert!(gamma_reflection_rhs(&rational(1, 2)).is_ok());
    }

    #[test]
    fn gamma_duplication_requires_guard_and_rejects_nonpositive_half_integers() {
        let z = Expr::symbol("z");
        assert!(matches!(
            gamma_duplication_rhs(&z),
            Err(SpecialFunctionError::MissingDomainGuard {
                identity: "gamma duplication",
                predicate: GAMMA_DUPLICATION_DOMAIN_PREDICATE,
            })
        ));

        let guarded_z = guarded(&z, GAMMA_DUPLICATION_DOMAIN_PREDICATE);
        let rhs = gamma_duplication_rhs(&guarded_z).expect("guarded duplication identity");
        assert!(has_predicate(&rhs, GAMMA_DUPLICATION_DOMAIN_PREDICATE));

        assert!(matches!(
            gamma_duplication_rhs(&rational(-1, 2)),
            Err(SpecialFunctionError::IdentityOutsideDomain {
                identity: "gamma duplication",
                ..
            })
        ));
        assert!(matches!(
            gamma_duplication_rhs(&Expr::integer(0)),
            Err(SpecialFunctionError::IdentityOutsideDomain {
                identity: "gamma duplication",
                ..
            })
        ));
        assert!(gamma_duplication_rhs(&rational(1, 2)).is_ok());
    }
}
