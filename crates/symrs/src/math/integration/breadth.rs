//! A narrowly bounded integration rule for exact logarithmic monomials.
//!
//! This module proposes one closed-form candidate for c*x^m*log(x)^n and
//! delegates its proof obligation to the existing exact differential checker.
//! It does not search imported Rubi rules and does not claim general integration
//! completeness.

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, ToPrimitive, Zero};
use thiserror::Error;

use crate::{DomainCondition, Expr, ExprError, ExprView, Symbol};

use crate::math::{
    CheckedReduction, IntegrationReductionLimits, IntegrationReductionResource,
    REAL_POSITIVE_DOMAIN_PREDICATE, ReductionCandidate, ReductionCheckError,
    check_reduction_with_limits,
};

/// Maximum degree handled by the bounded logarithmic-monomial rule.
pub const MAX_LOG_POWER_MONOMIAL_DEGREE: u32 = 63;
/// Maximum logarithm exponent handled by the bounded logarithmic-monomial rule.
pub const MAX_LOG_POWER_MONOMIAL_EXPONENT: u32 = 16;

/// Exact candidate-generation and verification limits for logarithmic monomials.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct LogPowerMonomialLimits {
    /// Maximum nonnegative exponent m in x^m*log(x)^n.
    pub max_monomial_degree: u32,
    /// Maximum positive integer exponent n on log(x).
    pub max_logarithm_power: u32,
    /// Limits for the independent differential identity checker.
    pub reduction: IntegrationReductionLimits,
}

impl LogPowerMonomialLimits {
    #[must_use]
    pub const fn unbounded() -> Self {
        Self {
            max_monomial_degree: u32::MAX,
            max_logarithm_power: u32::MAX,
            reduction: IntegrationReductionLimits::unbounded(),
        }
    }

    #[must_use]
    pub const fn with_max_monomial_degree(mut self, value: u32) -> Self {
        self.max_monomial_degree = value;
        self
    }

    #[must_use]
    pub const fn with_max_logarithm_power(mut self, value: u32) -> Self {
        self.max_logarithm_power = value;
        self
    }

    #[must_use]
    pub const fn with_reduction(mut self, value: IntegrationReductionLimits) -> Self {
        self.reduction = value;
        self
    }
}

impl Default for LogPowerMonomialLimits {
    fn default() -> Self {
        Self::unbounded()
    }
}

/// Exponent resource that stopped candidate generation.
#[derive(Clone, Copy, Debug, Eq, Error, PartialEq)]
pub enum LogPowerMonomialResource {
    /// The nonnegative power of the integration variable.
    #[error("monomial degree")]
    MonomialDegree,
    /// The positive power of the natural logarithm.
    #[error("logarithm power")]
    LogarithmPower,
}

/// Failure while recognizing, bounding, or exactly checking a logarithmic monomial.
#[derive(Clone, Debug, Error, Eq, PartialEq)]
pub enum LogPowerMonomialError {
    /// The input is not exactly a rational multiple of x^m*log(x)^n.
    #[error("integrand is outside the supported logarithmic-monomial form")]
    UnsupportedIntegrand,
    /// A recognized exponent exceeds the caller's explicit limit.
    #[error("logarithmic-monomial integration exceeded the {resource} limit ({limit})")]
    ResourceLimit {
        /// Exponent whose limit was reached.
        resource: LogPowerMonomialResource,
        /// Configured maximum exponent.
        limit: u32,
    },
    #[error(transparent)]
    Cancelled(#[from] symrs_core::Cancelled),
    /// Exact expression construction failed.
    #[error(transparent)]
    Expression(#[from] ExprError),
    /// The independent exact differential checker rejected or bounded the candidate.
    #[error(transparent)]
    Verification(#[from] ReductionCheckError),
}

/// Proposes and exactly checks the antiderivative of c*x^m*log(x)^n.
///
/// The recognized input shape is a nonzero exact rational c times optional
/// x^m and exactly one log(x)^n, with integer m >= 0 and n >= 1. The returned
/// CheckedReduction contains no residuals: its explicit contribution
/// differentiates to the input on the returned domain. The candidate is checked
/// by the same exact normalizer used by native reductions; a recognized shape is
/// not accepted unless that checker succeeds.
///
/// The only analytic domain added by this rule is x > 0, required by the real
/// natural logarithm. All conditions already attached to the source are retained
/// on both the checked result and its explicit contribution. No integration
/// constant is added.
///
/// # Errors
/// Returns UnsupportedIntegrand for any other expression shape, ResourceLimit
/// when either exponent exceeds the supplied bound, or a verification/expression
/// error if candidate construction or independent checking fails.
pub fn integrate_log_power_monomial(
    integrand: &Expr,
    variable: &Symbol,
) -> Result<CheckedReduction, LogPowerMonomialError> {
    integrate_log_power_monomial_with_limits(integrand, variable, LogPowerMonomialLimits::default())
}

/// Limit-aware version of integrate_log_power_monomial.
pub fn integrate_log_power_monomial_with_limits(
    integrand: &Expr,
    variable: &Symbol,
    limits: LogPowerMonomialLimits,
) -> Result<CheckedReduction, LogPowerMonomialError> {
    let (degree, logarithm_power, scalar) =
        recognize_log_power_monomial(integrand, variable, limits)?;
    let variable_expr = Expr::symbol(variable.name());
    let log_variable = Expr::apply("log", [variable_expr.clone()]);
    let powered_variable = Expr::pow(variable_expr.clone(), BigInt::from(degree) + BigInt::one())?;
    let denominator = BigInt::from(degree) + BigInt::one();
    let mut coefficient = scalar * BigRational::new(BigInt::one(), denominator.clone());
    let mut terms = Vec::new();

    for remaining_log_power in (0..=logarithm_power).rev() {
        symrs_core::check_cancelled()?;
        let logarithm_factor = match remaining_log_power {
            0 => Expr::integer(1),
            1 => log_variable.clone(),
            exponent => Expr::pow(log_variable.clone(), BigInt::from(exponent))?,
        };
        terms.push(Expr::mul([
            Expr::from_rational(coefficient.clone())?,
            powered_variable.clone(),
            logarithm_factor,
        ]));

        if remaining_log_power > 0 {
            coefficient *=
                BigRational::new(-BigInt::from(remaining_log_power), denominator.clone());
        }
    }

    let positive_domain =
        DomainCondition::predicate(REAL_POSITIVE_DOMAIN_PREDICATE, [variable_expr]);
    if integrand.domain_conditions().len() > limits.reduction.max_expression_nodes {
        return Err(LogPowerMonomialError::Verification(
            ReductionCheckError::ResourceExhausted(IntegrationReductionResource::ExpressionNodes),
        ));
    }
    let mut conditions = integrand.domain_conditions().to_vec();
    conditions.push(positive_domain);
    let explicit_contribution = conditions
        .iter()
        .cloned()
        .fold(Expr::add(terms), |expression, condition| {
            expression.with_domain_condition(condition)
        });
    let candidate = ReductionCandidate::new(explicit_contribution, Vec::new(), conditions);
    Ok(check_reduction_with_limits(
        integrand,
        candidate,
        variable,
        limits.reduction,
    )?)
}

fn recognize_log_power_monomial(
    integrand: &Expr,
    variable: &Symbol,
    limits: LogPowerMonomialLimits,
) -> Result<(u32, u32, BigRational), LogPowerMonomialError> {
    let mut degree = None;
    let mut logarithm_power = None;
    let mut scalar = BigRational::one();
    let mut scalar_seen = false;
    let factors = match integrand.view() {
        ExprView::Mul(factors) if factors.len() <= 3 => factors.to_vec(),
        ExprView::Mul(_) => return Err(LogPowerMonomialError::UnsupportedIntegrand),
        _ => vec![integrand.clone()],
    };

    for factor in factors {
        if let Some(power) = logarithm_power_of(&factor, variable, limits.max_logarithm_power)? {
            if logarithm_power.replace(power).is_some() {
                return Err(LogPowerMonomialError::UnsupportedIntegrand);
            }
        } else if let Some(power) =
            monomial_degree_of(&factor, variable, limits.max_monomial_degree)?
        {
            if degree.replace(power).is_some() {
                return Err(LogPowerMonomialError::UnsupportedIntegrand);
            }
        } else if let Some(value) = factor.as_rational() {
            if scalar_seen {
                return Err(LogPowerMonomialError::UnsupportedIntegrand);
            }
            scalar = value.clone();
            scalar_seen = true;
        } else {
            return Err(LogPowerMonomialError::UnsupportedIntegrand);
        }
    }

    let Some(logarithm_power) = logarithm_power else {
        return Err(LogPowerMonomialError::UnsupportedIntegrand);
    };
    if scalar.is_zero() {
        return Err(LogPowerMonomialError::UnsupportedIntegrand);
    }
    Ok((degree.unwrap_or(0), logarithm_power, scalar))
}

fn monomial_degree_of(
    expression: &Expr,
    variable: &Symbol,
    maximum: u32,
) -> Result<Option<u32>, LogPowerMonomialError> {
    match expression.view() {
        ExprView::Symbol(symbol) if symbol == variable => checked_exponent(
            &BigInt::from(1),
            LogPowerMonomialResource::MonomialDegree,
            maximum,
        )
        .map(Some),
        ExprView::Pow { base, exponent }
            if base.as_symbol() == Some(variable) && exponent > &BigInt::zero() =>
        {
            checked_exponent(exponent, LogPowerMonomialResource::MonomialDegree, maximum).map(Some)
        }
        _ => Ok(None),
    }
}

fn logarithm_power_of(
    expression: &Expr,
    variable: &Symbol,
    maximum: u32,
) -> Result<Option<u32>, LogPowerMonomialError> {
    match expression.view() {
        ExprView::Function { function, args }
            if function.name() == "log"
                && args.len() == 1
                && args[0].as_symbol() == Some(variable) =>
        {
            Ok(Some(1))
        }
        ExprView::Pow { base, exponent }
            if is_natural_log_of(base, variable) && exponent > &BigInt::zero() =>
        {
            checked_exponent(exponent, LogPowerMonomialResource::LogarithmPower, maximum).map(Some)
        }
        _ => Ok(None),
    }
}

fn is_natural_log_of(expression: &Expr, variable: &Symbol) -> bool {
    matches!(expression.view(),
        ExprView::Function { function, args }
            if function.name() == "log" && args.len() == 1 && args[0].as_symbol() == Some(variable))
}

fn checked_exponent(
    exponent: &BigInt,
    resource: LogPowerMonomialResource,
    maximum: u32,
) -> Result<u32, LogPowerMonomialError> {
    if exponent > &BigInt::from(maximum) {
        return Err(LogPowerMonomialError::ResourceLimit {
            resource,
            limit: maximum,
        });
    }
    exponent
        .to_u32()
        .ok_or(LogPowerMonomialError::ResourceLimit {
            resource,
            limit: maximum,
        })
}

#[cfg(test)]
mod tests {
    use num_bigint::BigInt;

    use super::*;
    use crate::math::{
        NativeIntegrationStrategy, NativeIntegrationTrace, ReductionCandidate, check_reduction,
        integrate_native,
    };

    struct CorpusCase {
        name: &'static str,
        degree: u32,
        logarithm_power: u32,
        numerator: i64,
        denominator: i64,
        // Whether the pre-fallback native strategy selected logarithmic by parts.
        native_expected: bool,
    }

    const COVERAGE_CORPUS: [CorpusCase; 9] = [
        CorpusCase {
            name: "log-cube",
            degree: 0,
            logarithm_power: 3,
            numerator: 1,
            denominator: 1,
            native_expected: false,
        },
        CorpusCase {
            name: "x-log",
            degree: 1,
            logarithm_power: 1,
            numerator: 1,
            denominator: 1,
            native_expected: true,
        },
        CorpusCase {
            name: "x-log-square",
            degree: 1,
            logarithm_power: 2,
            numerator: 1,
            denominator: 1,
            native_expected: true,
        },
        CorpusCase {
            name: "x2-log",
            degree: 2,
            logarithm_power: 1,
            numerator: 1,
            denominator: 1,
            native_expected: false,
        },
        CorpusCase {
            name: "x2-log-cube",
            degree: 2,
            logarithm_power: 3,
            numerator: 1,
            denominator: 1,
            native_expected: false,
        },
        CorpusCase {
            name: "x3-log-fourth",
            degree: 3,
            logarithm_power: 4,
            numerator: 1,
            denominator: 1,
            native_expected: false,
        },
        CorpusCase {
            name: "x4-log-sixth",
            degree: 4,
            logarithm_power: 6,
            numerator: 1,
            denominator: 1,
            native_expected: false,
        },
        CorpusCase {
            name: "x5-log-twelfth",
            degree: 5,
            logarithm_power: 12,
            numerator: 1,
            denominator: 1,
            native_expected: false,
        },
        CorpusCase {
            name: "scaled-x2-log-sixteenth",
            degree: 2,
            logarithm_power: 16,
            numerator: 2,
            denominator: 3,
            native_expected: false,
        },
    ];

    fn corpus_integrand(case: &CorpusCase) -> Expr {
        let x = Expr::symbol("x");
        let log_x = Expr::apply("log", [x.clone()]);
        let logarithm = if case.logarithm_power == 1 {
            log_x
        } else {
            Expr::pow(log_x, BigInt::from(case.logarithm_power)).expect("positive log power")
        };
        let variable_power = match case.degree {
            0 => Expr::integer(1),
            1 => x,
            degree => Expr::pow(x, BigInt::from(degree)).expect("positive monomial power"),
        };
        let scale = Expr::rational(case.numerator, case.denominator).expect("nonzero denominator");
        Expr::mul([scale, variable_power, logarithm])
    }

    #[test]
    fn fixed_corpus_tracks_checked_native_and_class_coverage() {
        let variable = Symbol::new("x");
        let mut native_count = 0;
        let mut after_union = 0;

        for case in &COVERAGE_CORPUS {
            let integrand = corpus_integrand(case);

            let native = integrate_native(&integrand, &variable);
            let native_verified = native.outcome().is_ok()
                && native.trace().iter().any(|event| {
                    matches!(
                        event,
                        NativeIntegrationTrace::FinalDerivativeVerified { accepted: true, .. }
                    )
                });
            let native_strategy = native.trace().iter().find_map(|event| match event {
                NativeIntegrationTrace::StrategySelected { strategy, .. } => Some(*strategy),
                _ => None,
            });
            assert_eq!(
                native_strategy == Some(NativeIntegrationStrategy::LogarithmicByParts),
                case.native_expected,
                "native reduction provenance: {}",
                case.name
            );
            if case.native_expected {
                assert!(
                    native_verified,
                    "baseline native integration: {}",
                    case.name
                );
            }
            native_count += usize::from(native_verified);

            let checked =
                integrate_log_power_monomial(&integrand, &variable).unwrap_or_else(|error| {
                    panic!("class integrator failed for {}: {error}", case.name)
                });
            let rechecked = check_reduction(
                &integrand,
                ReductionCandidate::new(
                    checked.explicit_contribution().clone(),
                    Vec::new(),
                    checked.validity_conditions().to_vec(),
                ),
                &variable,
            );
            assert!(rechecked.is_ok(), "exact derivative check: {rechecked:?}");
            after_union += 1;
        }

        assert_eq!(after_union, COVERAGE_CORPUS.len());
        assert!(native_count >= 2);
    }

    #[test]
    fn preserves_source_conditions_and_real_logarithm_domain() {
        let x = Expr::symbol("x");
        let log_x = Expr::apply("log", [x.clone()]);
        let source_condition = DomainCondition::NonZero(Expr::symbol("y"));
        let source = Expr::mul([x.clone(), Expr::pow(log_x, 3).expect("log cube")])
            .with_domain_condition(source_condition.clone());
        let checked = integrate_log_power_monomial(&source, &Symbol::new("x"))
            .expect("supported logarithmic monomial");
        let positive_x = DomainCondition::predicate(REAL_POSITIVE_DOMAIN_PREDICATE, [x]);

        assert!(checked.validity_conditions().contains(&source_condition));
        assert!(checked.validity_conditions().contains(&positive_x));
        assert!(
            checked
                .explicit_contribution()
                .domain_conditions()
                .contains(&source_condition)
        );
        assert!(
            checked
                .explicit_contribution()
                .domain_conditions()
                .contains(&positive_x)
        );
    }

    #[test]
    fn rejects_out_of_class_inputs_and_enforces_exponent_caps() {
        let x = Expr::symbol("x");
        let log_x = Expr::apply("log", [x.clone()]);
        let unsupported = Expr::mul([Expr::apply("sin", [x]), log_x]);
        assert_eq!(
            integrate_log_power_monomial(&unsupported, &Symbol::new("x")),
            Err(LogPowerMonomialError::UnsupportedIntegrand),
        );

        let x = Expr::symbol("x");
        let log_x = Expr::apply("log", [x.clone()]);
        let at_degree_cap = Expr::mul([
            Expr::pow(x.clone(), BigInt::from(MAX_LOG_POWER_MONOMIAL_DEGREE)).unwrap(),
            log_x.clone(),
        ]);
        assert!(integrate_log_power_monomial(&at_degree_cap, &Symbol::new("x")).is_ok());

        let over_degree = Expr::mul([
            Expr::pow(x, BigInt::from(MAX_LOG_POWER_MONOMIAL_DEGREE + 1)).unwrap(),
            log_x.clone(),
        ]);
        assert!(integrate_log_power_monomial(&over_degree, &Symbol::new("x")).is_ok());
        assert!(matches!(
            integrate_log_power_monomial_with_limits(
                &over_degree,
                &Symbol::new("x"),
                LogPowerMonomialLimits::unbounded()
                    .with_max_monomial_degree(MAX_LOG_POWER_MONOMIAL_DEGREE)
            ),
            Err(LogPowerMonomialError::ResourceLimit {
                resource: LogPowerMonomialResource::MonomialDegree,
                ..
            })
        ));

        let reduced_limits = LogPowerMonomialLimits {
            max_logarithm_power: 2,
            ..LogPowerMonomialLimits::default()
        };
        let log_cube = Expr::pow(log_x.clone(), BigInt::from(3)).unwrap();
        assert!(matches!(
            integrate_log_power_monomial_with_limits(&log_cube, &Symbol::new("x"), reduced_limits,),
            Err(LogPowerMonomialError::ResourceLimit {
                resource: LogPowerMonomialResource::LogarithmPower,
                limit: 2,
            })
        ));

        let over_log_power =
            Expr::pow(log_x, BigInt::from(MAX_LOG_POWER_MONOMIAL_EXPONENT + 1)).unwrap();
        assert!(matches!(
            integrate_log_power_monomial_with_limits(
                &over_log_power,
                &Symbol::new("x"),
                LogPowerMonomialLimits::unbounded()
                    .with_max_logarithm_power(MAX_LOG_POWER_MONOMIAL_EXPONENT)
            ),
            Err(LogPowerMonomialError::ResourceLimit {
                resource: LogPowerMonomialResource::LogarithmPower,
                ..
            })
        ));
    }
}
