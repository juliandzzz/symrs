//! Goal-directed rational cancellation with a checked polynomial-degree objective.
//!
//! A caller supplies the selected variable and a maximum degree. Cancellation
//! and guard reasoning reuse the C05 certificate; a separate exact predicate
//! then decides whether the resulting value meets the requested goal.

use thiserror::Error;

use crate::math::{
    GuardedCancellationCertificate, GuardedCancellationError, PolynomialUtilityOutcome,
    PolynomialUtilityUnsupported, certify_guarded_cancellation, polynomial_in_variable,
    verify_guarded_cancellation_certificate,
};
use crate::transform::{CheckedEvidence, TransformLimits};
use crate::{DomainCondition, Expr, ExprError, ExprView, Symbol};

/// A specific algebraic form requested from certified rational cancellation.
#[derive(Clone, Debug, Eq, Hash, PartialEq)]
#[non_exhaustive]
pub enum GoalSimplificationGoal {
    /// Cancel rational factors until the value is a polynomial in `variable`
    /// whose degree is at most `maximum_degree`.
    PolynomialDegreeAtMost {
        /// The variable whose polynomial degree is constrained.
        variable: Symbol,
        /// The largest accepted degree. The zero polynomial satisfies every bound.
        maximum_degree: u32,
    },
}

/// Why a certified cancellation result failed the requested goal.
#[derive(Clone, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum GoalSimplificationFailure {
    /// The result's value is not polynomial in the selected variable.
    NotPolynomialInVariable,
    /// The result is polynomial, but its degree exceeds the requested maximum.
    DegreeExceeded {
        /// The exact degree found by the polynomial utility.
        actual_degree: u32,
        /// The caller's maximum degree.
        maximum_degree: u32,
    },
}

/// A goal result carries the C05 cancellation certificate and its exact evidence.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct GoalSimplificationCertificate {
    goal: GoalSimplificationGoal,
    cancellation: GuardedCancellationCertificate,
}

impl GoalSimplificationCertificate {
    /// The goal that was established.
    pub fn goal(&self) -> &GoalSimplificationGoal {
        &self.goal
    }

    /// The original expression.
    pub fn source(&self) -> &Expr {
        self.cancellation.source()
    }

    /// The certified result, with all source-domain guards retained.
    pub fn result(&self) -> &Expr {
        self.cancellation.result()
    }

    /// Caller assumptions used to prove all retained guards.
    pub fn assumptions(&self) -> &[DomainCondition] {
        self.cancellation.assumptions()
    }

    /// The complete set of source and result conditions retained by C05.
    pub fn required_conditions(&self) -> &[DomainCondition] {
        self.cancellation.required_conditions()
    }

    /// Exact cross-product evidence from the existing transformation checker.
    pub fn evidence(&self) -> &CheckedEvidence {
        self.cancellation.evidence()
    }

    /// The underlying guarded-cancellation certificate.
    pub fn cancellation_certificate(&self) -> &GuardedCancellationCertificate {
        &self.cancellation
    }
}

/// A typed refusal to return a result that does not satisfy the requested goal.
#[derive(Clone, Debug, Error, Eq, PartialEq)]
#[non_exhaustive]
pub enum GoalSimplificationError {
    /// C05 rejected cancellation, a guard proof, or its exact identity check.
    #[error(transparent)]
    Cancellation(#[from] GuardedCancellationError),
    /// The generated exact result did not satisfy the requested polynomial goal.
    #[error("goal {goal:?} was not satisfied: {failure:?}")]
    GoalNotSatisfied {
        /// The requested output goal.
        goal: GoalSimplificationGoal,
        /// The exact reason the result failed the goal predicate.
        failure: GoalSimplificationFailure,
    },
    /// The existing polynomial utility could not decide the goal for this value.
    #[error("polynomial goal is unsupported: {0}")]
    UnsupportedGoal(#[from] PolynomialUtilityUnsupported),
    /// Goal checking exceeded the caller's expression-node budget.
    #[error("goal check visited {actual} expression nodes, above limit {limit}")]
    ResourceLimited {
        /// Maximum value-expression visits accepted during goal checking.
        limit: usize,
        /// Number of visits that would exceed the limit.
        actual: usize,
    },
    /// Reconstructing a condition-free value for the goal check failed.
    #[error(transparent)]
    Expression(#[from] ExprError),
}

/// Certifies a C05 rational cancellation only when it achieves `goal`.
///
/// C05 generates and verifies the rational-function cancellation, proves each
/// retained source/result guard from `assumptions`, and keeps those guards on
/// the result. This function then checks the requested degree bound on the
/// result's value, separately from its retained domain conditions. It never
/// returns a candidate that fails the goal or lacks the C05 exact evidence.
///
/// This slice only produces nontrivial results generated by C05; if no rational
/// cancellation is available, the typed C05 `NoCancellation` refusal is returned.
///
/// # Errors
/// Returns a typed refusal if C05 rejects the candidate or guards, if the
/// polynomial goal is unsupported or unmet, or if goal checking exceeds the
/// transformation expression-node budget.
pub fn simplify_for_goal(
    source: &Expr,
    assumptions: &[DomainCondition],
    goal: GoalSimplificationGoal,
    limits: TransformLimits,
) -> Result<GoalSimplificationCertificate, GoalSimplificationError> {
    let cancellation = certify_guarded_cancellation(source, assumptions, limits)?;
    check_goal(cancellation.result(), &goal, limits.max_expression_nodes)?;
    Ok(GoalSimplificationCertificate { goal, cancellation })
}

/// Independently rechecks both the C05 certificate and the stored goal.
///
/// # Errors
/// Returns the same typed refusals as [`simplify_for_goal`] if evidence, guard
/// implications, resource limits, or the goal predicate fail on rechecking.
pub fn verify_goal_simplification_certificate(
    certificate: &GoalSimplificationCertificate,
    limits: TransformLimits,
) -> Result<(), GoalSimplificationError> {
    verify_guarded_cancellation_certificate(&certificate.cancellation, limits)?;
    check_goal(
        certificate.result(),
        &certificate.goal,
        limits.max_expression_nodes,
    )
}

fn check_goal(
    result: &Expr,
    goal: &GoalSimplificationGoal,
    max_expression_nodes: usize,
) -> Result<(), GoalSimplificationError> {
    let GoalSimplificationGoal::PolynomialDegreeAtMost {
        variable,
        maximum_degree,
    } = goal;
    let mut visits = 0;
    let Some(value) = value_without_conditions(result, &mut visits, max_expression_nodes)? else {
        return Err(GoalSimplificationError::GoalNotSatisfied {
            goal: goal.clone(),
            failure: GoalSimplificationFailure::NotPolynomialInVariable,
        });
    };

    match polynomial_in_variable(&value, variable) {
        PolynomialUtilityOutcome::Value(None) => Ok(()),
        PolynomialUtilityOutcome::Value(Some(actual_degree))
            if actual_degree <= *maximum_degree =>
        {
            Ok(())
        }
        PolynomialUtilityOutcome::Value(Some(actual_degree)) => {
            Err(GoalSimplificationError::GoalNotSatisfied {
                goal: goal.clone(),
                failure: GoalSimplificationFailure::DegreeExceeded {
                    actual_degree,
                    maximum_degree: *maximum_degree,
                },
            })
        }
        PolynomialUtilityOutcome::NotPolynomial => Err(GoalSimplificationError::GoalNotSatisfied {
            goal: goal.clone(),
            failure: GoalSimplificationFailure::NotPolynomialInVariable,
        }),
        PolynomialUtilityOutcome::Unsupported(reason) => {
            Err(GoalSimplificationError::UnsupportedGoal(reason))
        }
    }
}

fn value_without_conditions(
    expression: &Expr,
    visits: &mut usize,
    limit: usize,
) -> Result<Option<Expr>, GoalSimplificationError> {
    let actual = (*visits).saturating_add(1);
    if actual > limit {
        return Err(GoalSimplificationError::ResourceLimited { limit, actual });
    }
    *visits = actual;

    match expression.view() {
        ExprView::Rational(value) => Ok(Some(Expr::from_rational(value.clone())?)),
        ExprView::Symbol(symbol) => Ok(Some(Expr::symbol(symbol.name()))),
        ExprView::Add(terms) => {
            let mut values = Vec::with_capacity(terms.len());
            for term in terms {
                let Some(value) = value_without_conditions(term, visits, limit)? else {
                    return Ok(None);
                };
                values.push(value);
            }
            Ok(Some(Expr::add(values)))
        }
        ExprView::Mul(factors) => {
            let mut values = Vec::with_capacity(factors.len());
            for factor in factors {
                let Some(value) = value_without_conditions(factor, visits, limit)? else {
                    return Ok(None);
                };
                values.push(value);
            }
            Ok(Some(Expr::mul(values)))
        }
        ExprView::Pow { base, exponent } => {
            let Some(base) = value_without_conditions(base, visits, limit)? else {
                return Ok(None);
            };
            Ok(Some(Expr::pow(base, exponent.clone())?))
        }
        ExprView::RationalPow { .. } => Ok(None),
        ExprView::Function { .. } => Ok(None),
    }
}

#[cfg(test)]
mod tests {
    use crate::math::{
        GoalSimplificationError, GoalSimplificationFailure, GoalSimplificationGoal,
        GuardedCancellationError, REAL_POSITIVE_DOMAIN_PREDICATE, simplify_for_goal,
        verify_goal_simplification_certificate,
    };
    use crate::transform::{CheckedEvidence, TransformLimits};
    use crate::{DomainCondition, Expr, Symbol};

    fn source_fraction() -> (Expr, Expr) {
        let x = Expr::symbol("x");
        let numerator = Expr::add([Expr::pow(x.clone(), 2).expect("square"), x.clone()]);
        let inverse = Expr::pow(x.clone(), -1).expect("inverse with nonzero guard");
        (x, Expr::mul([numerator, inverse]))
    }

    fn positive_x(x: &Expr) -> DomainCondition {
        DomainCondition::predicate(REAL_POSITIVE_DOMAIN_PREDICATE, [x.clone()])
    }

    fn degree_goal(maximum_degree: u32) -> GoalSimplificationGoal {
        GoalSimplificationGoal::PolynomialDegreeAtMost {
            variable: Symbol::new("x"),
            maximum_degree,
        }
    }

    #[test]
    fn cancellation_meets_degree_goal_and_retains_exact_guard_evidence() {
        let (x, source) = source_fraction();
        let assumption = positive_x(&x);
        let goal = degree_goal(1);
        let certificate = simplify_for_goal(
            &source,
            std::slice::from_ref(&assumption),
            goal.clone(),
            TransformLimits::default(),
        )
        .expect("guarded cancellation produces a degree-one polynomial");

        let nonzero_x = DomainCondition::NonZero(x.clone());
        let expected = Expr::add([x, Expr::integer(1)]).with_domain_condition(nonzero_x.clone());
        assert_eq!(certificate.goal(), &goal);
        assert_eq!(certificate.source(), &source);
        assert_eq!(certificate.result(), &expected);
        assert_eq!(certificate.assumptions(), &[assumption]);
        assert!(certificate.required_conditions().contains(&nonzero_x));
        assert!(
            certificate
                .result()
                .domain_conditions()
                .contains(&nonzero_x)
        );
        let CheckedEvidence::RationalPolynomialIdentity(proof) = certificate.evidence() else {
            panic!("goal certificate carries exact cross-product evidence");
        };
        assert_eq!(proof.source_cross_product(), proof.target_cross_product());
        verify_goal_simplification_certificate(&certificate, TransformLimits::default())
            .expect("independent goal and C05 evidence verification");
    }

    #[test]
    fn refuses_a_cancellation_whose_polynomial_degree_exceeds_the_goal() {
        let (x, source) = source_fraction();
        let assumption = positive_x(&x);
        assert!(matches!(
            simplify_for_goal(
                &source,
                &[assumption],
                degree_goal(0),
                TransformLimits::default(),
            ),
            Err(GoalSimplificationError::GoalNotSatisfied {
                failure: GoalSimplificationFailure::DegreeExceeded {
                    actual_degree: 1,
                    maximum_degree: 0,
                },
                ..
            })
        ));
    }

    #[test]
    fn refuses_naive_cancellation_that_would_drop_a_source_domain_guard() {
        let (x, source) = source_fraction();
        let nonzero_x = DomainCondition::NonZero(x.clone());
        let naive_result = Expr::add([x, Expr::integer(1)]);
        assert!(source.domain_conditions().contains(&nonzero_x));
        assert!(!naive_result.domain_conditions().contains(&nonzero_x));

        assert!(matches!(
            simplify_for_goal(
                &source,
                &[],
                degree_goal(1),
                TransformLimits::default(),
            ),
            Err(GoalSimplificationError::Cancellation(
                GuardedCancellationError::UnprovenCondition { condition }
            )) if condition == nonzero_x
        ));
    }

    #[test]
    fn verifier_rechecks_the_stored_goal() {
        let (x, source) = source_fraction();
        let assumption = positive_x(&x);
        let mut certificate = simplify_for_goal(
            &source,
            &[assumption],
            degree_goal(1),
            TransformLimits::default(),
        )
        .expect("goal certificate");
        certificate.goal = degree_goal(0);
        assert!(matches!(
            verify_goal_simplification_certificate(&certificate, TransformLimits::default()),
            Err(GoalSimplificationError::GoalNotSatisfied {
                failure: GoalSimplificationFailure::DegreeExceeded {
                    actual_degree: 1,
                    maximum_degree: 0,
                },
                ..
            })
        ));
    }
}
