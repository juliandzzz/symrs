//! Assumption-gated rewrites for principal real roots and absolute values.

use num_bigint::BigInt;
use thiserror::Error;

use super::complex_simplification::complex_im;
use super::{radical_simplification::square_root, rewrite_bottom_up};
use crate::math::PredicateDecision;
use crate::{Assumptions, DomainCondition, Expr, ExprView, Predicate};

pub(crate) fn simplify_real_branches(expr: &Expr, assumptions: &Assumptions) -> Expr {
    rewrite_bottom_up(expr, |node| {
        if let ExprView::Pow { base, exponent } = node.view()
            && !exponent.bit(0)
            && let Some(argument) = abs_argument(base)
            && complex_im(argument, Some(assumptions)).is_zero()
        {
            return Expr::pow(argument.clone(), exponent.clone()).ok();
        }
        let value = match abs_argument(node) {
            Some(argument) => argument,
            _ => {
                let (_, radicand) = square_root(node)?;
                let ExprView::Pow { base, exponent } = radicand.view() else {
                    return None;
                };
                if exponent != &BigInt::from(2) {
                    return None;
                }
                base
            }
        };
        if assumptions.decide(&Predicate::nonnegative(value.clone())) == PredicateDecision::True {
            Some(value.clone())
        } else if assumptions.decide(&Predicate::nonpositive(value.clone()))
            == PredicateDecision::True
        {
            Some(Expr::mul([Expr::integer(-1), value.clone()]))
        } else {
            None
        }
    })
}

fn abs_argument(expr: &Expr) -> Option<&Expr> {
    match expr.view() {
        ExprView::Function {
            function,
            args: [argument],
        } if matches!(function.name(), "abs" | "Abs") => Some(argument),
        _ => None,
    }
}

/// A checked result for the real identity sqrt(p^2) = p under p >= 0.
///
/// The certificate stores the original expression, the selected branch
/// argument, and the assumptions used. The result retains every source domain
/// condition; the nonnegativity premise remains in the certificate and is not
/// added as a new expression-domain restriction.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct BranchAwareSimplificationCertificate {
    source: Expr,
    branch_argument: Expr,
    assumptions: Assumptions,
    result: Expr,
}

impl BranchAwareSimplificationCertificate {
    /// The source expression, including all of its domain conditions.
    pub fn source(&self) -> &Expr {
        &self.source
    }

    /// The expression whose nonnegative branch was selected.
    pub fn branch_argument(&self) -> &Expr {
        &self.branch_argument
    }

    /// The assumption environment recorded in this certificate.
    pub fn assumptions(&self) -> &Assumptions {
        &self.assumptions
    }

    /// The simplified value with all source domain conditions retained.
    pub fn result(&self) -> &Expr {
        &self.result
    }

    /// All domain conditions carried by the result.
    pub fn required_conditions(&self) -> &[DomainCondition] {
        self.result.domain_conditions()
    }
}

/// A typed refusal to select an unsupported or unproved square-root branch.
#[derive(Clone, Debug, Error, Eq, PartialEq)]
#[non_exhaustive]
pub enum BranchAwareSimplifyError {
    /// The source is not exactly sqrt(p^2) with an explicit square node.
    #[error("source is outside the supported sqrt(p^2) class")]
    UnsupportedSource,
    /// The assumption environment did not prove p nonnegative.
    #[error(
        "cannot select sqrt({argument:?}^2) = {argument:?}: nonnegativity decision was {decision:?}"
    )]
    NonnegativeAssumptionNotProven {
        /// The expression whose sign is required to select the branch.
        argument: Expr,
        /// The exact decision returned by the assumption environment.
        decision: PredicateDecision,
    },
    /// The certificate does not recheck against its source and assumptions.
    #[error("branch-aware simplification certificate failed independent verification")]
    InvalidCertificate,
}

/// Rewrites sqrt(p^2) to p only when the existing assumptions prove p >= 0.
///
/// The supported source must contain an explicit square node and have no
/// multiplicative coefficient other than the implicit one. This operation does
/// not infer signs from trigonometric identities, split negative branches, or
/// introduce an absolute-value expression. The caller's assumptions are the
/// sole authority for selecting the nonnegative branch. Every condition already
/// attached to the source is retained on the result.
///
/// A caller-created Expr::apply("sqrt", [radicand]) does not add a square-root
/// domain condition by itself. If the caller has explicitly attached one (for
/// example real.positive(radicand)), it is part of the source and is retained.
/// The branch premise is recorded in the certificate rather than added as a
/// new expression-domain restriction.
///
/// # Errors
/// Returns UnsupportedSource outside the exact sqrt(p^2) shape, or
/// NonnegativeAssumptionNotProven with the assumption layer's False or Unknown
/// decision. No candidate expression is returned on refusal.
pub fn simplify_nonnegative_square_root(
    source: &Expr,
    assumptions: &Assumptions,
) -> Result<BranchAwareSimplificationCertificate, BranchAwareSimplifyError> {
    let argument =
        square_root_argument(source).ok_or(BranchAwareSimplifyError::UnsupportedSource)?;
    let decision = assumptions.decide(&Predicate::nonnegative(argument.clone()));
    if decision != PredicateDecision::True {
        return Err(BranchAwareSimplifyError::NonnegativeAssumptionNotProven {
            argument: argument.clone(),
            decision,
        });
    }

    let result = argument
        .clone()
        .with_conditions(source.domain_conditions().iter().cloned());
    let certificate = BranchAwareSimplificationCertificate {
        source: source.clone(),
        branch_argument: argument.clone(),
        assumptions: assumptions.clone(),
        result,
    };
    verify_branch_aware_simplification_certificate(&certificate)?;
    Ok(certificate)
}

/// Independently rechecks the source shape, branch premise, target, and guards.
///
/// # Errors
/// Returns InvalidCertificate if its source, branch argument, result, or
/// retained source conditions do not match the verified rewrite. If the stored
/// assumptions no longer prove nonnegativity, returns the same typed refusal as
/// simplify_nonnegative_square_root.
pub fn verify_branch_aware_simplification_certificate(
    certificate: &BranchAwareSimplificationCertificate,
) -> Result<(), BranchAwareSimplifyError> {
    let Some(argument) = square_root_argument(&certificate.source) else {
        return Err(BranchAwareSimplifyError::InvalidCertificate);
    };
    if argument != &certificate.branch_argument {
        return Err(BranchAwareSimplifyError::InvalidCertificate);
    }

    let decision = certificate
        .assumptions
        .decide(&Predicate::nonnegative(argument.clone()));
    if decision != PredicateDecision::True {
        return Err(BranchAwareSimplifyError::NonnegativeAssumptionNotProven {
            argument: argument.clone(),
            decision,
        });
    }

    let expected = argument
        .clone()
        .with_conditions(certificate.source.domain_conditions().iter().cloned());
    if certificate.result != expected
        || certificate
            .source
            .domain_conditions()
            .iter()
            .any(|condition| !certificate.result.domain_conditions().contains(condition))
    {
        return Err(BranchAwareSimplifyError::InvalidCertificate);
    }
    Ok(())
}

fn square_root_argument(expression: &Expr) -> Option<&Expr> {
    let ExprView::Function { function, args } = expression.view() else {
        return None;
    };
    if function.name() != "sqrt" || args.len() != 1 {
        return None;
    }
    let ExprView::Pow { base, exponent } = args[0].view() else {
        return None;
    };
    (exponent == &BigInt::from(2)).then_some(base)
}

#[cfg(test)]
mod tests {
    use num_bigint::BigInt;

    use crate::math::{PredicateDecision, TrigIdentityGoal, trig_identity};
    use crate::{Assumptions, DomainCondition, Expr, ExprView, Predicate};

    use super::{
        BranchAwareSimplifyError, simplify_nonnegative_square_root,
        verify_branch_aware_simplification_certificate,
    };

    fn power(base: Expr, exponent: i64) -> Expr {
        Expr::pow(base, BigInt::from(exponent)).expect("test power is defined")
    }

    fn assumptions(predicate: Predicate) -> Assumptions {
        let mut result = Assumptions::new();
        result
            .assume(predicate, true)
            .expect("test assumption is consistent");
        result
    }

    #[test]
    fn power_reduction_then_nonnegative_branch_returns_the_sine() {
        let x = Expr::symbol("x");
        let sine = Expr::apply("sin", [x.clone()]);
        let source = Expr::apply("sqrt", [power(sine.clone(), 2)]);

        // Step (a): the existing table applies the exact half-angle identity.
        let table_result = trig_identity(&source, TrigIdentityGoal::PowerReduction)
            .expect("the finite power-reduction table accepts this square");
        let doubled = Expr::mul([Expr::integer(2), x]);
        let cosine = Expr::apply("cos", [doubled]);
        let half_angle = Expr::mul([
            Expr::rational(1, 2).expect("one half is exact"),
            Expr::add([Expr::integer(1), Expr::mul([Expr::integer(-1), cosine])]),
        ]);
        assert_eq!(table_result.rewrites, 1);
        assert_eq!(table_result.expression, Expr::apply("sqrt", [half_angle]));

        // Step (b): the branch rule consumes only the caller's proved fact.
        let caller_facts = assumptions(Predicate::nonnegative(sine.clone()));
        let certificate = simplify_nonnegative_square_root(&source, &caller_facts)
            .expect("the caller proves the principal branch is sine");
        assert_eq!(certificate.result(), &sine);
        verify_branch_aware_simplification_certificate(&certificate)
            .expect("the independent checker accepts the certificate");
    }

    #[test]
    fn source_square_root_guards_are_retained_without_a_new_sqrt_guard() {
        let x = Expr::symbol("x");
        let sine = Expr::apply("sin", [x]);
        let radicand = power(sine.clone(), 2);
        let source_guard = DomainCondition::predicate("real.positive", [radicand.clone()]);
        let source = Expr::apply("sqrt", [radicand]).with_domain_condition(source_guard.clone());
        let caller_facts = assumptions(Predicate::nonnegative(sine.clone()));

        let certificate = simplify_nonnegative_square_root(&source, &caller_facts)
            .expect("the branch fact is sufficient");
        assert_eq!(
            certificate.result(),
            &sine.with_domain_condition(source_guard.clone())
        );
        assert_eq!(certificate.required_conditions(), &[source_guard]);
        assert!(
            matches!(certificate.result().view(), ExprView::Function { function, .. } if function.name() == "sin")
        );
        verify_branch_aware_simplification_certificate(&certificate)
            .expect("the source guard remains in the checked result");

        let mut dropped_guard = certificate.clone();
        dropped_guard.result = sine;
        assert_eq!(
            verify_branch_aware_simplification_certificate(&dropped_guard),
            Err(BranchAwareSimplifyError::InvalidCertificate)
        );
    }

    #[test]
    fn missing_or_false_sign_facts_refuse_without_mutating_the_source() {
        let sine = Expr::apply("sin", [Expr::symbol("x")]);
        let source = Expr::apply("sqrt", [power(sine.clone(), 2)]);
        let unchanged = source.clone();

        assert!(matches!(
            simplify_nonnegative_square_root(&source, &Assumptions::new()),
            Err(BranchAwareSimplifyError::NonnegativeAssumptionNotProven {
                argument,
                decision: PredicateDecision::Unknown,
            }) if argument == sine
        ));
        let negative_facts = assumptions(Predicate::negative(sine.clone()));
        assert!(matches!(
            simplify_nonnegative_square_root(&source, &negative_facts),
            Err(BranchAwareSimplifyError::NonnegativeAssumptionNotProven {
                argument,
                decision: PredicateDecision::False,
            }) if argument == sine
        ));
        assert_eq!(source, unchanged);
    }

    #[test]
    fn unsupported_coefficients_and_shapes_are_typed_refusals() {
        let sine = Expr::apply("sin", [Expr::symbol("x")]);
        let square = power(sine.clone(), 2);
        let coefficient_two = Expr::apply("sqrt", [Expr::mul([Expr::integer(2), square])]);
        let non_square = Expr::apply("sqrt", [sine]);
        let facts = Assumptions::new();

        assert_eq!(
            simplify_nonnegative_square_root(&coefficient_two, &facts),
            Err(BranchAwareSimplifyError::UnsupportedSource)
        );
        assert_eq!(
            simplify_nonnegative_square_root(&non_square, &facts),
            Err(BranchAwareSimplifyError::UnsupportedSource)
        );
    }

    #[test]
    fn verifier_rejects_a_tampered_result() {
        let sine = Expr::apply("sin", [Expr::symbol("x")]);
        let source = Expr::apply("sqrt", [power(sine.clone(), 2)]);
        let facts = assumptions(Predicate::positive(sine));
        let mut certificate = simplify_nonnegative_square_root(&source, &facts)
            .expect("positive implies nonnegative");
        certificate.result = Expr::integer(0);
        assert_eq!(
            verify_branch_aware_simplification_certificate(&certificate),
            Err(BranchAwareSimplifyError::InvalidCertificate)
        );
    }
}
