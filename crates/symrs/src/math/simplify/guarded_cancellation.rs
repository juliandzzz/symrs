//! Exact rational cancellation certified under proved domain assumptions.
//!
//! This is an extension layer over the existing checked rational-cancellation
//! entry point: it proves the checker-retained guards from caller facts, then
//! exposes a re-verifiable certificate. It does not duplicate polynomial
//! conversion or cross-product identity checking.

use std::collections::BTreeSet;

use thiserror::Error;

use crate::math::{
    DomainImplication, MAX_DOMAIN_REASONING_CONDITIONS, MAX_DOMAIN_REASONING_STEPS,
    implies_condition,
};
use crate::transform::{
    CheckedEvidence, TransformCandidate, TransformError, TransformLimits,
    check_transform_candidate_with_limits, rational_cancellation_with_limits,
};
use crate::{DomainCondition, Expr, ExprView};
use num_traits::Zero;

// Keep in sync with the private recursion bound in math::domain_reasoning.
const MAX_DOMAIN_REASONING_DEPTH: usize = 64;

/// Rule identifier recorded for this certified transformation class.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
#[non_exhaustive]
pub enum GuardedCancellationRuleId {
    /// Cancel rational-polynomial factors while proving all retained guards.
    CancelRationalFactorsUnderProvedConditions,
}

/// A verified rational cancellation with its assumptions, guards, and identity evidence.
///
/// The private fields prevent callers from forging a certificate through the public
/// API. The exact evidence comes from the existing transformation checker and records
/// the source/target polynomial cross-products.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct GuardedCancellationCertificate {
    source: Expr,
    result: Expr,
    assumptions: Box<[DomainCondition]>,
    required_conditions: Box<[DomainCondition]>,
    rule_ids: Box<[GuardedCancellationRuleId]>,
    evidence: CheckedEvidence,
}

impl GuardedCancellationCertificate {
    /// The original guarded expression.
    pub fn source(&self) -> &Expr {
        &self.source
    }

    /// The rationally cancelled expression, retaining its required guards.
    pub fn result(&self) -> &Expr {
        &self.result
    }

    /// The caller facts used to establish the required guards.
    pub fn assumptions(&self) -> &[DomainCondition] {
        &self.assumptions
    }

    /// All definedness conditions that the exact identity checker retained.
    pub fn required_conditions(&self) -> &[DomainCondition] {
        &self.required_conditions
    }

    /// The stable rule identifiers for the accepted transformation.
    pub fn rule_ids(&self) -> &[GuardedCancellationRuleId] {
        &self.rule_ids
    }

    /// The exact polynomial cross-product evidence produced by the checker.
    pub fn evidence(&self) -> &CheckedEvidence {
        &self.evidence
    }
}

/// A rejected or unverifiable guarded cancellation.
#[derive(Clone, Debug, Error, Eq, PartialEq)]
#[non_exhaustive]
pub enum GuardedCancellationError {
    /// The existing rational cancellation or identity checker rejected the input.
    #[error(transparent)]
    Transformation(#[from] TransformError),
    /// Bounded domain reasoning exceeded its condition, step, or recursion budget.
    #[error(transparent)]
    ResourceLimited(#[from] GuardedCancellationResource),
    /// No nontrivial rational cancellation was generated.
    #[error("no rational cancellation was available")]
    NoCancellation,
    /// A required domain condition was not proved from the supplied assumptions.
    #[error("cancellation condition was not proved: {condition:?}")]
    UnprovenCondition {
        /// The retained guard left unknown by bounded domain reasoning.
        condition: DomainCondition,
    },
    /// The recorded rule identifiers are invalid for this certificate type.
    #[error("certificate has invalid guarded-cancellation rule ids")]
    RuleIdMismatch,
    /// The recorded exact evidence differs from a fresh checker result.
    #[error("certificate evidence does not match the independently checked identity")]
    EvidenceMismatch,
}

/// The bounded-domain resource that prevented a guarded cancellation proof.
#[derive(Clone, Debug, Error, Eq, PartialEq)]
#[non_exhaustive]
pub enum GuardedCancellationResource {
    /// Too many caller assumptions or retained guards were supplied.
    #[error("domain reasoning condition count {actual} exceeds limit {limit}")]
    Conditions {
        /// Maximum number of domain conditions accepted by this adapter.
        limit: usize,
        /// Number of supplied assumptions or retained guards.
        actual: usize,
    },
    /// The conservative upper bound for all implication queries exceeded the step budget.
    #[error("domain reasoning step estimate {estimated} exceeds limit {limit}")]
    Steps {
        /// Maximum total estimated steps accepted by this adapter.
        limit: usize,
        /// Conservative number of steps required by this query batch.
        estimated: usize,
    },
    /// The implication query exceeded the domain reasoner's recursion-depth budget.
    #[error("domain reasoning depth {actual} exceeds limit {limit}")]
    Depth {
        /// Maximum recursion depth accepted by the reasoner.
        limit: usize,
        /// First recursion depth beyond the supported limit.
        actual: usize,
    },
}

/// Certifies rational cancellation only when every retained guard is proved.
///
/// Candidate generation and polynomial cross-product checking use the existing
/// `rational_cancellation_with_limits` entry point. Each condition it retains
/// (including negative-power nonzero obligations) must then be implied by
/// `assumptions` using the bounded domain reasoner. For example,
/// `real.positive(x)` proves `NonZero(x)`, and nonzero integer powers are
/// proved from nonzero bases. Unknown or over-budget queries are rejected; no
/// guard is silently removed. An upper-bound preflight accounts for the domain
/// reasoner's condition, step, and recursion limits before querying it. On
/// rejection the caller must keep the source.
///
/// # Errors
/// Returns a typed error for an unsupported expression, an exhausted exact-work
/// limit, no generated cancellation, or any unproved required condition.
pub fn certify_guarded_cancellation(
    source: &Expr,
    assumptions: &[DomainCondition],
    limits: TransformLimits,
) -> Result<GuardedCancellationCertificate, GuardedCancellationError> {
    let assumptions = assumptions
        .iter()
        .cloned()
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect::<Vec<_>>();
    let checked = rational_cancellation_with_limits(source, limits)?;
    if checked.source() == checked.target() {
        return Err(GuardedCancellationError::NoCancellation);
    }
    let required_conditions = checked.required_conditions().to_vec();
    prove_conditions(&assumptions, &required_conditions)?;

    Ok(GuardedCancellationCertificate {
        source: checked.source().clone(),
        result: checked.target().clone(),
        assumptions: assumptions.into_boxed_slice(),
        required_conditions: required_conditions.into_boxed_slice(),
        rule_ids: Box::new([GuardedCancellationRuleId::CancelRationalFactorsUnderProvedConditions]),
        evidence: checked.evidence().clone(),
    })
}

/// Reproves conditions and cross-product identity stored in a certificate.
///
/// The check does not trust the stored evidence: it reconstructs an existing
/// `TransformCandidate`, runs the exact checker under `limits`, and compares the
/// freshly generated cross-products and rule ids.
///
/// # Errors
/// Returns an error if any guard is not implied, the identity or limits fail, or
/// the certificate's rule/evidence fields do not match the fresh check.
pub fn verify_guarded_cancellation_certificate(
    certificate: &GuardedCancellationCertificate,
    limits: TransformLimits,
) -> Result<(), GuardedCancellationError> {
    if certificate.rule_ids.as_ref()
        != [GuardedCancellationRuleId::CancelRationalFactorsUnderProvedConditions]
    {
        return Err(GuardedCancellationError::RuleIdMismatch);
    }
    if certificate.source == certificate.result {
        return Err(GuardedCancellationError::NoCancellation);
    }
    prove_conditions(&certificate.assumptions, &certificate.required_conditions)?;
    let candidate = TransformCandidate::new(
        certificate.source.clone(),
        certificate.result.clone(),
        certificate.required_conditions.iter().cloned(),
    );
    let checked = check_transform_candidate_with_limits(&candidate, limits)?;
    if checked.evidence() != &certificate.evidence {
        return Err(GuardedCancellationError::EvidenceMismatch);
    }
    Ok(())
}

fn prove_conditions(
    assumptions: &[DomainCondition],
    conditions: &[DomainCondition],
) -> Result<(), GuardedCancellationError> {
    let condition_count = assumptions.len().max(conditions.len());
    if condition_count > MAX_DOMAIN_REASONING_CONDITIONS {
        return Err(GuardedCancellationResource::Conditions {
            limit: MAX_DOMAIN_REASONING_CONDITIONS,
            actual: condition_count,
        }
        .into());
    }

    let mut estimated_steps = 0;
    for condition in conditions {
        estimate_reasoner_setup(assumptions, &mut estimated_steps)?;
        estimate_implication(assumptions, condition, 0, &mut estimated_steps)?;
    }

    for condition in conditions {
        match implies_condition(assumptions, condition) {
            DomainImplication::Implied => {}
            DomainImplication::Unknown => {
                return Err(GuardedCancellationError::UnprovenCondition {
                    condition: condition.clone(),
                });
            }
        }
    }
    Ok(())
}

fn estimate_reasoner_setup(
    assumptions: &[DomainCondition],
    steps: &mut usize,
) -> Result<(), GuardedCancellationResource> {
    for assumption in assumptions {
        add_reasoning_step(steps)?;
        match assumption {
            DomainCondition::NonZero(expression) => {
                estimate_nonzero_fact_walk(expression, 0, steps)?;
            }
            DomainCondition::Predicate { name, args }
                if name.as_ref() == crate::math::REAL_POSITIVE_DOMAIN_PREDICATE
                    && args.len() == 1 =>
            {
                estimate_nonzero_fact_walk(&args[0], 0, steps)?;
            }
            DomainCondition::Predicate { .. } => {}
        }
    }
    Ok(())
}

fn estimate_implication(
    assumptions: &[DomainCondition],
    condition: &DomainCondition,
    depth: usize,
    steps: &mut usize,
) -> Result<(), GuardedCancellationResource> {
    check_reasoning_depth(depth)?;
    add_reasoning_step(steps)?;
    if assumptions.contains(condition) {
        return Ok(());
    }

    estimate_condition_defined(assumptions, condition, depth + 1, steps)?;
    if let DomainCondition::NonZero(expression) = condition {
        estimate_nonzero_query(expression, depth + 1, steps)?;
    }
    Ok(())
}

fn estimate_condition_defined(
    assumptions: &[DomainCondition],
    condition: &DomainCondition,
    depth: usize,
    steps: &mut usize,
) -> Result<(), GuardedCancellationResource> {
    match condition {
        DomainCondition::NonZero(expression) => {
            estimate_expression_defined(assumptions, expression, depth, steps)?;
        }
        DomainCondition::Predicate { args, .. } => {
            for argument in args {
                estimate_expression_defined(assumptions, argument, depth, steps)?;
            }
        }
    }
    Ok(())
}

fn estimate_expression_defined(
    assumptions: &[DomainCondition],
    expression: &Expr,
    depth: usize,
    steps: &mut usize,
) -> Result<(), GuardedCancellationResource> {
    check_reasoning_depth(depth)?;
    add_reasoning_step(steps)?;
    for condition in expression.domain_conditions() {
        estimate_implication(assumptions, condition, depth + 1, steps)?;
    }
    Ok(())
}

fn estimate_nonzero_fact_walk(
    expression: &Expr,
    depth: usize,
    steps: &mut usize,
) -> Result<(), GuardedCancellationResource> {
    check_reasoning_depth(depth)?;
    add_reasoning_step(steps)?;
    match expression.view() {
        ExprView::Mul(factors) => {
            for factor in factors {
                estimate_nonzero_fact_walk(factor, depth + 1, steps)?;
            }
        }
        ExprView::Pow { base, exponent } if !exponent.is_zero() => {
            estimate_nonzero_fact_walk(base, depth + 1, steps)?;
        }
        ExprView::RationalPow { base, .. } => estimate_nonzero_fact_walk(base, depth + 1, steps)?,
        ExprView::Rational(_)
        | ExprView::Symbol(_)
        | ExprView::Add(_)
        | ExprView::Pow { .. }
        | ExprView::Function { .. } => {}
    }
    Ok(())
}

fn estimate_nonzero_query(
    expression: &Expr,
    depth: usize,
    steps: &mut usize,
) -> Result<(), GuardedCancellationResource> {
    check_reasoning_depth(depth)?;
    add_reasoning_step(steps)?;
    match expression.view() {
        ExprView::Mul(factors) => {
            for factor in factors {
                estimate_nonzero_query(factor, depth + 1, steps)?;
            }
        }
        ExprView::Pow { base, exponent } if !exponent.is_zero() => {
            estimate_nonzero_query(base, depth + 1, steps)?;
        }
        ExprView::RationalPow { base, .. } => estimate_nonzero_query(base, depth + 1, steps)?,
        ExprView::Rational(_)
        | ExprView::Symbol(_)
        | ExprView::Add(_)
        | ExprView::Pow { .. }
        | ExprView::Function { .. } => {}
    }
    Ok(())
}

fn add_reasoning_step(steps: &mut usize) -> Result<(), GuardedCancellationResource> {
    let estimated = steps.saturating_add(1);
    if estimated > MAX_DOMAIN_REASONING_STEPS {
        return Err(GuardedCancellationResource::Steps {
            limit: MAX_DOMAIN_REASONING_STEPS,
            estimated,
        });
    }
    *steps = estimated;
    Ok(())
}

fn check_reasoning_depth(depth: usize) -> Result<(), GuardedCancellationResource> {
    if depth > MAX_DOMAIN_REASONING_DEPTH {
        return Err(GuardedCancellationResource::Depth {
            limit: MAX_DOMAIN_REASONING_DEPTH,
            actual: depth,
        });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{MAX_DOMAIN_REASONING_DEPTH, check_reasoning_depth};
    use crate::math::{
        GuardedCancellationError, GuardedCancellationResource, GuardedCancellationRuleId,
        MAX_DOMAIN_REASONING_CONDITIONS, MAX_DOMAIN_REASONING_STEPS,
        REAL_POSITIVE_DOMAIN_PREDICATE, certify_guarded_cancellation, differentiate,
        verify_guarded_cancellation_certificate,
    };
    use crate::transform::{
        CheckedEvidence, TransformError, TransformLimits, rational_cancellation_with_limits,
    };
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

    #[test]
    fn cancellation_proves_retained_guard_and_runs_through_existing_math_caller() {
        let (x, source) = source_fraction();
        let assumption = positive_x(&x);
        let limits = TransformLimits::default();
        let existing = rational_cancellation_with_limits(&source, limits)
            .expect("existing exact checker accepts the guarded identity");
        let certificate =
            certify_guarded_cancellation(&source, std::slice::from_ref(&assumption), limits)
                .expect("real positivity proves the retained x != 0 obligation");
        let nonzero_x = DomainCondition::NonZero(x.clone());
        let expected =
            Expr::add([x.clone(), Expr::integer(1)]).with_domain_condition(nonzero_x.clone());
        assert_eq!(certificate.source(), &source);
        assert_eq!(certificate.result(), &expected);
        assert_eq!(existing.target(), certificate.result());
        assert_eq!(certificate.assumptions(), &[assumption]);
        assert!(certificate.required_conditions().contains(&nonzero_x));
        assert!(
            certificate
                .result()
                .domain_conditions()
                .contains(&nonzero_x)
        );
        assert_eq!(
            certificate.rule_ids(),
            &[GuardedCancellationRuleId::CancelRationalFactorsUnderProvedConditions]
        );
        let CheckedEvidence::RationalPolynomialIdentity(proof) = certificate.evidence() else {
            panic!("cancellation uses exact cross-product evidence");
        };
        assert_eq!(proof.source_cross_product(), proof.target_cross_product());
        verify_guarded_cancellation_certificate(&certificate, limits)
            .expect("independent certificate verification");

        let derivative = differentiate(certificate.result(), &Symbol::new("x"))
            .expect("differentiate certified result");
        assert_eq!(
            derivative,
            Expr::integer(1).with_domain_condition(nonzero_x)
        );
    }

    #[test]
    fn unknown_nonzero_guard_is_rejected_and_source_domain_is_retained() {
        let (x, source) = source_fraction();
        let nonzero_x = DomainCondition::NonZero(x);
        assert!(source.domain_conditions().contains(&nonzero_x));
        assert!(matches!(
            certify_guarded_cancellation(&source, &[], TransformLimits::default()),
            Err(GuardedCancellationError::UnprovenCondition { condition })
                if condition == nonzero_x
        ));
    }

    #[test]
    fn verifier_rejects_tampered_evidence_and_non_cancellations_are_declined() {
        let (x, source) = source_fraction();
        let assumptions = [positive_x(&x)];
        let limits = TransformLimits::default();
        let mut certificate = certify_guarded_cancellation(&source, &assumptions, limits)
            .expect("certified cancellation");
        certificate.evidence = CheckedEvidence::Composition {
            first: Box::new(certificate.evidence.clone()),
            second: Box::new(certificate.evidence.clone()),
        };
        assert!(matches!(
            verify_guarded_cancellation_certificate(&certificate, limits),
            Err(GuardedCancellationError::EvidenceMismatch)
        ));

        let mut invalid_identity = certify_guarded_cancellation(&source, &assumptions, limits)
            .expect("certified cancellation");
        invalid_identity.result =
            Expr::integer(0).with_domain_condition(DomainCondition::NonZero(x.clone()));
        assert!(matches!(
            verify_guarded_cancellation_certificate(&invalid_identity, limits),
            Err(GuardedCancellationError::Transformation(
                TransformError::UnprovedIdentity { .. }
            ))
        ));

        let unchanged = Expr::add([Expr::symbol("x"), Expr::integer(1)]);
        assert!(matches!(
            certify_guarded_cancellation(&unchanged, &[], limits),
            Err(GuardedCancellationError::NoCancellation)
        ));
    }

    #[test]
    fn unsupported_and_resource_limited_inputs_are_typed_rejections() {
        let x = Expr::symbol("x");
        assert!(matches!(
            certify_guarded_cancellation(
                &Expr::apply("opaque", [x]),
                &[],
                TransformLimits::default(),
            ),
            Err(GuardedCancellationError::Transformation(_))
        ));

        let (_, source) = source_fraction();
        let limits = TransformLimits {
            max_expression_nodes: 0,
            ..TransformLimits::default()
        };
        assert!(matches!(
            certify_guarded_cancellation(
                &source,
                &[DomainCondition::NonZero(Expr::symbol("x"))],
                limits
            ),
            Err(GuardedCancellationError::Transformation(
                TransformError::ResourceLimited(_)
            ))
        ));
    }

    #[test]
    fn domain_reasoning_condition_and_step_budgets_are_typed_resources() {
        let (_, source) = source_fraction();
        let limits = TransformLimits::default();
        let too_many_assumptions = (0..=MAX_DOMAIN_REASONING_CONDITIONS)
            .map(|index| DomainCondition::NonZero(Expr::symbol(format!("a{index}"))))
            .collect::<Vec<_>>();
        assert!(matches!(
            certify_guarded_cancellation(&source, &too_many_assumptions, limits),
            Err(GuardedCancellationError::ResourceLimited(
                GuardedCancellationResource::Conditions { limit, actual }
            )) if limit == MAX_DOMAIN_REASONING_CONDITIONS
                && actual == MAX_DOMAIN_REASONING_CONDITIONS + 1
        ));

        let x = Expr::symbol("x");
        let factors = std::iter::once(x)
            .chain((0..520).map(|index| Expr::symbol(format!("y{index}"))))
            .collect::<Vec<_>>();
        let large_product = Expr::mul(factors);
        let large_assumption = DomainCondition::NonZero(large_product);
        assert!(matches!(
            certify_guarded_cancellation(&source, &[large_assumption], limits),
            Err(GuardedCancellationError::ResourceLimited(
                GuardedCancellationResource::Steps { limit, estimated }
            )) if limit == MAX_DOMAIN_REASONING_STEPS && estimated > limit
        ));
    }

    #[test]
    fn domain_reasoning_depth_budget_is_a_typed_resource() {
        assert!(matches!(
            check_reasoning_depth(MAX_DOMAIN_REASONING_DEPTH + 1),
            Err(GuardedCancellationResource::Depth { limit, actual })
                if limit == MAX_DOMAIN_REASONING_DEPTH && actual == limit + 1
        ));
    }
}
