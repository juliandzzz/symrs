#![allow(clippy::mutable_key_type)] // Expr's OnceLock is a derived hash cache.

//! Bounded, independently checked native integration reductions.
//!
//! Strategies only propose ReductionCandidate values. The checker verifies
//! their differential identity in a conservative polynomial normal form over
//! exact rational functions and structurally identical real logarithm atoms.
//! Candidates which need identities outside that class are rejected as
//! unsupported rather than inferred from numerical samples.

use std::collections::BTreeSet;

use num_rational::BigRational;
use num_traits::Zero;
use thiserror::Error;

use crate::math::{
    IntegrationError, REAL_POSITIVE_DOMAIN_PREDICATE, RationalIntegrationLimits, differentiate,
};
use crate::{DomainCondition, Expr, RationalFunction, Symbol};

mod conditions;
mod execute;
mod normalizer;
mod strategy;
mod validation;

use self::conditions::{
    collect_expression_conditions, condition_arguments, condition_is_declared, condition_is_proved,
    normalize_conditions,
};
use self::execute::execute_checked;
use self::normalizer::{RadicalContext, normalize_expression};
use self::strategy::select_strategy;
use self::validation::{
    estimate_differentiation_work, map_differentiation_error, validate_expression_size,
};

/// Resource that stopped a native reduction check or recursive execution.
#[derive(Clone, Copy, Debug, Eq, Error, PartialEq)]
pub enum IntegrationReductionResource {
    /// A checker or recursive-dispatch work counter was exhausted.
    #[error("work")]
    Work,
    /// An expression exceeded the configured number of distinct nodes.
    #[error("expression nodes")]
    ExpressionNodes,
    /// An expression exceeded the configured tree depth.
    #[error("expression depth")]
    ExpressionDepth,
    /// A sparse logarithm polynomial exceeded its term limit.
    #[error("logarithm-polynomial terms")]
    LogarithmPolynomialTerms,
    /// An integer exponent exceeded the configured bound.
    #[error("integer power")]
    IntegerPower,
    /// A reduction contained too many residual integrals.
    #[error("residual count")]
    ResidualCount,
    /// Recursive reduction exceeded the configured depth.
    #[error("recursion depth")]
    RecursionDepth,
    /// A rational-function coefficient exceeded its sparse-term limit.
    #[error("rational-function terms")]
    RationalFunctionTerms,
}

/// Bounds for differential checking and residual composition.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct IntegrationReductionLimits {
    /// Maximum nested native integration depth.
    pub max_recursion_depth: usize,
    /// Checker work cap.
    pub max_work: usize,
    /// Maximum distinct nodes in any checked expression.
    pub max_expression_nodes: usize,
    /// Maximum expression tree depth accepted by the checker.
    pub max_expression_depth: usize,
    /// Maximum terms in a sparse polynomial over logarithm atoms.
    pub max_logarithm_polynomial_terms: usize,
    /// Maximum terms in either polynomial of a rational-function coefficient.
    pub max_rational_function_terms: usize,
    /// Maximum absolute integer exponent normalized by the checker.
    pub max_integer_power: u32,
    /// Maximum finite residual list in one candidate.
    pub max_residuals: usize,
    /// Limits forwarded to the existing specialized rational integrator.
    pub rational_integration: RationalIntegrationLimits,
}

impl IntegrationReductionLimits {
    #[must_use]
    pub const fn unbounded() -> Self {
        Self {
            max_recursion_depth: usize::MAX,
            max_work: usize::MAX,
            max_expression_nodes: usize::MAX,
            max_expression_depth: usize::MAX,
            max_logarithm_polynomial_terms: usize::MAX,
            max_rational_function_terms: usize::MAX,
            max_integer_power: u32::MAX,
            max_residuals: usize::MAX,
            rational_integration: RationalIntegrationLimits::unbounded(),
        }
    }

    #[must_use]
    pub const fn with_max_recursion_depth(mut self, value: usize) -> Self {
        self.max_recursion_depth = value;
        self
    }

    #[must_use]
    pub const fn with_max_work(mut self, value: usize) -> Self {
        self.max_work = value;
        self
    }

    #[must_use]
    pub const fn with_max_expression_nodes(mut self, value: usize) -> Self {
        self.max_expression_nodes = value;
        self
    }

    #[must_use]
    pub const fn with_max_expression_depth(mut self, value: usize) -> Self {
        self.max_expression_depth = value;
        self
    }

    #[must_use]
    pub const fn with_max_logarithm_polynomial_terms(mut self, value: usize) -> Self {
        self.max_logarithm_polynomial_terms = value;
        self
    }

    #[must_use]
    pub const fn with_max_rational_function_terms(mut self, value: usize) -> Self {
        self.max_rational_function_terms = value;
        self
    }

    #[must_use]
    pub const fn with_max_integer_power(mut self, value: u32) -> Self {
        self.max_integer_power = value;
        self
    }

    #[must_use]
    pub const fn with_max_residuals(mut self, value: usize) -> Self {
        self.max_residuals = value;
        self
    }

    #[must_use]
    pub const fn with_rational_integration(mut self, value: RationalIntegrationLimits) -> Self {
        self.rational_integration = value;
        self
    }
}

impl Default for IntegrationReductionLimits {
    fn default() -> Self {
        Self::unbounded()
    }
}

/// One constant-coefficient residual integral in a reduction candidate.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ResidualIntegral {
    coefficient: BigRational,
    integrand: Expr,
}

impl ResidualIntegral {
    /// Creates a residual with an exact rational constant coefficient.
    pub fn new(coefficient: BigRational, integrand: Expr) -> Self {
        Self {
            coefficient,
            integrand,
        }
    }

    /// Exact constant multiplying this residual integral.
    pub fn coefficient(&self) -> &BigRational {
        &self.coefficient
    }

    /// Residual integrand.
    pub fn integrand(&self) -> &Expr {
        &self.integrand
    }
}

/// An untrusted proposed differential reduction.
///
/// The declared conditions are a conjunction defining where the identity is
/// claimed. The checker requires them to cover every source, contribution,
/// residual, and differentiation definedness requirement it cannot prove.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ReductionCandidate {
    explicit_contribution: Expr,
    residuals: Vec<ResidualIntegral>,
    required_conditions: Vec<DomainCondition>,
}

impl ReductionCandidate {
    /// Creates an untrusted candidate. No evidence is implied by construction.
    pub fn new(
        explicit_contribution: Expr,
        residuals: Vec<ResidualIntegral>,
        required_conditions: Vec<DomainCondition>,
    ) -> Self {
        Self {
            explicit_contribution,
            residuals,
            required_conditions,
        }
    }

    /// Proposed explicit antiderivative contribution.
    pub fn explicit_contribution(&self) -> &Expr {
        &self.explicit_contribution
    }

    /// Proposed finite list of residual integrals.
    pub fn residuals(&self) -> &[ResidualIntegral] {
        &self.residuals
    }

    /// Declared conditions for the proposed identity.
    pub fn required_conditions(&self) -> &[DomainCondition] {
        &self.required_conditions
    }
}

/// Why an untrusted reduction could not be certified.
#[derive(Clone, Debug, Error, Eq, PartialEq)]
pub enum ReductionCheckError {
    #[error(transparent)]
    Cancelled(#[from] symrs_core::Cancelled),
    /// The normalized differential identity is not zero.
    #[error("candidate differential identity is invalid")]
    InvalidIdentity,
    /// A required source or logarithm domain condition was not declared.
    #[error("candidate omits required domain condition {0:?}")]
    MissingDomainCondition(DomainCondition),
    /// The expression uses an identity outside the conservative supported class.
    #[error("candidate uses an unsupported differential identity")]
    UnsupportedVerification,
    /// A finite expression, work, or coefficient bound was reached.
    #[error("reduction verification exhausted {0}")]
    ResourceExhausted(IntegrationReductionResource),
}

impl From<symrs_core::BudgetExceeded> for ReductionCheckError {
    fn from(error: symrs_core::BudgetExceeded) -> Self {
        error.into_error(|_| Self::ResourceExhausted(IntegrationReductionResource::Work))
    }
}

/// Opaque evidence that the conservative differential identity check succeeded.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ReductionEvidence {
    normal_form_terms: usize,
    checked_residuals: usize,
    work_used: usize,
}

impl ReductionEvidence {
    /// Number of nonzero terms in the checked identity normal form (zero on success).
    pub fn normal_form_terms(&self) -> usize {
        self.normal_form_terms
    }

    /// Number of residual terms included in the identity.
    pub fn checked_residuals(&self) -> usize {
        self.checked_residuals
    }

    /// Checker work units consumed to establish this identity.
    pub fn work_used(&self) -> usize {
        self.work_used
    }
}

/// A reduction that only the independent checker can construct.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CheckedReduction {
    source: Expr,
    explicit_contribution: Expr,
    residuals: Vec<ResidualIntegral>,
    validity_conditions: Vec<DomainCondition>,
    evidence: ReductionEvidence,
}

impl CheckedReduction {
    /// Integrand represented by this checked reduction.
    pub fn source(&self) -> &Expr {
        &self.source
    }
    /// Independently checked explicit antiderivative contribution.
    pub fn explicit_contribution(&self) -> &Expr {
        &self.explicit_contribution
    }
    /// Residuals that still require integration.
    pub fn residuals(&self) -> &[ResidualIntegral] {
        &self.residuals
    }
    /// Conjunction of conditions on which the checked identity is valid.
    pub fn validity_conditions(&self) -> &[DomainCondition] {
        &self.validity_conditions
    }
    /// Evidence produced by the exact symbolic checker.
    pub fn evidence(&self) -> &ReductionEvidence {
        &self.evidence
    }
}

/// Independently checks source = D(A) + sum(c_i * g_i) on the declared domain.
pub fn check_reduction(
    source: &Expr,
    candidate: ReductionCandidate,
    variable: &Symbol,
) -> Result<CheckedReduction, ReductionCheckError> {
    check_reduction_with_limits(
        source,
        candidate,
        variable,
        IntegrationReductionLimits::default(),
    )
}

/// Limit-aware version of check_reduction.
pub fn check_reduction_with_limits(
    source: &Expr,
    candidate: ReductionCandidate,
    variable: &Symbol,
    limits: IntegrationReductionLimits,
) -> Result<CheckedReduction, ReductionCheckError> {
    if candidate.residuals.len() > limits.max_residuals {
        return Err(ReductionCheckError::ResourceExhausted(
            IntegrationReductionResource::ResidualCount,
        ));
    }

    let mut checked_expressions = vec![source.clone(), candidate.explicit_contribution.clone()];
    checked_expressions.extend(
        candidate
            .residuals
            .iter()
            .map(|residual| residual.integrand.clone()),
    );
    checked_expressions.extend(condition_arguments(&candidate.required_conditions));
    for expression in &checked_expressions {
        validate_expression_size(expression, limits)?;
    }

    let mut budget = symrs_core::WorkGuard::with_limit(Some(limits.max_work));
    budget.charge(estimate_differentiation_work(
        &candidate.explicit_contribution,
        limits,
    )?)?;
    let derivative = differentiate(&candidate.explicit_contribution, variable)
        .map_err(map_differentiation_error)?;
    validate_expression_size(&derivative, limits)?;

    let mut required = BTreeSet::new();
    for expression in [source, &candidate.explicit_contribution, &derivative] {
        required.extend(collect_expression_conditions(expression, limits)?);
    }
    for residual in &candidate.residuals {
        required.extend(collect_expression_conditions(&residual.integrand, limits)?);
    }

    let mut radical_context = RadicalContext::from_expressions(&checked_expressions, &derivative);
    for expression in condition_arguments(&candidate.required_conditions) {
        required.extend(collect_expression_conditions(&expression, limits)?);
    }

    let validity_conditions = normalize_conditions(candidate.required_conditions, variable);
    let mut missing = required
        .into_iter()
        .filter(|condition| {
            !condition_is_proved(condition, variable)
                && !condition_is_declared(condition, &validity_conditions)
        })
        .collect::<Vec<_>>();
    missing.sort_by_key(|condition| match condition {
        DomainCondition::Predicate { name, .. }
            if name.as_ref() == REAL_POSITIVE_DOMAIN_PREDICATE =>
        {
            0
        }
        DomainCondition::NonZero(_) => 1,
        _ => 2,
    });
    if let Some(condition) = missing.into_iter().next() {
        return Err(ReductionCheckError::MissingDomainCondition(condition));
    }

    let mut difference =
        normalize_expression(source, 0, limits, &mut budget, &mut radical_context)?;
    difference = difference.subtract(
        &normalize_expression(&derivative, 0, limits, &mut budget, &mut radical_context)?,
        limits,
        &mut budget,
    )?;
    for residual in &candidate.residuals {
        let residual_form = normalize_expression(
            &residual.integrand,
            0,
            limits,
            &mut budget,
            &mut radical_context,
        )?;
        let scaled = residual_form.scale(
            &RationalFunction::from_rational(residual.coefficient.clone()),
            limits,
            &mut budget,
        )?;
        difference = difference.subtract(&scaled, limits, &mut budget)?;
    }
    if !difference.is_zero_over_radicals(&radical_context, limits, &mut budget)? {
        return Err(ReductionCheckError::InvalidIdentity);
    }
    let checked_residuals = candidate.residuals.len();
    let work_used = budget.used();
    Ok(CheckedReduction {
        source: source.clone(),
        explicit_contribution: candidate.explicit_contribution,
        residuals: candidate.residuals,
        validity_conditions,
        evidence: ReductionEvidence {
            normal_form_terms: 0,
            checked_residuals,
            work_used,
        },
    })
}

/// An exact final antiderivative produced only after all checked residuals resolve.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CertifiedAntiderivative {
    expression: Expr,
    validity_conditions: Vec<DomainCondition>,
    evidence: ReductionEvidence,
}

impl CertifiedAntiderivative {
    /// Guarded expression for the completed antiderivative.
    pub fn expression(&self) -> &Expr {
        &self.expression
    }

    /// Extracts the guarded antiderivative expression.
    pub fn into_expression(self) -> Expr {
        self.expression
    }
    /// Conjunction of domain conditions on the final derivative identity.
    pub fn validity_conditions(&self) -> &[DomainCondition] {
        &self.validity_conditions
    }
    /// Independent symbolic evidence for the final derivative identity.
    pub fn evidence(&self) -> &ReductionEvidence {
        &self.evidence
    }
}

/// Integration strategy labels used in the native execution trace.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum NativeIntegrationStrategy {
    /// Recursive integration by parts for x * log(x)^n, for n=1 or 2.
    LogarithmicByParts,
    /// A recognized scalar multiple of u'/u.
    LogarithmicDerivative,
    /// A checked identity followed by the specialized rational backend.
    RationalBackendResidual,
    /// Decomposes a finite sum into independently checked residual integrals.
    AdditiveDecomposition,
    /// Partially reduces M08's certificate for a factored logarithmic ratio,
    /// then resolves and composes its remaining logarithmic-derivative residual.
    ///
    /// Coverage is limited to c * (P'/P - Q'/Q), where P and Q are exactly two
    /// distinct nonlinear irreducible univariate factors of multiplicity one
    /// and c is a nonzero rational. Repeated or rational-linear factors,
    /// three-or-more-factor cases, and non-log-ratio residual shapes are
    /// unsupported. It uses log_abs, so no positive-domain premise is needed
    /// or inferred for the ratio, and automatic Rubi dispatch is unchanged.
    /// The split uses an arbitrary target addend as its explicit contribution:
    /// canonical `Expr::add` order does not encode a semantic `P`/`Q` role. Either
    /// addend leaves a logarithmic-derivative residual recognized by the native
    /// strategy, so the split is order-independent and consumers must not
    /// identify factor roles by child position. See audit record
    /// `transform.factored-log-ratio-term-order`.
    /// The candidate carries every condition on M08's complete target through
    /// composition; residual replacement drops none, though the independent
    /// checker may discharge conditions it proves redundant.
    FactoredLogRatioResidual,
}

/// Method used to resolve one residual integral.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ResidualResolutionMethod {
    /// The exact specialized rational integration backend.
    RationalBackend,
    /// A lower-depth native reduction, independently checked and composed.
    RecursiveNativeReduction,
}

/// Why bounded native integration did not complete.
#[derive(Clone, Debug, Error, Eq, PartialEq)]
pub enum NativeIntegrationFailure {
    /// No supported mathematical strategy applies to the integrand.
    #[error("no supported native integration strategy applies")]
    UnsupportedStrategy,
    /// A proposed or composed reduction failed independent checking.
    #[error(transparent)]
    ReductionCheck(#[from] ReductionCheckError),
    /// The rational backend rejected or exhausted its specialized algorithm.
    #[error(transparent)]
    RationalIntegration(#[from] IntegrationError),
    /// A residual could not be dispatched to a supported backend or strategy.
    #[error("residual integral is not resolved")]
    UnresolvedResidual,
    /// An active integrand reappeared during recursive reduction.
    #[error("native integration detected a residual cycle")]
    CycleDetected,
    /// The recursive strategy depth exceeded its configured bound.
    #[error("native integration exhausted its recursion-depth limit")]
    RecursionDepthExceeded,
    /// A partially resolved reduction cannot be reported as an antiderivative.
    #[error("reduction still contains unresolved residuals")]
    IncompleteReduction,
}

/// Ordered steps showing strategy choice, independent checking, composition, and completion.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum NativeIntegrationTrace {
    /// The mathematical strategy selected a candidate family.
    StrategySelected {
        strategy: NativeIntegrationStrategy,
        integrand: Expr,
    },
    /// The full generated differential identity before checking.
    CandidateGenerated {
        integrand: Expr,
        candidate: ReductionCandidate,
    },
    /// Independent checker result for the proposed identity.
    ReductionChecked {
        accepted: bool,
        failure: Option<ReductionCheckError>,
    },
    /// A residual was delegated to a backend or recursively reduced.
    ResidualResolved {
        integrand: Expr,
        method: ResidualResolutionMethod,
    },
    /// A checked child certificate was composed and the parent rechecked.
    ReductionsComposed {
        explicit_contribution: Expr,
        remaining_residuals: usize,
    },
    /// Exact final derivative verification result.
    FinalDerivativeVerified {
        accepted: bool,
        failure: Option<NativeIntegrationFailure>,
    },
}

/// Result of native integration together with its auditable reduction trace.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct NativeIntegrationExecution {
    outcome: Result<CertifiedAntiderivative, NativeIntegrationFailure>,
    trace: Vec<NativeIntegrationTrace>,
}

impl NativeIntegrationExecution {
    /// Final exact result, or a typed explanation why execution did not complete.
    pub fn outcome(&self) -> &Result<CertifiedAntiderivative, NativeIntegrationFailure> {
        &self.outcome
    }

    /// Extracts the final exact result, discarding the execution trace.
    pub fn into_outcome(self) -> Result<CertifiedAntiderivative, NativeIntegrationFailure> {
        self.outcome
    }
    /// Ordered candidates, checker decisions, backend steps, and final verification.
    pub fn trace(&self) -> &[NativeIntegrationTrace] {
        &self.trace
    }
}

/// Integrates using bounded native reductions and the exact rational backend with default limits.
pub fn integrate_native(integrand: &Expr, variable: &Symbol) -> NativeIntegrationExecution {
    integrate_native_with_limits(integrand, variable, IntegrationReductionLimits::default())
}

/// Runs independently checked native reductions with caller-supplied limits.
pub fn integrate_native_with_limits(
    integrand: &Expr,
    variable: &Symbol,
    limits: IntegrationReductionLimits,
) -> NativeIntegrationExecution {
    let mut trace = Vec::new();
    if let Err(error) = validate_expression_size(integrand, limits) {
        let failure = NativeIntegrationFailure::ReductionCheck(error);
        trace.push(NativeIntegrationTrace::FinalDerivativeVerified {
            accepted: false,
            failure: Some(failure.clone()),
        });
        return NativeIntegrationExecution {
            outcome: Err(failure),
            trace,
        };
    }
    let selection = match select_strategy(integrand, variable, limits, true) {
        Ok(selection) => selection,
        Err(failure) => {
            trace.push(NativeIntegrationTrace::FinalDerivativeVerified {
                accepted: false,
                failure: Some(failure.clone()),
            });
            return NativeIntegrationExecution {
                outcome: Err(failure),
                trace,
            };
        }
    };
    let Some((strategy, candidate)) = selection else {
        trace.push(NativeIntegrationTrace::FinalDerivativeVerified {
            accepted: false,
            failure: Some(NativeIntegrationFailure::UnsupportedStrategy),
        });
        return NativeIntegrationExecution {
            outcome: Err(NativeIntegrationFailure::UnsupportedStrategy),
            trace,
        };
    };
    trace.push(NativeIntegrationTrace::StrategySelected {
        strategy,
        integrand: integrand.clone(),
    });
    trace.push(NativeIntegrationTrace::CandidateGenerated {
        integrand: integrand.clone(),
        candidate: candidate.clone(),
    });
    let checked = match check_reduction_with_limits(integrand, candidate, variable, limits) {
        Ok(checked) => {
            trace.push(NativeIntegrationTrace::ReductionChecked {
                accepted: true,
                failure: None,
            });
            checked
        }
        Err(error) => {
            trace.push(NativeIntegrationTrace::ReductionChecked {
                accepted: false,
                failure: Some(error.clone()),
            });
            trace.push(NativeIntegrationTrace::FinalDerivativeVerified {
                accepted: false,
                failure: Some(NativeIntegrationFailure::ReductionCheck(error.clone())),
            });
            return NativeIntegrationExecution {
                outcome: Err(NativeIntegrationFailure::ReductionCheck(error)),
                trace,
            };
        }
    };
    execute_checked(integrand, checked, variable, limits, trace)
}

/// Resolves residuals in an already checked reduction, then independently certifies completion.
pub fn resolve_checked_reduction(
    checked: CheckedReduction,
    variable: &Symbol,
    limits: IntegrationReductionLimits,
) -> NativeIntegrationExecution {
    let source = checked.source.clone();
    execute_checked(&source, checked, variable, limits, Vec::new())
}

/// Replaces one checked residual with another checked reduction and rechecks the composition.
pub fn replace_residual_with_reduction(
    parent: &CheckedReduction,
    residual_index: usize,
    child: &CheckedReduction,
    variable: &Symbol,
    limits: IntegrationReductionLimits,
) -> Result<CheckedReduction, ReductionCheckError> {
    let residual = parent
        .residuals
        .get(residual_index)
        .ok_or(ReductionCheckError::InvalidIdentity)?;
    if residual.integrand != child.source {
        return Err(ReductionCheckError::InvalidIdentity);
    }
    let mut residuals =
        Vec::with_capacity(parent.residuals.len().saturating_sub(1) + child.residuals.len());
    residuals.extend(
        parent
            .residuals
            .iter()
            .enumerate()
            .filter(|(index, _)| *index != residual_index)
            .map(|(_, residual)| residual.clone()),
    );
    if !residual.coefficient.is_zero() {
        residuals.extend(child.residuals.iter().map(|child_residual| {
            ResidualIntegral::new(
                &residual.coefficient * &child_residual.coefficient,
                child_residual.integrand.clone(),
            )
        }));
    }
    if residuals.len() > limits.max_residuals {
        return Err(ReductionCheckError::ResourceExhausted(
            IntegrationReductionResource::ResidualCount,
        ));
    }
    let explicit_contribution = if residual.coefficient.is_zero() {
        parent.explicit_contribution.clone()
    } else {
        Expr::add([
            parent.explicit_contribution.clone(),
            Expr::mul([
                Expr::from_rational(residual.coefficient.clone())
                    .expect("BigRational has a nonzero denominator"),
                child.explicit_contribution.clone(),
            ]),
        ])
    };
    let mut conditions = parent.validity_conditions.clone();
    if !residual.coefficient.is_zero() {
        conditions.extend(child.validity_conditions.iter().cloned());
    }
    check_reduction_with_limits(
        &parent.source,
        ReductionCandidate::new(explicit_contribution, residuals, conditions),
        variable,
        limits,
    )
}

#[cfg(test)]
mod tests {
    use super::execute::{ResolverContext, resolve_inner};
    use super::*;
    use num_traits::One;
    use std::collections::HashSet;

    #[test]
    fn genuine_recursive_reentry_remains_typed_as_cycle() {
        let variable = Symbol::new("x");
        let source = Expr::apply("unhandled", [Expr::symbol("x")]);
        let limits = IntegrationReductionLimits::default();
        let checked = CheckedReduction {
            source: source.clone(),
            explicit_contribution: Expr::integer(0),
            residuals: vec![ResidualIntegral::new(BigRational::one(), source.clone())],
            validity_conditions: Vec::new(),
            evidence: ReductionEvidence {
                normal_form_terms: 0,
                checked_residuals: 1,
                work_used: 0,
            },
        };
        let mut trace = Vec::new();
        let mut context = ResolverContext {
            variable: &variable,
            limits,
            work: symrs_core::WorkGuard::with_limit(Some(limits.max_work)),
            active_integrands: HashSet::from([source]),
            trace: &mut trace,
        };

        assert!(matches!(
            resolve_inner(checked, 1, &mut context),
            Err(NativeIntegrationFailure::CycleDetected)
        ));
    }
}
