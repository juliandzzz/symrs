#![allow(clippy::mutable_key_type)] // Expr equality and ordering ignore its derived hash cache.

//! Scalar PDE solution metadata and exact constant-coefficient transport.

use num_rational::BigRational;
use num_traits::Zero;
use std::collections::HashMap;
use thiserror::Error;

use crate::math::differentiate;
use crate::traversal::substitute;
use crate::{Expr, ExprError, ExprView, Symbol};

use super::analysis::{
    MAX_PDE_EXPRESSION_NODES, MAX_PDE_RATIONAL_BITS, PdeAnalysisError, normal_form,
};

/// A first-order scalar PDE represented as a*u_x + b*u_t + r(x,t,u) = 0.
///
/// The dependent symbol is a scalar placeholder for u(x,t) inside remainder.
/// No partial-derivative node is added to the scalar expression core.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct FirstOrderPde {
    spatial_variable: Symbol,
    temporal_variable: Symbol,
    dependent_variable: Symbol,
    spatial_derivative_coefficient: Expr,
    temporal_derivative_coefficient: Expr,
    remainder: Expr,
}

impl FirstOrderPde {
    /// Creates the equation a*u_x + b*u_t + remainder = 0.
    pub fn new(
        spatial_variable: Symbol,
        temporal_variable: Symbol,
        dependent_variable: Symbol,
        spatial_derivative_coefficient: Expr,
        temporal_derivative_coefficient: Expr,
        remainder: Expr,
    ) -> Self {
        Self {
            spatial_variable,
            temporal_variable,
            dependent_variable,
            spatial_derivative_coefficient,
            temporal_derivative_coefficient,
            remainder,
        }
    }

    /// Returns the spatial independent variable.
    pub fn spatial_variable(&self) -> &Symbol {
        &self.spatial_variable
    }

    /// Returns the temporal independent variable.
    pub fn temporal_variable(&self) -> &Symbol {
        &self.temporal_variable
    }

    /// Returns the dependent-variable placeholder.
    pub fn dependent_variable(&self) -> &Symbol {
        &self.dependent_variable
    }

    pub(super) fn quasilinear_coefficients(&self) -> [&Expr; 3] {
        [
            &self.spatial_derivative_coefficient,
            &self.temporal_derivative_coefficient,
            &self.remainder,
        ]
    }
}

/// Initial profile recorded on the time-zero line.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PdeInitialCondition {
    time: Expr,
    profile: Expr,
    velocity: Option<Expr>,
}

impl PdeInitialCondition {
    /// Returns the exact initial time, which is zero in this slice.
    pub fn time(&self) -> &Expr {
        &self.time
    }

    /// Returns the exact profile u(x, 0).
    pub fn profile(&self) -> &Expr {
        &self.profile
    }

    /// Returns the checked time derivative at zero, when required by the PDE.
    pub fn velocity(&self) -> Option<&Expr> {
        self.velocity.as_ref()
    }
}

/// A candidate solution with verified PDE residual and initial profile.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PdeSolution {
    expression: Expr,
    verification_residual: Expr,
    initial_condition: PdeInitialCondition,
}

impl PdeSolution {
    /// Returns the explicit expression for u(x,t).
    pub fn expression(&self) -> &Expr {
        &self.expression
    }

    /// Returns the exact PDE residual on the constructed solution.
    pub fn verification_residual(&self) -> &Expr {
        &self.verification_residual
    }

    /// Returns the initial profile checked by the solver.
    pub fn initial_condition(&self) -> &PdeInitialCondition {
        &self.initial_condition
    }

    /// Returns domain restrictions retained on the candidate expression.
    pub fn domain_conditions(&self) -> &[crate::DomainCondition] {
        self.expression.domain_conditions()
    }

    pub(super) fn verified_initial_value(
        expression: Expr,
        verification_residual: Expr,
        profile: Expr,
        velocity: Option<Expr>,
    ) -> Self {
        debug_assert!(is_zero(&verification_residual));
        Self {
            expression,
            verification_residual,
            initial_condition: PdeInitialCondition {
                time: Expr::integer(0),
                profile,
                velocity,
            },
        }
    }
}

/// Exact solver result with typed unsupported and resource-limit outcomes.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum PdeSolveOutcome {
    /// A solution passed both the residual and initial-profile checks.
    Solved(PdeSolution),
    /// The equation or profile is outside the supported mathematical class.
    Unsupported(PdeUnsupported),
    /// A documented expression or coefficient bound was reached.
    ResourceLimit(PdeResourceLimit),
}

/// Typed reasons a PDE is outside the documented solver class.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PdeUnsupported {
    /// The dependent variable occurs nonlinearly in the represented PDE.
    NonlinearEquation,
    /// A source-domain guard on an equation coefficient is not modeled here.
    SourceDomainConditions,
    /// The derivative or coefficient pattern is not constant-coefficient transport.
    UnsupportedCoefficientPattern,
    /// The lower-order part includes forcing independent of u.
    NonzeroForcing,
}

/// Deterministic resource limits used by the PDE solver.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PdeResourceLimit {
    /// Total input DAG nodes exceed MAX_PDE_EXPRESSION_NODES.
    ExpressionNodes { observed: usize, maximum: usize },
    /// An exact rational parameter exceeds MAX_PDE_RATIONAL_BITS.
    RationalBits { maximum: u64 },
}

/// Invalid symbols, initial data, or failed exact verification.
#[derive(Clone, Debug, Error, Eq, PartialEq)]
pub enum PdeError {
    /// Spatial, temporal, and dependent variable symbols must be distinct.
    #[error("spatial, temporal, and dependent variables must be distinct")]
    InvalidVariables,
    /// A candidate contains the dependent variable as a free symbol.
    #[error("candidate contains dependent variable symbol {0}")]
    DependentVariableInCandidate(String),
    /// Initial amplitude and spatial rate must be exact unguarded rationals.
    #[error("initial amplitude and spatial rate must be exact unguarded rationals")]
    InvalidInitialData,
    /// The generated candidate failed exact PDE residual verification.
    #[error("constructed PDE solution failed exact residual verification")]
    VerificationFailed,
    /// The candidate did not reproduce its specified t=0 profile.
    #[error("constructed PDE solution failed exact initial-profile verification")]
    InitialConditionVerificationFailed,
    /// Verification exceeded the expression work bound.
    #[error("PDE residual verification exceeded its expression work bound")]
    VerificationResourceLimit,
    /// An expression constructor rejected a generated expression.
    #[error(transparent)]
    Expression(#[from] ExprError),
    /// The expression differentiator does not support a candidate expression.
    #[error(transparent)]
    Differentiation(#[from] crate::math::DifferentiationError),
    /// Exact normalization during candidate verification failed.
    #[error(transparent)]
    Analysis(#[from] PdeAnalysisError),
}

/// Solves constant-coefficient transport-reaction PDEs with an exponential profile.
///
/// The represented equation must be u_t + v*u_x + lambda*u = 0 with constant
/// (possibly symbolic) v and lambda. The supplied exact initial profile is A*exp(k*x)
/// at t=0, with rational A and k. The returned candidate is
/// A*exp(k*x - (v*k + lambda)*t). Both the PDE residual and the t=0 profile are
/// checked exactly before a Solved result is returned. Real exp is total, so
/// the supported equations have no singular points or added domain guards.
///
/// Nonlinear dependence on u returns Unsupported(NonlinearEquation). Other
/// coefficient patterns and nonzero forcing are also typed Unsupported. Input
/// DAGs and rational parameters are limited by MAX_PDE_EXPRESSION_NODES and
/// MAX_PDE_RATIONAL_BITS.
///
/// # Errors
/// Returns InvalidVariables when the three variable symbols are not distinct,
/// InvalidInitialData for non-rational or guarded profile parameters, or an
/// expression/differentiation error when candidate construction fails.
pub fn solve_exponential_transport_pde(
    pde: &FirstOrderPde,
    initial_amplitude: &Expr,
    spatial_rate: &Expr,
) -> Result<PdeSolveOutcome, PdeError> {
    validate_variables(pde)?;
    let input_nodes = pde
        .spatial_derivative_coefficient
        .node_count()
        .saturating_add(pde.temporal_derivative_coefficient.node_count())
        .saturating_add(pde.remainder.node_count())
        .saturating_add(initial_amplitude.node_count())
        .saturating_add(spatial_rate.node_count());
    if input_nodes > MAX_PDE_EXPRESSION_NODES {
        return Ok(PdeSolveOutcome::ResourceLimit(
            PdeResourceLimit::ExpressionNodes {
                observed: input_nodes,
                maximum: MAX_PDE_EXPRESSION_NODES,
            },
        ));
    }
    if !pde
        .spatial_derivative_coefficient
        .domain_conditions()
        .is_empty()
        || !pde
            .temporal_derivative_coefficient
            .domain_conditions()
            .is_empty()
        || !pde.remainder.domain_conditions().is_empty()
    {
        return Ok(PdeSolveOutcome::Unsupported(
            PdeUnsupported::SourceDomainConditions,
        ));
    }
    if contains_value_symbol(&pde.spatial_derivative_coefficient, &pde.dependent_variable)
        || contains_value_symbol(
            &pde.temporal_derivative_coefficient,
            &pde.dependent_variable,
        )
    {
        return Ok(PdeSolveOutcome::Unsupported(
            PdeUnsupported::NonlinearEquation,
        ));
    }
    let (linear, forcing) = match affine_coefficients(&pde.remainder, &pde.dependent_variable) {
        Ok(coefficients) => coefficients,
        Err(()) => {
            return Ok(PdeSolveOutcome::Unsupported(
                PdeUnsupported::NonlinearEquation,
            ));
        }
    };
    if !is_zero(&forcing) {
        return Ok(PdeSolveOutcome::Unsupported(PdeUnsupported::NonzeroForcing));
    }
    if pde.temporal_derivative_coefficient != Expr::integer(1) {
        return Ok(PdeSolveOutcome::Unsupported(
            PdeUnsupported::UnsupportedCoefficientPattern,
        ));
    }
    let velocity = &pde.spatial_derivative_coefficient;
    if [
        &pde.spatial_variable,
        &pde.temporal_variable,
        &pde.dependent_variable,
    ]
    .into_iter()
    .any(|coordinate| velocity.contains_symbol(coordinate) || linear.contains_symbol(coordinate))
    {
        return Ok(PdeSolveOutcome::Unsupported(
            PdeUnsupported::UnsupportedCoefficientPattern,
        ));
    }
    let amplitude = exact_rational(initial_amplitude).ok_or(PdeError::InvalidInitialData)?;
    let rate = exact_rational(spatial_rate).ok_or(PdeError::InvalidInitialData)?;
    if [
        velocity.as_rational(),
        linear.as_rational(),
        Some(&amplitude),
        Some(&rate),
    ]
    .into_iter()
    .flatten()
    .any(|value| rational_bits(value) > MAX_PDE_RATIONAL_BITS)
    {
        return Ok(PdeSolveOutcome::ResourceLimit(
            PdeResourceLimit::RationalBits {
                maximum: MAX_PDE_RATIONAL_BITS,
            },
        ));
    }

    let x = Expr::symbol(pde.spatial_variable.name());
    let t = Expr::symbol(pde.temporal_variable.name());
    let amplitude_expr = Expr::from_normalized_rational(amplitude.clone());
    let rate_expr = Expr::from_normalized_rational(rate.clone());
    let temporal_rate = Expr::add([Expr::mul([velocity.clone(), rate_expr.clone()]), linear]);
    let exponent = Expr::add([
        Expr::mul([rate_expr, x.clone()]),
        Expr::mul([Expr::integer(-1), temporal_rate, t.clone()]),
    ]);
    let expression = Expr::mul([amplitude_expr, Expr::apply("exp", [exponent])]);
    let residual = normal_form(verify_first_order_pde_solution(pde, &expression)?)?;
    if !is_zero(&residual) {
        return Err(PdeError::VerificationFailed);
    }

    let initial_profile = Expr::mul([
        Expr::from_normalized_rational(amplitude),
        Expr::apply(
            "exp",
            [Expr::mul([Expr::from_normalized_rational(rate), x])],
        ),
    ]);
    let initial_value = substitute(
        &expression,
        &HashMap::from([(Expr::symbol(pde.temporal_variable.name()), Expr::integer(0))]),
    )?;
    if initial_value != initial_profile {
        return Err(PdeError::InitialConditionVerificationFailed);
    }
    Ok(PdeSolveOutcome::Solved(
        PdeSolution::verified_initial_value(expression, residual, initial_profile, None),
    ))
}

/// Substitutes a candidate u(x,t) into the PDE and returns its exact residual.
///
/// A zero residual value verifies the equation in the expression kernel's
/// exact algebra. Candidates must be explicit expressions in the independent
/// variables and free parameters; the PDE's dependent symbol must not occur
/// freely in the candidate value or any domain-condition operand. Other free
/// symbols are treated as constants by formal differentiation. This routine
/// does not classify or solve the PDE.
///
/// # Errors
/// Returns DependentVariableInCandidate when the candidate contains the PDE's
/// dependent symbol, InvalidVariables for symbol collisions,
/// VerificationResourceLimit when the input DAGs are too large, or
/// differentiation/substitution errors.
pub fn verify_first_order_pde_solution(
    pde: &FirstOrderPde,
    candidate: &Expr,
) -> Result<Expr, PdeError> {
    validate_variables(pde)?;
    let input_nodes = pde
        .spatial_derivative_coefficient
        .node_count()
        .saturating_add(pde.temporal_derivative_coefficient.node_count())
        .saturating_add(pde.remainder.node_count())
        .saturating_add(candidate.node_count());
    if input_nodes > MAX_PDE_EXPRESSION_NODES {
        return Err(PdeError::VerificationResourceLimit);
    }
    if candidate.contains_symbol(&pde.dependent_variable) {
        return Err(PdeError::DependentVariableInCandidate(
            pde.dependent_variable.name().to_owned(),
        ));
    }
    let spatial_derivative = differentiate(candidate, &pde.spatial_variable)?;
    let temporal_derivative = differentiate(candidate, &pde.temporal_variable)?;
    let replacements = HashMap::from([(
        Expr::symbol(pde.dependent_variable.name()),
        candidate.clone(),
    )]);
    let spatial_coefficient = substitute(&pde.spatial_derivative_coefficient, &replacements)?;
    let temporal_coefficient = substitute(&pde.temporal_derivative_coefficient, &replacements)?;
    let remainder = substitute(&pde.remainder, &replacements)?;
    Ok(Expr::add([
        Expr::mul([spatial_coefficient, spatial_derivative]),
        Expr::mul([temporal_coefficient, temporal_derivative]),
        remainder,
    ]))
}

fn validate_variables(pde: &FirstOrderPde) -> Result<(), PdeError> {
    if pde.spatial_variable == pde.temporal_variable
        || pde.spatial_variable == pde.dependent_variable
        || pde.temporal_variable == pde.dependent_variable
    {
        return Err(PdeError::InvalidVariables);
    }
    Ok(())
}

fn exact_rational(expression: &Expr) -> Option<BigRational> {
    if expression.domain_conditions().is_empty() {
        expression.as_rational().cloned()
    } else {
        None
    }
}

fn rational_bits(value: &BigRational) -> u64 {
    value.numer().bits().max(value.denom().bits())
}

fn is_zero(expression: &Expr) -> bool {
    expression.as_rational().is_some_and(Zero::is_zero)
}

fn contains_value_symbol(expression: &Expr, symbol: &Symbol) -> bool {
    match expression.view() {
        ExprView::Symbol(candidate) => candidate == symbol,
        _ => expression
            .children()
            .iter()
            .any(|child| contains_value_symbol(child, symbol)),
    }
}

fn affine_coefficients(expression: &Expr, dependent: &Symbol) -> Result<(Expr, Expr), ()> {
    if !contains_value_symbol(expression, dependent) {
        return Ok((Expr::integer(0), expression.clone()));
    }
    match expression.view() {
        ExprView::Symbol(symbol) if symbol == dependent => Ok((Expr::integer(1), Expr::integer(0))),
        ExprView::Add(terms) => {
            let mut linear = Vec::with_capacity(terms.len());
            let mut constant = Vec::with_capacity(terms.len());
            for term in terms {
                let (term_linear, term_constant) = affine_coefficients(term, dependent)?;
                linear.push(term_linear);
                constant.push(term_constant);
            }
            Ok((Expr::add(linear), Expr::add(constant)))
        }
        ExprView::Mul(factors) => {
            let mut dependent_factor = None;
            let mut independent_factors = Vec::with_capacity(factors.len());
            for factor in factors {
                if contains_value_symbol(factor, dependent) {
                    if dependent_factor.is_some() {
                        return Err(());
                    }
                    dependent_factor = Some(affine_coefficients(factor, dependent)?);
                } else {
                    independent_factors.push(factor.clone());
                }
            }
            let multiplier = Expr::mul(independent_factors);
            let Some((linear, constant)) = dependent_factor else {
                return Err(());
            };
            Ok((
                Expr::mul([multiplier.clone(), linear]),
                Expr::mul([multiplier, constant]),
            ))
        }
        ExprView::Pow { base, exponent } if exponent == &num_bigint::BigInt::from(1) => {
            affine_coefficients(base, dependent)
        }
        ExprView::Rational(_)
        | ExprView::Symbol(_)
        | ExprView::Pow { .. }
        | ExprView::RationalPow { .. }
        | ExprView::Function { .. } => Err(()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pde(
        spatial_coefficient: Expr,
        temporal_coefficient: Expr,
        remainder: Expr,
    ) -> FirstOrderPde {
        FirstOrderPde::new(
            Symbol::new("x"),
            Symbol::new("t"),
            Symbol::new("u"),
            spatial_coefficient,
            temporal_coefficient,
            remainder,
        )
    }

    #[test]
    fn refuses_bare_dependent_placeholder_candidate_with_typed_error() {
        let equation = pde(Expr::integer(1), Expr::integer(1), Expr::integer(0));
        let dependent = Expr::symbol("u");
        let error = verify_first_order_pde_solution(&equation, &dependent)
            .expect_err("dependent placeholder is not a candidate expression");

        assert_eq!(
            error,
            PdeError::DependentVariableInCandidate("u".to_owned())
        );
        assert_eq!(
            error.to_string(),
            "candidate contains dependent variable symbol u"
        );
    }

    #[test]
    fn refuses_nested_dependent_placeholder_candidate() {
        let equation = pde(Expr::integer(1), Expr::integer(1), Expr::integer(0));
        let nested = Expr::pow(Expr::symbol("u"), 2).expect("square dependent placeholder");

        assert_eq!(
            verify_first_order_pde_solution(&equation, &nested),
            Err(PdeError::DependentVariableInCandidate("u".to_owned()))
        );
    }

    #[test]
    fn refuses_dependent_placeholder_in_candidate_domain_conditions() {
        let equation = pde(Expr::integer(1), Expr::integer(1), Expr::integer(0));
        let candidate = Expr::symbol("x")
            .with_domain_condition(crate::DomainCondition::NonZero(Expr::symbol("u")));

        assert_eq!(
            verify_first_order_pde_solution(&equation, &candidate),
            Err(PdeError::DependentVariableInCandidate("u".to_owned()))
        );
    }

    #[test]
    fn independent_candidate_returns_its_exact_pde_residual() {
        let equation = pde(Expr::integer(1), Expr::integer(1), Expr::integer(0));
        let candidate = Expr::symbol("x");

        assert_eq!(
            verify_first_order_pde_solution(&equation, &candidate),
            Ok(Expr::integer(1))
        );
    }

    #[test]
    fn solves_transport_equation_and_verifies_residual_and_initial_profile() {
        let equation = pde(Expr::integer(2), Expr::integer(1), Expr::integer(0));
        let outcome =
            solve_exponential_transport_pde(&equation, &Expr::integer(3), &Expr::integer(4))
                .expect("solve exact exponential transport profile");
        let PdeSolveOutcome::Solved(solution) = outcome else {
            panic!("constant-coefficient transport PDE is supported");
        };
        let x = Expr::symbol("x");
        let t = Expr::symbol("t");
        let expected = Expr::mul([
            Expr::integer(3),
            Expr::apply(
                "exp",
                [Expr::add([
                    Expr::mul([Expr::integer(4), x.clone()]),
                    Expr::mul([Expr::integer(-8), t]),
                ])],
            ),
        ]);
        assert_eq!(solution.expression(), &expected);
        assert!(is_zero(solution.verification_residual()));
        assert_eq!(solution.initial_condition().time(), &Expr::integer(0));
        assert_eq!(
            solution.initial_condition().profile(),
            &Expr::mul([
                Expr::integer(3),
                Expr::apply("exp", [Expr::mul([Expr::integer(4), x])]),
            ])
        );
        assert!(solution.domain_conditions().is_empty());
    }

    #[test]
    fn reaction_coefficient_is_included_in_characteristic_exponent() {
        let u = Expr::symbol("u");
        let equation = pde(
            Expr::integer(2),
            Expr::integer(1),
            Expr::mul([Expr::integer(5), u]),
        );
        let outcome =
            solve_exponential_transport_pde(&equation, &Expr::integer(3), &Expr::integer(4))
                .expect("solve constant-reaction transport PDE");
        let PdeSolveOutcome::Solved(solution) = outcome else {
            panic!("constant-reaction transport PDE is supported");
        };
        let x = Expr::symbol("x");
        let t = Expr::symbol("t");
        let expected = Expr::mul([
            Expr::integer(3),
            Expr::apply(
                "exp",
                [Expr::add([
                    Expr::mul([Expr::integer(4), x]),
                    Expr::mul([Expr::integer(-13), t]),
                ])],
            ),
        ]);
        assert_eq!(solution.expression(), &expected);
        assert!(is_zero(solution.verification_residual()));
    }

    #[test]
    fn exact_exponential_profile_admits_a_symbolic_constant_velocity() {
        let [c, x, t] = ["c", "x", "t"].map(Expr::symbol);
        let one = Expr::integer(1);
        let equation = pde(c.clone(), one.clone(), Expr::integer(0));
        let PdeSolveOutcome::Solved(solution) =
            solve_exponential_transport_pde(&equation, &one, &one).unwrap()
        else {
            panic!("a symbolic constant velocity is admissible");
        };
        assert_eq!(
            solution.expression(),
            &Expr::apply(
                "exp",
                [Expr::add([x, Expr::mul([Expr::integer(-1), c, t])])]
            )
        );
        assert!(is_zero(solution.verification_residual()));
    }

    #[test]
    fn nonlinear_dependent_term_returns_typed_unsupported() {
        let nonlinear = Expr::pow(Expr::symbol("u"), 2).expect("square");
        let equation = pde(Expr::integer(1), Expr::integer(1), nonlinear);
        assert_eq!(
            solve_exponential_transport_pde(&equation, &Expr::integer(1), &Expr::integer(1))
                .expect("classify nonlinear PDE"),
            PdeSolveOutcome::Unsupported(PdeUnsupported::NonlinearEquation)
        );
    }

    #[test]
    fn nonlinear_derivative_coefficient_returns_typed_unsupported() {
        let equation = pde(Expr::symbol("u"), Expr::integer(1), Expr::integer(0));
        assert_eq!(
            solve_exponential_transport_pde(&equation, &Expr::integer(1), &Expr::integer(1))
                .expect("classify nonlinear gradient coefficient"),
            PdeSolveOutcome::Unsupported(PdeUnsupported::NonlinearEquation)
        );
    }

    #[test]
    fn variable_transport_speed_is_typed_unsupported() {
        let equation = pde(Expr::symbol("x"), Expr::integer(1), Expr::integer(0));
        assert_eq!(
            solve_exponential_transport_pde(&equation, &Expr::integer(1), &Expr::integer(1))
                .expect("classify variable-speed PDE"),
            PdeSolveOutcome::Unsupported(PdeUnsupported::UnsupportedCoefficientPattern)
        );
    }

    #[test]
    fn nonzero_forcing_is_typed_unsupported() {
        let u = Expr::symbol("u");
        let remainder = Expr::add([Expr::mul([Expr::integer(2), u]), Expr::integer(1)]);
        let equation = pde(Expr::integer(2), Expr::integer(1), remainder);
        assert_eq!(
            solve_exponential_transport_pde(&equation, &Expr::integer(1), &Expr::integer(1))
                .expect("classify forced PDE"),
            PdeSolveOutcome::Unsupported(PdeUnsupported::NonzeroForcing)
        );
    }

    #[test]
    fn source_domain_guards_are_not_dropped() {
        let guarded_speed = Expr::integer(2)
            .with_domain_condition(crate::DomainCondition::NonZero(Expr::symbol("x")));
        let equation = pde(guarded_speed, Expr::integer(1), Expr::integer(0));
        assert_eq!(
            solve_exponential_transport_pde(&equation, &Expr::integer(1), &Expr::integer(1))
                .expect("classify guarded coefficient"),
            PdeSolveOutcome::Unsupported(PdeUnsupported::SourceDomainConditions)
        );
    }

    #[test]
    fn nonrational_initial_profile_is_rejected() {
        let equation = pde(Expr::integer(1), Expr::integer(1), Expr::integer(0));
        assert_eq!(
            solve_exponential_transport_pde(
                &equation,
                &Expr::apply("sin", [Expr::integer(1)]),
                &Expr::integer(1),
            ),
            Err(PdeError::InvalidInitialData)
        );
    }

    #[test]
    fn oversized_exact_rational_parameter_returns_resource_limit() {
        let numerator = num_bigint::BigInt::from(1) << (MAX_PDE_RATIONAL_BITS as usize);
        let amplitude = Expr::from_rational(BigRational::from_integer(numerator))
            .expect("large exact rational");
        let equation = pde(Expr::integer(1), Expr::integer(1), Expr::integer(0));
        assert_eq!(
            solve_exponential_transport_pde(&equation, &amplitude, &Expr::integer(1))
                .expect("check rational parameter limit"),
            PdeSolveOutcome::ResourceLimit(PdeResourceLimit::RationalBits {
                maximum: MAX_PDE_RATIONAL_BITS,
            })
        );
    }

    #[test]
    fn oversized_input_dag_returns_resource_limit() {
        let remainder = Expr::add(
            (0..=MAX_PDE_EXPRESSION_NODES).map(|index| Expr::symbol(format!("p{index}"))),
        );
        let equation = pde(Expr::integer(1), Expr::integer(1), remainder);
        assert!(matches!(
            solve_exponential_transport_pde(&equation, &Expr::integer(1), &Expr::integer(1)),
            Ok(PdeSolveOutcome::ResourceLimit(
                PdeResourceLimit::ExpressionNodes { maximum, .. }
            )) if maximum == MAX_PDE_EXPRESSION_NODES
        ));
    }
}
