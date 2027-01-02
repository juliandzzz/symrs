#![allow(clippy::mutable_key_type)] // Expr equality and ordering ignore its derived hash cache.

//! Exact scalar first-order equations: explicit linear solutions and local first integrals.

mod clairaut;
mod first_integral;

pub use clairaut::{ClairautSolution, solve_clairaut};
pub use first_integral::{
    FirstIntegral, FirstIntegralMethod, solve_first_integral, solve_riccati_with_particular,
};

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Zero};
use std::collections::HashMap;
use thiserror::Error;

use super::coefficients::affine_coefficients;
use super::higher_order_ode::{HigherOrderOdeError, polynomial_particular};
use crate::math::differentiate;
use crate::math::simplify::field_bridge::{BridgeError, OpaquePolicy, normalize_opaque};
use crate::traversal::substitute;
use crate::{DomainCondition, Expr, ExprError, Symbol};

/// A scalar first-order ODE `N(x,y) y′ + M(x,y) = 0`.
///
/// The dependent symbol stands for `y(x)` in both coefficients. The direct
/// and first-integral solvers share this representation.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct FirstOrderOde {
    independent: Symbol,
    dependent: Symbol,
    derivative_coefficient: Expr,
    remainder: Expr,
}

impl FirstOrderOde {
    /// Creates an ODE from its derivative coefficient and remaining terms.
    ///
    /// The equation is derivative_coefficient * y' + remainder = 0; the
    /// dependent symbol in remainder denotes y(x).
    pub fn new(
        independent: Symbol,
        dependent: Symbol,
        derivative_coefficient: Expr,
        remainder: Expr,
    ) -> Self {
        Self {
            independent,
            dependent,
            derivative_coefficient,
            remainder,
        }
    }

    /// Returns the independent variable.
    pub fn independent_variable(&self) -> &Symbol {
        &self.independent
    }

    /// Returns the dependent-variable placeholder.
    pub fn dependent_variable(&self) -> &Symbol {
        &self.dependent
    }
}

/// Exact initial data for a solved ODE.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct OdeInitialCondition {
    point: Expr,
    value: Expr,
}

impl OdeInitialCondition {
    /// Returns the rational initial point.
    pub fn point(&self) -> &Expr {
        &self.point
    }

    /// Returns the rational initial value.
    pub fn value(&self) -> &Expr {
        &self.value
    }
}

/// A solution whose substituted ODE residual has exact value zero.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct OdeSolution {
    expression: Expr,
    verification_residual: Expr,
    singular_points: Box<[Expr]>,
    initial_condition: Option<OdeInitialCondition>,
    equation: FirstOrderOde,
    family: SolutionFamily,
}

impl OdeSolution {
    /// The normalized equation used to verify this solution.
    pub fn equation(&self) -> &FirstOrderOde {
        &self.equation
    }

    /// Returns the explicit expression for y(x).
    pub fn expression(&self) -> &Expr {
        &self.expression
    }

    /// Returns the exact residual a(x)y' + r(x,y) after substitution.
    ///
    /// The residual's value is zero; any domain conditions on the solution are
    /// retained on this expression.
    pub fn verification_residual(&self) -> &Expr {
        &self.verification_residual
    }

    /// Returns the singular points excluded by the selected standard form.
    pub fn singular_points(&self) -> &[Expr] {
        &self.singular_points
    }

    /// Returns the exact initial condition supplied to the IC solver, if any.
    pub fn initial_condition(&self) -> Option<&OdeInitialCondition> {
        self.initial_condition.as_ref()
    }

    /// Returns the solution expression's retained source-domain conditions.
    pub fn domain_conditions(&self) -> &[DomainCondition] {
        self.expression.domain_conditions()
    }
}

/// Solver result, distinguishing solved, unsupported, and bounded work.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum OdeSolveOutcome {
    /// A closed-form solution was constructed and its equation residual checked.
    Solved(OdeSolution),
    /// The equation is outside the documented coefficient or nonlinear class.
    Unsupported(OdeUnsupported),
    /// A documented resource bound was reached.
    ResourceLimit(OdeResourceLimit),
}

/// Typed reasons an ODE is not in the implemented mathematical class.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum OdeUnsupported {
    /// The dependent variable occurs nonlinearly, including in its derivative coefficient.
    NonlinearEquation,
    /// An input coefficient carries source-domain conditions not modeled by this slice.
    SourceDomainConditions,
    /// The linear equation does not match a supported coefficient pattern.
    UnsupportedCoefficientPattern,
    /// An Euler equation has nonzero forcing; logarithmic and other forced cases are excluded.
    EulerForcing,
    /// The Euler exponent is rational but not integral, requiring real branch handling.
    NonIntegerEulerExponent,
}

/// Resource-limit classifications for the explicit solution API.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum OdeResourceLimit {
    /// Historical input-size limit, no longer enforced.
    ExpressionNodes { observed: usize, maximum: usize },
    /// Historical Euler power limit, no longer enforced.
    PowerMagnitude { maximum: i64 },
    /// Exact polynomial forcing exceeded its degree or coefficient limits.
    PolynomialForcing,
}

/// Invalid input or failed exact construction/verification.
#[derive(Clone, Debug, Error, Eq, PartialEq)]
pub enum OdeError {
    /// The caller interrupted the computation or its deadline elapsed.
    #[error(transparent)]
    Cancelled(#[from] symrs_core::Cancelled),
    /// Independent, dependent, and integration-constant symbols must be distinct.
    #[error("independent, dependent, and integration-constant symbols must be distinct")]
    InvalidSymbols,
    /// The candidate expression contains the dependent variable as a free symbol.
    #[error("candidate contains dependent variable symbol {0}")]
    DependentVariableInCandidate(String),
    /// Initial point and value must be exact, unguarded rational expressions.
    #[error("initial point and value must be exact unguarded rationals")]
    InvalidInitialCondition,
    /// An Euler equation cannot be initialized at its singular point x = 0.
    #[error("initial point is the singular point x = 0")]
    SingularInitialPoint,
    /// A generated solution did not reduce to a zero ODE residual.
    #[error("constructed ODE solution failed exact residual verification")]
    VerificationFailed,
    /// Historical residual expansion limit, no longer enforced.
    #[error("ODE residual expansion exceeded its expression work bound")]
    VerificationResourceLimit,
    /// An expression constructor rejected a generated exact expression.
    #[error(transparent)]
    Expression(#[from] ExprError),
    /// The expression differentiator does not support a candidate expression.
    #[error(transparent)]
    Differentiation(#[from] crate::math::DifferentiationError),
    /// Exact normalization of a coefficient or residual failed.
    #[error(transparent)]
    Algebra(#[from] BridgeError),
}

/// Solves the documented exact first-order linear ODE subset.
///
/// Supported equations are y' + b*y = p(x) with rational b and p in Q[x],
/// and homogeneous Euler equations x*y' + b*y = 0 with integer b. The output
/// uses integration_constant as the arbitrary real constant. Euler solutions
/// are local to one connected component of x != 0; that singular point is
/// explicitly excluded from their domain.
///
/// General nonlinear equations are returned as Unsupported with the typed
/// reason NonlinearEquation. Use the first-integral API for nonlinear families.
///
/// # Errors
/// Returns OdeError::InvalidSymbols if the three named symbols collide, or a
/// construction/differentiation error if exact candidate construction fails.
pub fn solve_first_order_ode(
    ode: &FirstOrderOde,
    integration_constant: &Symbol,
) -> Result<OdeSolveOutcome, OdeError> {
    validate_symbols(ode, integration_constant)?;
    symrs_core::check_cancelled()?;

    if !ode.derivative_coefficient.domain_conditions().is_empty()
        || !ode.remainder.domain_conditions().is_empty()
    {
        return Ok(OdeSolveOutcome::Unsupported(
            OdeUnsupported::SourceDomainConditions,
        ));
    }
    if ode.derivative_coefficient.contains_symbol(&ode.dependent) {
        return Ok(OdeSolveOutcome::Unsupported(
            OdeUnsupported::NonlinearEquation,
        ));
    }

    let Some((linear, constant)) = affine_coefficients(&ode.remainder, &ode.dependent)? else {
        return Ok(OdeSolveOutcome::Unsupported(
            OdeUnsupported::NonlinearEquation,
        ));
    };

    let variable = Expr::symbol(ode.independent.name());
    let family = if ode.derivative_coefficient == Expr::integer(1) {
        let Some(linear) = linear.as_rational() else {
            return Ok(OdeSolveOutcome::Unsupported(
                OdeUnsupported::UnsupportedCoefficientPattern,
            ));
        };
        let forcing = Expr::mul([Expr::integer(-1), constant.clone()]);
        let particular = match polynomial_particular(
            &[linear.clone(), BigRational::one()],
            &forcing,
            &ode.independent,
            &variable,
        ) {
            Ok(particular) => particular,
            Err(HigherOrderOdeError::Cancelled(reason)) => return Err(reason.into()),
            Err(HigherOrderOdeError::VerificationFailed) => {
                return Err(OdeError::VerificationFailed);
            }
            Err(HigherOrderOdeError::ResourceLimit(_)) => {
                return Ok(OdeSolveOutcome::ResourceLimit(
                    OdeResourceLimit::PolynomialForcing,
                ));
            }
            Err(HigherOrderOdeError::UnsupportedForcing) => {
                return Ok(OdeSolveOutcome::Unsupported(
                    OdeUnsupported::UnsupportedCoefficientPattern,
                ));
            }
            Err(error) => unreachable!("polynomial particular solution: {error}"),
        };
        SolutionFamily::ConstantCoefficient {
            linear: linear.clone(),
            particular,
        }
    } else if ode.derivative_coefficient == variable {
        if !constant.is_zero() {
            return Ok(OdeSolveOutcome::Unsupported(OdeUnsupported::EulerForcing));
        }
        let Some(linear) = linear.as_rational() else {
            return Ok(OdeSolveOutcome::Unsupported(
                OdeUnsupported::UnsupportedCoefficientPattern,
            ));
        };
        if linear.denom() != &BigInt::one() {
            return Ok(OdeSolveOutcome::Unsupported(
                OdeUnsupported::NonIntegerEulerExponent,
            ));
        }
        SolutionFamily::Euler {
            exponent: -linear.numer(),
        }
    } else {
        return Ok(OdeSolveOutcome::Unsupported(
            OdeUnsupported::UnsupportedCoefficientPattern,
        ));
    };

    let (expression, singular_points) = match &family {
        SolutionFamily::ConstantCoefficient { linear, particular } => {
            let integration_constant_expr = Expr::symbol(integration_constant.name());
            let exponential = if linear.is_zero() {
                Expr::integer(1)
            } else {
                Expr::apply(
                    "exp",
                    [Expr::mul([
                        Expr::from_normalized_rational(-linear),
                        variable,
                    ])],
                )
            };
            let expression = Expr::add([
                Expr::mul([integration_constant_expr, exponential]),
                particular.clone(),
            ]);
            (expression, Vec::new().into_boxed_slice())
        }
        SolutionFamily::Euler { exponent } => {
            let power = Expr::pow(variable.clone(), exponent.clone())?;
            let expression = Expr::mul([Expr::symbol(integration_constant.name()), power])
                .with_domain_condition(DomainCondition::NonZero(variable.clone()));
            (expression, vec![Expr::integer(0)].into_boxed_slice())
        }
    };
    let residual = verify_first_order_ode_solution(ode, &expression)?;
    if !residual.is_zero() {
        return Err(OdeError::VerificationFailed);
    }
    Ok(OdeSolveOutcome::Solved(OdeSolution {
        expression,
        verification_residual: residual,
        singular_points,
        initial_condition: None,
        equation: ode.clone(),
        family,
    }))
}

/// Solves a supported ODE with exact rational initial data.
///
/// For a constant-coefficient linear equation, the integration constant is chosen using the exact
/// initial pair; for an Euler equation the exact rational power at a nonzero
/// point determines it. An initial condition at x=0 for the Euler class is
/// rejected because the solver works on a connected component of x != 0.
///
/// # Errors
/// Returns InvalidInitialCondition for non-rational or guarded initial data,
/// SingularInitialPoint at an Euler singular point, or any error reported by
/// solve_first_order_ode.
pub fn solve_first_order_ode_with_initial_condition(
    ode: &FirstOrderOde,
    integration_constant: &Symbol,
    initial_point: &Expr,
    initial_value: &Expr,
) -> Result<OdeSolveOutcome, OdeError> {
    let point = exact_rational(initial_point).ok_or(OdeError::InvalidInitialCondition)?;
    let value = exact_rational(initial_value).ok_or(OdeError::InvalidInitialCondition)?;
    let outcome = solve_first_order_ode(ode, integration_constant)?;
    let OdeSolveOutcome::Solved(mut solution) = outcome else {
        return Ok(outcome);
    };
    if solution
        .singular_points
        .iter()
        .any(|singular| singular.as_rational() == Some(&point))
    {
        return Err(OdeError::SingularInitialPoint);
    }

    let point_expr = Expr::from_normalized_rational(point.clone());
    let value_expr = Expr::from_normalized_rational(value.clone());
    let constant_value = match &solution.family {
        SolutionFamily::ConstantCoefficient { linear, particular } => {
            let at_point =
                HashMap::from([(Expr::symbol(ode.independent.name()), point_expr.clone())]);
            let particular_at_point = substitute(particular, &at_point)?;
            let multiplier = Expr::add([
                value_expr.clone(),
                Expr::mul([Expr::integer(-1), particular_at_point]),
            ]);
            if linear.is_zero() {
                multiplier
            } else {
                let exponent =
                    Expr::mul([Expr::from_normalized_rational(linear.clone()), point_expr]);
                Expr::mul([multiplier, Expr::apply("exp", [exponent])])
            }
        }
        SolutionFamily::Euler { exponent } => {
            value_expr.div(&Expr::pow(point_expr, exponent.clone())?)?
        }
    };
    let replacements = HashMap::from([(Expr::symbol(integration_constant.name()), constant_value)]);
    solution.expression = substitute(&solution.expression, &replacements)?;
    solution.verification_residual = verify_first_order_ode_solution(ode, &solution.expression)?;
    if !solution.verification_residual.is_zero() {
        return Err(OdeError::VerificationFailed);
    }
    solution.initial_condition = Some(OdeInitialCondition {
        point: Expr::from_normalized_rational(point),
        value: value_expr,
    });
    Ok(OdeSolveOutcome::Solved(solution))
}

/// Substitutes a candidate y(x) into the equation and returns its exact residual.
///
/// A residual value of zero certifies the candidate in the expression kernel's
/// exact algebra; inherited domain conditions remain attached to the residual.
/// The candidate must be an explicit expression in the independent variable
/// and any other free parameters. The equation's dependent symbol must not occur
/// freely in the candidate value or its domain conditions; free symbols nested
/// in powers or functions are rejected as well. Other free symbols are treated
/// as constants by formal differentiation. This function also handles equations
/// outside the supported solver families.
///
/// # Errors
/// Returns DependentVariableInCandidate when the candidate contains the
/// dependent symbol, or an error if formal differentiation or exact substitution fails.
pub fn verify_first_order_ode_solution(
    ode: &FirstOrderOde,
    candidate: &Expr,
) -> Result<Expr, OdeError> {
    if ode.independent == ode.dependent {
        return Err(OdeError::InvalidSymbols);
    }
    symrs_core::check_cancelled()?;
    if candidate.contains_symbol(&ode.dependent) {
        return Err(OdeError::DependentVariableInCandidate(
            ode.dependent.name().to_owned(),
        ));
    }
    let derivative = differentiate(candidate, &ode.independent)?;
    let replacements = HashMap::from([(Expr::symbol(ode.dependent.name()), candidate.clone())]);
    let derivative_coefficient = substitute(&ode.derivative_coefficient, &replacements)?;
    let remainder = substitute(&ode.remainder, &replacements)?;
    let residual = Expr::add([Expr::mul([derivative_coefficient, derivative]), remainder]);
    Ok(symrs_core::expand(&residual)?)
}

#[derive(Clone, Debug, Eq, PartialEq)]
enum SolutionFamily {
    ConstantCoefficient {
        linear: BigRational,
        particular: Expr,
    },
    Euler {
        exponent: BigInt,
    },
}

fn normal(value: Expr) -> Result<Expr, OdeError> {
    if value.as_rational().is_some() || value.as_symbol().is_some() {
        return Ok(value);
    }
    Ok(normalize_opaque(
        &value,
        OpaquePolicy::SplitFractionalPowers,
        None,
    )?)
}

fn validate_symbols(ode: &FirstOrderOde, integration_constant: &Symbol) -> Result<(), OdeError> {
    if ode.independent == ode.dependent
        || ode.independent == *integration_constant
        || ode.dependent == *integration_constant
    {
        return Err(OdeError::InvalidSymbols);
    }
    Ok(())
}

pub(super) fn exact_rational(expression: &Expr) -> Option<BigRational> {
    if expression.domain_conditions().is_empty() {
        expression.as_rational().cloned()
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ode(
        derivative_coefficient: Expr,
        remainder: Expr,
    ) -> (FirstOrderOde, Symbol, Symbol, Symbol) {
        let independent = Symbol::new("x");
        let dependent = Symbol::new("y");
        let integration_constant = Symbol::new("C");
        (
            FirstOrderOde::new(
                independent.clone(),
                dependent.clone(),
                derivative_coefficient,
                remainder,
            ),
            independent,
            dependent,
            integration_constant,
        )
    }

    #[test]
    fn solves_constant_coefficient_linear_ode_and_verifies_residual() {
        let y = Expr::symbol("y");
        let remainder = Expr::add([Expr::mul([Expr::integer(2), y.clone()]), Expr::integer(-6)]);
        let (ode, _, _, constant) = ode(Expr::integer(1), remainder);
        let OdeSolveOutcome::Solved(solution) =
            solve_first_order_ode(&ode, &constant).expect("solve constant-coefficient ODE")
        else {
            panic!("constant-coefficient equation is supported");
        };

        let x = Expr::symbol("x");
        let expected = Expr::add([
            Expr::integer(3),
            Expr::mul([
                Expr::symbol("C"),
                Expr::apply("exp", [Expr::mul([Expr::integer(-2), x])]),
            ]),
        ]);
        assert_eq!(solution.expression(), &expected);
        assert!(solution.verification_residual().is_zero());
        assert!(solution.singular_points().is_empty());
    }

    #[test]
    fn solves_rational_polynomial_forcing_with_and_without_initial_data() {
        let x = Expr::symbol("x");
        let y = Expr::symbol("y");
        let (ode, _, _, constant) = ode(
            Expr::integer(1),
            Expr::add([y, Expr::mul([Expr::integer(-1), x.clone()])]),
        );
        let OdeSolveOutcome::Solved(general) = solve_first_order_ode(&ode, &constant).unwrap()
        else {
            panic!("expected polynomial forcing");
        };
        let expected = Expr::add([
            x.clone(),
            Expr::integer(-1),
            Expr::mul([
                Expr::symbol(constant.name()),
                Expr::apply("exp", [Expr::mul([Expr::integer(-1), x.clone()])]),
            ]),
        ]);
        assert_eq!(general.expression(), &expected);
        let OdeSolveOutcome::Solved(ivp) = solve_first_order_ode_with_initial_condition(
            &ode,
            &constant,
            &Expr::integer(1),
            &Expr::integer(0),
        )
        .unwrap() else {
            panic!("expected exact initial data");
        };
        assert_eq!(ivp.expression(), &Expr::add([x, Expr::integer(-1)]));
        assert!(ivp.verification_residual().is_zero());
    }

    #[test]
    fn solves_zero_linear_coefficient_with_exact_rational_initial_data() {
        let (ode, _, _, constant) = ode(Expr::integer(1), Expr::integer(-3));
        let OdeSolveOutcome::Solved(solution) = solve_first_order_ode_with_initial_condition(
            &ode,
            &constant,
            &Expr::integer(2),
            &Expr::integer(7),
        )
        .expect("solve and apply initial condition") else {
            panic!("constant-coefficient equation is supported");
        };

        let x = Expr::symbol("x");
        assert_eq!(
            solution.expression(),
            &Expr::add([Expr::integer(1), Expr::mul([Expr::integer(3), x])])
        );
        assert!(solution.verification_residual().is_zero());
        let condition = solution
            .initial_condition()
            .expect("initial condition recorded");
        assert_eq!(condition.point(), &Expr::integer(2));
        assert_eq!(condition.value(), &Expr::integer(7));
    }

    #[test]
    fn applies_initial_data_to_nonzero_constant_coefficient_family() {
        let y = Expr::symbol("y");
        let (ode, _, _, constant) = ode(
            Expr::integer(1),
            Expr::add([Expr::mul([Expr::integer(2), y]), Expr::integer(-6)]),
        );
        let OdeSolveOutcome::Solved(solution) = solve_first_order_ode_with_initial_condition(
            &ode,
            &constant,
            &Expr::integer(1),
            &Expr::integer(4),
        )
        .expect("solve with exponential initial value") else {
            panic!("constant-coefficient equation is supported");
        };
        let x = Expr::symbol("x");
        assert_eq!(
            solution.expression(),
            &Expr::add([
                Expr::integer(3),
                Expr::mul([
                    Expr::apply("exp", [Expr::integer(2)]),
                    Expr::apply("exp", [Expr::mul([Expr::integer(-2), x])]),
                ]),
            ])
        );
        assert!(solution.verification_residual().is_zero());
    }

    #[test]
    fn solves_euler_equation_with_singularity_and_initial_condition() {
        let x = Expr::symbol("x");
        let y = Expr::symbol("y");
        let remainder = Expr::mul([Expr::integer(-2), y]);
        let (ode, _, _, constant) = ode(x, remainder);
        let OdeSolveOutcome::Solved(solution) = solve_first_order_ode_with_initial_condition(
            &ode,
            &constant,
            &Expr::integer(2),
            &Expr::integer(12),
        )
        .expect("solve Euler equation away from singular point") else {
            panic!("Euler equation is supported");
        };

        let x = Expr::symbol("x");
        assert_eq!(
            solution.expression(),
            &Expr::mul([Expr::integer(3), Expr::pow(x.clone(), 2).expect("square"),])
                .with_domain_condition(DomainCondition::NonZero(x.clone()))
        );
        assert_eq!(solution.singular_points(), &[Expr::integer(0)]);
        assert!(
            solution
                .domain_conditions()
                .contains(&DomainCondition::NonZero(x))
        );
        assert!(solution.verification_residual().is_zero());
    }

    #[test]
    fn solves_negative_integer_euler_power_on_negative_interval() {
        let y = Expr::symbol("y");
        let (ode, _, _, constant) = ode(Expr::symbol("x"), Expr::mul([Expr::integer(2), y]));
        let OdeSolveOutcome::Solved(solution) = solve_first_order_ode_with_initial_condition(
            &ode,
            &constant,
            &Expr::integer(-2),
            &Expr::integer(3),
        )
        .expect("solve negative-power Euler equation on x < 0") else {
            panic!("integer Euler equation is supported");
        };
        let x = Expr::symbol("x");
        assert_eq!(
            solution.expression(),
            &Expr::mul([
                Expr::integer(12),
                Expr::pow(x.clone(), -2).expect("inverse square"),
            ])
        );
        assert!(
            solution
                .domain_conditions()
                .contains(&DomainCondition::NonZero(x))
        );
        assert!(solution.verification_residual().is_zero());
    }

    #[test]
    fn rejects_initial_data_at_euler_singularity() {
        let (ode, _, _, constant) = ode(
            Expr::symbol("x"),
            Expr::mul([Expr::integer(-1), Expr::symbol("y")]),
        );
        assert_eq!(
            solve_first_order_ode_with_initial_condition(
                &ode,
                &constant,
                &Expr::integer(0),
                &Expr::integer(2),
            ),
            Err(OdeError::SingularInitialPoint)
        );
    }

    #[test]
    fn rejects_shared_coefficient_dag_without_unfolding_it() {
        let mut coefficient = Expr::symbol("x");
        for _ in 0..32 {
            coefficient = Expr::apply("f", [coefficient.clone(), coefficient]);
        }
        let (equation, _, _, constant) = ode(coefficient.clone(), Expr::integer(0));
        assert_eq!(
            solve_first_order_ode(&equation, &constant).unwrap(),
            OdeSolveOutcome::Unsupported(OdeUnsupported::UnsupportedCoefficientPattern)
        );

        let guarded =
            coefficient.with_domain_condition(DomainCondition::NonZero(Expr::symbol("y")));
        let (equation, _, _, _) = ode(guarded, Expr::integer(0));
        assert_eq!(
            solve_first_order_ode(&equation, &constant).unwrap(),
            OdeSolveOutcome::Unsupported(OdeUnsupported::SourceDomainConditions)
        );
    }

    #[test]
    fn nonlinear_equations_return_typed_unsupported() {
        let y = Expr::symbol("y");
        let nonlinear = Expr::pow(y, 2).expect("square");
        let (ode, _, _, constant) = ode(Expr::integer(1), nonlinear);
        assert_eq!(
            solve_first_order_ode(&ode, &constant).expect("classify nonlinear ODE"),
            OdeSolveOutcome::Unsupported(OdeUnsupported::NonlinearEquation)
        );
    }

    #[test]
    fn fractional_euler_power_is_typed_unsupported() {
        let y = Expr::symbol("y");
        let half = Expr::rational(1, 2).expect("rational coefficient");
        let (ode, _, _, constant) = ode(Expr::symbol("x"), Expr::mul([half, y]));
        assert_eq!(
            solve_first_order_ode(&ode, &constant).expect("classify fractional Euler ODE"),
            OdeSolveOutcome::Unsupported(OdeUnsupported::NonIntegerEulerExponent)
        );
    }

    #[test]
    fn euler_exponent_is_not_limited_by_machine_word_size() {
        let power = BigInt::one() << 70usize;
        let (ode, _, _, constant) = ode(
            Expr::symbol("x"),
            Expr::integer(-&power) * Expr::symbol("y"),
        );
        let OdeSolveOutcome::Solved(solution) = solve_first_order_ode(&ode, &constant).unwrap()
        else {
            panic!("integer Euler power")
        };
        assert_eq!(
            solution.expression().without_conditions(),
            Expr::from(&constant) * Expr::pow(Expr::symbol("x"), power).unwrap()
        );
        assert!(solution.verification_residual().is_zero());
    }

    #[test]
    fn large_inputs_are_classified_by_equation_not_dag_size() {
        let coefficient = Expr::add((0..=2_048).map(|index| Expr::symbol(format!("p{index}"))));
        let (equation, _, _, constant) = ode(coefficient, Expr::integer(0));
        assert_eq!(
            solve_first_order_ode(&equation, &constant).unwrap(),
            OdeSolveOutcome::Unsupported(OdeUnsupported::UnsupportedCoefficientPattern)
        );
        assert!(
            verify_first_order_ode_solution(&equation, &Expr::integer(2))
                .unwrap()
                .is_zero()
        );
    }

    #[test]
    fn arbitrary_candidate_is_plugged_into_original_equation() {
        let y = Expr::symbol("y");
        let (ode, _, _, _) = ode(
            Expr::integer(1),
            Expr::add([Expr::mul([Expr::integer(2), y]), Expr::integer(-6)]),
        );
        let x = Expr::symbol("x");
        let candidate = Expr::add([
            Expr::integer(3),
            Expr::mul([
                Expr::symbol("K"),
                Expr::apply("exp", [Expr::mul([Expr::integer(-2), x])]),
            ]),
        ]);
        let residual = verify_first_order_ode_solution(&ode, &candidate)
            .expect("differentiate and substitute candidate");
        assert!(residual.is_zero());
    }

    #[test]
    fn verifier_rejects_dependent_symbol_as_free_candidate() {
        let (equation, _, dependent, _) = ode(Expr::integer(1), Expr::integer(0));
        assert_eq!(
            verify_first_order_ode_solution(&equation, &Expr::symbol(dependent.name())),
            Err(OdeError::DependentVariableInCandidate("y".to_owned()))
        );
    }

    #[test]
    fn verifier_accepts_constant_candidate_for_zero_derivative() {
        let (equation, _, _, _) = ode(Expr::integer(1), Expr::integer(0));
        let residual = verify_first_order_ode_solution(&equation, &Expr::integer(3))
            .expect("verify constant solution of y'=0");
        assert!(residual.is_zero());
    }

    #[test]
    fn verifier_accepts_exponential_candidate_for_y_prime_equals_y() {
        let y = Expr::symbol("y");
        let remainder = Expr::mul([Expr::integer(-1), y]);
        let (equation, independent, _, _) = ode(Expr::integer(1), remainder);
        let candidate = Expr::apply("exp", [Expr::symbol(independent.name())]);
        let residual = verify_first_order_ode_solution(&equation, &candidate)
            .expect("verify exp(x) solves y'=y");
        assert!(residual.is_zero());
    }

    #[test]
    fn verifier_rejects_dependent_symbol_nested_in_function_and_power() {
        let (equation, _, dependent, _) = ode(Expr::integer(1), Expr::integer(0));
        let square = Expr::pow(Expr::symbol(dependent.name()), 2).expect("square");
        let candidate = Expr::apply("sin", [square]);
        assert_eq!(
            verify_first_order_ode_solution(&equation, &candidate),
            Err(OdeError::DependentVariableInCandidate("y".to_owned()))
        );
    }

    #[test]
    fn rejects_nonrational_and_colliding_initial_data_symbols() {
        let y = Expr::symbol("y");
        let (ode, _, _, constant) = ode(Expr::integer(1), y);
        assert_eq!(
            solve_first_order_ode_with_initial_condition(
                &ode,
                &constant,
                &Expr::apply("exp", [Expr::integer(1)]),
                &Expr::integer(1),
            ),
            Err(OdeError::InvalidInitialCondition)
        );
        assert_eq!(
            solve_first_order_ode(&ode, &Symbol::new("x")),
            Err(OdeError::InvalidSymbols)
        );
    }
}
