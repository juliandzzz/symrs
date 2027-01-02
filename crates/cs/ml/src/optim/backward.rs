//! Exact expressions for the first backward-error corrections of GD and additive-noise SGD.

use std::collections::BTreeSet;

use num_rational::BigRational;
use symrs::math::{DifferentiationError, REAL_POSITIVE_DOMAIN_PREDICATE, SymbolicMatrixError};
use symrs::{
    Assumptions, DomainCondition, Expr, ExprError, GuardResult, Predicate, Symbol,
    SymbolicExprMatrix, differentiate, free_symbols, ln,
};
use symrs_sde::{SdeConvention, SdeError, SdeSystem};
use thiserror::Error;

/// Invalid inputs or failures in the underlying symbolic operations.
#[derive(Clone, Debug, Eq, Error, PartialEq)]
pub enum BackwardError {
    #[error("gradient flow needs at least one state and distinct state coordinates")]
    InvalidStates,
    #[error("the step must be independent of state and time")]
    StepDependsOnCoordinates,
    #[error("the step must be strictly positive")]
    NonPositiveStep,
    #[error("the SGD objective must be autonomous")]
    TimeDependentObjective,
    #[error("the SGD noise factor and its domain must be independent of state and time")]
    CoordinateDependentNoise,
    #[error("the quadratic Euler multiplier 1 - step * curvature must be strictly positive")]
    NonPositiveMultiplier,
    #[error(transparent)]
    Differentiation(#[from] DifferentiationError),
    #[error(transparent)]
    Expression(#[from] ExprError),
    #[error(transparent)]
    Matrix(#[from] SymbolicMatrixError),
    #[error(transparent)]
    Sde(#[from] SdeError),
}

/// Returns the first implicit regularizer `R = ||∇f||² / 4` in Euclidean coordinates.
/// Symbols outside `states` are held fixed.
pub fn implicit_regularizer(objective: &Expr, states: &[Symbol]) -> Result<Expr, BackwardError> {
    validate_states(states)?;
    Ok(gradient_regularizer(&gradient(objective, states)?))
}

/// Returns the first modified objective `f + h R`, where `R = ||∇f||² / 4`.
/// A state-independent symbolic step with undecided sign is guarded by `h > 0`.
pub fn modified_objective(
    objective: &Expr,
    states: &[Symbol],
    step: &Expr,
) -> Result<Expr, BackwardError> {
    validate_states(states)?;
    let step = checked_step(step, states)?;
    Ok(Expr::add([
        objective.clone(),
        Expr::mul([step, gradient_regularizer(&gradient(objective, states)?)]),
    ]))
}

/// Returns the autonomous modified drift `-∇(f + h R)` in state order.
///
/// For `b = -∇f`, the time-`h` flow of `b + h b₁` is
/// `x + h b + h²(b₁ + Db b / 2) + O(h³)`. Matching the Euler update gives
/// `b₁ = -Db b / 2 = -Hess(f) ∇f / 2 = -∇R`. The remainder is local where
/// the objective is sufficiently smooth (e.g. `C³` on a neighborhood); the
/// returned drift is not an exact finite-step embedding for general objectives.
pub fn modified_gradient_flow(
    objective: &Expr,
    states: &[Symbol],
    step: &Expr,
) -> Result<Vec<Expr>, BackwardError> {
    validate_states(states)?;
    let step = checked_step(step, states)?;
    Ok(corrected_drift(objective, states, &step)?)
}

/// Returns the first weak modified Itô diffusion for `x⁺ = x + h(-∇f(x) + ξ)`.
///
/// The draws `ξ` are i.i.d. across steps and independent of the initial state,
/// centered, with finite absolute third moment and covariance `B Bᵀ`. `B` is
/// the supplied real, state- and time-independent noise factor, with one row per
/// state; its columns need not be linearly independent. Zero columns mean no noise.
/// Parameters of `f` and of the noise law are held fixed in the step expansion.
/// The constructed instantaneous covariance is exactly `h B Bᵀ`.
///
/// For an observable `φ`, the SGD step has second coefficient
/// `(b bᵀ + B Bᵀ) : Hess(φ) / 2`, with `b = -∇f`. In the semigroup expansion
/// `I + h L₀ + h²(L₁ + L₀² / 2)`, `L₀ = b·∇` contributes the `b bᵀ` term
/// and `Db b·∇ / 2`. The Itô drift subtracts the latter via `-h∇R`, while
/// diffusion `√h B` supplies the covariance term.
///
/// The one-step expectations agree through order `h²` (defect `O(h³)` when
/// both expansions have bounded remainders; for example, `f` has bounded
/// derivatives of orders 1–7 and `φ` is bounded with bounded derivatives through
/// order 6, all continuous). This is not a strong or finite-step distributional match.
pub fn modified_sgd(
    objective: &Expr,
    states: &[Symbol],
    step: &Expr,
    time: Symbol,
    noise_factor: &SymbolicExprMatrix,
) -> Result<SdeSystem, BackwardError> {
    let coordinates = || states.iter().chain([&time]);
    let step = checked_step(step, coordinates())?;
    if objective.contains_symbol(&time) {
        return Err(BackwardError::TimeDependentObjective);
    }
    let noise_domain =
        Expr::integer(0).with_conditions(noise_factor.domain_conditions().iter().cloned());
    if depends_on(&noise_domain, coordinates())
        || noise_factor
            .iter_stored()
            .any(|(_, _, entry)| depends_on(entry, coordinates()))
    {
        return Err(BackwardError::CoordinateDependentNoise);
    }

    let drift = corrected_drift(objective, states, &step)?;
    let root = Expr::pow_rational(step, BigRational::new(1.into(), 2.into()))?;
    let drivers = noise_factor.columns();
    let scaling = SymbolicExprMatrix::from_triplets(
        drivers,
        drivers,
        (0..drivers).map(|i| (i, i, root.clone())),
    )?;
    Ok(SdeSystem::new(
        states.to_vec(),
        time,
        SdeConvention::Ito,
        drift,
        noise_factor.mul(&scaling)?,
    )?)
}

/// Returns the exact rate `r = log(1 - h λ) / h` for the quadratic mode
/// `f(x) = λ(x - x*)² / 2 + const`, with real constant curvature `λ`.
///
/// For `h > 0` and `1 - h λ > 0`, `ẋ = r(x - x*)` has time-`h`
/// multiplier `exp(h r) = 1 - h λ`, exactly the GD update about `x*`.
/// This also applies modewise to a real symmetric quadratic Hessian in an
/// orthonormal eigenbasis. Zero and negative Euler multipliers have no real
/// scalar exponential embedding. Undecided positivity is a domain condition.
pub fn quadratic_flow_rate(curvature: &Expr, step: &Expr) -> Result<Expr, BackwardError> {
    let step = positive(step, BackwardError::NonPositiveStep)?;
    let multiplier = Expr::add([
        Expr::integer(1),
        Expr::mul([Expr::integer(-1), step.clone(), curvature.clone()]),
    ]);
    let multiplier = positive(&multiplier, BackwardError::NonPositiveMultiplier)?;
    Ok(Expr::mul([Expr::pow(step, -1)?, ln(multiplier)]))
}

fn validate_states(states: &[Symbol]) -> Result<(), BackwardError> {
    if states.is_empty() || states.iter().collect::<BTreeSet<_>>().len() != states.len() {
        return Err(BackwardError::InvalidStates);
    }
    Ok(())
}

fn corrected_drift(
    objective: &Expr,
    states: &[Symbol],
    step: &Expr,
) -> Result<Vec<Expr>, DifferentiationError> {
    let gradient = gradient(objective, states)?;
    let regularizer = gradient_regularizer(&gradient);
    states
        .iter()
        .zip(gradient)
        .map(|(state, df)| {
            let dr = differentiate(&regularizer, state)?;
            Ok(Expr::mul([
                Expr::integer(-1),
                Expr::add([df, Expr::mul([step.clone(), dr])]),
            ]))
        })
        .collect()
}

fn gradient(objective: &Expr, states: &[Symbol]) -> Result<Vec<Expr>, DifferentiationError> {
    states
        .iter()
        .map(|state| differentiate(objective, state))
        .collect()
}

fn gradient_regularizer(gradient: &[Expr]) -> Expr {
    let squares = gradient.iter().map(|g| Expr::mul([g.clone(), g.clone()]));
    let quarter = Expr::from_normalized_rational(BigRational::new(1.into(), 4.into()));
    Expr::mul([quarter, Expr::add(squares)])
}

fn checked_step<'a>(
    step: &Expr,
    coordinates: impl IntoIterator<Item = &'a Symbol>,
) -> Result<Expr, BackwardError> {
    if depends_on(step, coordinates) {
        return Err(BackwardError::StepDependsOnCoordinates);
    }
    positive(step, BackwardError::NonPositiveStep)
}

fn depends_on<'a>(expression: &Expr, coordinates: impl IntoIterator<Item = &'a Symbol>) -> bool {
    let symbols = free_symbols(expression);
    coordinates
        .into_iter()
        .any(|coordinate| symbols.contains(coordinate))
}

fn positive(value: &Expr, error: BackwardError) -> Result<Expr, BackwardError> {
    let unguarded = value.without_conditions();
    match Assumptions::new().decide_guard(&Predicate::positive(unguarded.clone())) {
        GuardResult::True => Ok(value.clone()),
        GuardResult::False => Err(error),
        GuardResult::Unknown => Ok(value.with_domain_condition(DomainCondition::predicate(
            REAL_POSITIVE_DOMAIN_PREDICATE,
            [unguarded],
        ))),
    }
}

#[cfg(test)]
mod tests {
    use symrs::{ExprExt, exp, parse_expr, simplify_elementary};

    use super::*;

    #[test]
    fn implicit_regularizer_and_modified_flow_match_euler_through_quadratic_order() {
        let states = [Symbol::new("x"), Symbol::new("y")];
        let objective = expr("x^2*y + 1/3*y^3");
        let h = expr("h");
        let regularizer = implicit_regularizer(&objective, &states).unwrap();
        assert_identity(&regularizer, &expr("x^2*y^2 + 1/4*(x^2+y^2)^2"));

        let corrected = modified_objective(&objective, &states, &h).unwrap();
        assert_identity(
            &corrected,
            &expr("x^2*y + 1/3*y^3 + h*(x^2*y^2+1/4*(x^2+y^2)^2)"),
        );
        assert!(
            corrected
                .domain_conditions()
                .contains(&positive_condition(&h))
        );

        let drift = modified_gradient_flow(&objective, &states, &h).unwrap();
        // Add h Db b / 2, the contribution of the leading drift to the flow expansion.
        assert_identity(
            &Expr::add([drift[0].clone(), expr("h*(x^3 + 3*x*y^2)")]),
            &expr("-2*x*y"),
        );
        assert_identity(
            &Expr::add([drift[1].clone(), expr("h*(3*x^2*y + y^3)")]),
            &expr("-(x^2+y^2)"),
        );
    }

    #[test]
    fn a_state_independent_step_is_not_differentiated() {
        let h = Expr::apply("fixed_step", [expr("p")]);
        let drift = modified_gradient_flow(&expr("x^2"), &[Symbol::new("x")], &h).unwrap();
        assert_identity(
            &drift[0],
            &Expr::add([expr("-2*x"), Expr::mul([expr("-2*x"), h.clone()])]),
        );
        assert!(
            drift[0]
                .domain_conditions()
                .contains(&positive_condition(&h))
        );
    }

    #[test]
    fn sgd_matches_the_weak_second_coefficient_with_correlated_noise() {
        let states = [Symbol::new("x"), Symbol::new("y")];
        let time = Symbol::new("t");
        let h = expr("h");
        let factor =
            SymbolicExprMatrix::from_rows(vec![vec![expr("p")], vec![Expr::integer(-2)]]).unwrap();
        let modified =
            modified_sgd(&expr("x^2*y + 1/3*y^3"), &states, &h, time.clone(), &factor).unwrap();
        let covariance = modified.covariance().unwrap();
        assert_eq!(covariance.shape(), (2, 2));
        assert!(
            covariance
                .domain_conditions()
                .contains(&positive_condition(&h))
        );
        for (row, entries) in [["h*p^2", "-2*h*p"], ["-2*h*p", "4*h"]].iter().enumerate() {
            for (column, entry) in entries.iter().enumerate() {
                assert_identity(&covariance.entry(row, column).unwrap(), &expr(entry));
            }
        }

        let leading = SdeSystem::new(
            states.to_vec(),
            time,
            SdeConvention::Ito,
            vec![expr("-2*x*y"), expr("-(x^2+y^2)")],
            SymbolicExprMatrix::zeros(2, 0).unwrap(),
        )
        .unwrap();
        let observable = expr("x^2*y + x*y^2");
        let l0 = leading.infinitesimal_generator(&observable).unwrap();
        let lh = modified.infinitesimal_generator(&observable).unwrap();
        let l0_squared = leading.infinitesimal_generator(&l0).unwrap();
        let sde_increment_over_h = Expr::add([lh, Expr::mul([expr("1/2*h"), l0_squared])]);
        let sgd_increment_over_h = Expr::add([
            l0,
            expr("h*(((2*x*y)^2+p^2)*y + (2*x*y*(x^2+y^2)-2*p)*(2*x+2*y) + ((x^2+y^2)^2+4)*x)"),
        ]);
        assert_identity(&sde_increment_over_h, &sgd_increment_over_h);
    }

    #[test]
    fn sgd_retains_noise_domain_even_for_omitted_zeros() {
        let condition = DomainCondition::NonZero(expr("p"));
        let zero = Expr::integer(0).with_domain_condition(condition.clone());
        let factor = SymbolicExprMatrix::from_rows(vec![vec![zero]]).unwrap();
        let modified = modified_sgd(
            &expr("x^2"),
            &[Symbol::new("x")],
            &expr("h"),
            Symbol::new("t"),
            &factor,
        )
        .unwrap();
        let covariance = modified.covariance().unwrap();
        assert_eq!(covariance.stored_entries(), 0);
        assert!(covariance.domain_conditions().contains(&condition));
    }

    #[test]
    fn quadratic_mode_exponentiates_to_the_exact_euler_multiplier() {
        let h = expr("h");
        let lambda = expr("lambda");
        let rate = quadratic_flow_rate(&lambda, &h).unwrap();
        let multiplier = expr("1-h*lambda");
        assert!(rate.domain_conditions().contains(&positive_condition(&h)));
        assert!(
            rate.domain_conditions()
                .contains(&positive_condition(&multiplier))
        );
        let flow = simplify_elementary(&exp(Expr::mul([h.clone(), rate]))).unwrap();
        assert_identity(&flow, &multiplier);

        let zero_rate = quadratic_flow_rate(&Expr::integer(0), &h).unwrap();
        let unchanged = simplify_elementary(&exp(Expr::mul([h, zero_rate]))).unwrap();
        assert_identity(&unchanged, &Expr::integer(1));
    }

    #[test]
    fn deterministic_construction_rejects_invalid_coordinates_steps_and_functions() {
        let x = Symbol::new("x");
        let states = [x.clone()];
        let f = expr("x^2");
        assert_eq!(
            implicit_regularizer(&f, &[]),
            Err(BackwardError::InvalidStates)
        );
        assert_eq!(
            implicit_regularizer(&f, &[x.clone(), x]),
            Err(BackwardError::InvalidStates)
        );
        let state_dependent_step =
            Expr::integer(1).with_domain_condition(DomainCondition::NonZero(expr("x")));
        for step in [expr("x^2"), state_dependent_step] {
            assert_eq!(
                modified_objective(&f, &states, &step),
                Err(BackwardError::StepDependsOnCoordinates)
            );
        }
        for step in [expr("0"), expr("-1/4"), expr("-1-h^2")] {
            assert_eq!(
                modified_gradient_flow(&f, &states, &step),
                Err(BackwardError::NonPositiveStep)
            );
        }
        assert!(matches!(
            implicit_regularizer(&Expr::apply("unknown_objective", [expr("x")]), &states),
            Err(BackwardError::Differentiation(_))
        ));
        for lambda in [expr("2"), expr("3")] {
            assert_eq!(
                quadratic_flow_rate(&lambda, &expr("1/2")),
                Err(BackwardError::NonPositiveMultiplier)
            );
        }
    }

    #[test]
    fn sgd_checks_autonomy_and_uses_sde_shape_validation() {
        let x = Symbol::new("x");
        let t = Symbol::new("t");
        let states = [x.clone()];
        let objective = expr("x^2");
        let h = expr("h");
        let factor = SymbolicExprMatrix::identity(1).unwrap();
        assert_eq!(
            modified_sgd(&expr("x*t"), &states, &h, t.clone(), &factor),
            Err(BackwardError::TimeDependentObjective)
        );
        assert_eq!(
            modified_sgd(&objective, &states, &expr("t"), t.clone(), &factor),
            Err(BackwardError::StepDependsOnCoordinates)
        );
        let state_guarded_zero =
            Expr::integer(0).with_domain_condition(DomainCondition::NonZero(expr("x")));
        for entry in [expr("x"), expr("t"), state_guarded_zero] {
            let varying = SymbolicExprMatrix::from_rows(vec![vec![entry]]).unwrap();
            assert_eq!(
                modified_sgd(&objective, &states, &h, t.clone(), &varying),
                Err(BackwardError::CoordinateDependentNoise)
            );
        }
        assert_eq!(
            modified_sgd(&Expr::integer(0), &states, &h, x, &factor),
            Err(BackwardError::Sde(SdeError::InvalidCoordinates))
        );
        assert!(matches!(
            modified_sgd(
                &objective,
                &states,
                &h,
                t,
                &SymbolicExprMatrix::identity(2).unwrap()
            ),
            Err(BackwardError::Sde(SdeError::Shape {
                states: 1,
                rows: 2,
                ..
            }))
        ));
    }

    fn expr(source: &str) -> Expr {
        parse_expr(source)
            .unwrap_or_else(|error| panic!("invalid test expression {source:?}: {error}"))
    }

    fn assert_identity(actual: &Expr, expected: &Expr) {
        let residual = Expr::add([
            actual.clone(),
            Expr::mul([Expr::integer(-1), expected.clone()]),
        ]);
        let expanded = residual.expand().unwrap();
        assert!(
            expanded.is_zero(),
            "{actual} != {expected}; residual: {expanded}"
        );
    }

    fn positive_condition(value: &Expr) -> DomainCondition {
        DomainCondition::predicate(REAL_POSITIVE_DOMAIN_PREDICATE, [value.clone()])
    }
}
