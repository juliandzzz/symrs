//! Exact expressions for the first backward-error corrections of GD and additive-noise SGD.

use std::collections::BTreeSet;

use num_rational::BigRational;
use symrs::{
    Assumptions, DifferentiationError, DomainCondition, Expr, ExprError, GuardResult, Predicate,
    REAL_POSITIVE_DOMAIN_PREDICATE, Symbol, SymbolicExprMatrix, SymbolicMatrixError, differentiate,
    free_symbols, ln,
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
mod tests;
