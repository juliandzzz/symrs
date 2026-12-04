//! Itô path weights and classical equilibrium response identities.

use symrs::{
    DifferentiationError, DomainCondition, Expr, PredicateDecision, REAL_POSITIVE_DOMAIN_PREDICATE,
    Symbol, differentiate, exact_equal, is_exact_positive, simplify_full,
};
use symrs_sde::{SdeError, SdeSystem};
use thiserror::Error;

/// Failure to construct a path weight or evaluate a response identity.
#[derive(Clone, Debug, Eq, PartialEq, Error)]
#[non_exhaustive]
pub enum ResponseError {
    #[error("the velocity and response vectors have different lengths ({velocities} and {fields})")]
    FieldShape { velocities: usize, fields: usize },
    #[error("thermal energy must be strictly positive")]
    NonPositiveThermalEnergy,
    #[error("equilibrium thermal energy must be independent of the lag")]
    LagDependentThermalEnergy,
    #[error(transparent)]
    Sde(#[from] SdeError),
    #[error(transparent)]
    Differentiation(#[from] DifferentiationError),
}

/// Result of testing the positive-lag fluctuation–dissipation identity.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct FdtCheck {
    residual: Expr,
    decision: PredicateDecision,
}

impl FdtCheck {
    /// The simplified residual `k_B T * R(τ) + dC(τ)/dτ`, with its domain restrictions.
    #[must_use]
    pub fn residual(&self) -> &Expr {
        &self.residual
    }

    /// Whether the residual is exactly zero on its stated domain.
    /// `Unknown` means the symbolic check did not establish equality or inequality.
    #[must_use]
    pub fn decision(&self) -> PredicateDecision {
        self.decision
    }
}

/// Evaluates the bulk Martin–Siggia–Rose–Janssen–De Dominicis action density.
///
/// The SDE is put in Itô form `dx = a dt + B dW`, with independent standard
/// Brownian increments `E[dW_k dW_l] = δ_kl dt`. For `Q = B Bᵀ`, this returns
/// `pᵀ(v - a) - pᵀ Q p / 2`, in the `exp(-S)` convention with each response
/// field `p` integrated along an imaginary contour. Averaging the Fourier
/// constraint over each prepoint Gaussian increment gives the quadratic term
/// without an extra drift Jacobian or an inverse of `Q`.
///
/// Both input slices are in SDE state order. For the formal path integral,
/// `v` denotes the path velocity and `p` is independent of the model coordinates.
/// The returned density can also be evaluated at arbitrary expressions. The
/// initial law and endpoint terms are not part of this bulk density.
///
/// # Errors
/// Returns an error if either slice has the wrong length or the SDE local
/// Laplace symbol cannot be evaluated.
pub fn msrjd_integrand(
    system: &SdeSystem,
    velocities: &[Expr],
    response_fields: &[Expr],
) -> Result<Expr, ResponseError> {
    if velocities.len() != response_fields.len() {
        return Err(ResponseError::FieldShape {
            velocities: velocities.len(),
            fields: response_fields.len(),
        });
    }

    let symbol = system.local_laplace_symbol(response_fields)?;
    let kinetic = velocities
        .iter()
        .zip(response_fields)
        .map(|(velocity, response)| Expr::mul([velocity.clone(), response.clone()]));
    Ok(Expr::add(
        kinetic.chain([Expr::mul([Expr::integer(-1), symbol])]),
    ))
}

/// Checks `k_B T * R_AB(τ) = -dC_AB(τ)/dτ` at strictly positive lag.
///
/// Supply the equilibrium connected correlation `C_AB(τ) = ⟨A(s+τ)B(s)⟩_c`
/// and the causal response of `A(s+τ)` to `h(s)` with the perturbing energy
/// `-h(s)B`. Use their positive-lag branches, not a step or delta function at
/// the origin. The test is conditional on the supplied functions’ domains and
/// does not establish equilibrium, causality, or equal-time behavior.
///
/// # Errors
/// Returns an error if the thermal energy is provably nonpositive or depends
/// on the lag, or if the correlation cannot be symbolically differentiated.
pub fn check_equilibrium_fdt(
    lag: &Symbol,
    thermal_energy: &Expr,
    response: &Expr,
    correlation: &Expr,
) -> Result<FdtCheck, ResponseError> {
    if thermal_energy.contains_symbol(lag) {
        return Err(ResponseError::LagDependentThermalEnergy);
    }
    let energy_sign = is_exact_positive(thermal_energy);
    if thermal_energy.is_zero() || energy_sign == PredicateDecision::False {
        return Err(ResponseError::NonPositiveThermalEnergy);
    }

    let slope = differentiate(correlation, lag)?;
    let residual = simplify_full(
        &Expr::add([Expr::mul([thermal_energy.clone(), response.clone()]), slope]),
        None,
    )
    .with_domain_condition(positive_domain(Expr::symbol(lag.name())));
    let residual = if energy_sign == PredicateDecision::Unknown {
        residual.with_domain_condition(positive_domain(thermal_energy.clone()))
    } else {
        residual
    };
    let zero = Expr::integer(0).with_conditions(residual.domain_conditions().iter().cloned());
    let decision = exact_equal(&residual, &zero);
    Ok(FdtCheck { residual, decision })
}

fn positive_domain(value: Expr) -> DomainCondition {
    DomainCondition::predicate(REAL_POSITIVE_DOMAIN_PREDICATE, [value])
}

#[cfg(test)]
mod tests;
