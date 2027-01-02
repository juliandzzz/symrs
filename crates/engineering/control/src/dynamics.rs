//! Nonlinear state dynamics, sparse linearization and polynomial stability.

use std::collections::BTreeSet;

use num_rational::BigRational;
use num_traits::Signed;
use symrs::{Expr, Polynomial, PolynomialError, Symbol};
use symrs_sparse_ad::ad::{SparseAdLimits, SparseMatrix, sparse_jacobian_with_limits};
use symrs_sparse_ad::kernel::{KernelLanguage, SparseKernel, SparseStorage};
use symrs_verify::sos::{self, LyapunovCertificate, PutinarCertificate, SosError, SosOptions};

use crate::exact::{check_order, field};
use crate::nonlinear::lie_derivative;
use crate::{ControlError, Result};

/// `x′ = f(x, u)`. Inputs may include tunable parameters. For closed-loop
/// stability, supply the autonomous vector field after substituting feedback.
#[derive(Clone, Debug)]
pub struct StateDynamics {
    variables: Vec<Symbol>,
    rhs: SparseMatrix,
}

/// Exact identities for a supplied Lyapunov function on a neighborhood of zero.
#[derive(Clone, Debug)]
pub struct LyapunovProof {
    /// Certificate for `V − ε ‖x‖² ≥ 0`.
    pub positivity: PutinarCertificate,
    /// Certificate for `−∇V · f ≥ 0` (stability, not necessarily asymptotic stability).
    pub decrease: PutinarCertificate,
}

impl StateDynamics {
    /// One right-hand side per state. States and inputs must be disjoint and unique.
    pub fn new(states: &[Symbol], inputs: &[Symbol], dynamics: Vec<Expr>) -> Result<Self> {
        if states.is_empty() || states.len() != dynamics.len() {
            return Err(ControlError::Shape("state vector"));
        }
        let mut seen = BTreeSet::new();
        for variable in states.iter().chain(inputs) {
            if !seen.insert(variable) {
                return Err(ControlError::DuplicateState(variable.name().to_owned()));
            }
        }
        Ok(Self {
            variables: [states, inputs].concat(),
            rhs: SparseMatrix::column(dynamics)?,
        })
    }

    /// Returns `(∂f/∂x, ∂f/∂u)` in the declared orders. Limits apply to each block.
    pub fn sparse_state_jacobians(
        &self,
        limits: SparseAdLimits,
    ) -> Result<(SparseMatrix, SparseMatrix)> {
        let (states, inputs) = self.variables.split_at(self.rhs.values().len());
        Ok((
            sparse_jacobian_with_limits(self.rhs.values(), states, limits)?,
            sparse_jacobian_with_limits(self.rhs.values(), inputs, limits)?,
        ))
    }

    /// Emits all right-hand sides, including zeros. Arguments are states then inputs.
    pub fn emit_dynamics_kernel(
        &self,
        name: &str,
        language: KernelLanguage,
    ) -> Result<SparseKernel> {
        Ok(self
            .rhs
            .emit_kernel(&self.variables, name, language, SparseStorage::Csr)?)
    }

    /// One input column per state then control. Returns `[equation][point]`.
    pub fn eval_dynamics_batch(&self, columns: &[&[f64]]) -> Result<Vec<Vec<f64>>> {
        Ok(self.rhs.eval_batch_columns_f64(&self.variables, columns)?)
    }

    /// Searches for a polynomial `V` with `V ≥ ε ‖x‖²` and `V̇ ≤ 0` globally.
    /// The origin must be an equilibrium. `None` is inconclusive.
    pub fn synthesize_sos_lyapunov(
        &self,
        degree_bound: u32,
        epsilon: &BigRational,
        options: SosOptions,
    ) -> Result<Option<LyapunovCertificate>> {
        Ok(sos::synthesize_lyapunov(
            &self.variables,
            &self.autonomous_polynomials()?,
            degree_bound,
            epsilon,
            options,
        )?)
    }

    /// Certifies a candidate on `{x: gᵢ(x) ≥ 0}`. Each `gᵢ` must be strictly
    /// positive at zero, ensuring a neighborhood rather than a vacuous domain.
    /// An empty region list requests a global proof. `None` is inconclusive.
    pub fn verify_sos_lyapunov(
        &self,
        candidate: &Polynomial,
        epsilon: &BigRational,
        region: &[Polynomial],
        degree_bound: u32,
        options: SosOptions,
    ) -> Result<Option<LyapunovProof>> {
        let dynamics = self.autonomous_polynomials()?;
        if !epsilon.denom().is_positive() || !epsilon.is_positive() {
            return Err(SosError::Input("epsilon must be positive").into());
        }
        if std::iter::once(candidate)
            .chain(&dynamics)
            .chain(region)
            .flat_map(Polynomial::variables)
            .any(|s| !self.variables.contains(s))
        {
            return Err(SosError::Input("expected polynomials in state variables only").into());
        }
        if std::iter::once(candidate)
            .chain(&dynamics)
            .any(|p| constant(p).is_some())
        {
            return Err(SosError::Input("candidate and dynamics must vanish at zero").into());
        }
        if region
            .iter()
            .any(|g| !constant(g).is_some_and(Signed::is_positive))
        {
            return Err(SosError::Input("region must contain zero in its strict interior").into());
        }

        let norm = self
            .variables
            .iter()
            .map(|x| Expr::pow(Expr::symbol(x.name()), 2))
            .collect::<std::result::Result<Vec<_>, _>>()?;
        let margin = Expr::mul([Expr::from_normalized_rational(-epsilon), Expr::add(norm)]);
        let target = Polynomial::from_expr(&margin)?.add(candidate);
        let Some(positivity) =
            sos::putinar_certificate(&target, region, &[], degree_bound, options)?
        else {
            return Ok(None);
        };
        let lie = lie_derivative(&candidate.to_expr(), self.rhs.values(), &self.variables)?;
        let decrease = field(&lie)?.neg().to_polynomial()?;
        Ok(
            sos::putinar_certificate(&decrease, region, &[], degree_bound, options)?.map(
                |decrease| LyapunovProof {
                    positivity,
                    decrease,
                },
            ),
        )
    }

    fn autonomous_polynomials(&self) -> Result<Vec<Polynomial>> {
        if self.variables.len() != self.rhs.values().len() {
            return Err(SosError::Input("substitute feedback before checking stability").into());
        }
        check_order(self.variables.len())?;
        self.rhs
            .values()
            .iter()
            .map(|expr| {
                if !expr.domain_conditions().is_empty() {
                    return Err(PolynomialError::DomainRestricted.into());
                }
                Ok(field(expr)?.to_polynomial()?)
            })
            .collect()
    }
}

fn constant(p: &Polynomial) -> Option<&BigRational> {
    p.terms().next().and_then(|(powers, coefficient)| {
        powers
            .iter()
            .all(|&power| power == 0)
            .then_some(coefficient)
    })
}
