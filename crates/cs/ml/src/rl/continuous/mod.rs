//! Exact stochastic HJB expressions and stationary discounted entropy-regularized LQR.

use num_rational::BigRational;
use num_traits::{Signed, Zero};
use symrs::real_geometry::formula::RealFormula;
use symrs::{
    DifferentiationError, Expr, ExprError, Symbol, SymbolicExprMatrix, SymbolicMatrixError, abs,
    differentiate, exp, ln, pi,
};
use symrs_control::ControlError;
use symrs_control::riccati::{solve_lqr, verify_lqr_candidate};
use symrs_sde::{SdeConvention, SdeError, SdeSystem};
use thiserror::Error;

/// Failures when constructing exact continuous-time control formulas.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum ContinuousRlError {
    #[error("the finite action set must not be empty")]
    EmptyActions,
    #[error("{0} must be a positive rational")]
    NonPositiveRate(&'static str),
    #[error("{0} dimensions do not match the state dimension")]
    Shape(&'static str),
    #[error("the supplied Riccati matrix is not unconditionally certified")]
    UncertifiedRiccatiMatrix,
    #[error(transparent)]
    Sde(#[from] SdeError),
    #[error(transparent)]
    Differentiation(#[from] DifferentiationError),
    #[error(transparent)]
    Control(#[from] ControlError),
    #[error(transparent)]
    Matrix(#[from] SymbolicMatrixError),
    #[error(transparent)]
    Expression(#[from] ExprError),
}

/// The drift, diffusion and running reward for one action on common state/time coordinates.
#[derive(Clone, Debug)]
pub struct HjbAction {
    convention: SdeConvention,
    drift: Vec<Expr>,
    diffusion: SymbolicExprMatrix,
    reward: Expr,
}

impl HjbAction {
    /// Specifies one action. Its coefficient shapes are checked against the HJB model.
    #[must_use]
    pub fn new(
        convention: SdeConvention,
        drift: Vec<Expr>,
        diffusion: SymbolicExprMatrix,
        reward: Expr,
    ) -> Self {
        Self {
            convention,
            drift,
            diffusion,
            reward,
        }
    }
}

/// A reward-maximizing discounted diffusion control problem with finitely many actions.
#[derive(Clone, Debug)]
pub struct FiniteActionHjb {
    time: Symbol,
    discount: Expr,
    actions: Vec<(SdeSystem, Expr)>,
}

impl FiniteActionHjb {
    /// Constructs one checked diffusion per action, all using the given coordinates.
    ///
    /// # Errors
    /// Rejects an empty action set, a nonpositive discount, or an invalid action diffusion.
    pub fn new(
        states: &[Symbol],
        time: Symbol,
        discount: BigRational,
        actions: Vec<HjbAction>,
    ) -> Result<Self, ContinuousRlError> {
        if actions.is_empty() {
            return Err(ContinuousRlError::EmptyActions);
        }
        let discount = Expr::from_normalized_rational(positive_rate(discount, "discount")?);
        let actions = actions
            .into_iter()
            .map(|action| {
                let system = SdeSystem::new(
                    states.to_vec(),
                    time.clone(),
                    action.convention,
                    action.drift,
                    action.diffusion,
                )?;
                Ok((system, action.reward))
            })
            .collect::<Result<_, SdeError>>()?;
        Ok(Self {
            time,
            discount,
            actions,
        })
    }

    /// Substitutes a real value candidate `V`, differentiable in time and twice in state.
    /// The SDE generator is spatial only; this method adds `∂ₜV − ρV` once,
    /// outside the action maximum or log-sum-exp.
    ///
    /// # Errors
    /// Propagates unsupported differentiation or generator operations.
    pub fn residual(&self, value: &Expr) -> Result<HjbResidual, ContinuousRlError> {
        let candidates = self
            .actions
            .iter()
            .map(|(system, reward)| Ok(reward + system.infinitesimal_generator(value)?))
            .collect::<Result<_, SdeError>>()?;
        let dt = if value.contains_symbol(&self.time) {
            differentiate(value, &self.time)?
        } else {
            Expr::integer(0)
        };
        Ok(HjbResidual {
            common: dt - &self.discount * value,
            candidates,
        })
    }
}

/// A value candidate substituted into a finite-action stochastic HJB equation.
#[derive(Clone, Debug)]
pub struct HjbResidual {
    common: Expr,
    candidates: Vec<Expr>,
}

impl HjbResidual {
    /// Returns `rₐ + ℒₐV` in action order, with `ℒₐ` the spatial Itô generator.
    pub fn action_candidates(&self) -> &[Expr] {
        &self.candidates
    }

    /// Returns `∂ₜV − ρV + maxₐ(rₐ + ℒₐV)`; the HJB equation sets this to zero.
    /// The symbolic maximum uses `max(a,b) = (a+b+|a−b|)/2` for real scores.
    #[must_use]
    pub fn hard(&self) -> Expr {
        let half = half();
        let best = self
            .candidates
            .iter()
            .cloned()
            .reduce(|a, b| (&a + &b + abs(a - b)) * &half)
            .expect("the finite action set is nonempty");
        &self.common + best
    }

    /// Returns `∂ₜV − ρV + α log ∑ₐ exp((rₐ+ℒₐV)/α)` for a Shannon entropy
    /// reward bonus `α H(π)`. The sum uses counting measure, not a uniform prior.
    ///
    /// # Errors
    /// Rejects a temperature `α` that is not a positive rational.
    pub fn soft(&self, temperature: BigRational) -> Result<Expr, ContinuousRlError> {
        let alpha = positive_rate(temperature, "temperature")?;
        if let [only] = self.candidates.as_slice() {
            return Ok(&self.common + only);
        }
        let inverse_alpha = Expr::from_normalized_rational(alpha.recip());
        let partition = Expr::add(
            self.candidates
                .iter()
                .map(|candidate| exp(candidate * &inverse_alpha)),
        );
        Ok(&self.common + Expr::from_normalized_rational(alpha) * ln(partition))
    }
}

/// Discounted, stationary LQR with dynamics `dX=(AX+Bu)dt+ΣdW` and rate `ρ > 0`.
///
/// The objective minimizes the discounted `xᵀQx + uᵀRu` cost minus `α` times
/// differential entropy. Controls are unconstrained Lebesgue densities on `R^m`;
/// noise is additive and independent of control. Matrix symbols denote fixed
/// real parameters, not state or time coordinates.
#[derive(Debug)]
pub struct EntropyLqr<'a> {
    shifted_a: SymbolicExprMatrix,
    b: &'a SymbolicExprMatrix,
    q: &'a SymbolicExprMatrix,
    r: &'a SymbolicExprMatrix,
    noise: &'a SymbolicExprMatrix,
    discount: Expr,
    alpha: Expr,
}

/// Quadratic HJB candidate `V(x)=xᵀPx+c` and its pointwise minimizing Gaussian.
///
/// The CARE certificate concerns `A − BK − (ρ/2)I`, not `A − BK`. These
/// formulas do not certify unrestricted infinite-horizon optimality: that
/// requires appropriate admissibility and transversality hypotheses.
#[derive(Clone, Debug)]
pub struct EntropyLqrSolution {
    p: SymbolicExprMatrix,
    mean_gain: SymbolicExprMatrix,
    covariance: SymbolicExprMatrix,
    offset: Expr,
}

impl<'a> EntropyLqr<'a> {
    /// Prepares the CARE drift `A − (ρ/2)I`. Use zero noise columns for deterministic dynamics.
    ///
    /// # Errors
    /// Rejects nonpositive rates, non-square `A`, and `Σ` with the wrong row count.
    /// The CARE entrypoints check the remaining matrix shapes and weight conditions.
    pub fn new(
        a: &SymbolicExprMatrix,
        b: &'a SymbolicExprMatrix,
        q: &'a SymbolicExprMatrix,
        r: &'a SymbolicExprMatrix,
        noise: &'a SymbolicExprMatrix,
        discount: BigRational,
        temperature: BigRational,
    ) -> Result<Self, ContinuousRlError> {
        let discount = Expr::from_normalized_rational(positive_rate(discount, "discount")?);
        let alpha = Expr::from_normalized_rational(positive_rate(temperature, "temperature")?);
        if noise.rows() != a.rows() {
            return Err(ContinuousRlError::Shape("noise"));
        }
        let shifted_a = a.add(&diagonal(a.rows(), &(-(&discount * half())))?)?;
        Ok(Self {
            shifted_a,
            b,
            q,
            r,
            noise,
            discount,
            alpha,
        })
    }

    /// Solves and certifies the shifted CARE in exact radicals for one or two states
    /// with specialized rational `A`, `B`, `Q`, and `R`.
    ///
    /// # Errors
    /// Propagates exact CARE and matrix errors, including the inherited resource limits.
    pub fn solve(&self) -> Result<EntropyLqrSolution, ContinuousRlError> {
        let solution = solve_lqr(&self.shifted_a, self.b, self.q, self.r)?;
        self.assemble(solution.riccati_matrix())
    }

    /// Builds the Gaussian and value formulas only after an unconditional certificate
    /// for the supplied rational-function `P`. Unlike [`Self::solve`], this also
    /// permits higher orders within the control verifier's bounds.
    ///
    /// # Errors
    /// Rejects both false and conditional certificates. Propagates control and
    /// matrix errors; the normalizer requires a polynomial-entry determinant of `R`.
    pub fn certify_candidate(
        &self,
        p: &SymbolicExprMatrix,
    ) -> Result<EntropyLqrSolution, ContinuousRlError> {
        if verify_lqr_candidate(&self.shifted_a, self.b, self.q, self.r, p)? != RealFormula::True {
            return Err(ContinuousRlError::UncertifiedRiccatiMatrix);
        }
        self.assemble(p)
    }

    fn assemble(&self, p: &SymbolicExprMatrix) -> Result<EntropyLqrSolution, ContinuousRlError> {
        let m = self.r.rows();
        let r_inverse = self.r.inverse()?;
        let half_alpha = &self.alpha * half();
        let mean_gain = diagonal(m, &Expr::integer(-1))?
            .mul(&r_inverse)?
            .mul(&self.b.transpose()?)?
            .mul(p)?;
        let covariance = diagonal(m, &half_alpha)?.mul(&r_inverse)?;
        let noise_covariance = self.noise.mul(&self.noise.transpose()?)?;
        let noise_cost = p.mul(&noise_covariance)?.trace()?;
        let normalizer_squared = Expr::pow(pi() * &self.alpha, m)?.div(&self.r.determinant()?)?;
        let offset = (noise_cost - half_alpha * ln(normalizer_squared)).div(&self.discount)?;
        Ok(EntropyLqrSolution {
            p: p.clone(),
            mean_gain,
            covariance,
            offset,
        })
    }
}

impl EntropyLqrSolution {
    /// Returns the certified quadratic coefficient `P`.
    pub fn riccati_matrix(&self) -> &SymbolicExprMatrix {
        &self.p
    }

    /// Returns the Gaussian mean `−R⁻¹BᵀPx` for a state column vector.
    ///
    /// # Errors
    /// Rejects a state of the wrong shape or propagates exact matrix errors.
    pub fn mean(
        &self,
        state: &SymbolicExprMatrix,
    ) -> Result<SymbolicExprMatrix, ContinuousRlError> {
        if state.shape() != (self.p.rows(), 1) {
            return Err(ContinuousRlError::Shape("state"));
        }
        Ok(self.mean_gain.mul(state)?)
    }

    /// Returns the state-independent control covariance `(α/2)R⁻¹`.
    pub fn control_covariance(&self) -> &SymbolicExprMatrix {
        &self.covariance
    }

    /// Returns `c = [tr(PΣΣᵀ) − (α/2) log((πα)^m / det R)] / ρ`.
    pub fn value_offset(&self) -> &Expr {
        &self.offset
    }
}

fn positive_rate(rate: BigRational, name: &'static str) -> Result<BigRational, ContinuousRlError> {
    if rate.denom().is_zero() || !rate.is_positive() {
        return Err(ContinuousRlError::NonPositiveRate(name));
    }
    Ok(rate.reduced())
}

fn half() -> Expr {
    Expr::from_normalized_rational(BigRational::new(1.into(), 2.into()))
}

fn diagonal(size: usize, value: &Expr) -> Result<SymbolicExprMatrix, SymbolicMatrixError> {
    SymbolicExprMatrix::from_triplets(size, size, (0..size).map(|i| (i, i, value.clone())))
}

#[cfg(test)]
mod tests;
