//! Exact stochastic HJB expressions and stationary discounted entropy-regularized LQR.

use num_rational::BigRational;
use num_traits::{Signed, Zero};
use symrs::math::{DifferentiationError, SymbolicMatrixError};
use symrs::real_geometry::formula::RealFormula;
use symrs::{Expr, ExprError, Symbol, SymbolicExprMatrix, abs, differentiate, exp, ln, pi};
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
mod tests {
    use super::*;
    use symrs::Polynomial;

    #[test]
    fn hjb_adds_time_once_and_uses_the_ito_generator_for_stratonovich_actions() {
        let x = Expr::symbol("x");
        let t = Expr::symbol("t");
        let x_squared = x.pow_i64(2).unwrap();
        let value = t.pow_i64(2).unwrap() + &x_squared;
        let model = scalar_hjb(vec![HjbAction::new(
            SdeConvention::Stratonovich,
            vec![t.clone()],
            matrix([[x.clone()]]),
            n(3),
        )]);
        let residual = model.residual(&value).unwrap();
        // The drift correction contributes x² and the second derivative contributes x².
        let expected_action = 3 + 2 * &t * &x + 2 * &x_squared;
        let [action] = residual.action_candidates() else {
            panic!("expected one action");
        };
        assert!(
            Polynomial::from_expr(&(action - expected_action))
                .unwrap()
                .is_zero()
        );
        let expected = 3 + 2 * &t * &x + 2 * &t - 2 * t.pow_i64(2).unwrap();
        assert!(
            Polynomial::from_expr(&(residual.hard() - &expected))
                .unwrap()
                .is_zero()
        );
        assert!(
            Polynomial::from_expr(&(residual.soft(rate(5)).unwrap() - expected))
                .unwrap()
                .is_zero()
        );
        assert!(matches!(
            residual.soft(rate(0)),
            Err(ContinuousRlError::NonPositiveRate("temperature"))
        ));
    }

    #[test]
    fn hard_and_shannon_soft_hjb_combine_the_same_ordered_actions() {
        let x = Expr::symbol("x");
        let t = Expr::symbol("t");
        let left = x.clone();
        let right = 1 - &x;
        let model = scalar_hjb(vec![stationary(left.clone()), stationary(right.clone())]);
        let residual = model.residual(&t).unwrap();
        assert_eq!(residual.action_candidates(), &[left.clone(), right.clone()]);
        let common = 1 - 2 * &t;
        assert_eq!(
            residual.hard(),
            &common + frac(1, 2) * (1 + abs(&x - (1 - &x)))
        );
        assert_eq!(
            residual.soft(rate(2)).unwrap(),
            common + 2 * ln(exp(frac(1, 2) * &left) + exp(frac(1, 2) * &right))
        );
    }

    #[test]
    fn shannon_bonus_counts_distinct_actions_even_if_their_scores_tie() {
        let model = scalar_hjb(vec![stationary(n(5)), stationary(n(5)), stationary(n(5))]);
        let residual = model.residual(&n(0)).unwrap();
        assert_eq!(residual.soft(rate(2)).unwrap(), 2 * ln(3 * exp(frac(5, 2))));
    }

    #[test]
    fn hjb_rejects_empty_actions_invalid_discount_and_incompatible_sde_shapes() {
        let x = Symbol::new("x");
        let t = Symbol::new("t");
        assert!(matches!(
            FiniteActionHjb::new(std::slice::from_ref(&x), t.clone(), rate(1), vec![]),
            Err(ContinuousRlError::EmptyActions)
        ));
        assert!(matches!(
            FiniteActionHjb::new(
                std::slice::from_ref(&x),
                t.clone(),
                BigRational::new_raw(1.into(), 0.into()),
                vec![stationary(n(0))],
            ),
            Err(ContinuousRlError::NonPositiveRate("discount"))
        ));
        assert!(matches!(
            FiniteActionHjb::new(
                &[x],
                t,
                rate(1),
                vec![HjbAction::new(
                    SdeConvention::Ito,
                    vec![],
                    ints([[0]]),
                    n(0)
                )],
            ),
            Err(ContinuousRlError::Sde(SdeError::Shape { .. }))
        ));
    }

    #[test]
    fn scalar_lqr_uses_discount_shift_gaussian_factors_and_additive_noise_trace() {
        // A=4 and ρ=6 give A_shift=1, with P=3 and K=3. The physical drift
        // A-BK is positive; only the shifted closed loop is certified Hurwitz.
        let sigma = Expr::symbol("sigma");
        let (a, b, q, r, noise) = (
            ints([[4]]),
            ints([[1]]),
            ints([[3]]),
            ints([[1]]),
            matrix([[sigma.clone(), n(1)]]),
        );
        let problem = EntropyLqr::new(&a, &b, &q, &r, &noise, rate(6), rate(3)).unwrap();
        let solution = problem.solve().unwrap();
        assert_eq!(solution.riccati_matrix(), &ints([[3]]));
        let x = Expr::symbol("x");
        assert_eq!(
            solution.mean(&matrix([[x.clone()]])).unwrap(),
            matrix([[-3 * x]])
        );
        assert_eq!(solution.control_covariance(), &matrix([[frac(3, 2)]]));
        let expected_noise = 3 * (sigma.pow_i64(2).unwrap() + 1);
        let expected_offset = frac(1, 6) * (expected_noise - frac(3, 2) * ln(3 * pi()));
        assert_eq!(solution.value_offset(), &expected_offset);
        assert!(matches!(
            problem.certify_candidate(&ints([[-1]])),
            Err(ContinuousRlError::UncertifiedRiccatiMatrix)
        ));
        assert!(matches!(
            solution.mean(&ints([[1, 2]])),
            Err(ContinuousRlError::Shape("state"))
        ));
    }

    #[test]
    fn certified_higher_order_lqr_uses_the_control_dimension_in_the_normalizer() {
        let (a, b, q, r, noise) = (
            SymbolicExprMatrix::identity(3).unwrap(),
            ints([[2, 0], [0, 4], [0, 0]]),
            ints([[4, 0, 0], [0, 4, 0], [0, 0, 2]]),
            ints([[2, 0], [0, 8]]),
            SymbolicExprMatrix::zeros(3, 0).unwrap(),
        );
        let problem = EntropyLqr::new(&a, &b, &q, &r, &noise, rate(4), rate(4)).unwrap();
        assert!(matches!(
            problem.solve(),
            Err(ContinuousRlError::Control(ControlError::ClosedFormOrder))
        ));
        let solution = problem.certify_candidate(&a).unwrap();
        assert_eq!(solution.riccati_matrix(), &a);
        assert_eq!(
            solution.mean(&ints([[3], [4], [5]])).unwrap(),
            ints([[-3], [-2]])
        );
        assert_eq!(
            solution.control_covariance(),
            &matrix([[n(1), n(0)], [n(0), frac(1, 4)]])
        );
        let expected_offset = frac(-1, 2) * ln(frac(1, 16) * (4 * pi()).pow_i64(2).unwrap());
        assert_eq!(solution.value_offset(), &expected_offset);
    }

    #[test]
    fn lqr_does_not_promote_a_conditional_care_certificate_to_a_solution() {
        let (a, b, q, r, noise) = (
            ints([[0]]),
            ints([[0]]),
            matrix([[2 * Expr::symbol("q_parameter")]]),
            ints([[1]]),
            ints([[0]]),
        );
        let problem = EntropyLqr::new(&a, &b, &q, &r, &noise, rate(2), rate(1)).unwrap();
        assert!(matches!(
            problem.certify_candidate(&matrix([[Expr::symbol("q_parameter")]])),
            Err(ContinuousRlError::UncertifiedRiccatiMatrix)
        ));
    }

    #[test]
    fn lqr_validates_rates_noise_rows_and_control_dimensions() {
        let a = ints([[1]]);
        assert!(matches!(
            EntropyLqr::new(&a, &a, &a, &a, &a, rate(0), rate(1)),
            Err(ContinuousRlError::NonPositiveRate("discount"))
        ));
        assert!(matches!(
            EntropyLqr::new(&a, &a, &a, &a, &a, rate(1), rate(-1)),
            Err(ContinuousRlError::NonPositiveRate("temperature"))
        ));
        assert!(matches!(
            EntropyLqr::new(&a, &a, &a, &a, &ints([[1], [1]]), rate(1), rate(1)),
            Err(ContinuousRlError::Shape("noise"))
        ));
        let bad_b = ints([[1], [1]]);
        let problem = EntropyLqr::new(&a, &bad_b, &a, &a, &a, rate(1), rate(1)).unwrap();
        assert!(matches!(
            problem.solve(),
            Err(ContinuousRlError::Control(ControlError::Shape("B")))
        ));
    }

    fn scalar_hjb(actions: Vec<HjbAction>) -> FiniteActionHjb {
        FiniteActionHjb::new(&[Symbol::new("x")], Symbol::new("t"), rate(2), actions).unwrap()
    }

    fn stationary(reward: Expr) -> HjbAction {
        HjbAction::new(SdeConvention::Ito, vec![n(0)], ints([[0]]), reward)
    }

    fn rate(value: i32) -> BigRational {
        BigRational::from_integer(value.into())
    }

    fn n(value: i32) -> Expr {
        Expr::integer(value)
    }

    fn frac(numerator: i32, denominator: i32) -> Expr {
        Expr::rational(numerator, denominator).unwrap()
    }

    fn ints<const M: usize, const N: usize>(entries: [[i32; N]; M]) -> SymbolicExprMatrix {
        matrix(entries.map(|row| row.map(n)))
    }

    fn matrix<const M: usize, const N: usize>(entries: [[Expr; N]; M]) -> SymbolicExprMatrix {
        SymbolicExprMatrix::from_rows(entries.into_iter().map(Vec::from).collect()).unwrap()
    }
}
