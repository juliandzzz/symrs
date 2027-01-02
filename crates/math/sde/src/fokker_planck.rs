//! Characteristic pullbacks and Hermite separation for the Itô forward equation.

use std::collections::BTreeSet;

use symrs::math::parametric::symbolic::{ExpansionError, SymbolicExpansion};
use symrs::math::{OrthogonalPolynomialError, hermite_he_polynomial};
use symrs::pde::{PdeAnalysisError, quasilinear::QuasilinearPde};
use symrs::{Expr, ExprError, ExprView, Symbol, check_cancelled, exp, substitute};
use thiserror::Error;

use crate::calculus::{SdeError, partial};
use crate::operators::{SdePde, SpatialOperator};

/// Failure to reduce or verify a Fokker–Planck equation.
#[derive(Clone, Debug, Eq, Error, PartialEq)]
#[non_exhaustive]
pub enum FokkerPlanckError {
    #[error("unsupported Fokker–Planck reduction: {0}")]
    Unsupported(&'static str),
    #[error("a separated mode needs one degree per state (expected {expected}, got {got})")]
    DegreeCount { expected: usize, got: usize },
    #[error("the candidate failed exact Fokker–Planck verification")]
    VerificationFailed,
    #[error(transparent)]
    Cancelled(#[from] symrs::Cancelled),
    #[error(transparent)]
    Sde(#[from] SdeError),
    #[error(transparent)]
    Pde(#[from] PdeAnalysisError),
    #[error(transparent)]
    Expression(#[from] ExprError),
    #[error(transparent)]
    Hermite(#[from] OrthogonalPolynomialError),
    #[error(transparent)]
    Expansion(#[from] ExpansionError),
}

impl SdePde {
    /// Evolves time-zero data along the drift characteristics `dxᵢ/dt = aᵢ xᵢ + cᵢ`.
    /// The density acquires the inverse flow Jacobian `exp(−t Σ aᵢ)`. For constant
    /// nonzero covariance, the initial data must be an exponential of an affine
    /// phase. These Laplace modes need not be normalizable probability densities.
    /// Correlated noise contributes the full transported quadratic form.
    ///
    /// # Errors
    /// Rejects backward equations, unsupported dynamics or initial data, and
    /// candidates whose forward residual cannot be proved zero.
    pub fn characteristic_solution(&self, initial: &Expr) -> Result<Expr, FokkerPlanckError> {
        let density = self.forward_coefficients()?.transport_density(initial)?;
        self.verify_density(density)
    }

    /// Builds the product of forward Ornstein–Uhlenbeck eigenfunctions of the
    /// requested degrees. For `bᵢ = aᵢ (xᵢ − μᵢ)`, `vᵢ = −Dᵢᵢ/(2 aᵢ)` the monic
    /// Hermite factor multiplies `exp(−(xᵢ − μᵢ)²/(2 vᵢ) + nᵢ aᵢ t)`.
    /// The zero mode is an unnormalized stationary Gaussian for `vᵢ > 0`;
    /// higher modes are signed. Symbolic divisions retain their nonzero guards.
    ///
    /// # Errors
    /// Requires a forward equation with diagonal affine drift, constant diagonal
    /// covariance, nonzero slopes and variances, and one degree per state.
    /// Each separated equation must have exactly zero residual.
    pub fn separated_mode(&self, degrees: &[usize]) -> Result<Expr, FokkerPlanckError> {
        let density = self.forward_coefficients()?.hermite_product(degrees)?;
        self.verify_density(density)
    }

    fn forward_coefficients(&self) -> Result<&SpatialOperator, FokkerPlanckError> {
        check_cancelled()?;
        self.forward_operator()
            .ok_or(FokkerPlanckError::Unsupported("backward equation"))
    }

    fn verify_density(&self, density: Expr) -> Result<Expr, FokkerPlanckError> {
        let residual = self.residual(&density)?;
        if !residual.is_zero() {
            return Err(FokkerPlanckError::VerificationFailed);
        }
        Ok(density.with_conditions(residual.domain_conditions().iter().cloned()))
    }
}

impl SpatialOperator {
    fn transport_density(&self, initial: &Expr) -> Result<Expr, FokkerPlanckError> {
        if initial.contains_symbol(&self.time) {
            return Err(FokkerPlanckError::Unsupported(
                "initial data depend on time",
            ));
        }
        let slopes = self.diagonal_slopes()?;
        let feet = self.drift_characteristics()?.curves(&self.time)?;
        let positions = feet.initial_positions();
        let shift = self
            .states
            .iter()
            .cloned()
            .map(Expr::from)
            .zip(positions.iter().cloned())
            .collect();
        let time = Expr::from(self.time.clone());
        let mut phase = -Expr::add(slopes.iter().cloned()) * &time;
        if self.covariance.stored_entries() != 0 {
            phase += self.noise_phase(initial, positions, &slopes)?;
        }
        let transported = substitute(initial, &shift)?;
        let density = (transported * exp(phase))
            .with_conditions(self.covariance.domain_conditions().iter().cloned());
        Ok(density)
    }

    fn hermite_product(&self, degrees: &[usize]) -> Result<Expr, FokkerPlanckError> {
        if degrees.len() != self.states.len() {
            return Err(FokkerPlanckError::DegreeCount {
                expected: self.states.len(),
                got: degrees.len(),
            });
        }
        if self.covariance.iter_stored().any(|(i, j, _)| i != j) {
            return Err(FokkerPlanckError::Unsupported(
                "separation requires diagonal covariance",
            ));
        }
        let slopes = self.diagonal_slopes()?;
        let mut factors = Vec::with_capacity(degrees.len());
        for (i, (&degree, slope)) in degrees.iter().zip(slopes).enumerate() {
            check_cancelled()?;
            let diffusion = self
                .covariance
                .get(i, i)
                .ok_or(FokkerPlanckError::Unsupported("missing diagonal diffusion"))?;
            if slope.is_zero() {
                return Err(FokkerPlanckError::Unsupported(
                    "zero drift slope in Hermite mode",
                ));
            }
            let offset = self.first[i].div(&slope)?;
            let variance = diffusion.div(&(-2 * &slope))?;
            let polynomial = monic_hermite(degree, &self.states[i], &offset, &variance)?;
            let phase = (&offset * &self.first[i]).div(diffusion)?
                + Expr::integer(degree) * slope * Expr::from(self.time.clone());
            factors.push(polynomial * exp(phase));
        }
        Ok(Expr::mul(factors).with_conditions(self.covariance.domain_conditions().iter().cloned()))
    }

    fn diagonal_slopes(&self) -> Result<Vec<Expr>, FokkerPlanckError> {
        for (_, _, covariance) in self.covariance.iter_stored() {
            check_cancelled()?;
            if !self.parameter(covariance) {
                return Err(FokkerPlanckError::Unsupported("nonconstant covariance"));
            }
        }
        self.states
            .iter()
            .zip(&self.first)
            .map(|(state, drift)| {
                let slope = partial(drift, state)?;
                if !self.parameter(&slope)
                    || drift.contains_symbol(&self.time)
                    || self
                        .states
                        .iter()
                        .any(|x| x != state && drift.contains_symbol(x))
                {
                    return Err(FokkerPlanckError::Unsupported(
                        "drift must be diagonal affine",
                    ));
                }
                Ok(slope)
            })
            .collect()
    }

    fn parameter(&self, value: &Expr) -> bool {
        !value.contains_symbol(&self.time) && !self.states.iter().any(|x| value.contains_symbol(x))
    }

    fn drift_characteristics(&self) -> Result<QuasilinearPde, FokkerPlanckError> {
        let mut independent = self.states.clone();
        independent.push(self.time.clone());
        let mut coefficients = self.first.clone();
        coefficients.push(Expr::integer(1));
        let mut used = independent.iter().collect::<BTreeSet<_>>();
        used.extend(self.first.iter().flat_map(Expr::free_symbols_iter));
        let mut name = String::from("symrs::sde::density");
        while used.contains(&Symbol::new(&name)) {
            check_cancelled()?;
            name.push('_');
        }
        Ok(QuasilinearPde::new(
            independent,
            Symbol::new(name),
            coefficients,
            Expr::integer(0),
        )?)
    }

    // In the drift frame the diffusivity of pair (i,j) is Dᵢⱼ exp(−(aᵢ+aⱼ)t).
    // Its exact clock is t for resonant pairs, including pure translations.
    fn noise_phase(
        &self,
        initial: &Expr,
        positions: &[Expr],
        slopes: &[Expr],
    ) -> Result<Expr, FokkerPlanckError> {
        let ExprView::Function {
            function,
            args: [phase],
        } = initial.view()
        else {
            return Err(FokkerPlanckError::Unsupported(
                "diffusion needs exponential initial data",
            ));
        };
        if function.name() != "exp" {
            return Err(FokkerPlanckError::Unsupported(
                "diffusion needs exponential initial data",
            ));
        }
        let wave = self.gradient(phase)?;
        if !wave.iter().all(|k| self.parameter(k)) {
            return Err(FokkerPlanckError::Unsupported(
                "the Laplace phase must be affine",
            ));
        }
        let scales = positions
            .iter()
            .zip(&self.states)
            .map(|(y, x)| partial(y, x))
            .collect::<Result<Vec<_>, _>>()?;
        let mut terms = Vec::new();
        for (i, j, diffusion) in self.diffusion_terms() {
            check_cancelled()?;
            let weight = diffusion * &wave[i] * &wave[j];
            if weight.is_zero() {
                continue;
            }
            let rate = &slopes[i] + &slopes[j];
            let clock = if rate.is_zero() {
                Expr::from(self.time.clone())
            } else {
                (1 - &scales[i] * &scales[j]).div(&rate)?
            };
            terms.push(weight * clock);
        }
        Ok(Expr::add(terms))
    }
}

// Homogenize Heₙ(z) to v^(n/2) Heₙ(z/√v) without introducing a square-root branch.
fn monic_hermite(
    degree: usize,
    state: &Symbol,
    centered: &Expr,
    variance: &Expr,
) -> Result<Expr, FokkerPlanckError> {
    let basis = hermite_he_polynomial(degree, state)?;
    let ring = SymbolicExpansion::new(state, |node, s| node.as_symbol() == Some(s), Expr::is_zero);
    let mut terms = Vec::new();
    for (power, coefficient) in ring.polynomial(&basis)? {
        check_cancelled()?;
        let mut term = coefficient;
        if power != 0 {
            term *= Expr::pow(centered.clone(), power)?;
        }
        if power != degree {
            term *= Expr::pow(variance.clone(), (degree - power) / 2)?;
        }
        terms.push(term);
    }
    Ok(Expr::add(terms))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{SdeConvention, SdeSystem};
    use symrs::{
        CancellationToken, SymbolicExprMatrix, differentiate, expand, simplify_elementary,
        with_cancellation,
    };

    fn process(drift: Vec<Expr>, sigma: SymbolicExprMatrix) -> SdeSystem {
        let states = (0..drift.len())
            .map(|i| Symbol::new(format!("x{i}")))
            .collect();
        SdeSystem::new(states, Symbol::new("t"), SdeConvention::Ito, drift, sigma).unwrap()
    }

    fn x(i: usize) -> Expr {
        Expr::symbol(format!("x{i}"))
    }

    fn trace(value: &Expr) -> Expr {
        let at_zero = substitute(
            value,
            &[(Expr::symbol("t"), Expr::integer(0))]
                .into_iter()
                .collect(),
        )
        .unwrap();
        simplify_elementary(&at_zero).unwrap()
    }

    #[test]
    fn drift_only_characteristics_pull_back_joint_data_with_the_jacobian() {
        let model = process(
            vec![-2 * x(0), x(1), Expr::integer(3)],
            SymbolicExprMatrix::zeros(3, 0).unwrap(),
        );
        let pde = model.fokker_planck().unwrap();
        let initial = x(0) * x(1) + x(2);
        let transported = pde.characteristic_solution(&initial).unwrap();
        assert_eq!(trace(&transported), initial);
        assert!(pde.residual(&transported).unwrap().is_zero());
        let missing_jacobian = transported * exp(-Expr::symbol("t"));
        assert!(!pde.residual(&missing_jacobian).unwrap().is_zero());
    }

    #[test]
    fn correlated_laplace_mode_satisfies_the_original_flux_equation() {
        let sigma = SymbolicExprMatrix::from_rows(
            [[1, 0], [2, 1], [-1, 4]]
                .map(|r| r.map(Expr::integer).to_vec())
                .to_vec(),
        )
        .unwrap();
        let model = process(vec![-x(0), 2 * x(1) + 3, Expr::integer(4)], sigma);
        let pde = model.fokker_planck().unwrap();
        let initial = exp(x(0) - 2 * x(1) + 3 * x(2));
        let solution = pde.characteristic_solution(&initial).unwrap();
        assert_eq!(trace(&solution), initial);
        assert!(pde.residual(&solution).unwrap().is_zero());
        // Replay in divergence form, counting each ordered covariance entry.
        let mut flux = differentiate(&solution, model.time()).unwrap();
        for (state, drift) in model.states().iter().zip(model.drift()) {
            flux += differentiate(&(drift * &solution), state).unwrap();
        }
        let covariance = model.covariance().unwrap();
        for (i, j, value) in covariance.iter_stored() {
            let first = differentiate(&(value * &solution), &model.states()[i]).unwrap();
            flux -=
                Expr::rational(1, 2).unwrap() * differentiate(&first, &model.states()[j]).unwrap();
        }
        assert!(expand(&flux).unwrap().is_zero());
    }

    #[test]
    fn shared_noise_resonance_uses_the_linear_clock() {
        let sigma = SymbolicExprMatrix::from_rows(vec![vec![Expr::integer(1)]; 2]).unwrap();
        let pde = process(vec![2 * x(0), -2 * x(1)], sigma)
            .fokker_planck()
            .unwrap();
        let initial = exp(x(0) + x(1));
        let solution = pde.characteristic_solution(&initial).unwrap();
        assert_eq!(trace(&solution), initial);
        assert!(solution.domain_conditions().is_empty());
        assert!(pde.residual(&solution).unwrap().is_zero());
        assert!(
            !pde.residual(&(solution * exp(-Expr::symbol("t"))))
                .unwrap()
                .is_zero()
        );
    }

    #[test]
    fn shifted_anisotropic_ou_product_has_the_predicted_eigenvalue() {
        let drift = (0..4)
            .map(|i| Expr::integer(i + 1) * (Expr::integer(i + 1) - x(i)))
            .collect();
        let sigma =
            SymbolicExprMatrix::from_triplets(4, 4, (0..4).map(|i| (i, i, Expr::integer(i + 1))))
                .unwrap();
        let model = process(drift, sigma);
        let pde = model.fokker_planck().unwrap();
        let solution = pde.separated_mode(&[0, 1, 2, 3]).unwrap();
        assert!(pde.residual(&solution).unwrap().is_zero());
        assert_eq!(
            differentiate(&solution, model.time()).unwrap(),
            -20 * &solution
        );
        let gaussian = pde.separated_mode(&[0; 4]).unwrap();
        assert!(pde.residual(&gaussian).unwrap().is_zero());
        let centered = |i| x(i) - Expr::integer(i + 1);
        let h2 = centered(2).pow_i64(2).unwrap() - Expr::rational(3, 2).unwrap();
        let h3 = centered(3).pow_i64(3).unwrap() - 6 * centered(3);
        let expected = centered(1) * h2 * h3 * gaussian;
        let trace_error = expand(&(trace(&solution) - trace(&expected))).unwrap();
        assert!(trace_error.is_zero(), "{trace_error}");
    }

    #[test]
    fn symbolic_ou_modes_preserve_nonzero_parameter_guards() {
        let rate = Expr::symbol("a");
        let sigma = Expr::symbol("s");
        let model = process(
            vec![-&rate * (x(0) - Expr::symbol("mu"))],
            SymbolicExprMatrix::from_rows(vec![vec![sigma.clone()]]).unwrap(),
        );
        let pde = model.fokker_planck().unwrap();
        let mode = pde.separated_mode(&[2]).unwrap();
        assert!(!mode.domain_conditions().is_empty());
        let residual = pde.residual(&mode).unwrap();
        assert!(residual.is_zero(), "{residual}");
        assert!(substitute(&mode, &[(sigma, Expr::integer(0))].into_iter().collect()).is_err());
    }

    #[test]
    fn tensor_modes_scale_without_expanding_the_cartesian_product() {
        for dimensions in [8, 64, 128] {
            let drift = (0..dimensions).map(|i| -x(i)).collect();
            let pde = process(drift, SymbolicExprMatrix::identity(dimensions).unwrap())
                .fokker_planck()
                .unwrap();
            let solution = pde.separated_mode(&vec![4; dimensions]).unwrap();
            assert!(solution.contains_symbol(&Symbol::new(format!("x{}", dimensions - 1))));
            assert!(!solution.is_zero());
            assert!(pde.residual(&solution).unwrap().is_zero());
            let gaussian = pde.separated_mode(&vec![0; dimensions]).unwrap();
            assert!(pde.residual(&gaussian).unwrap().is_zero());
        }
    }

    #[test]
    fn reductions_reject_incompatible_inputs_and_honor_cancellation() {
        let coupled = process(vec![-x(0), x(0)], SymbolicExprMatrix::identity(2).unwrap());
        assert!(
            coupled
                .fokker_planck()
                .unwrap()
                .separated_mode(&[0, 0])
                .is_err()
        );
        let model = process(vec![-x(0)], SymbolicExprMatrix::identity(1).unwrap());
        let forward = model.fokker_planck().unwrap();
        assert!(
            model
                .backward_equation()
                .unwrap()
                .separated_mode(&[0])
                .is_err()
        );
        assert!(forward.separated_mode(&[]).is_err());
        assert!(forward.characteristic_solution(&exp(x(0) * x(0))).is_err());
        assert!(
            forward
                .characteristic_solution(&exp(Expr::symbol("t")))
                .is_err()
        );
        let token = CancellationToken::new();
        token.cancel();
        with_cancellation(&token, || {
            assert!(matches!(
                forward.separated_mode(&[5]),
                Err(FokkerPlanckError::Cancelled(_))
            ));
            assert!(matches!(
                forward.characteristic_solution(&x(0)),
                Err(FokkerPlanckError::Cancelled(_))
            ));
        });
    }
}
