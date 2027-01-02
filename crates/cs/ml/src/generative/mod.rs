//! Exact diffusion paths, score and flow identities, and generative transport.

use symrs::ExprError;
use symrs::math::{DifferentiationError, SymbolicMatrixError};
use symrs_sde::SdeError;
use thiserror::Error;

mod diffusion;
pub mod entropic_transport;
mod gaussian;
pub mod gaussian_transport;
mod interpolant;
pub mod langevin;
mod score_matching;

pub use diffusion::DiffusionPath;
pub use gaussian::GaussianKernel;
pub use interpolant::StochasticInterpolant;
pub use score_matching::{
    denoising_score_loss, implicit_score_loss, likelihood_weighted_dsm, sliced_score_loss,
    standard_normal_terminal_kl,
};

/// Invalid inputs or an exact symbolic operation that could not be constructed.
#[derive(Clone, Debug, Eq, Error, PartialEq)]
pub enum GenerativeError {
    #[error("{parameter} must be strictly positive")]
    NonPositive { parameter: &'static str },
    #[error("times must be ordered and lie in the schedule domain")]
    TimeRange,
    #[error("coordinates must be distinct and probes independent of spatial coordinates")]
    InvalidCoordinates,
    #[error("expected {expected} spatial components, got {actual}; dimension must be nonzero")]
    Dimension { expected: usize, actual: usize },
    #[error(transparent)]
    Expression(#[from] ExprError),
    #[error(transparent)]
    Differentiation(#[from] DifferentiationError),
    #[error(transparent)]
    Matrix(#[from] SymbolicMatrixError),
    #[error(transparent)]
    Sde(#[from] SdeError),
}

fn check_dimension(expected: usize, actual: usize) -> Result<(), GenerativeError> {
    if expected == 0 || expected != actual {
        return Err(GenerativeError::Dimension { expected, actual });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use num_rational::BigRational;
    use num_traits::Zero;
    use symrs::{
        Expr, Symbol, differentiate, exp, expand, simplify_elementary, simplify_full, substitute,
    };

    use super::*;

    #[test]
    fn vp_linear_schedule_has_exact_transition_and_stationary_probability_flow() {
        let time = Symbol::new("t");
        let path = DiffusionPath::vp(time, rat(1, 1), rat(3, 1)).unwrap();
        let kernel = path.transition(&rat(1, 4), &rat(3, 4)).unwrap();
        let (a, v) = kernel.coefficients();
        assert_eq!(a, &exp(r(-1, 2)));
        assert_eq!(v, &(1 - exp(Expr::integer(-1))));

        let z = Symbol::new("x");
        let x = Expr::symbol(z.name());
        let s = -&x;
        let density = exp(r(-1, 2) * &x * &x);
        let ode = path
            .probability_flow(std::slice::from_ref(&z), &[s])
            .unwrap();
        assert_zero(&ode.drift()[0]);
        assert!(ode.covariance().unwrap().get(0, 0).is_none());

        let forward = path.forward_sde(&[z]).unwrap();
        let pde = forward.fokker_planck().unwrap();
        assert_zero(&pde.residual(&density).unwrap());
    }

    #[test]
    fn ve_and_edm_distinguish_initial_perturbation_and_noise_clock() {
        let t = Symbol::new("t");
        let ve = DiffusionPath::ve(t.clone(), rat(2, 1), rat(1, 2)).unwrap();
        assert_eq!(
            ve.transition(&rat(1, 3), &rat(2, 3))
                .unwrap()
                .coefficients(),
            (&Expr::integer(1), &(4 * (exp(r(2, 3)) - exp(r(1, 3))))),
        );
        assert_eq!(
            ve.kernel().coefficients().1,
            &(4 * (exp(Expr::symbol("t")) - 1)),
        );
        assert!(DiffusionPath::ve(t.clone(), rat(0, 1), rat(1, 1)).is_err());

        let edm = DiffusionPath::edm(t);
        assert_eq!(
            edm.transition(&rat(1, 2), &rat(5, 2))
                .unwrap()
                .signal_to_noise()
                .unwrap(),
            r(1, 6),
        );
        let dirac = edm.transition(&rat(0, 1), &rat(0, 1)).unwrap();
        assert!(
            dirac
                .log_density(&[Expr::integer(0)], &[Expr::integer(0)])
                .is_err()
        );
        assert!(edm.transition(&rat(3, 1), &rat(2, 1)).is_err());
    }

    #[test]
    fn invalid_raw_rational_parameters_and_times_return_errors() {
        let t = Symbol::new("t");
        let invalid = BigRational::new_raw(1.into(), 0.into());
        assert!(matches!(
            DiffusionPath::vp(t.clone(), rat(1, 1), invalid.clone()),
            Err(GenerativeError::Expression(
                symrs::ExprError::ZeroDenominator
            ))
        ));
        assert!(matches!(
            DiffusionPath::edm(t).transition(&rat(0, 1), &invalid),
            Err(GenerativeError::Expression(
                symrs::ExprError::ZeroDenominator
            ))
        ));
    }

    #[test]
    fn rectified_markov_transitions_compose_without_claiming_pathwise_equivalence() {
        let path = DiffusionPath::rectified(Symbol::new("t"));
        let a = path.transition(&rat(0, 1), &rat(1, 4)).unwrap();
        let b = path.transition(&rat(1, 4), &rat(1, 2)).unwrap();
        let c = path.transition(&rat(0, 1), &rat(1, 2)).unwrap();
        let ((a1, v1), (a2, v2)) = (a.coefficients(), b.coefficients());
        let (a3, v3) = c.coefficients();
        assert_eq!(&(a1 * a2), a3);
        assert_eq!(&(a2 * a2 * v1 + v2), v3);
        let endpoint = path.transition(&rat(0, 1), &rat(1, 1)).unwrap();
        let x = Expr::symbol("x");
        assert_eq!(endpoint.signal_to_noise().unwrap(), Expr::integer(0));
        assert!(
            endpoint
                .tweedie_mean(std::slice::from_ref(&x), &[-&x])
                .is_err()
        );
        assert!(
            path.reverse_sde(&[Symbol::new("x")], &[-x], &rat(1, 1), &Symbol::new("u"))
                .is_err()
        );
        assert!(path.transition(&rat(0, 1), &rat(5, 4)).is_err());
    }

    #[test]
    fn conditional_score_is_log_density_gradient_and_tweedie_inverts_gaussian_channel() {
        let kernel = DiffusionPath::rectified(Symbol::new("t"))
            .transition(&rat(0, 1), &rat(1, 2))
            .unwrap();
        let x = Expr::symbol("x");
        let xs = std::slice::from_ref(&x);
        let x0 = [Expr::symbol("x0")];
        let score = kernel.conditional_score(xs, &x0).unwrap();
        let gradient =
            differentiate(&kernel.log_density(xs, &x0).unwrap(), &Symbol::new("x")).unwrap();
        assert_zero(&(gradient - &score[0]));
        assert_zero(&(kernel.tweedie_mean(xs, &score).unwrap()[0].clone() - &x0[0]));

        // X0 ~ N(0, I) gives X_(1/2) ~ N(0, 1/2 I); the posterior mean is x.
        assert_zero(&(kernel.tweedie_mean(xs, &[-2 * &x]).unwrap()[0].clone() - &x));
        assert!(kernel.conditional_score(&[], &x0).is_err());
    }

    #[test]
    fn reverse_sde_uses_increasing_reverse_clock_and_correct_score_sign() {
        let path = DiffusionPath::edm(Symbol::new("t"));
        let x = Expr::symbol("x");
        let u = Expr::symbol("u");
        let states = [Symbol::new("x")];
        let score = [-&x * Expr::symbol("t")];
        let reverse = path
            .reverse_sde(&states, &score, &rat(2, 1), &Symbol::new("u"))
            .unwrap();
        assert_zero(&(&reverse.drift()[0] + 2 * (2 - &u) * (2 - &u) * x));
        let cov = reverse.covariance().unwrap();
        assert_zero(&(cov.get(0, 0).unwrap() - 2 * (2 - &u)));
        assert!(
            path.reverse_sde(&states, &[u], &rat(2, 1), &Symbol::new("u"))
                .is_err()
        );
    }

    #[test]
    fn flow_matching_targets_agree_after_conditioning_on_gaussian_noise() {
        let time = Symbol::new("t");
        let t = Expr::symbol("t");
        let x0 = [Expr::symbol("data")];
        let x1 = [Expr::symbol("noise")];
        let z = [Expr::symbol("z")];
        let straight =
            StochasticInterpolant::linear(time.clone(), &x0, &x1, Expr::integer(0)).unwrap();
        let (_, velocity) = straight.sample_and_velocity(&z).unwrap();
        assert_eq!(velocity, [&x1[0] - &x0[0]]);
        assert!(straight.conditional_velocity(&x0).is_err());

        let gamma = &t * (1 - &t);
        let noisy = StochasticInterpolant::linear(time.clone(), &x0, &x1, gamma.clone()).unwrap();
        let (at, velocity) = noisy.sample_and_velocity(&z).unwrap();
        assert_zero(&(&velocity[0] - &differentiate(&at[0], &time).unwrap()));
        assert_zero(&(gamma * (&noisy.conditional_velocity(&at).unwrap()[0] - &velocity[0])));
        assert!(noisy.sample_and_velocity(&[t]).is_err());
    }

    #[test]
    fn interpolant_diffusive_flux_cancels_score_drift_for_a_gaussian() {
        let time = Symbol::new("t");
        let x = Expr::symbol("x");
        let states = [Symbol::new("x")];
        let model =
            StochasticInterpolant::new(time, vec![Expr::integer(0)], Expr::integer(1)).unwrap();
        let p = exp(r(-1, 2) * &x * &x);
        let system = model
            .marginal_dynamics(&states, &[Expr::integer(0)], &[-&x], &r(3, 2))
            .unwrap();
        assert_zero(&system.fokker_planck().unwrap().residual(&p).unwrap());
        assert!(
            model
                .marginal_dynamics(&states, &[Expr::integer(0)], &[-&x], &r(-1, 2))
                .is_err()
        );
        assert!(
            model
                .marginal_dynamics(&states, &[Expr::integer(0)], &[-&x], &x)
                .is_err()
        );
    }

    #[test]
    fn sliced_loss_with_isotropic_probes_averages_to_implicit_score_loss() {
        let (x, y) = (Expr::symbol("x"), Expr::symbol("y"));
        let states = [Symbol::new("x"), Symbol::new("y")];
        let model = [&x * &y + &x, 2 * &x - &y * &y];
        let (one, zero) = (Expr::integer(1), Expr::integer(0));
        // E[v vᵀ] = I for the four equally-weighted sign probes.
        let signs = [one.clone(), -&one];
        let sum = Expr::add(signs.iter().flat_map(|u| {
            signs
                .iter()
                .map(|v| sliced_score_loss(&states, &model, &[u.clone(), v.clone()]).unwrap())
        }));
        let implicit = implicit_score_loss(&states, &model).unwrap();
        assert_zero(&(r(1, 4) * sum - implicit));
        assert!(sliced_score_loss(&states, &model, &[x, zero]).is_err());
    }

    #[test]
    fn dsm_and_implicit_risks_differ_only_by_constant_in_gaussian_example() {
        let path = DiffusionPath::edm(Symbol::new("t"));
        let kernel = path.transition(&rat(0, 1), &rat(1, 1)).unwrap();
        let (x, x0, theta) = (Expr::symbol("x"), Expr::symbol("x0"), Expr::symbol("theta"));
        let s = [&theta * &x];
        let dsm = denoising_score_loss(
            &kernel,
            std::slice::from_ref(&x),
            std::slice::from_ref(&x0),
            &s,
        )
        .unwrap();
        let implicit = implicit_score_loss(&[Symbol::new("x")], &s).unwrap();
        let weighted = likelihood_weighted_dsm(
            &path,
            std::slice::from_ref(&x),
            std::slice::from_ref(&x0),
            &s,
        )
        .unwrap();
        let weighted_at_one = substitute(
            &weighted,
            &HashMap::from([(Expr::symbol("t"), Expr::integer(1))]),
        )
        .unwrap();
        assert_zero(&(weighted_at_one - &dsm));

        // Degree-two Gaussian averages over independent X0 and Z are exact on the
        // four sign points (first and second moments coincide). Use X = X0 + Z.
        let nodes = [(-1, -1), (-1, 1), (1, -1), (1, 1)];
        let integrate = |f: &Expr| {
            r(1, 4)
                * Expr::add(nodes.map(|(a, z)| {
                    substitute(
                        f,
                        &HashMap::from([
                            (x0.clone(), Expr::integer(a)),
                            (x.clone(), Expr::integer(a + z)),
                        ]),
                    )
                    .unwrap()
                }))
        };
        assert_zero(&(integrate(&dsm) - 2 * integrate(&implicit) - 1));
        assert_zero(
            &(standard_normal_terminal_kl(&kernel, std::slice::from_ref(&x0)).unwrap()
                - r(1, 2) * &x0 * &x0),
        );
    }

    fn rat(n: i64, d: i64) -> BigRational {
        BigRational::new(n.into(), d.into())
    }

    fn r(n: i64, d: i64) -> Expr {
        Expr::from_normalized_rational(rat(n, d))
    }

    fn assert_zero(expression: &Expr) {
        let expanded = expand(expression).unwrap();
        let simplified = simplify_full(&simplify_elementary(&expanded).unwrap(), None);
        assert!(
            simplified.as_rational().is_some_and(Zero::is_zero),
            "{expression} simplifies to {simplified}"
        );
    }
}
