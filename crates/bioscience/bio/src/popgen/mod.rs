//! Exact diffusion and coalescent formulas for abstract allele-frequency models.

mod coalescent;
mod demography;
mod diffusion;
mod linkage;

use crate::ScalarDomain as Domain;
use symrs::math::{
    GammaError, HypergeometricError, PiecewiseError, SymbolicMatrixError, hypergeometric_pfq,
};
use symrs::{Expr, ExprError};
use symrs_sde::SdeError;
use thiserror::Error;

pub use coalescent::{KingmanMoments, NeutralSpectrum, NeutralityConstants, kingman_moments};
pub use demography::{Epoch, ExponentialDemography, PiecewiseDemography};
pub use diffusion::{FrequencyDiffusion, FrequencyDrift};
pub use linkage::OhtaKimuraMoments;

/// Invalid model inputs or a failure of a downstream symbolic operation.
#[derive(Clone, Debug, Error, Eq, PartialEq)]
pub enum PopulationError {
    #[error("{0}")]
    Domain(&'static str),
    #[error(transparent)]
    Expression(#[from] ExprError),
    #[error(transparent)]
    Diffusion(#[from] SdeError),
    #[error(transparent)]
    Gamma(#[from] GammaError),
    #[error(transparent)]
    Hypergeometric(#[from] HypergeometricError),
    #[error(transparent)]
    Piecewise(#[from] PiecewiseError),
    #[error(transparent)]
    Matrix(#[from] SymbolicMatrixError),
}

trait RequireDomain {
    fn require(self, value: &Expr, message: &'static str) -> Result<Expr, PopulationError>;
}

impl RequireDomain for Domain {
    fn require(self, value: &Expr, message: &'static str) -> Result<Expr, PopulationError> {
        self.restrict(value).ok_or(PopulationError::Domain(message))
    }
}

fn sub(lhs: Expr, rhs: Expr) -> Expr {
    Expr::add([lhs, neg(rhs)])
}

fn neg(value: Expr) -> Expr {
    Expr::mul([Expr::integer(-1), value])
}

fn complement(value: Expr) -> Expr {
    sub(Expr::integer(1), value)
}

fn quotient(numerator: Expr, denominator: Expr) -> Result<Expr, PopulationError> {
    Ok(Expr::mul([numerator, Expr::pow(denominator, -1)?]))
}

fn exprel(z: Expr) -> Result<Expr, PopulationError> {
    small_pfq(&[1], &[2], z)
}

fn small_pfq(upper: &[u8], lower: &[u8], z: Expr) -> Result<Expr, PopulationError> {
    if z.is_zero() {
        return Ok(Expr::integer(1).with_conditions(z.domain_conditions().iter().cloned()));
    }
    let upper: Vec<_> = upper.iter().copied().map(Expr::integer).collect();
    let lower: Vec<_> = lower.iter().copied().map(Expr::integer).collect();
    Ok(hypergeometric_pfq(&upper, &lower, z)?)
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroU32;

    use num_traits::Zero;

    use symrs::math::PiecewiseEvaluation;
    use symrs::{
        AlgebraicRewrite, Assumptions, Expr, ExprExt, ExprView, Piecewise, RewriteRule, Symbol,
        SymbolicExprMatrix, differentiate, ln,
    };

    use super::*;

    #[test]
    fn zero_selection_discharges_the_constant_erf_domain_guard() {
        let clock = FrequencyDiffusion::wright_fisher(&int(1)).unwrap();
        let s = Expr::symbol("s");
        let fixation = clock.fixation_probability(&rat(1, 2), &s).unwrap();
        let at_zero = fixation.subs([(s, int(0))]).unwrap();
        let simplified = symrs::simplify_full(&at_zero, None);
        assert_eq!(simplified.without_conditions(), rat(1, 2));
        let erf_zero = Expr::integer(1).with_domain_condition(symrs::DomainCondition::predicate(
            symrs::math::REAL_ERF_DOMAIN_PREDICATE,
            [int(0)],
        ));
        assert!(
            symrs::math::remove_redundant_conditions(erf_zero.domain_conditions()).is_empty(),
            "retained {:?}",
            erf_zero.domain_conditions()
        );
    }

    #[test]
    fn variance_and_both_operators_use_the_documented_clocks() {
        let x = Expr::symbol("x");
        let state = Symbol::new("x");
        let time = Symbol::new("t");
        for (model, c) in [
            (
                FrequencyDiffusion::wright_fisher(&int(10)).unwrap(),
                rat(1, 10),
            ),
            (FrequencyDiffusion::moran(&int(10)).unwrap(), rat(1, 5)),
        ] {
            let sde = model
                .sde(state.clone(), time.clone(), &FrequencyDrift::neutral())
                .unwrap();
            let variance = c.clone() * x.clone() * (1 - x.clone());
            assert_equal(
                sde.covariance().unwrap().entry(0, 0).unwrap(),
                variance.clone(),
            );
            let backward = sde.backward_equation().unwrap();
            assert_equal(backward.residual(&square(&x)).unwrap(), variance);
            let forward = sde.fokker_planck().unwrap();
            assert_equal(forward.residual(&int(1)).unwrap(), c);
        }
    }

    #[test]
    fn neutral_absorption_and_conditioning_satisfy_distinct_poisson_equations() {
        let x = Expr::symbol("x");
        let model = FrequencyDiffusion::wright_fisher(&int(3)).unwrap();
        let sde = model
            .sde(
                Symbol::new("x"),
                Symbol::new("t"),
                &FrequencyDrift::neutral(),
            )
            .unwrap();
        let backward = sde.backward_equation().unwrap();
        let expected = model.mean_absorption_time(&x, &int(0)).unwrap();
        assert_equal(backward.residual(&expected).unwrap(), int(-1));
        let f = model.neutral_time_to_fixation(&x).unwrap();
        let l = model.neutral_time_to_loss(&x).unwrap();
        assert_equal(backward.residual(&(x.clone() * f)).unwrap(), -x.clone());
        assert_equal(
            backward.residual(&((1 - x.clone()) * l)).unwrap(),
            x.clone() - 1,
        );
        for boundary in [int(0), int(1)] {
            assert_eq!(
                model.mean_absorption_time(&boundary, &int(2)).unwrap(),
                int(0)
            );
            assert_eq!(
                model.fixation_probability(&boundary, &int(-2)).unwrap(),
                boundary
            );
        }
        assert!(model.neutral_time_to_fixation(&int(0)).is_err());
        assert!(model.neutral_time_to_loss(&int(1)).is_err());
    }

    #[test]
    fn genic_fixation_and_absorption_match_poisson_perturbations() {
        let model = FrequencyDiffusion::wright_fisher(&rat(1, 2)).unwrap();
        let x = rat(1, 3);
        let y = rat(2, 3);
        let q = Expr::symbol("q");
        let probability = model.fixation_probability(&x, &q).unwrap();
        let absorption = model.mean_absorption_time(&x, &q).unwrap();
        // For L = x(1-x)(∂² + q∂), each order solves U_j″ = -U_(j−1)′.
        assert_quadratic_jet(&probability, &q, [x.clone(), rat(1, 9), rat(1, 81)]);
        let t0 = -(x.clone() * ln(&x) + y.clone() * ln(&y));
        let t1 = rat(1, 2) * (square(&x) * ln(&x) - square(&y) * ln(&y));
        let t2 = -rat(1, 3) * (square(&x) * &x * ln(&x) + square(&y) * &y * ln(&y) + &x * &y);
        assert_quadratic_jet(&absorption, &q, [t0, t1, t2]);
    }

    #[test]
    fn genic_conditional_means_match_weighted_poisson_equations() {
        let model = FrequencyDiffusion::wright_fisher(&rat(1, 2)).unwrap();
        let q = Expr::symbol("q");
        for x in [rat(1, 3), rat(4, 5)] {
            let y = 1 - &x;
            let probability = model.fixation_probability(&x, &q).unwrap();
            let fixation = model.conditional_time_to_fixation(&x, &q).unwrap();
            let loss = model.conditional_time_to_loss(&x, &q).unwrap();
            // V=E[T 1_hit1] solves x(1−x)(V″+q V′)=-u, with both boundary
            // values zero. The q² coefficient solves V₂″=-V₁′-(1-2x)/12.
            let poisson_jet = |z: &Expr| {
                let z2 = square(z);
                let z3 = &z2 * z;
                [
                    -z * ln(z),
                    -rat(1, 2) * &z2 * ln(z),
                    -rat(1, 3) * &z3 * ln(z) + rat(1, 18) * z3 + rat(1, 12) * z2 - rat(5, 36) * z,
                ]
            };
            assert_quadratic_jet(&(&probability * &fixation), &q, poisson_jet(&y));
            let [v0, v1, v2] = poisson_jet(&x);
            assert_quadratic_jet(&((1 - &probability) * &loss), &q, [v0, -v1, v2]);
            for mean in [&fixation, &loss] {
                for condition in mean.domain_conditions() {
                    if let symrs::DomainCondition::NonZero(denominator) = condition {
                        let denominator = AlgebraicRewrite
                            .rewrite(denominator, &SpecialFunctionJet)
                            .unwrap();
                        let neutral = AlgebraicRewrite
                            .rewrite(&denominator, &AtZero(q.as_symbol().unwrap()))
                            .unwrap();
                        assert!(
                            neutral
                                .as_rational()
                                .is_some_and(|number| !number.is_zero())
                        );
                    }
                }
            }
            assert_eq!(
                model.conditional_time_to_fixation(&x, &int(0)).unwrap(),
                model.neutral_time_to_fixation(&x).unwrap()
            );
        }
        assert_eq!(
            model
                .conditional_time_to_fixation(&int(1), &int(-2))
                .unwrap(),
            int(0)
        );
        assert_eq!(
            model.conditional_time_to_loss(&int(0), &int(2)).unwrap(),
            int(0)
        );
        assert!(
            model
                .conditional_time_to_fixation(&int(0), &int(2))
                .is_err()
        );
        assert!(model.conditional_time_to_loss(&int(1), &int(2)).is_err());
    }

    #[test]
    fn genic_conditional_means_recover_the_exact_unconditional_mean() {
        let model = FrequencyDiffusion::wright_fisher(&rat(1, 2)).unwrap();
        for q in [int(-3), int(3)] {
            let x = rat(1, 3);
            let u = model.fixation_probability(&x, &q).unwrap();
            let total = model.mean_absorption_time(&x, &q).unwrap();
            let from_conditioning = &u * model.conditional_time_to_fixation(&x, &q).unwrap()
                + (1 - &u) * model.conditional_time_to_loss(&x, &q).unwrap();
            let value = AlgebraicRewrite
                .rewrite(&(total - from_conditioning), &IntegerArgumentIdentities)
                .unwrap();
            assert!(
                symrs::RationalFunction::from_expr_algebraic(&value)
                    .unwrap()
                    .is_zero()
            );
        }
    }

    #[test]
    fn beta_and_tilted_beta_annihilate_the_forward_operator() {
        let x = Expr::symbol("x");
        let model = FrequencyDiffusion::wright_fisher(&int(4)).unwrap();
        for genic in [int(0), rat(1, 8)] {
            let drift = FrequencyDrift::new(&genic, &rat(1, 4), &rat(3, 8)).unwrap();
            let density = model.stationary_density(&x, &drift).unwrap();
            let sde = model
                .sde(Symbol::new("x"), Symbol::new("t"), &drift)
                .unwrap();
            assert_equal(
                sde.fokker_planck().unwrap().residual(&density).unwrap(),
                int(0),
            );
            if genic.is_zero() {
                assert_equal(density, int(12) * x.clone() * square(&(1 - x.clone())));
            }
        }
        let q = Expr::symbol("q");
        let drift = FrequencyDrift::new(&(rat(1, 8) * &q), &rat(1, 4), &rat(3, 8)).unwrap();
        let density = model.stationary_density(&x, &drift).unwrap();
        let beta = int(12) * &x * square(&(1 - &x));
        // The tilt normalizer has derivatives E[X]=2/5 and E[X²]=1/5 under Beta(2,3).
        let first = &beta * (&x - rat(2, 5));
        let second = &beta * (square(&x) - rat(4, 5) * &x + rat(3, 25));
        assert_quadratic_jet(&density, &q, [beta, first, second]);
        assert!(
            model
                .stationary_density(&x, &FrequencyDrift::neutral())
                .is_err()
        );
    }

    #[test]
    fn kingman_raw_moments_match_independent_waiting_time_convolution() {
        let m = kingman_moments(lineages(3), 3);
        // T₃ ~ Exp(3), T₂ ~ Exp(1); tree length is 3T₃ + 2T₂.
        assert_eq!(m.mrca(), [int(1), rat(4, 3), rat(26, 9), rat(80, 9)]);
        assert_eq!(m.total_length(), [int(1), int(3), int(14), int(90)]);
        assert_eq!(m.covariance(), &rat(7, 3));
        let singleton = kingman_moments(lineages(1), 2);
        assert_eq!(singleton.mrca(), [int(1), int(0), int(0)]);
        assert_eq!(singleton.total_length(), singleton.mrca());
    }

    #[test]
    fn neutrality_constants_match_four_leaf_tree_length_variances() {
        let spectrum = NeutralSpectrum::new(4).unwrap();
        assert_eq!(
            spectrum.expected_counts(&int(6)).unwrap(),
            [int(6), int(3), int(2)]
        );
        assert_eq!(
            spectrum.fay_wu_h_weights().collect::<Vec<_>>(),
            [rat(1, 3), int(0), int(-1)]
        );
        let constants = spectrum.neutrality_constants();
        assert_eq!(constants.watterson(), (&rat(11, 6), &rat(49, 36)));
        // For raw H, the sum of branch weights in states 4,3,2 is respectively
        // 4/3, 2/3, and a random W with P(W=0)=1/3, P(W=-2/3)=2/3.
        let mean_w = -rat(4, 9);
        let mean_w_squared = rat(8, 27);
        let variance = rat(1, 4)
            * (square(&rat(4, 3)) * rat(1, 36)
                + square(&rat(2, 3)) * rat(1, 9)
                + int(2) * mean_w_squared
                - square(&mean_w));
        assert_eq!(constants.fay_wu_variance(), &[rat(4, 9), variance]);
        let [e1, e2] = constants.tajima_denominator();
        // Tajima raw numerator weights are (−1/22,4/33,−1/22).
        let tip = rat(-1, 22);
        let internal = rat(4, 33);
        let v1 = square(&tip) * rat(4, 3) + square(&internal) * rat(1, 2);
        let w_balanced = 2 * internal.clone();
        let w_unbalanced = 2 * tip.clone();
        let w_mean = rat(1, 3) * w_balanced.clone() + rat(2, 3) * w_unbalanced.clone();
        let w_squares = rat(1, 3) * square(&w_balanced) + rat(2, 3) * square(&w_unbalanced);
        let v2 = rat(1, 4)
            * (square(&(4 * tip.clone())) * rat(1, 36)
                + square(&(2 * tip + internal)) * rat(1, 9)
                + 2 * w_squares
                - square(&w_mean));
        let (a1, a2) = constants.watterson();
        assert_eq!(e1.clone() * a1.clone(), v1);
        assert_eq!(e2.clone() * (square(a1) + a2.clone()), v2);
        assert_eq!(
            NeutralSpectrum::new(3)
                .unwrap()
                .neutrality_constants()
                .tajima_denominator(),
            &[int(0), int(0)]
        );
    }

    #[test]
    fn fay_wu_three_leaf_coefficients_follow_from_the_two_exponential_waits() {
        let spectrum = NeutralSpectrum::new(3).unwrap();
        let variances = spectrum.neutrality_constants();
        // The total H weight is +1 with three lineages and −1/3 with two.
        let theta_squared = rat(1, 4) * (rat(1, 9) + rat(1, 9));
        let theta = square(&rat(1, 3)) + square(&rat(-2, 3)) * rat(1, 2);
        assert_eq!(variances.fay_wu_variance(), &[theta, theta_squared]);
    }

    #[test]
    fn standardized_estimates_preserve_signs_and_reject_degenerate_denominators() {
        let spectrum = NeutralSpectrum::new(4).unwrap();
        let counts = [1, 0, 0];
        let inverse_root = |x: Expr| {
            Expr::pow_rational(x, num_rational::BigRational::new((-1).into(), 2.into())).unwrap()
        };
        assert_eq!(
            spectrum.tajima_d(&counts).unwrap(),
            rat(-1, 22) * inverse_root(rat(2, 363))
        );
        assert_eq!(
            spectrum.normalized_fay_wu_h(&counts).unwrap(),
            rat(1, 3) * inverse_root(rat(8, 33))
        );
        assert!(spectrum.tajima_d(&[0, 0, 0]).is_err());
        assert!(spectrum.normalized_fay_wu_h(&[0, 0, 0]).is_err());
        assert!(spectrum.tajima_d(&[1, 2]).is_err());
        assert!(NeutralSpectrum::new(3).unwrap().tajima_d(&[1, 2]).is_err());
    }

    #[test]
    fn piecewise_hazard_jumps_at_joins_while_integral_is_continuous() {
        let epochs = vec![
            Epoch::new(&int(2), &int(3)).unwrap(),
            Epoch::new(&int(3), &int(6)).unwrap(),
        ];
        let clock = PiecewiseDemography::new(epochs, &int(12)).unwrap();
        for (time, hazard, integral) in [
            (int(0), int(2), int(0)),
            (int(1), int(2), int(2)),
            (int(2), int(1), int(4)),
            (int(4), int(1), int(6)),
            (int(5), rat(1, 2), int(7)),
            (int(9), rat(1, 2), int(9)),
        ] {
            let (rate, accumulated) = clock.hazards(lineages(4), &time).unwrap();
            assert_eq!(selected(&rate), hazard);
            assert_eq!(selected(&accumulated), integral);
        }
    }

    #[test]
    fn exponential_hazard_preserves_zero_growth_and_signed_growth() {
        let constant = ExponentialDemography::new(&int(6), &int(0)).unwrap();
        assert_eq!(
            constant.hazards(lineages(4), &int(5)).unwrap(),
            (int(1), int(5))
        );
        assert_eq!(
            constant.hazards(lineages(1), &int(5)).unwrap(),
            (int(0), int(0))
        );
        let growth = Expr::symbol("g");
        let variable = ExponentialDemography::new(&int(6), &growth).unwrap();
        let (rate, integral) = variable.hazards(lineages(4), &int(5)).unwrap();
        assert_quadratic_jet(&rate, &growth, [int(1), int(-5), int(25)]);
        assert_quadratic_jet(&integral, &growth, [int(5), rat(-25, 2), rat(125, 3)]);
        assert!(variable.hazards(lineages(4), &int(-1)).is_err());
    }

    #[test]
    fn ohta_kimura_system_matches_the_haplotype_generator() {
        let model = FrequencyDiffusion::wright_fisher(&int(5)).unwrap();
        let (r, u, v) = (rat(1, 7), rat(1, 13), rat(1, 11));
        let moments = OhtaKimuraMoments::new(&model, &r, &u, &v).unwrap();
        let (matrix, forcing) = moments.system().unwrap();
        let (x, y, z) = (
            Expr::symbol("ab11"),
            Expr::symbol("ab10"),
            Expr::symbol("ab01"),
        );
        let w = 1 - x.clone() - y.clone() - z.clone();
        let (p, q) = (x.clone() + y.clone(), x.clone() + z.clone());
        let d = x.clone() - p.clone() * q.clone();
        let (a, b) = (p.clone() * (1 - p.clone()), q.clone() * (1 - q.clone()));
        let basis = [
            a.clone(),
            b.clone(),
            a * b,
            (1 - 2 * p) * (1 - 2 * q) * d.clone(),
            square(&d),
        ];
        let drift = [
            u.clone() * (z.clone() - x.clone()) + v.clone() * (y.clone() - x.clone())
                - r.clone() * d.clone(),
            u.clone() * (w.clone() - y.clone())
                + v.clone() * (x.clone() - y.clone())
                + r.clone() * d.clone(),
            u * (x.clone() - z.clone()) + v * (w - z.clone()) + r * d,
        ];
        let rates = mul_column(&matrix, &basis);
        for ((field, rate), constant) in basis.into_iter().zip(rates).zip(forcing) {
            let generator = haplotype_generator(&field, &[x.clone(), y.clone(), z.clone()], &drift);
            assert_equal(generator, rate + constant);
        }
    }

    #[test]
    fn ohta_kimura_equilibrium_solves_affine_system_and_ratio() {
        let model = FrequencyDiffusion::moran(&int(10)).unwrap();
        let moments = OhtaKimuraMoments::new(&model, &rat(1, 7), &rat(1, 13), &rat(1, 11)).unwrap();
        let (matrix, forcing) = moments.system().unwrap();
        let eq = moments.equilibrium().unwrap();
        for (value, constant) in mul_column(&matrix, &eq).into_iter().zip(forcing) {
            assert_eq!(value + constant, int(0));
        }
        assert_eq!(
            moments.stationary_ld_ratio().unwrap() * eq[2].clone(),
            eq[4]
        );
        let degenerate = OhtaKimuraMoments::new(&model, &int(0), &int(0), &rat(1, 13)).unwrap();
        assert_eq!(
            degenerate.equilibrium().unwrap()[2..],
            [int(0), int(0), int(0)]
        );
        assert!(degenerate.stationary_ld_ratio().is_err());
    }

    fn haplotype_generator(field: &Expr, coordinates: &[Expr; 3], drift: &[Expr; 3]) -> Expr {
        let mut total = int(0);
        for (i, xi) in coordinates.iter().enumerate() {
            let gradient = differentiate(field, xi.as_symbol().unwrap()).unwrap();
            total += gradient.clone() * drift[i].clone();
            for (j, xj) in coordinates.iter().enumerate() {
                let second = differentiate(&gradient, xj.as_symbol().unwrap()).unwrap();
                let delta = Expr::integer(u8::from(i == j));
                let a = rat(1, 10) * xi.clone() * (delta - xj.clone());
                total += a * second;
            }
        }
        total
    }

    fn mul_column(matrix: &SymbolicExprMatrix, column: &[Expr; 5]) -> Vec<Expr> {
        (0..5)
            .map(|i| Expr::add((0..5).map(|j| matrix.entry(i, j).unwrap() * column[j].clone())))
            .collect()
    }

    fn assert_quadratic_jet(expression: &Expr, parameter: &Expr, expected: [Expr; 3]) {
        let parameter = parameter.as_symbol().unwrap();
        let mut differentiated = AlgebraicRewrite
            .rewrite(expression, &SpecialFunctionJet)
            .unwrap();
        for (order, value) in expected.into_iter().enumerate() {
            if order != 0 {
                differentiated = differentiate(&differentiated, parameter).unwrap();
            }
            assert_equal(
                AlgebraicRewrite
                    .rewrite(&differentiated, &AtZero(parameter))
                    .unwrap(),
                value,
            );
        }
    }

    struct AtZero<'a>(&'a Symbol);

    impl RewriteRule for AtZero<'_> {
        fn apply(&self, expression: &Expr) -> Option<Expr> {
            (expression.as_symbol() == Some(self.0)).then(|| int(0))
        }
    }

    struct SpecialFunctionJet;

    impl RewriteRule for SpecialFunctionJet {
        fn apply(&self, expression: &Expr) -> Option<Expr> {
            let ExprView::Function { function, args } = expression.view() else {
                return None;
            };
            let (linear, quadratic) = match function.name() {
                "exp" => (int(1), rat(1, 2)),
                "HypergeometricPFQ" => {
                    let parameters = &args[..args.len() - 1];
                    if parameters == [int(1), int(1), int(1), int(2)] {
                        (rat(1, 2), rat(1, 6))
                    } else if parameters == [int(2), int(2), int(1), int(1), int(2), int(2)] {
                        (rat(1, 4), rat(1, 18))
                    } else if parameters == [int(1), int(1), int(1), int(3)] {
                        (rat(1, 3), rat(1, 12))
                    } else if parameters == [int(2), int(2), int(1), int(2), int(3), int(3)] {
                        (rat(2, 9), rat(1, 24))
                    } else {
                        assert_eq!(parameters, [int(1), int(1), int(2), int(5)]);
                        (rat(2, 5), rat(1, 10))
                    }
                }
                _ => return None,
            };
            let z = args.last().unwrap();
            Some(1 + linear * z + quadratic * square(z))
        }
    }

    // Eliminate shifted series by exact contiguous identities. Keep each unshifted
    // 2F2 value as an independent atom; no finite truncation or evaluation is used.
    struct IntegerArgumentIdentities;

    impl RewriteRule for IntegerArgumentIdentities {
        fn apply(&self, expression: &Expr) -> Option<Expr> {
            let ExprView::Function { function, args } = expression.view() else {
                return None;
            };
            let z = args.last().unwrap();
            let exponent = z.as_rational().unwrap();
            let exp_integer = || {
                assert!(exponent.is_integer());
                Expr::pow(Expr::symbol("expOne"), exponent.to_integer()).unwrap()
            };
            Some(match function.name() {
                "exp" => exp_integer(),
                "log" => Expr::symbol(format!("logAtom({z})")),
                "HypergeometricPFQ" => {
                    let parameters = &args[..args.len() - 1];
                    let h = || Expr::symbol(format!("seriesAtom({z})"));
                    let rel = || quotient(exp_integer() - 1, z.clone()).unwrap();
                    if parameters == [int(1), int(1), int(1), int(2)] {
                        rel()
                    } else if parameters == [int(2), int(2), int(1), int(1), int(2), int(2)] {
                        h()
                    } else if parameters == [int(1), int(1), int(1), int(3)] {
                        quotient(2 * (rel() - 1), z.clone()).unwrap()
                    } else {
                        assert_eq!(parameters, [int(2), int(2), int(1), int(2), int(3), int(3)]);
                        quotient(4 * (h() - 1), z.clone()).unwrap()
                    }
                }
                _ => return None,
            })
        }
    }

    fn selected(piecewise: &Piecewise) -> Expr {
        match piecewise.evaluate(&Assumptions::new()) {
            PiecewiseEvaluation::Selected { value, .. } => value,
            other => panic!("expected a selected epoch, got {other:?}"),
        }
    }

    fn assert_equal(expression: Expr, expected: Expr) {
        // Identities are checked on their documented common domain.
        let difference = (expression - expected).without_conditions();
        let residual = difference
            .expand()
            .unwrap()
            .simplify_full()
            .without_conditions();
        assert!(
            residual.is_zero(),
            "residual {residual} (before simplification: {difference})"
        );
    }

    fn square(x: &Expr) -> Expr {
        Expr::pow(x.clone(), 2).unwrap()
    }
    fn int(x: i64) -> Expr {
        Expr::integer(x)
    }
    fn rat(x: i64, y: i64) -> Expr {
        Expr::rational(x, y).unwrap()
    }
    fn lineages(x: u32) -> NonZeroU32 {
        NonZeroU32::new(x).unwrap()
    }
}
