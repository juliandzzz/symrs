//! Exact one-step certificates for optimization methods.
//!
//! Symbols denote real function values, inner products, or norms of the iterates
//! specified by each method. The constructors check the algebraic identities;
//! analytic premises such as convexity are hypotheses, not inferred from an objective.

use num_rational::BigRational;
use num_traits::{One, Signed, Zero, pow};
use symrs::math::{PolynomialUtilityOutcome, coefficient_in_variable};
use symrs::{Expr, Symbol, SymbolicExprMatrix, expand};
use thiserror::Error;

/// Invalid parameters for a method certificate.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum MethodError {
    /// A raw rational value has a zero denominator.
    #[error("rational parameter has a zero denominator")]
    ZeroDenominator,
    /// A parameter is outside the domain of the requested certificate.
    #[error("{parameter} must satisfy {range}")]
    InvalidRange {
        /// Parameter or parameter product that failed the check.
        parameter: &'static str,
        /// Admissible range.
        range: &'static str,
    },
}

/// A checked identity expressing a one-step decrease as a sum of nonnegative terms.
/// Each term is nonnegative under the corresponding method's documented hypotheses.
#[derive(Debug, Clone)]
#[must_use]
pub struct DescentCertificate {
    decrease: Expr,
    terms: Box<[Expr]>,
}

impl DescentCertificate {
    /// Returns the decrease and its decomposing terms, in the order documented by the method.
    #[must_use]
    pub fn decomposition(&self) -> (&Expr, &[Expr]) {
        (&self.decrease, &self.terms)
    }
}

/// Heavy-ball constants for the minimax quadratic spectral radius.
#[derive(Debug, Clone)]
#[must_use]
pub struct HeavyBallCertificate {
    step: Expr,
    momentum: Expr,
    radius: Expr,
}

impl HeavyBallCertificate {
    /// Returns the step size and momentum, respectively.
    #[must_use]
    pub fn parameters(&self) -> (&Expr, &Expr) {
        (&self.step, &self.momentum)
    }

    /// Returns the maximum per-mode spectral radius, not a uniform iterate norm factor.
    #[must_use]
    pub fn spectral_radius(&self) -> &Expr {
        &self.radius
    }
}

/// Checked conditional moment recursion for one eigendirection of a Local SGD round.
#[derive(Debug, Clone)]
#[must_use]
pub struct LocalSgdCertificate {
    gain: BigRational,
    noise_gain: BigRational,
}

impl LocalSgdCertificate {
    /// Returns `(E[e_next | error], E[e_next² | error])`, where `error` is the
    /// starting error and `variance` is the common per-step noise variance in this mode.
    #[must_use]
    pub fn conditional_moments(&self, error: Expr, variance: Expr) -> (Expr, Expr) {
        let mean = scale(self.gain.clone(), error);
        let mean_square = Expr::add([
            square(mean.clone()),
            scale(self.noise_gain.clone(), variance),
        ]);
        (mean, mean_square)
    }
}

/// Gradient descent: `f(x)-f(x_next) >= η(1-Lη/2)||g||²` for a differentiable
/// `L`-smooth objective, `g=∇f(x)`, and `x_next=x-ηg`. Convexity is unnecessary;
/// the segment between iterates must lie in the smoothness domain.
/// The decomposing term is the smoothness slack at `(x, x_next)`.
///
/// # Errors
/// Requires exact rationals with `L > 0` and `0 < ηL <= 2`.
pub fn gradient_descent(
    l: BigRational,
    step: BigRational,
) -> Result<DescentCertificate, MethodError> {
    let l = positive(l, "L")?;
    let step = positive(step, "step")?;
    let half_l = &l / BigRational::from_integer(2.into());
    let two = BigRational::from_integer(2.into());
    require(&step * &l <= two, "step * L", "0 < step * L <= 2")?;

    let improvement = Expr::symbol("f_x") - Expr::symbol("f_next");
    let norm_squared = Expr::symbol("norm_g_squared");
    let decrease = improvement.clone()
        - scale(
            &step * (BigRational::one() - &half_l * &step),
            norm_squared.clone(),
        );
    let smoothness = Expr::add([
        improvement,
        scale(-&step, norm_squared.clone()),
        scale(half_l * step.pow(2), norm_squared),
    ]);
    Ok(checked_descent(
        decrease,
        [(BigRational::one(), smoothness)],
    ))
}

/// Nesterov acceleration for differentiable, convex, `L`-smooth `f` on
/// Euclidean space, with a minimizer `u`. For `θ in (0,1]`, set
/// `y=(1-θ)x+θz`, `g=∇f(y)`, `x_next=y-g/L`, and `z_next=z-g/(θL)`.
///
/// The potential `A(f(x)-f(u)) + L||z-u||²/2` is nonincreasing across this
/// step with `A_before=(1-θ)/θ²`, `A_after=1/θ²`. A sequence of such bounds
/// telescopes when adjacent weights match. Terms are the weighted smoothness
/// slack at `y` and convexity slacks for the comparisons from `y` to `x` and `u`.
///
/// # Errors
/// Requires exact rationals with `L > 0` and `0 < θ <= 1`.
pub fn nesterov_acceleration(
    l: BigRational,
    theta: BigRational,
) -> Result<DescentCertificate, MethodError> {
    let l = positive(l, "L")?;
    let theta = positive(theta, "theta")?;
    let one = BigRational::one();
    require(theta <= one, "theta", "0 < theta <= 1")?;

    let complement = &one - &theta;
    let after_weight = theta.pow(2).recip();
    let before_weight = &complement * &after_weight;
    let z_step = (&theta * &l).recip();
    let half_l = &l / BigRational::from_integer(2.into());
    let [fx, fy, fn_, fu] = ["f_x", "f_y", "f_next", "f_u"].map(Expr::symbol);
    let [gx, gu, norm_g_squared, norm_z_minus_u_squared] = [
        "g_dot_x_minus_y",
        "g_dot_u_minus_y",
        "norm_g_squared",
        "norm_z_minus_u_squared",
    ]
    .map(Expr::symbol);
    let g_z_minus_u = Expr::add([
        scale(-&complement / &theta, gx.clone()),
        scale(-&one, gu.clone()),
    ]);
    let z_next_squared = Expr::add([
        norm_z_minus_u_squared.clone(),
        scale(-BigRational::from_integer(2.into()) * &z_step, g_z_minus_u),
        scale(z_step.pow(2), norm_g_squared.clone()),
    ]);
    let before = Expr::add([
        scale(before_weight.clone(), fx.clone() - fu.clone()),
        scale(half_l.clone(), norm_z_minus_u_squared),
    ]);
    let after = Expr::add([
        scale(after_weight.clone(), fn_.clone() - fu.clone()),
        scale(half_l, z_next_squared),
    ]);
    let smoothness = fy.clone()
        - fn_
        - scale(
            (BigRational::from_integer(2.into()) * l).recip(),
            norm_g_squared,
        );
    let convex_x = fx - fy.clone() - gx;
    let convex_u = fu - fy - gu;
    Ok(checked_descent(
        before - after,
        [
            (after_weight.clone(), smoothness),
            (before_weight, convex_x),
            (theta * after_weight, convex_u),
        ],
    ))
}

/// Mirror descent with a differentiable, `σ`-strongly convex mirror map `h`
/// (strong convexity convention `D_h(v,x) >= σ||v-x||²/2` for a fixed norm).
/// Here `D_h(v,x) = h(v)-h(x)-⟨∇h(x),v-x⟩`.
/// Assume the feasible set is convex and lies in the differentiability domain
/// of `h`, `f` is convex on that set, `g` gives a supporting subgradient at `x`,
/// and `x_next` attains the feasible minimum of `η⟨g,v⟩ + D_h(v,x)`.
/// For any feasible comparator `u`, the checked decrease is:
///
/// `D_h(u,x)-D_h(u,x_next) + η²||g||_*²/(2σ) - η(f(x)-f(u)) >= 0`.
/// The terms follow from the three-point identity: convexity, mirror-step
/// optimality, strong convexity of `h`, dual Cauchy, and a Young square.
///
/// # Errors
/// Requires exact rationals with `σ > 0` and `η > 0`.
pub fn mirror_descent(
    sigma: BigRational,
    step: BigRational,
) -> Result<DescentCertificate, MethodError> {
    let sigma = positive(sigma, "sigma")?;
    let step = positive(step, "step")?;
    let half_sigma = &sigma / BigRational::from_integer(2.into());
    let [hx, hn, hu, px_u, px_next, p_next_u] = [
        "h_x",
        "h_next",
        "h_u",
        "grad_h_x_dot_u_minus_x",
        "grad_h_x_dot_next_minus_x",
        "grad_h_next_dot_u_minus_next",
    ]
    .map(Expr::symbol);
    let [fx, fu, g_u, g_next, displacement_norm, dual_g_norm] = [
        "f_x",
        "f_u",
        "g_dot_u_minus_x",
        "g_dot_next_minus_x",
        "norm_next_minus_x",
        "dual_norm_g",
    ]
    .map(Expr::symbol);

    let d_u_x = hu.clone() - hx.clone() - px_u.clone();
    let d_u_next = hu - hn.clone() - p_next_u.clone();
    let d_next_x = hn - hx - px_next.clone();
    let f_gap = fx - fu;
    let decrease = Expr::add([
        d_u_x - d_u_next,
        scale(
            step.pow(2) / (BigRational::from_integer(2.into()) * &sigma),
            square(dual_g_norm.clone()),
        ),
        scale(-&step, f_gap.clone()),
    ]);
    let convexity = scale(-BigRational::one(), f_gap) - g_u.clone();
    let optimality = Expr::add([
        scale(step.clone(), g_u - g_next.clone()),
        p_next_u,
        px_next - px_u,
    ]);
    let strong_convexity = d_next_x - scale(half_sigma.clone(), square(displacement_norm.clone()));
    let dual_cauchy = Expr::add([
        g_next,
        Expr::mul([displacement_norm.clone(), dual_g_norm.clone()]),
    ]);
    let young = square(displacement_norm - scale(&step / sigma, dual_g_norm));
    Ok(checked_descent(
        decrease,
        [
            (step.clone(), convexity),
            (BigRational::one(), optimality),
            (BigRational::one(), strong_convexity),
            (step, dual_cauchy),
            (half_sigma, young),
        ],
    ))
}

/// Proximal gradient majorization: `F(x)-F(x_next) >= (1/η-L/2)||x_next-x||²`
/// for `F=f+h` on Euclidean space, with differentiable `L`-smooth `f`, proper
/// closed convex `h`, finite `F(x)`, and `x_next=prox_{ηh}(x-η∇f(x))`.
/// The terms are the smoothness and proximal subgradient slacks. Convexity
/// of `f` is not needed for this one-step bound.
///
/// # Errors
/// Requires exact rationals with `L > 0` and the majorization range `0 < ηL <= 1`.
pub fn proximal_gradient_descent(
    l: BigRational,
    step: BigRational,
) -> Result<DescentCertificate, MethodError> {
    let l = positive(l, "L")?;
    let step = positive(step, "step")?;
    let one = BigRational::one();
    require(&step * &l <= one, "step * L", "0 < step * L <= 1")?;
    let half_l = l / BigRational::from_integer(2.into());
    let inverse_step = step.recip();
    let [fx, fn_, hx, hn, gd, displacement_squared] = [
        "f_x",
        "f_next",
        "h_x",
        "h_next",
        "g_dot_next_minus_x",
        "norm_next_minus_x_squared",
    ]
    .map(Expr::symbol);
    let f_drop = fx - fn_;
    let h_drop = hx - hn;
    let decrease = Expr::add([f_drop.clone(), h_drop.clone()])
        - scale(&inverse_step - &half_l, displacement_squared.clone());
    let smoothness = Expr::add([
        f_drop,
        gd.clone(),
        scale(half_l, displacement_squared.clone()),
    ]);
    let subgradient = h_drop - gd - scale(inverse_step, displacement_squared);
    Ok(checked_descent(
        decrease,
        [(one.clone(), smoothness), (one, subgradient)],
    ))
}

/// Minimax spectral tuning of fixed-coefficient heavy-ball on real SPD quadratics
/// with Hessian spectrum in `[μ,L]`. The worst case is over that interval, not
/// over all strongly convex smooth functions, and the criterion is spectral
/// radius, not nonasymptotic decrease of the objective.
///
/// For `t∈[0,1]` and `λ=(1-t)μ+tL`, the companion matrix has first row `[a, -r²]`,
/// with `a=1+r²-αλ=2r(1-2t)` for the returned step `α` and radius `r`.
/// Its exact Lyapunov energy is `(error-a*previous/2)² + 4r²t(1-t)*previous²`;
/// the update multiplies it by `r²`. For `μ<L` this is positive definite in
/// the interior. At the endpoints the roots repeat, and iterates can contain
/// a factor linear in the iteration count. For `μ=L` the iteration reaches
/// the minimizer in one step and the two-state companion matrix is nilpotent.
///
/// For any competing tuning with worst radius `q<1`, the product of `1-root`
/// at each endpoint equals `αλ`, so `αμ >= (1-q)²` and `αL <= (1+q)²`.
/// These inequalities give `q >= r`; the returned tuning attains equality.
///
/// # Errors
/// Requires exact rationals with `0 < μ <= L`.
pub fn heavy_ball_quadratic(
    mu: BigRational,
    l: BigRational,
) -> Result<HeavyBallCertificate, MethodError> {
    let mu = positive(mu, "mu")?;
    let l = positive(l, "L")?;
    require(mu <= l, "mu", "0 < mu <= L")?;

    verify_heavy_ball();
    let [lo, hi] = [mu, l].map(|bound| {
        Expr::pow_rational(rational(bound), BigRational::new(1.into(), 2.into()))
            .expect("positive rational square root")
    });
    let [sum, gap] = root_sum_and_gap(&lo, &hi);
    let inverse_sum = Expr::pow(sum, -1).expect("positive root sum");
    let step = Expr::mul([Expr::integer(4), square(inverse_sum.clone())]);
    let radius = Expr::mul([gap, inverse_sum]);
    let momentum = square(radius.clone());
    Ok(HeavyBallCertificate {
        step,
        momentum,
        radius,
    })
}

/// Certifies one Local SGD round in a Hessian eigendirection with eigenvalue
/// `λ > 0`. Equal-weight workers start at the same iterate and take the same
/// number of steps on a homogeneous quadratic with common real symmetric
/// Hessian and minimizer, then average the endpoints. Additive gradient noises
/// in this direction are independent across workers and steps and independent
/// of the round start, have mean zero, and share a finite variance.
///
/// With `a=1-ηλ`, `K` local steps and `n` workers, the deterministic mean
/// gain is `a^K`, the squared-error contraction factor is `a^(2K) < 1`,
/// and the additive variance multiplier is `η²(1-a^(2K))/(n(1-a²))`.
/// Sum the per-mode second moments for squared Euclidean error. The recursion
/// does not claim that noisy expected error always decreases.
/// The exact rational output size can grow linearly in `K`.
///
/// # Errors
/// Requires exact rationals with `λ > 0`, `0 < ηλ < 2`, and nonzero counts.
pub fn local_sgd_quadratic(
    lambda: BigRational,
    step: BigRational,
    local_steps: usize,
    workers: usize,
) -> Result<LocalSgdCertificate, MethodError> {
    let lambda = positive(lambda, "lambda")?;
    let step = positive(step, "step")?;
    let product = &step * lambda;
    require(
        product < BigRational::from_integer(2.into()),
        "step * lambda",
        "0 < step * lambda < 2",
    )?;
    require(local_steps > 0, "local_steps", "local_steps > 0")?;
    require(workers > 0, "workers", "workers > 0")?;

    let a = BigRational::one() - product;
    verify_local_sgd(&a, &step);
    let a_squared = a.pow(2);
    let gain = pow(a, local_steps);
    let divisor = BigRational::from_integer(workers.into()) * (BigRational::one() - a_squared);
    let noise_gain = step.pow(2) * (BigRational::one() - gain.pow(2)) / divisor;
    Ok(LocalSgdCertificate { gain, noise_gain })
}

fn checked_descent<const N: usize>(
    decrease: Expr,
    terms: [(BigRational, Expr); N],
) -> DescentCertificate {
    let terms = terms.map(|(weight, slack)| {
        assert!(!weight.is_negative(), "negative weight in descent proof");
        scale(weight, slack)
    });
    assert_identity(decrease.clone(), Expr::add(terms.iter().cloned()));
    DescentCertificate {
        decrease,
        terms: Box::new(terms),
    }
}

fn verify_heavy_ball() {
    let [lo, hi] = ["sqrt_mu", "sqrt_L"].map(Expr::symbol);
    let [sum, gap] = root_sum_and_gap(&lo, &hi);
    let t = Expr::symbol("t");
    let one = Expr::integer(1);
    let four = Expr::integer(4);
    // Clear the common positive denominator before checking polynomial identities.
    let d = square(sum.clone());
    let beta_num = square(gap.clone());
    let mu = square(lo);
    let l = square(hi);
    let lambda = Expr::add([mu.clone(), Expr::mul([t.clone(), l.clone() - mu.clone()])]);
    let a_num = Expr::add([d.clone(), beta_num.clone()]) - Expr::mul([four.clone(), lambda]);
    let a_half = scale(BigRational::new(1.into(), 2.into()), a_num.clone());
    assert_identity(
        a_half.clone(),
        Expr::mul([
            sum.clone(),
            gap.clone(),
            one.clone() - Expr::mul([Expr::integer(2), t.clone()]),
        ]),
    );
    let d_beta = Expr::mul([d.clone(), beta_num.clone()]);
    let [x, y] = ["error", "previous"].map(Expr::symbol);
    let yy = square(y.clone());
    let energy_num = Expr::add([
        Expr::mul([d.clone(), square(x.clone())]),
        Expr::mul([Expr::integer(-1), a_num.clone(), x.clone(), y.clone()]),
        Expr::mul([beta_num.clone(), yy.clone()]),
    ]);
    assert_identity(
        Expr::mul([d.clone(), energy_num]),
        Expr::add([
            square(Expr::mul([d.clone(), x]) - Expr::mul([a_half.clone(), y])),
            Expr::mul([four.clone(), d_beta.clone(), t.clone(), one - t, yy]),
        ]),
    );
    assert_identity(
        square(sum.clone() - gap.clone()),
        Expr::mul([four.clone(), mu]),
    );
    assert_identity(
        square(Expr::add([sum.clone(), gap.clone()])),
        Expr::mul([four, l]),
    );

    let negative_half_a = scale(-BigRational::one(), a_half);
    let t_num = matrix_2x2([
        [a_num, scale(-BigRational::one(), beta_num.clone())],
        [d.clone(), Expr::integer(0)],
    ]);
    let p_num = matrix_2x2([[d, negative_half_a.clone()], [negative_half_a, beta_num]]);
    let updated = t_num
        .transpose()
        .and_then(|transpose| transpose.mul(&p_num))
        .and_then(|product| product.mul(&t_num))
        .expect("multiply fixed 2x2 heavy-ball matrices");
    for row in 0..2 {
        for col in 0..2 {
            assert_identity(
                updated.entry(row, col).expect("2x2 update entry"),
                Expr::mul([
                    d_beta.clone(),
                    p_num.entry(row, col).expect("2x2 energy entry"),
                ]),
            );
        }
    }
}

fn verify_local_sgd(a: &BigRational, step: &BigRational) {
    let [error, variance, gain_k] = ["error", "variance", "gain_k"].map(Expr::symbol);
    let noise = Symbol::new("noise");
    let coefficient = |expr: &Expr, degree| match coefficient_in_variable(expr, &noise, degree) {
        PolynomialUtilityOutcome::Value(coefficient) => coefficient,
        outcome => panic!("expected a polynomial in the additive noise: {outcome:?}"),
    };
    let a_squared = a.pow(2);
    let drift = scale(a.clone(), error.clone());
    let update = drift.clone() - scale(step.clone(), Expr::symbol(noise.name()));
    assert_identity(coefficient(&update, 0), drift);
    let squared_step = square(update);
    let conditional_second_moment =
        coefficient(&squared_step, 0) + &variance * coefficient(&squared_step, 2);
    assert_identity(
        conditional_second_moment,
        Expr::add([
            scale(a_squared.clone(), square(error)),
            scale(step.pow(2), variance),
        ]),
    );

    let one = Expr::integer(1);
    let numerator_k = one.clone() - square(gain_k.clone());
    let numerator_next = one - square(scale(a.clone(), gain_k));
    assert_identity(
        numerator_next,
        Expr::add([
            scale(a_squared.clone(), numerator_k),
            rational(BigRational::one() - a_squared),
        ]),
    );
}

fn root_sum_and_gap(lo: &Expr, hi: &Expr) -> [Expr; 2] {
    [lo + hi, hi - lo]
}

fn matrix_2x2(rows: [[Expr; 2]; 2]) -> SymbolicExprMatrix {
    SymbolicExprMatrix::from_rows(rows.into_iter().map(Vec::from).collect())
        .expect("fixed 2x2 proof matrix")
}

fn assert_identity(left: Expr, right: Expr) {
    let residual = expand(&(left - right)).expect("polynomial proof expands exactly");
    assert!(
        residual.is_zero(),
        "nonzero symbolic certificate residual: {residual:?}"
    );
}

fn positive(value: BigRational, parameter: &'static str) -> Result<BigRational, MethodError> {
    if value.denom().is_zero() {
        return Err(MethodError::ZeroDenominator);
    }
    let value = value.reduced();
    require(value.is_positive(), parameter, "strictly positive")?;
    Ok(value)
}

fn require(
    condition: bool,
    parameter: &'static str,
    range: &'static str,
) -> Result<(), MethodError> {
    condition
        .then_some(())
        .ok_or(MethodError::InvalidRange { parameter, range })
}

fn rational(value: BigRational) -> Expr {
    Expr::from_normalized_rational(value)
}

fn scale(coefficient: BigRational, value: Expr) -> Expr {
    Expr::mul([rational(coefficient), value])
}

fn square(value: Expr) -> Expr {
    Expr::pow(value, 2).expect("positive integer power")
}

#[cfg(test)]
mod tests {
    use symrs::RationalFunction;

    use super::*;

    #[test]
    fn gradient_descent_attains_smoothness_bound_on_quadratic() {
        let proof = gradient_descent(q(3, 1), q(1, 2)).unwrap();
        assert_decomposition(
            &proof,
            [
                ("f_x", q(6, 1)),
                ("f_next", q(3, 2)),
                ("norm_g_squared", q(36, 1)),
            ],
            &[q(0, 1)],
        );
        let boundary = gradient_descent(q(3, 1), q(2, 3)).unwrap();
        assert_eq!(
            boundary.decomposition().0,
            &(Expr::symbol("f_x") - Expr::symbol("f_next"))
        );
    }

    #[test]
    fn nesterov_potential_uses_both_convexity_comparisons() {
        let proof = nesterov_acceleration(q(2, 1), q(1, 2)).unwrap();
        // f(x)=x², x=3, z=1, u=0, y=2, x_next=0, z_next=-3.
        assert_decomposition(
            &proof,
            [
                ("f_x", q(9, 1)),
                ("f_y", q(4, 1)),
                ("f_next", q(0, 1)),
                ("f_u", q(0, 1)),
                ("g_dot_x_minus_y", q(4, 1)),
                ("g_dot_u_minus_y", q(-8, 1)),
                ("norm_g_squared", q(16, 1)),
                ("norm_z_minus_u_squared", q(1, 1)),
            ],
            &[q(0, 1), q(2, 1), q(8, 1)],
        );
        let initial = nesterov_acceleration(q(2, 1), q(1, 1)).unwrap();
        assert!(initial.decomposition().1[1].is_zero());
    }

    #[test]
    fn mirror_descent_keeps_the_constrained_optimality_slack() {
        let proof = mirror_descent(q(1, 1), q(1, 2)).unwrap();
        // h(x)=x²/2, f(x)=x, feasible x>=0; x=1/4, x_next=0, u=1.
        assert_decomposition(
            &proof,
            [
                ("h_x", q(1, 32)),
                ("h_next", q(0, 1)),
                ("h_u", q(1, 2)),
                ("grad_h_x_dot_u_minus_x", q(3, 16)),
                ("grad_h_x_dot_next_minus_x", q(-1, 16)),
                ("grad_h_next_dot_u_minus_next", q(0, 1)),
                ("f_x", q(1, 4)),
                ("f_u", q(1, 1)),
                ("g_dot_u_minus_x", q(3, 4)),
                ("g_dot_next_minus_x", q(-1, 4)),
                ("norm_next_minus_x", q(1, 4)),
                ("dual_norm_g", q(1, 1)),
            ],
            &[q(0, 1), q(1, 4), q(0, 1), q(0, 1), q(1, 32)],
        );
    }

    #[test]
    fn proximal_gradient_descent_checks_the_nonsmooth_subgradient_term() {
        let proof = proximal_gradient_descent(q(1, 1), q(1, 2)).unwrap();
        // f(x)=x²/2, h(x)=|x|, x=1/2 and prox step x_next=0.
        assert_decomposition(
            &proof,
            [
                ("f_x", q(1, 8)),
                ("f_next", q(0, 1)),
                ("h_x", q(1, 2)),
                ("h_next", q(0, 1)),
                ("g_dot_next_minus_x", q(-1, 4)),
                ("norm_next_minus_x_squared", q(1, 4)),
            ],
            &[q(0, 1), q(1, 4)],
        );
    }

    #[test]
    fn heavy_ball_spectral_radius_is_not_an_iterate_norm_factor() {
        let proof = heavy_ball_quadratic(q(1, 1), q(9, 1)).unwrap();
        let (step, momentum) = proof.parameters();
        assert_eq!(step.as_rational(), Some(&q(1, 4)));
        assert_eq!(momentum.as_rational(), Some(&q(1, 4)));
        assert_eq!(proof.spectral_radius().as_rational(), Some(&q(1, 2)));
        let a = q(1, 1) + momentum.as_rational().unwrap() - step.as_rational().unwrap();
        let e_1 = &a * q(1, 1) - momentum.as_rational().unwrap() * q(0, 1);
        assert_eq!(e_1, q(1, 1));
        assert_eq!(a * e_1 - momentum.as_rational().unwrap(), q(3, 4));
    }

    #[test]
    fn heavy_ball_handles_equal_bounds_and_exact_irrational_constants() {
        let equal = heavy_ball_quadratic(q(4, 1), q(4, 1)).unwrap();
        assert_eq!(equal.parameters().0.as_rational(), Some(&q(1, 4)));
        assert!(equal.parameters().1.is_zero());
        assert!(equal.spectral_radius().is_zero());

        let irrational = heavy_ball_quadratic(q(1, 1), q(2, 1)).unwrap();
        let root = Expr::pow_rational(Expr::integer(2), q(1, 2)).unwrap();
        let expected_sum = Expr::add([root.clone(), Expr::integer(1)]);
        assert_eq!(
            irrational.spectral_radius(),
            &Expr::mul([
                root - Expr::integer(1),
                Expr::pow(expected_sum, -1).unwrap()
            ])
        );
    }

    #[test]
    fn local_sgd_matches_exhaustive_independent_two_worker_round() {
        let proof = local_sgd_quadratic(q(1, 1), q(1, 2), 2, 2).unwrap();
        let (mean, second) = proof.conditional_moments(Expr::integer(2), Expr::integer(1));
        let mut enumerated_mean = q(0, 1);
        let mut enumerated_second = q(0, 1);
        for outcome in 0..16 {
            let mut endpoints = [q(2, 1), q(2, 1)];
            for (worker, error) in endpoints.iter_mut().enumerate() {
                for step in 0..2 {
                    let noise = if outcome & (1 << (worker * 2 + step)) == 0 {
                        q(-1, 1)
                    } else {
                        q(1, 1)
                    };
                    *error = (&*error - noise) * q(1, 2);
                }
            }
            let average = endpoints.into_iter().sum::<BigRational>() / q(2, 1);
            enumerated_mean += &average / q(16, 1);
            enumerated_second += average.pow(2) / q(16, 1);
        }
        assert_eq!(mean.as_rational(), Some(&enumerated_mean));
        assert_eq!(second.as_rational(), Some(&enumerated_second));
        assert_eq!(enumerated_mean, q(1, 2));
        assert_eq!(enumerated_second, q(13, 32));
    }

    #[test]
    fn local_sgd_preserves_the_signed_mean_gain_and_exact_cancellation() {
        let negative = local_sgd_quadratic(q(1, 1), q(3, 2), 1, 2).unwrap();
        let (mean, second) = negative.conditional_moments(Expr::integer(2), Expr::integer(1));
        assert_eq!(mean.as_rational(), Some(&q(-1, 1)));
        assert_eq!(second.as_rational(), Some(&q(17, 8)));

        let zero = local_sgd_quadratic(q(1, 1), q(1, 1), 3, 2).unwrap();
        let (mean, second) = zero.conditional_moments(Expr::integer(2), Expr::integer(1));
        assert!(mean.is_zero());
        assert_eq!(second.as_rational(), Some(&q(1, 2)));
    }

    #[test]
    fn method_domains_reject_invalid_rational_and_round_parameters() {
        assert_eq!(
            gradient_descent(BigRational::new_raw(1.into(), 0.into()), q(1, 1)).unwrap_err(),
            MethodError::ZeroDenominator
        );
        assert!(gradient_descent(BigRational::new_raw((-2).into(), (-4).into()), q(1, 1)).is_ok());
        assert!(gradient_descent(q(1, 1), q(0, 1)).is_err());
        assert!(gradient_descent(q(1, 1), q(5, 2)).is_err());
        assert!(nesterov_acceleration(q(1, 1), q(5, 4)).is_err());
        assert!(mirror_descent(q(0, 1), q(1, 1)).is_err());
        assert!(proximal_gradient_descent(q(2, 1), q(3, 4)).is_err());
        assert!(heavy_ball_quadratic(q(3, 1), q(2, 1)).is_err());
        assert!(local_sgd_quadratic(q(1, 1), q(2, 1), 1, 1).is_err());
        assert!(local_sgd_quadratic(q(1, 1), q(1, 1), 0, 1).is_err());
        assert!(local_sgd_quadratic(q(1, 1), q(1, 1), 1, 0).is_err());
    }

    #[test]
    #[should_panic(expected = "nonzero symbolic certificate residual")]
    fn checker_rejects_an_incorrect_decomposition() {
        let _ = checked_descent(Expr::symbol("x"), [(q(1, 1), Expr::symbol("y"))]);
    }

    fn q(n: i64, d: i64) -> BigRational {
        BigRational::new(n.into(), d.into())
    }

    fn assert_decomposition<const N: usize>(
        proof: &DescentCertificate,
        values: [(&str, BigRational); N],
        expected_terms: &[BigRational],
    ) {
        let (decrease, terms) = proof.decomposition();
        let values = values
            .into_iter()
            .map(|(name, value)| (Symbol::new(name), value))
            .collect();
        let evaluate = |expr: &Expr| {
            RationalFunction::from_expr_algebraic(expr)
                .unwrap()
                .evaluate(&values)
                .unwrap()
        };
        let actual_terms: Vec<_> = terms.iter().map(evaluate).collect();
        assert_eq!(actual_terms, expected_terms);
        assert_eq!(evaluate(decrease), expected_terms.iter().sum());
    }
}
