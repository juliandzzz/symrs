//! Exact privacy accounting for Gaussian shifts, fixed-order Rényi composition, and
//! Poisson subsampling under add/remove adjacency.
//!
//! This module computes implications of stated bounds. It does not infer a mechanism’s
//! sensitivity, verify a supplied privacy guarantee, or implement a noise sampler.

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Signed, Zero};
use symrs::{Expr, exp, ln};
use symrs_stats::Distribution;
use thiserror::Error;

/// Maximum order of the explicitly expanded Poisson Gaussian moment.
pub const MAX_SUBSAMPLED_GAUSSIAN_ORDER: i32 = 4096;

/// Invalid parameters or incompatible guarantees for privacy accounting.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Error)]
pub enum PrivacyError {
    #[error("a rational parameter has a zero denominator")]
    ZeroDenominator,
    #[error("Rényi order must be greater than one")]
    InvalidRenyiOrder,
    #[error("Rényi orders must agree for fixed-order composition")]
    RenyiOrderMismatch,
    #[error("epsilon must be nonnegative")]
    InvalidEpsilon,
    #[error("delta must lie in [0, 1]")]
    InvalidDelta,
    #[error("Rényi conversion requires delta in (0, 1)")]
    InvalidConversionDelta,
    #[error("Poisson inclusion probability must lie in [0, 1]")]
    InvalidInclusionProbability,
    #[error("the standardized Gaussian shift must be nonnegative")]
    InvalidGaussianShift,
    #[error("L2 sensitivity must be nonnegative")]
    InvalidSensitivity,
    #[error("Gaussian noise standard deviation must be positive")]
    InvalidNoiseStdDev,
    #[error("Poisson Gaussian order must be in 2..={MAX_SUBSAMPLED_GAUSSIAN_ORDER}")]
    InvalidSubsampledGaussianOrder,
}

/// A numerical bound on Rényi divergence at a single order, in both directions.
///
/// The type preserves the parameter domains and cannot carry a directed Gaussian mixture
/// moment. A mechanism-level guarantee depends on the assumptions of its constructor.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RdpBound {
    order: BigRational,
    epsilon: BigRational,
}

/// An exact pair of parameters for a symmetric approximate-DP guarantee.
///
/// Epsilon may be symbolic but is nonnegative by construction. The pair is not a
/// certificate that any particular mechanism satisfies the underlying assumptions.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ApproxDpBound {
    epsilon: Expr,
    delta: BigRational,
}

/// The Gaussian reference experiment `N(0, 1)` versus `N(mu, 1)` for `mu >= 0`.
///
/// Its tradeoff is the reference curve for `mu`-Gaussian DP. The model stores `mu²`
/// exactly, which remains rational after independent product composition.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GaussianDp {
    mu_squared: BigRational,
}

/// A standard-normal quantile parameter `t` for the Gaussian f-DP graph.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GaussianThreshold<'a> {
    /// The point with type-I error zero.
    NegativeInfinity,
    /// Name of the symbolic parameter `t`, ranging over all finite real numbers.
    RealParameter(&'a str),
    /// The point with type-I error one.
    PositiveInfinity,
}

impl RdpBound {
    /// Records a caller-established symmetric RDP guarantee at one order.
    ///
    /// Only the parameters are checked. The caller must establish that both ordered
    /// Rényi divergences are bounded by `epsilon` for every neighboring pair.
    ///
    /// # Errors
    /// Rejects malformed rationals, `order <= 1`, or negative `epsilon`.
    pub fn from_assumed_guarantee(
        order: &BigRational,
        epsilon: &BigRational,
    ) -> Result<Self, PrivacyError> {
        let order = renyi_order(order)?;
        let epsilon = normalized(epsilon)?;
        if epsilon.is_negative() {
            return Err(PrivacyError::InvalidEpsilon);
        }
        Ok(Self { order, epsilon })
    }

    /// Returns `(order, epsilon)` as exact rationals.
    pub fn parameters(&self) -> (&BigRational, &BigRational) {
        (&self.order, &self.epsilon)
    }

    /// Adds the fixed-order RDP bounds for two successive releases.
    ///
    /// For an adaptive second release, `next` must hold for the conditional mechanism
    /// at every fixed transcript from the first release, uniformly over neighbors
    /// under the same adjacency relation. Independence is not required.
    ///
    /// # Errors
    /// Returns [`PrivacyError::RenyiOrderMismatch`] if the orders differ.
    pub fn compose_adaptive(&self, next: &Self) -> Result<Self, PrivacyError> {
        if self.order != next.order {
            return Err(PrivacyError::RenyiOrderMismatch);
        }
        Ok(Self {
            order: self.order.clone(),
            epsilon: &self.epsilon + &next.epsilon,
        })
    }

    /// Converts the bound to approximate DP with `epsilon + log(1/delta)/(order - 1)`.
    /// A zero Rényi bound implies identical neighboring output laws, so it yields zero
    /// epsilon without the logarithmic penalty.
    ///
    /// # Errors
    /// Rejects a malformed rational or a `delta` outside `(0, 1)`.
    pub fn to_approximate_dp(&self, delta: &BigRational) -> Result<ApproxDpBound, PrivacyError> {
        let delta = normalized(delta)?;
        if !delta.is_positive() || delta >= BigRational::one() {
            return Err(PrivacyError::InvalidConversionDelta);
        }
        let epsilon = if self.epsilon.is_zero() {
            Expr::integer(0)
        } else {
            let inverse_order_gap = (&self.order - BigRational::one()).recip();
            Expr::add([
                Expr::from_normalized_rational(self.epsilon.clone()),
                Expr::mul([
                    Expr::from_normalized_rational(inverse_order_gap),
                    ln(Expr::from_normalized_rational(delta.recip())),
                ]),
            ])
        };
        Ok(ApproxDpBound { epsilon, delta })
    }
}

impl ApproxDpBound {
    /// Records caller-established symmetric approximate-DP parameters.
    ///
    /// This checks the numerical domain, not the guarantee for any actual mechanism.
    ///
    /// # Errors
    /// Rejects malformed rationals, negative `epsilon`, or a `delta` outside `[0, 1]`.
    pub fn from_assumed_guarantee(
        epsilon: &BigRational,
        delta: &BigRational,
    ) -> Result<Self, PrivacyError> {
        let epsilon = normalized(epsilon)?;
        if epsilon.is_negative() {
            return Err(PrivacyError::InvalidEpsilon);
        }
        Ok(Self {
            epsilon: Expr::from_normalized_rational(epsilon),
            delta: probability(delta, PrivacyError::InvalidDelta)?,
        })
    }

    /// Returns `(epsilon, delta)` without numerical approximation.
    pub fn parameters(&self) -> (&Expr, &BigRational) {
        (&self.epsilon, &self.delta)
    }

    /// Amplifies an add/remove guarantee by independent, per-record Poisson sampling.
    ///
    /// Every record is independently included with the same probability `q`; the
    /// base mechanism uses independent randomness, and only its output on the
    /// subsample is released. The base guarantee must apply to all add/remove
    /// neighbors of possible subsamples. Both directions
    /// are bounded by `(log(1 + q * (exp(epsilon) - 1)), q * delta)`.
    ///
    /// For an event let `P` be its probability on the smaller sample and `Q` its
    /// probability conditional on including the added record, both averaged over
    /// the same shared-record sampling. Write `a = exp(epsilon)`, `b = 1 - q + qa`,
    /// and `R = (1 - q)P + qQ`. Then `Q <= aP + delta` gives `R <= bP + q delta`.
    /// The reverse inequality follows from `P <= aQ + delta`, since
    /// `b(1 - q + q/a) >= 1` and `b/a <= 1`.
    ///
    /// # Errors
    /// Rejects a malformed rational or an inclusion probability outside `[0, 1]`.
    pub fn amplify_poisson_add_remove(
        &self,
        inclusion_probability: &BigRational,
    ) -> Result<Self, PrivacyError> {
        let q = probability(
            inclusion_probability,
            PrivacyError::InvalidInclusionProbability,
        )?;
        let epsilon = if q.is_one() {
            self.epsilon.clone()
        } else if q.is_zero() || self.epsilon.is_zero() {
            Expr::integer(0)
        } else {
            ln(Expr::add([
                Expr::from_normalized_rational(BigRational::one() - &q),
                Expr::mul([
                    Expr::from_normalized_rational(q.clone()),
                    exp(&self.epsilon),
                ]),
            ]))
        };
        Ok(Self {
            epsilon,
            delta: q * &self.delta,
        })
    }
}

impl GaussianDp {
    /// Constructs the Gaussian reference pair at a given standardized shift.
    ///
    /// # Errors
    /// Rejects a malformed rational or a negative `mu`.
    pub fn new(mu: &BigRational) -> Result<Self, PrivacyError> {
        let mu = normalized(mu)?;
        if mu.is_negative() {
            return Err(PrivacyError::InvalidGaussianShift);
        }
        Ok(Self {
            mu_squared: mu.pow(2),
        })
    }

    /// Models a vector-valued query with additive isotropic Gaussian noise.
    ///
    /// The caller must bound the query’s L2 shift over all neighbors by `l2_sensitivity`.
    /// The same covariance `noise_stddev² * I` must apply to all datasets. The resulting
    /// standardized shift is `l2_sensitivity / noise_stddev`; it is exact for a pair
    /// attaining that sensitivity and bounds all smaller shifts.
    ///
    /// # Errors
    /// Rejects malformed rationals, a negative sensitivity, or a nonpositive noise scale.
    pub fn from_gaussian_noise(
        l2_sensitivity: &BigRational,
        noise_stddev: &BigRational,
    ) -> Result<Self, PrivacyError> {
        let sensitivity = normalized(l2_sensitivity)?;
        let scale = normalized(noise_stddev)?;
        if sensitivity.is_negative() {
            return Err(PrivacyError::InvalidSensitivity);
        }
        if !scale.is_positive() {
            return Err(PrivacyError::InvalidNoiseStdDev);
        }
        Ok(Self {
            mu_squared: (sensitivity / scale).pow(2),
        })
    }

    /// Returns the exact square of the standardized shift.
    pub fn mu_squared(&self) -> &BigRational {
        &self.mu_squared
    }

    /// Computes `order * mu² / 2`, the Gaussian Rényi divergence in either direction.
    ///
    /// # Errors
    /// Rejects a malformed rational or `order <= 1`.
    pub fn rdp(&self, order: &BigRational) -> Result<RdpBound, PrivacyError> {
        let order = renyi_order(order)?;
        let epsilon = self.gaussian_renyi(&order);
        Ok(RdpBound { order, epsilon })
    }

    /// Returns the exact `(type-I error, minimal type-II error)` on the reference curve.
    ///
    /// For real `t` the graph point is `(Phi(t), Phi(-t - mu))`, where `Phi` denotes
    /// the standard-normal CDF and the likelihood-ratio test rejects above `-t`.
    /// This is a parametric representation of `Phi(Phi^-1(1 - alpha) - mu)`, not a
    /// numerical quantile routine. The endpoints are `(0, 1)` and `(1, 0)`. When
    /// `mu = 0`, the curve is exactly `beta = 1 - alpha` (randomized tests allowed).
    pub fn tradeoff(&self, threshold: GaussianThreshold<'_>) -> (Expr, Expr) {
        let t = match threshold {
            GaussianThreshold::NegativeInfinity => return (Expr::integer(0), Expr::integer(1)),
            GaussianThreshold::PositiveInfinity => return (Expr::integer(1), Expr::integer(0)),
            GaussianThreshold::RealParameter(name) => Expr::symbol(name),
        };
        let normal = Distribution::normal(Expr::integer(0), Expr::integer(1))
            .expect("standard normal parameters are valid");
        let alpha = normal_cdf(&normal, &t);
        let beta = if self.mu_squared.is_zero() {
            Expr::add([
                Expr::integer(1),
                Expr::mul([Expr::integer(-1), alpha.clone()]),
            ])
        } else {
            let mu = Expr::pow_rational(
                Expr::from_normalized_rational(self.mu_squared.clone()),
                BigRational::new(1.into(), 2.into()),
            )
            .expect("the square root of the squared shift is defined");
            let shifted = Expr::mul([Expr::integer(-1), Expr::add([t, mu])]);
            normal_cdf(&normal, &shifted)
        };
        (alpha, beta)
    }

    /// Combines independent Gaussian DP guarantees by adding squared shifts.
    ///
    /// For each fixed neighboring pair the released laws must factor as products
    /// on both datasets, and each factor must satisfy its stated GDP bound. The
    /// Gaussian reference experiments compose exactly because the log likelihood
    /// ratios add as independent normal variables. An empty product has shift zero.
    /// The product bound follows from tensorization of testing tradeoff dominance.
    /// This API does not claim adaptive composition of arbitrary GDP bounds.
    pub fn compose_independent(bounds: &[Self]) -> Self {
        Self {
            mu_squared: bounds.iter().map(|bound| &bound.mu_squared).sum(),
        }
    }

    /// Returns the directed Rényi divergence `D_order(R || P)` of a Gaussian mixture.
    ///
    /// For `P = N(0, 1)`, `Q = N(mu, 1)` and `R = (1 - q)P + qQ`,
    /// the exact moment under `P` of `(dR/dP)^order` is
    /// `sum_k binom(order,k) (1-q)^(order-k) q^k exp(k(k-1) mu²/2)`.
    /// The result is its natural logarithm divided by `order - 1`.
    /// Indeed, for `X ~ P`, the likelihood ratio `dQ/dP` is `exp(mu X - mu²/2)`;
    /// its `k`th moment is the exponential above by the normal moment formula.
    ///
    /// With independent Poisson inclusion and add/remove adjacency, suppose the
    /// base query adds independent Gaussian noise of the same isotropic covariance
    /// to every subsample. Each shared subsample then induces such a shifted pair.
    /// If `mu` uniformly bounds the standardized shift, the same expression bounds
    /// the marginal divergence from the larger to the smaller dataset by
    /// conditioning on the shared sample and then applying data processing. This
    /// does not bound the reverse divergence. For a bidirectional result, see
    /// [`ApproxDpBound::amplify_poisson_add_remove`]. The expanded moment has
    /// linearly many terms in `order`.
    ///
    /// # Errors
    /// Requires integer `order` in `2..=MAX_SUBSAMPLED_GAUSSIAN_ORDER` and a valid
    /// rational `inclusion_probability` in `[0, 1]`.
    pub fn poisson_mixture_forward_rdp(
        &self,
        order: i32,
        inclusion_probability: &BigRational,
    ) -> Result<Expr, PrivacyError> {
        if !(2..=MAX_SUBSAMPLED_GAUSSIAN_ORDER).contains(&order) {
            return Err(PrivacyError::InvalidSubsampledGaussianOrder);
        }
        let q = probability(
            inclusion_probability,
            PrivacyError::InvalidInclusionProbability,
        )?;
        if q.is_zero() || self.mu_squared.is_zero() {
            return Ok(Expr::integer(0));
        }
        if q.is_one() {
            return Ok(Expr::from_normalized_rational(
                self.gaussian_renyi(&BigRational::from_integer(order.into())),
            ));
        }
        let moment = self.poisson_moment(order, q);
        let scale = BigRational::new(1.into(), (order - 1).into());
        Ok(Expr::mul([
            Expr::from_normalized_rational(scale),
            ln(moment),
        ]))
    }

    fn gaussian_renyi(&self, order: &BigRational) -> BigRational {
        order * &self.mu_squared / BigInt::from(2)
    }

    fn poisson_moment(&self, order: i32, q: BigRational) -> Expr {
        let one_minus_q = BigRational::one() - &q;
        let zero_count = one_minus_q.pow(order);
        let odds = q / one_minus_q;
        let mut weight = &zero_count * &odds * BigInt::from(order);
        let constant = Expr::from_normalized_rational(zero_count + &weight);
        let higher_counts = (2..=order).map(|k| {
            weight *= &odds * BigRational::new((order - k + 1).into(), k.into());
            let exponent = &self.mu_squared * BigInt::from(k * (k - 1) / 2);
            Expr::mul([
                Expr::from_normalized_rational(weight.clone()),
                exp(Expr::from_normalized_rational(exponent)),
            ])
        });
        Expr::add(std::iter::once(constant).chain(higher_counts))
    }
}

fn renyi_order(order: &BigRational) -> Result<BigRational, PrivacyError> {
    let order = normalized(order)?;
    if order <= BigRational::one() {
        return Err(PrivacyError::InvalidRenyiOrder);
    }
    Ok(order)
}

fn probability(input: &BigRational, error: PrivacyError) -> Result<BigRational, PrivacyError> {
    let value = normalized(input)?;
    if value.is_negative() || value > BigRational::one() {
        return Err(error);
    }
    Ok(value)
}

fn normalized(input: &BigRational) -> Result<BigRational, PrivacyError> {
    if input.denom().is_zero() {
        return Err(PrivacyError::ZeroDenominator);
    }
    Ok(input.reduced())
}

fn normal_cdf(normal: &Distribution, x: &Expr) -> Expr {
    normal
        .cdf(x)
        .expect("the Gaussian threshold is a real parameter")
        .default()
        .expect("the normal CDF is a single expression on the real line")
        .clone()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gaussian_rdp_accepts_fractional_orders_and_composes_exactly() {
        let order = rat(5, 2);
        let model = GaussianDp::from_gaussian_noise(&rat(3, 5), &rat(6, 5)).unwrap();
        let first = model.rdp(&order).unwrap();
        let second = RdpBound::from_assumed_guarantee(&rat(10, 4), &rat(7, 16)).unwrap();
        let identity = GaussianDp::new(&rat(0, 1)).unwrap().rdp(&order).unwrap();

        assert_eq!(model.mu_squared(), &rat(1, 4));
        assert_eq!(first.parameters(), (&order, &rat(5, 16)));
        assert_eq!(first.compose_adaptive(&identity).unwrap(), first);
        assert_eq!(
            first.compose_adaptive(&second).unwrap().parameters(),
            (&order, &rat(3, 4)),
        );
        assert_eq!(
            first.compose_adaptive(&model.rdp(&rat(2, 1)).unwrap()),
            Err(PrivacyError::RenyiOrderMismatch),
        );
    }

    #[test]
    fn renyi_conversion_is_symbolic_and_exact_on_zero_bound() {
        let delta = rat(1, 10);
        let bound = RdpBound::from_assumed_guarantee(&rat(5, 2), &rat(1, 4)).unwrap();
        let approx = bound.to_approximate_dp(&delta).unwrap();
        let epsilon = Expr::add([exact(1, 4), Expr::mul([exact(2, 3), ln(Expr::integer(10))])]);
        assert_eq!(approx.parameters(), (&epsilon, &delta));
        assert_eq!(
            approx
                .amplify_poisson_add_remove(&rat(1, 2))
                .unwrap()
                .parameters(),
            (
                &ln(Expr::add([
                    exact(1, 2),
                    Expr::mul([exact(1, 2), exp(epsilon)])
                ])),
                &rat(1, 20)
            ),
        );

        let zero = RdpBound::from_assumed_guarantee(&rat(5, 2), &rat(0, 1)).unwrap();
        assert_eq!(
            zero.to_approximate_dp(&delta).unwrap().parameters(),
            (&Expr::integer(0), &delta),
        );
        for invalid_delta in [rat(-1, 10), rat(0, 1), rat(1, 1), rat(11, 10)] {
            assert_eq!(
                bound.to_approximate_dp(&invalid_delta),
                Err(PrivacyError::InvalidConversionDelta),
            );
        }
    }

    #[test]
    fn gaussian_gdp_graph_has_correct_orientation_and_endpoints() {
        let mu = rat(3, 2);
        let model = GaussianDp::new(&mu).unwrap();
        let (alpha, beta) = model.tradeoff(GaussianThreshold::RealParameter("t"));
        let normal = Distribution::normal(Expr::integer(0), Expr::integer(1)).unwrap();
        assert_eq!(
            normal.cdf(&Expr::symbol("t")).unwrap().default(),
            Some(&alpha)
        );
        let beta_argument = Expr::mul([
            Expr::integer(-1),
            Expr::add([Expr::symbol("t"), exact(3, 2)]),
        ]);
        assert_eq!(normal.cdf(&beta_argument).unwrap().default(), Some(&beta));
        assert!(!alpha.domain_conditions().is_empty());
        assert!(!beta.domain_conditions().is_empty());

        for model in [model, GaussianDp::new(&rat(0, 1)).unwrap()] {
            assert_eq!(
                model.tradeoff(GaussianThreshold::NegativeInfinity),
                (Expr::integer(0), Expr::integer(1)),
            );
            assert_eq!(
                model.tradeoff(GaussianThreshold::PositiveInfinity),
                (Expr::integer(1), Expr::integer(0)),
            );
        }
    }

    #[test]
    fn gaussian_gdp_identity_uses_the_exact_complement() {
        let model = GaussianDp::new(&rat(0, 1)).unwrap();
        let (alpha, beta) = model.tradeoff(GaussianThreshold::RealParameter("u"));
        assert_eq!(
            beta,
            Expr::add([Expr::integer(1), Expr::mul([Expr::integer(-1), alpha])]),
        );
    }

    #[test]
    fn independent_gaussian_gdp_composition_adds_squared_shifts() {
        let zero = GaussianDp::new(&rat(0, 1)).unwrap();
        let three = GaussianDp::new(&rat(3, 1)).unwrap();
        let four = GaussianDp::new(&rat(4, 1)).unwrap();
        let five = GaussianDp::new(&rat(5, 1)).unwrap();
        assert_eq!(GaussianDp::compose_independent(&[]), zero);
        assert_eq!(GaussianDp::compose_independent(&[three, zero, four]), five);

        let one = GaussianDp::new(&rat(1, 1)).unwrap();
        let composed = GaussianDp::compose_independent(&[one.clone(), one]);
        assert_eq!(composed.mu_squared(), &rat(2, 1));
        assert_eq!(composed.rdp(&rat(3, 2)).unwrap().parameters().1, &rat(3, 2));
    }

    #[test]
    fn poisson_gaussian_matches_second_and_third_order_binomial_moments() {
        let model = GaussianDp::new(&rat(2, 1)).unwrap();
        let second = ln(Expr::add([
            exact(8, 9),
            Expr::mul([exact(1, 9), exp(Expr::integer(4))]),
        ]));
        assert_eq!(model.poisson_mixture_forward_rdp(2, &rat(1, 3)), Ok(second));

        let third_moment = Expr::add([
            exact(1, 2),
            Expr::mul([exact(3, 8), exp(Expr::integer(4))]),
            Expr::mul([exact(1, 8), exp(Expr::integer(12))]),
        ]);
        assert_eq!(
            model.poisson_mixture_forward_rdp(3, &rat(1, 2)),
            Ok(Expr::mul([exact(1, 2), ln(third_moment)])),
        );
    }

    #[test]
    fn poisson_gaussian_collapses_at_inclusion_and_shift_boundaries() {
        let model = GaussianDp::new(&rat(3, 2)).unwrap();
        let zero = GaussianDp::new(&rat(0, 1)).unwrap();
        assert_eq!(
            model.poisson_mixture_forward_rdp(2, &rat(0, 1)),
            Ok(Expr::integer(0))
        );
        assert_eq!(
            zero.poisson_mixture_forward_rdp(5, &rat(1, 2)),
            Ok(Expr::integer(0))
        );
        assert_eq!(
            model.poisson_mixture_forward_rdp(5, &rat(1, 1)),
            Ok(exact(45, 8))
        );
        assert_eq!(
            zero.poisson_mixture_forward_rdp(MAX_SUBSAMPLED_GAUSSIAN_ORDER, &rat(1, 2)),
            Ok(Expr::integer(0)),
        );
        for order in [i32::MIN, 1, MAX_SUBSAMPLED_GAUSSIAN_ORDER + 1, i32::MAX] {
            assert_eq!(
                model.poisson_mixture_forward_rdp(order, &rat(1, 2)),
                Err(PrivacyError::InvalidSubsampledGaussianOrder),
            );
        }
    }

    #[test]
    fn approximate_dp_poisson_amplifies_both_parameters_and_preserves_identities() {
        let base = ApproxDpBound::from_assumed_guarantee(&rat(2, 1), &rat(1, 20)).unwrap();
        let epsilon = ln(Expr::add([
            exact(2, 3),
            Expr::mul([exact(1, 3), exp(Expr::integer(2))]),
        ]));
        let amplified = base.amplify_poisson_add_remove(&rat(1, 3)).unwrap();
        assert_eq!(amplified.parameters(), (&epsilon, &rat(1, 60)));
        assert_eq!(
            base.amplify_poisson_add_remove(&rat(1, 1)),
            Ok(base.clone())
        );
        assert_eq!(
            base.amplify_poisson_add_remove(&rat(0, 1))
                .unwrap()
                .parameters(),
            (&Expr::integer(0), &rat(0, 1)),
        );

        let pure = ApproxDpBound::from_assumed_guarantee(&rat(2, 1), &rat(0, 1)).unwrap();
        assert!(
            pure.amplify_poisson_add_remove(&rat(1, 3))
                .unwrap()
                .parameters()
                .1
                .is_zero()
        );
        let vacuous = ApproxDpBound::from_assumed_guarantee(&rat(0, 1), &rat(1, 1)).unwrap();
        assert_eq!(
            vacuous
                .amplify_poisson_add_remove(&rat(1, 3))
                .unwrap()
                .parameters(),
            (&Expr::integer(0), &rat(1, 3)),
        );
    }

    #[test]
    fn privacy_parameters_validate_external_domains_and_normalize_raw_ratios() {
        let zero = rat(0, 1);
        let one = rat(1, 1);
        let two = rat(2, 1);
        let negative = rat(-1, 1);
        let malformed = BigRational::new_raw(1.into(), 0.into());
        assert_eq!(
            GaussianDp::new(&malformed),
            Err(PrivacyError::ZeroDenominator)
        );
        assert_eq!(
            GaussianDp::new(&negative),
            Err(PrivacyError::InvalidGaussianShift)
        );
        assert_eq!(
            GaussianDp::new(&BigRational::new_raw((-4).into(), (-2).into())),
            GaussianDp::new(&two),
        );
        assert_eq!(
            GaussianDp::from_gaussian_noise(&negative, &one),
            Err(PrivacyError::InvalidSensitivity),
        );
        for scale in [&zero, &negative] {
            assert_eq!(
                GaussianDp::from_gaussian_noise(&one, scale),
                Err(PrivacyError::InvalidNoiseStdDev)
            );
        }
        assert_eq!(
            GaussianDp::from_gaussian_noise(&zero, &one),
            GaussianDp::new(&zero)
        );
        assert_eq!(
            RdpBound::from_assumed_guarantee(&one, &zero),
            Err(PrivacyError::InvalidRenyiOrder)
        );
        assert_eq!(
            RdpBound::from_assumed_guarantee(&two, &negative),
            Err(PrivacyError::InvalidEpsilon)
        );
        assert_eq!(
            ApproxDpBound::from_assumed_guarantee(&negative, &zero),
            Err(PrivacyError::InvalidEpsilon)
        );
        let model = GaussianDp::new(&one).unwrap();
        let base = ApproxDpBound::from_assumed_guarantee(&one, &zero).unwrap();
        for invalid in [&negative, &two] {
            assert_eq!(
                ApproxDpBound::from_assumed_guarantee(&one, invalid),
                Err(PrivacyError::InvalidDelta)
            );
            assert_eq!(
                base.amplify_poisson_add_remove(invalid),
                Err(PrivacyError::InvalidInclusionProbability)
            );
            assert_eq!(
                model.poisson_mixture_forward_rdp(2, invalid),
                Err(PrivacyError::InvalidInclusionProbability)
            );
        }
        assert_eq!(
            base.amplify_poisson_add_remove(&malformed),
            Err(PrivacyError::ZeroDenominator)
        );
    }

    fn rat(numerator: i64, denominator: i64) -> BigRational {
        BigRational::new(numerator.into(), denominator.into())
    }

    fn exact(numerator: i64, denominator: i64) -> Expr {
        Expr::from_normalized_rational(rat(numerator, denominator))
    }
}
