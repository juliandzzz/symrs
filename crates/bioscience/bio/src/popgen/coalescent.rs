//! Constant-clock Kingman moments and unfolded neutral frequency-spectrum constants.

use std::num::NonZeroU32;

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Zero};
use symrs::Expr;

use super::{Domain, PopulationError, RequireDomain};

/// For `n` sampled leaves, class `i` means that `i` leaves carry the derived allele.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct NeutralSpectrum(u32);

/// Raw moments in Kingman time, with `k -> k-1` at rate `k*(k-1)/2`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct KingmanMoments {
    mrca: Vec<Expr>,
    total_length: Vec<Expr>,
    covariance: Expr,
}

/// Exact finite-sample coefficients under the constant-size infinite-sites model.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct NeutralityConstants {
    a1: Expr,
    a2: Expr,
    tajima_pairwise_variance: [Expr; 2],
    tajima_contrast_variance: [Expr; 2],
    tajima_denominator: [Expr; 2],
    fay_wu_variance: [Expr; 2],
}

impl NeutralSpectrum {
    /// A segregating spectrum requires `sample >= 2`.
    pub fn new(sample: u32) -> Result<Self, PopulationError> {
        if sample < 2 {
            return Err(PopulationError::Domain(
                "an unfolded spectrum needs at least two leaves",
            ));
        }
        Ok(Self(sample))
    }

    /// Returns `[E ξ_1, ..., E ξ_(n-1)] = [θ/1, ..., θ/(n-1)]`.
    /// The mutation rate per lineage in Kingman time is `θ/2`.
    pub fn expected_counts(self, theta: &Expr) -> Result<Vec<Expr>, PopulationError> {
        let theta = Domain::Nonnegative.require(theta, "theta must be nonnegative")?;
        Ok((1..self.0)
            .map(|i| Expr::mul([theta.clone(), rational(1, i)]))
            .collect())
    }

    /// Exact weights of the raw contrast `H = π - θ_H`, in class order.
    pub fn fay_wu_h_weights(self) -> impl ExactSizeIterator<Item = Expr> {
        let n = i128::from(self.0);
        (1..self.0).map(move |i| {
            let i = i128::from(i);
            rational(2 * i * (n - 2 * i), n * (n - 1))
        })
    }

    /// Watterson harmonic sums, Tajima D denominator coefficients, and Fay–Wu H variance.
    pub fn neutrality_constants(self) -> NeutralityConstants {
        let (a1, a2) = harmonics(self.0);
        let n = i128::from(self.0);
        let b1 = ratio(n + 1, 3 * (n - 1));
        let b2 = ratio(2 * (n * n + n + 3), 9 * n * (n - 1));
        let c1 = &b1 - a1.recip();
        let c2 = &b2 - ratio(n + 2, n) / &a1 + &a2 / (&a1 * &a1);
        let tajima_denominator = [as_expr(&c1 / &a1), as_expr(&c2 / (&a1 * &a1 + &a2))];
        let b_next = &a2 + ratio(1, n * n);
        let h_theta = ratio(2 * (n - 2), 3 * (n - 1));
        let h_theta_squared = (ratio(18 * n * n * (3 * n + 2), 1) * b_next
            - ratio(88 * n * n * n + 9 * n * n - 13 * n + 6, 1))
            * ratio(4, 9 * n * (n - 1) * (n - 1));
        NeutralityConstants {
            a1: as_expr(a1),
            a2: as_expr(a2),
            tajima_pairwise_variance: [as_expr(b1), as_expr(b2)],
            tajima_contrast_variance: [as_expr(c1), as_expr(c2)],
            tajima_denominator,
            fay_wu_variance: [as_expr(h_theta), as_expr(h_theta_squared)],
        }
    }

    /// Exact Tajima D for unfolded site counts `ξ₁,…,ξ_(n−1)`. A zero variance is undefined.
    pub fn tajima_d(self, counts: &[u32]) -> Result<Expr, PopulationError> {
        let segregating = self.segregating_sites(counts)?;
        let constants = self.neutrality_constants();
        let watterson = super::quotient(segregating.clone(), constants.a1.clone())?;
        let n = i128::from(self.0);
        let pi = Expr::add((1..self.0).zip(counts).map(|(i, count)| {
            let i = i128::from(i);
            Expr::integer(*count) * rational(2 * i * (n - i), n * (n - 1))
        }));
        let [e1, e2] = constants.tajima_denominator;
        standardize(
            pi - watterson,
            e1 * &segregating + e2 * &segregating * (segregating.clone() - 1),
        )
    }

    /// Exact standardized `π − θ_H`, plugging in the unbiased estimates
    /// `S/a₁` for `θ` and `S(S−1)/(a₁²+a₂)` for `θ²`. A zero variance is undefined.
    pub fn normalized_fay_wu_h(self, counts: &[u32]) -> Result<Expr, PopulationError> {
        let segregating = self.segregating_sites(counts)?;
        let constants = self.neutrality_constants();
        let theta = super::quotient(segregating.clone(), constants.a1.clone())?;
        let theta_squared = super::quotient(
            &segregating * (segregating.clone() - 1),
            &constants.a1 * &constants.a1 + constants.a2,
        )?;
        let numerator = Expr::add(
            self.fay_wu_h_weights()
                .zip(counts)
                .map(|(weight, count)| weight * Expr::integer(*count)),
        );
        let [v1, v2] = constants.fay_wu_variance;
        standardize(numerator, v1 * theta + v2 * theta_squared)
    }

    fn segregating_sites(self, counts: &[u32]) -> Result<Expr, PopulationError> {
        if counts.len() != (self.0 - 1) as usize {
            return Err(PopulationError::Domain(
                "expected one count per segregating frequency class",
            ));
        }
        Ok(Expr::integer(
            counts.iter().map(|&count| u64::from(count)).sum::<u64>(),
        ))
    }
}

impl NeutralityConstants {
    /// `(a₁, a₂) = (Σ 1/i, Σ 1/i²)`, with `i=1,…,n−1`.
    /// Watterson uses `S/a₁`; `Var(S) = a₁*θ + a₂*θ²`.
    pub fn watterson(&self) -> (&Expr, &Expr) {
        (&self.a1, &self.a2)
    }

    /// `(b₁,b₂)` such that `Var(π) = b₁*θ + b₂*θ²`.
    pub fn tajima_pairwise_variance(&self) -> &[Expr; 2] {
        &self.tajima_pairwise_variance
    }

    /// `(c₁,c₂)` such that `Var(π − S/a₁) = c₁*θ + c₂*θ²`.
    pub fn tajima_contrast_variance(&self) -> &[Expr; 2] {
        &self.tajima_contrast_variance
    }

    /// `(e₁,e₂)` such that the squared Tajima D denominator is `e₁*S + e₂*S*(S−1)`.
    /// Both are zero for `n=2` and `n=3`, where the contrast is degenerate.
    pub fn tajima_denominator(&self) -> &[Expr; 2] {
        &self.tajima_denominator
    }

    /// `(v₁,v₂)` such that `Var(π − θ_H) = v₁*θ + v₂*θ²`.
    pub fn fay_wu_variance(&self) -> &[Expr; 2] {
        &self.fay_wu_variance
    }
}

impl KingmanMoments {
    /// Raw moments of the time to the MRCA, starting at order zero.
    pub fn mrca(&self) -> &[Expr] {
        &self.mrca
    }

    /// Raw moments of the total length, excluding any stem above the MRCA.
    pub fn total_length(&self) -> &[Expr] {
        &self.total_length
    }

    /// Covariance of the time to the MRCA and total length.
    pub fn covariance(&self) -> &Expr {
        &self.covariance
    }
}

/// Computes raw moments through `order` by adding the independent exponential
/// holding times. One sampled leaf has zero time and length.
pub fn kingman_moments(sample: NonZeroU32, order: usize) -> KingmanMoments {
    let mut mrca = vec![BigRational::zero(); order];
    let mut length = mrca.clone();
    let mut covariance = BigRational::zero();
    for k in 2..=sample.get() {
        let k = u64::from(k);
        let mean = ratio(2, k * (k - 1));
        let length_mean = ratio(2, k - 1);
        covariance += &mean * &length_mean;
        add_exponential(&mut mrca, &mean);
        add_exponential(&mut length, &length_mean);
    }
    KingmanMoments {
        mrca: with_zeroth_moment(mrca),
        total_length: with_zeroth_moment(length),
        covariance: as_expr(covariance),
    }
}

fn standardize(numerator: Expr, variance: Expr) -> Result<Expr, PopulationError> {
    let variance =
        Domain::Positive.require(&variance, "standardization requires a positive variance")?;
    Ok(numerator * Expr::pow_rational(variance, ratio(-1, 2))?)
}

fn add_exponential(moments: &mut [BigRational], mean: &BigRational) {
    let mut previous = BigRational::one();
    for (index, moment) in moments.iter_mut().enumerate() {
        // M_new(j) = M_old(j) + j * E[X] * M_new(j-1) for exponential X.
        *moment += mean * &previous * BigInt::from(index + 1);
        previous = moment.clone();
    }
}

fn with_zeroth_moment(values: Vec<BigRational>) -> Vec<Expr> {
    std::iter::once(Expr::integer(1))
        .chain(values.into_iter().map(as_expr))
        .collect()
}

fn harmonics(sample: u32) -> (BigRational, BigRational) {
    (1..u64::from(sample)).fold((BigRational::zero(), BigRational::zero()), |(a1, a2), i| {
        (a1 + ratio(1, i), a2 + ratio(1, i * i))
    })
}

fn rational(numerator: impl Into<BigInt>, denominator: impl Into<BigInt>) -> Expr {
    as_expr(ratio(numerator, denominator))
}

fn ratio(numerator: impl Into<BigInt>, denominator: impl Into<BigInt>) -> BigRational {
    BigRational::new(numerator.into(), denominator.into())
}

fn as_expr(rational: BigRational) -> Expr {
    Expr::from_normalized_rational(rational)
}
