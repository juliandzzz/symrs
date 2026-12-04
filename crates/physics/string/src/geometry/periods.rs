//! Exact one-parameter hypergeometric mirror symmetry near the large-complex-structure point.
//!
//! For `θ = z d/dz` the operator is `θ⁴ − C z ∏ᵢ(θ + αᵢ)`. Its Frobenius
//! periods are `ω₀(z)` and `ω₀(z) log z + g(z)`, with `ω₀(0) = 1`, `g(0) = 0`.
//! The mirror coordinate is `q = z exp(g/ω₀)`. The Yukawa coupling is normalized
//! to the classical triple intersection `κ` at `q = 0`.
//!
//! The built-in geometric presets use `ω₀[n] = ∏ⱼ(dⱼ n)! / ∏ᵢ(wᵢ n)!` and
//! `κ = ∏ⱼ dⱼ / ∏ᵢ wᵢ`, where `dⱼ` are defining degrees and `wᵢ` ambient weights.
//!
//! Every precision argument is an inclusive maximum degree. Series are dense,
//! in ascending degree, and represent classes modulo the next power; omitted
//! coefficients are unknown, not zero.

use std::alloc::Layout;

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Signed, Zero};
use rayon::prelude::*;
use thiserror::Error;

const PARALLEL_YUKAWA_MIN_DEGREE: usize = 32;

/// Hypergeometric Picard–Fuchs operator and its Yukawa normalization.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PicardFuchs {
    alphas: [BigRational; 4],
    scale: BigRational,
    classical_intersection: BigRational,
}

/// The fundamental period `ω₀` and the regular part `g` of the logarithmic period.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FrobeniusPeriods {
    fundamental: Vec<BigRational>,
    logarithmic_regular: Vec<BigRational>,
}

/// Invalid parameters, unrepresentable precision, or nonintegral enumerative output.
#[derive(Clone, Debug, Error, PartialEq, Eq)]
#[non_exhaustive]
pub enum PeriodError {
    /// The hypergeometric exponents do not satisfy the Calabi–Yau symmetry.
    #[error("exponents must lie in (0, 1) and pair under α ↦ 1 − α")]
    InvalidExponents,
    /// The discriminant scale is not positive.
    #[error("discriminant scale must be a positive rational")]
    InvalidScale,
    /// The classical triple intersection is not positive.
    #[error("classical triple intersection must be a positive rational")]
    InvalidIntersection,
    /// The dense coefficient buffer cannot be represented at this precision.
    #[error("maximum degree {max_degree} exceeds dense series capacity")]
    PrecisionTooLarge { max_degree: usize },
    /// The multicover coefficient at this degree is not an integer.
    #[error("genus-zero multicover inversion is nonintegral at degree {degree}")]
    NonIntegralInvariant { degree: usize },
}

impl PicardFuchs {
    /// Constructs a hypergeometric operator with exact scale and intersection.
    ///
    /// This checks the operator parameters, not whether they come from a
    /// Calabi–Yau threefold or whether the chosen scale is geometric.
    ///
    /// # Errors
    ///
    /// Returns [`PeriodError`] if the exponents are not in `(0, 1)` or do
    /// not pair under `α ↦ 1 − α`, or if either normalization is not positive.
    pub fn new(
        mut alphas: [BigRational; 4],
        scale: BigRational,
        classical_intersection: BigRational,
    ) -> Result<Self, PeriodError> {
        let one = BigRational::one();
        for alpha in &mut alphas {
            if alpha.denom().is_zero() {
                return Err(PeriodError::InvalidExponents);
            }
            *alpha = alpha.reduced();
            if !alpha.is_positive() || *alpha >= one {
                return Err(PeriodError::InvalidExponents);
            }
        }
        alphas.sort_unstable();
        if &alphas[0] + &alphas[3] != one || &alphas[1] + &alphas[2] != one {
            return Err(PeriodError::InvalidExponents);
        }
        if scale.denom().is_zero() || !scale.is_positive() {
            return Err(PeriodError::InvalidScale);
        }
        if classical_intersection.denom().is_zero() || !classical_intersection.is_positive() {
            return Err(PeriodError::InvalidIntersection);
        }
        Ok(Self {
            alphas,
            scale: scale.reduced(),
            classical_intersection: classical_intersection.reduced(),
        })
    }

    /// Degree-five hypersurface in `ℙ⁴`.
    #[must_use]
    pub fn quintic() -> Self {
        Self::geometric([1, 2, 3, 4], 5, 3_125, 5)
    }

    /// Degree-six hypersurface in `ℙ(1,1,1,1,2)`.
    #[must_use]
    pub fn sextic() -> Self {
        Self::geometric([1, 2, 4, 5], 6, 11_664, 3)
    }

    /// Degree-eight hypersurface in `ℙ(1,1,1,1,4)`.
    #[must_use]
    pub fn octic() -> Self {
        Self::geometric([1, 3, 5, 7], 8, 65_536, 2)
    }

    /// Degree-ten hypersurface in `ℙ(1,1,1,2,5)`.
    #[must_use]
    pub fn decic() -> Self {
        Self::geometric([1, 3, 7, 9], 10, 800_000, 1)
    }

    /// Complete intersection of a quadric and a quartic in `ℙ⁵`.
    #[must_use]
    pub fn quartic_quadric() -> Self {
        Self::geometric([1, 2, 2, 3], 4, 1_024, 8)
    }

    /// Complete intersection of two cubics in `ℙ⁵`.
    #[must_use]
    pub fn bicubic() -> Self {
        Self::geometric([1, 1, 2, 2], 3, 729, 9)
    }

    /// Complete intersection of a cubic and two quadrics in `ℙ⁶`.
    #[must_use]
    pub fn cubic_two_quadrics() -> Self {
        Self::geometric([2, 3, 3, 4], 6, 432, 12)
    }

    /// Complete intersection of four quadrics in `ℙ⁷`.
    #[must_use]
    pub fn four_quadrics() -> Self {
        Self::geometric([1, 1, 1, 1], 2, 256, 16)
    }

    /// Sorted exponents `αᵢ` of the four linear factors.
    #[must_use]
    pub fn alphas(&self) -> &[BigRational; 4] {
        &self.alphas
    }

    /// Scale `C` of the discriminant `1 − C z`.
    #[must_use]
    pub fn scale(&self) -> &BigRational {
        &self.scale
    }

    /// Classical triple intersection `κ` in the specified normalization.
    #[must_use]
    pub fn classical_intersection(&self) -> &BigRational {
        &self.classical_intersection
    }

    /// Computes `ω₀(z)` and `g(z)` through `z^max_degree`.
    ///
    /// # Errors
    ///
    /// Returns [`PeriodError::PrecisionTooLarge`] if the coefficient count
    /// cannot be represented by a dense coefficient buffer.
    pub fn frobenius_periods(&self, max_degree: usize) -> Result<FrobeniusPeriods, PeriodError> {
        Ok(self.frobenius(precision_len(max_degree)?))
    }

    /// Computes the mirror map `q(z) = z exp(g(z)/ω₀(z))` through `z^max_degree`.
    ///
    /// # Errors
    ///
    /// Returns [`PeriodError::PrecisionTooLarge`] if the coefficient count
    /// cannot be represented by a dense coefficient buffer.
    pub fn mirror_map(&self, max_degree: usize) -> Result<Vec<BigRational>, PeriodError> {
        let len = precision_len(max_degree)?;
        let mut q = Vec::with_capacity(len);
        q.push(BigRational::zero());
        if max_degree != 0 {
            let (_, jacobian) = self.period_and_log_jacobian(max_degree);
            q.extend(exp_integral(&jacobian[1..], &BigRational::one()));
        }
        Ok(q)
    }

    /// Computes the flat-coordinate Yukawa coupling `K(q)` through `q^max_degree`.
    ///
    /// In the algebraic coordinate this is
    /// `K(q(z)) = κ / ((1 − C z) ω₀(z)² (d log q / d log z)³)`.
    ///
    /// # Errors
    ///
    /// Returns [`PeriodError::PrecisionTooLarge`] if the coefficient count
    /// cannot be represented by a dense coefficient buffer.
    pub fn yukawa_coupling(&self, max_degree: usize) -> Result<Vec<BigRational>, PeriodError> {
        let len = precision_len(max_degree)?;
        let (period, jacobian) = self.period_and_log_jacobian(len);
        let residue_factor = self.yukawa_residue_factor(&period, &jacobian);
        // Taking Res in z instead of q lowers the Jacobian power by one:
        // [q^n] K(q) = [z^n] (K(q(z)) d log q/d log z) exp(−n g/ω₀).
        let log_derivative = &jacobian[1..];
        let coefficient = |n: usize| {
            let coordinate_weight = exp_integral(&log_derivative[..n], &-integer(n));
            reversed_dot(&residue_factor[..=n], &coordinate_weight)
        };
        let degrees = 0..len;
        Ok(if max_degree >= PARALLEL_YUKAWA_MIN_DEGREE {
            degrees.into_par_iter().map(coefficient).collect()
        } else {
            degrees.map(coefficient).collect()
        })
    }

    /// Computes degree-one through `max_degree` genus-zero Gopakumar–Vafa counts.
    ///
    /// The result starts with degree one (degree zero returns an empty vector).
    /// These counts satisfy `K(q) = κ + Σ₍d≥1₎ n_d d³ q^d/(1 − q^d)`.
    ///
    /// # Errors
    ///
    /// Returns [`PeriodError::PrecisionTooLarge`] for unrepresentable precision,
    /// or [`PeriodError::NonIntegralInvariant`] at the first nonintegral count
    /// (possible for custom operators or nongeometric normalizations).
    pub fn genus_zero_gv(&self, max_degree: usize) -> Result<Vec<BigInt>, PeriodError> {
        let mut remaining = self.yukawa_coupling(max_degree)?;
        let mut invariants = Vec::with_capacity(max_degree);
        for degree in 1..=max_degree {
            let contribution = &remaining[degree];
            let invariant = contribution / integer(degree).pow(3);
            if !invariant.is_integer() {
                return Err(PeriodError::NonIntegralInvariant { degree });
            }
            invariants.push(invariant.to_integer());
            let contribution = contribution.clone();
            for multiple in (degree..=max_degree).step_by(degree).skip(1) {
                remaining[multiple] -= &contribution;
            }
        }
        Ok(invariants)
    }

    fn geometric(numerators: [u32; 4], denominator: u32, scale: usize, kappa: usize) -> Self {
        Self {
            alphas: numerators.map(|n| BigRational::new(n.into(), denominator.into())),
            scale: integer(scale),
            classical_intersection: integer(kappa),
        }
    }

    fn frobenius(&self, len: usize) -> FrobeniusPeriods {
        let mut fundamental = Vec::with_capacity(len);
        let mut logarithmic_regular = Vec::with_capacity(len);
        fundamental.push(BigRational::one());
        logarithmic_regular.push(BigRational::zero());
        let mut log_derivative = BigRational::zero();
        let four = integer(4);

        // Differentiate the Frobenius recurrence with exponent ρ at ρ = 0.
        for degree in 1..len {
            let n = integer(degree);
            let previous_degree = integer(degree - 1);
            let mut step = self.scale.clone();
            for alpha in &self.alphas {
                let factor = &previous_degree + alpha;
                step *= &factor;
                log_derivative += factor.recip();
            }
            log_derivative -= &four / &n;
            let coefficient = &fundamental[degree - 1] * step / n.pow(4);
            logarithmic_regular.push(&coefficient * &log_derivative);
            fundamental.push(coefficient);
        }
        FrobeniusPeriods {
            fundamental,
            logarithmic_regular,
        }
    }

    fn period_and_log_jacobian(&self, len: usize) -> (Vec<BigRational>, Vec<BigRational>) {
        let FrobeniusPeriods {
            fundamental,
            logarithmic_regular: mut jacobian,
        } = self.frobenius(len);
        divide_by_unit(&mut jacobian, &fundamental);
        for (n, coefficient) in jacobian.iter_mut().enumerate().skip(1) {
            *coefficient *= integer(n);
        }
        jacobian[0] = BigRational::one();
        (fundamental, jacobian)
    }

    fn yukawa_residue_factor(
        &self,
        period: &[BigRational],
        jacobian: &[BigRational],
    ) -> Vec<BigRational> {
        let period_times_jacobian = product(period, jacobian);
        let mut denominator = product(&period_times_jacobian, &period_times_jacobian);
        for n in (1..denominator.len()).rev() {
            let discriminant_term = &self.scale * &denominator[n - 1];
            denominator[n] -= discriminant_term;
        }
        let mut numerator = vec![BigRational::zero(); denominator.len()];
        numerator[0] = self.classical_intersection.clone();
        divide_by_unit(&mut numerator, &denominator);
        numerator
    }
}

impl FrobeniusPeriods {
    /// Coefficients of the holomorphic fundamental period `ω₀(z)`.
    #[must_use]
    pub fn fundamental(&self) -> &[BigRational] {
        &self.fundamental
    }

    /// Coefficients of `g(z)` in the logarithmic period `ω₀(z) log z + g(z)`.
    #[must_use]
    pub fn logarithmic_regular(&self) -> &[BigRational] {
        &self.logarithmic_regular
    }
}

fn precision_len(max_degree: usize) -> Result<usize, PeriodError> {
    max_degree
        .checked_add(1)
        .filter(|&len| Layout::array::<BigRational>(len).is_ok())
        .ok_or(PeriodError::PrecisionTooLarge { max_degree })
}

/// Integrates the nonconstant terms against `dz/z` and exponentiates the result.
fn exp_integral(nonconstant: &[BigRational], scale: &BigRational) -> Vec<BigRational> {
    let mut result = Vec::with_capacity(nonconstant.len() + 1);
    result.push(BigRational::one());
    for n in 1..=nonconstant.len() {
        let coefficient = reversed_dot(&nonconstant[..n], &result) * scale / integer(n);
        result.push(coefficient);
    }
    result
}

/// Divides by a series with constant coefficient one.
fn divide_by_unit(series: &mut [BigRational], denominator: &[BigRational]) {
    for n in 1..series.len() {
        let (previous, current) = series.split_at_mut(n);
        current[0] -= reversed_dot(&denominator[1..=n], previous);
    }
}

fn product(left: &[BigRational], right: &[BigRational]) -> Vec<BigRational> {
    (0..left.len())
        .map(|n| reversed_dot(&left[..=n], &right[..=n]))
        .collect()
}

fn reversed_dot(left: &[BigRational], right: &[BigRational]) -> BigRational {
    left.iter()
        .zip(right.iter().rev())
        .map(|(a, b)| a * b)
        .sum()
}

fn integer(n: usize) -> BigRational {
    BigRational::from_integer(n.into())
}

#[cfg(test)]
mod tests;
