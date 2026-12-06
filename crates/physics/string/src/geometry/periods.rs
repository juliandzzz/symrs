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
mod tests {
    use super::{PeriodError, PicardFuchs};
    use num_bigint::BigInt;
    use num_rational::BigRational;

    #[test]
    fn quintic_frobenius_periods_and_mirror_map() {
        let quintic = PicardFuchs::quintic();
        assert_eq!(
            quintic.alphas(),
            &[frac(1, 5), frac(2, 5), frac(3, 5), frac(4, 5)]
        );
        assert_eq!(quintic.scale(), &frac(3_125, 1));
        let periods = quintic.frobenius_periods(3).unwrap();
        assert_eq!(
            periods.fundamental(),
            rationals([1, 120, 113_400, 168_168_000])
        );
        assert_eq!(
            &periods.logarithmic_regular()[..3],
            rationals([0, 770, 810_225])
        );
        assert_eq!(
            quintic.mirror_map(4).unwrap(),
            rationals([0, 1, 770, 1_014_275, 1_703_916_750]),
        );
    }

    #[test]
    fn quintic_yukawa_and_genus_zero_gv() {
        let quintic = PicardFuchs::quintic();
        assert_eq!(
            quintic.yukawa_coupling(4).unwrap(),
            rationals([5, 2_875, 4_876_875, 8_564_575_000, 15_517_926_796_875]),
        );
        assert_eq!(
            quintic.genus_zero_gv(4).unwrap(),
            [2_875, 609_250, 317_206_375, 242_467_530_000_i64].map(BigInt::from),
        );
    }

    #[test]
    fn weighted_hypersurfaces_agree_with_published_instanton_counts() {
        // Klemm–Theisen, arXiv:hep-th/9205041, §5, instanton table.
        let cases = [
            (
                PicardFuchs::sextic(),
                3,
                360,
                [7_884, 6_028_452, 11_900_417_220, 34_600_752_005_688],
            ),
            (
                PicardFuchs::octic(),
                2,
                1_680,
                [
                    29_504,
                    128_834_912,
                    1_423_720_546_880,
                    23_193_056_024_793_312,
                ],
            ),
            (
                PicardFuchs::decic(),
                1,
                15_120,
                [
                    231_200,
                    12_215_785_600,
                    1_700_894_366_474_400,
                    350_154_658_851_324_656_000_i128,
                ],
            ),
        ];
        for (model, intersection, first_period_coefficient, counts) in cases {
            assert_eq!(model.classical_intersection(), &frac(intersection, 1));
            assert_eq!(
                model.frobenius_periods(1).unwrap().fundamental(),
                rationals([1, first_period_coefficient]),
            );
            assert_eq!(model.genus_zero_gv(4).unwrap(), counts.map(BigInt::from));
        }
    }

    #[test]
    fn ordinary_projective_complete_intersection_normalizations() {
        // The period coefficients are ∏(dᵢ n)!/(n!)^(ambient dimension + 1).
        // The first GV count is the top Chern number of ⊕ Sym^(dᵢ)(S*) on the Grassmannian of lines.
        let cases = [
            (PicardFuchs::quartic_quadric(), 8, [1, 48, 15_120], 1_280),
            (PicardFuchs::bicubic(), 9, [1, 36, 8_100], 1_053),
            (PicardFuchs::cubic_two_quadrics(), 12, [1, 24, 3_240], 720),
            (PicardFuchs::four_quadrics(), 16, [1, 16, 1_296], 512),
        ];
        for (model, intersection, period, lines) in cases {
            assert_eq!(model.classical_intersection(), &frac(intersection, 1));
            assert_eq!(
                model.frobenius_periods(2).unwrap().fundamental(),
                rationals(period)
            );
            assert_eq!(model.genus_zero_gv(1).unwrap(), [BigInt::from(lines)]);
        }
    }

    #[test]
    fn precision_is_inclusive_and_prefix_consistent() {
        let quintic = PicardFuchs::quintic();
        let constant_periods = quintic.frobenius_periods(0).unwrap();
        assert_eq!(constant_periods.fundamental(), rationals([1]));
        assert_eq!(constant_periods.logarithmic_regular(), rationals([0]));
        assert_eq!(quintic.mirror_map(0).unwrap(), rationals([0]));
        assert_eq!(quintic.yukawa_coupling(0).unwrap(), rationals([5]));
        assert!(quintic.genus_zero_gv(0).unwrap().is_empty());
        assert_eq!(quintic.mirror_map(1).unwrap(), rationals([0, 1]));
        assert_eq!(
            quintic.yukawa_coupling(2).unwrap(),
            quintic.yukawa_coupling(4).unwrap()[..3]
        );
        assert_eq!(
            quintic.genus_zero_gv(2).unwrap(),
            quintic.genus_zero_gv(4).unwrap()[..2]
        );

        for max_degree in [usize::MAX, usize::MAX - 1] {
            let error = PeriodError::PrecisionTooLarge { max_degree };
            assert_eq!(quintic.frobenius_periods(max_degree).unwrap_err(), error);
            assert_eq!(quintic.mirror_map(max_degree).unwrap_err(), error);
            assert_eq!(quintic.yukawa_coupling(max_degree).unwrap_err(), error);
            assert_eq!(quintic.genus_zero_gv(max_degree).unwrap_err(), error);
        }
    }

    #[test]
    fn construction_normalizes_exponents_and_rejects_invalid_parameters() {
        let kappa = frac(5, 1);
        let scale = frac(3_125, 1);
        let exponents = [
            BigRational::new_raw((-4).into(), (-5).into()),
            frac(1, 5),
            frac(3, 5),
            frac(2, 5),
        ];
        assert_eq!(
            PicardFuchs::new(exponents.clone(), scale.clone(), kappa.clone()).unwrap(),
            PicardFuchs::quintic()
        );

        for invalid in [
            [frac(1, 10), frac(4, 10), frac(7, 10), frac(8, 10)],
            [frac(0, 1), frac(1, 5), frac(4, 5), frac(1, 1)],
            [
                frac(1, 5),
                frac(2, 5),
                frac(3, 5),
                BigRational::new_raw(4.into(), 0.into()),
            ],
        ] {
            assert_eq!(
                PicardFuchs::new(invalid, scale.clone(), kappa.clone()),
                Err(PeriodError::InvalidExponents)
            );
        }
        assert_eq!(
            PicardFuchs::new(exponents.clone(), frac(0, 1), kappa),
            Err(PeriodError::InvalidScale)
        );
        assert_eq!(
            PicardFuchs::new(exponents, scale, frac(-1, 1)),
            Err(PeriodError::InvalidIntersection)
        );
    }

    #[test]
    fn nongeometric_normalization_does_not_round_nonintegral_counts() {
        let quintic = PicardFuchs::quintic();
        let custom = PicardFuchs::new(
            quintic.alphas().clone(),
            quintic.scale().clone(),
            frac(1, 2),
        )
        .unwrap();
        assert_eq!(
            custom.yukawa_coupling(1).unwrap(),
            [frac(1, 2), frac(575, 2)]
        );
        assert_eq!(
            custom.genus_zero_gv(1),
            Err(PeriodError::NonIntegralInvariant { degree: 1 })
        );
    }

    #[test]
    fn parallel_yukawa_preserves_degree_order() {
        let model = PicardFuchs::four_quadrics();
        let n = super::PARALLEL_YUKAWA_MIN_DEGREE;
        let run = |num_threads| {
            rayon::ThreadPoolBuilder::new()
                .num_threads(num_threads)
                .build()
                .unwrap()
                .install(|| model.yukawa_coupling(n).unwrap())
        };
        let parallel = run(2);
        assert_eq!(parallel, run(1));
        assert_eq!(parallel[..n], model.yukawa_coupling(n - 1).unwrap());
    }

    fn frac(numerator: i64, denominator: i64) -> BigRational {
        BigRational::new(numerator.into(), denominator.into())
    }

    fn rationals<const N: usize>(values: [i64; N]) -> [BigRational; N] {
        values.map(|n| BigRational::from_integer(n.into()))
    }
}
