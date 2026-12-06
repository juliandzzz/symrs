//! Exact results for the zero-field, isotropic ferromagnetic square-lattice Ising model.
//!
//! Write `K = J/(k_B T)` and `P(K) = lim log(Z)/N = -F/(N k_B T)` for the
//! thermodynamic-limit reduced pressure per site. The series expand `P`, not `-P`.
//! Their analytic corrections have rational coefficients; the elementary parts
//! `log(2)` (high temperature) and `2K` (low temperature) are separated.

use std::cmp::Ordering;

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Signed, Zero};
use symrs::math::{
    AlgebraicExpressionRootError, RealAlgebraic, RealAlgebraicError,
    evaluate_real_algebraic_expression,
};
use symrs::simplify_full;
use symrs_core::{Expr, ExprError};
use thiserror::Error;

/// Input and exact-expression errors for the square-lattice Ising model.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum IsingError {
    /// The requested dense series cannot be allocated.
    #[error("Ising series order {order} exceeds coefficient storage capacity")]
    SeriesOrderTooLarge { order: usize },
    /// The temperature weight is not a rational in the closed unit interval.
    #[error("Kramers–Wannier temperature weight must be a rational in [0, 1]")]
    InvalidDualWeight,
    /// The hyperbolic temperature parameter is negative or a malformed rational.
    #[error("sinh(2K) must be nonnegative")]
    InvalidMagnetizationParameter,
    /// Construction of an exact algebraic expression failed.
    #[error(transparent)]
    Expression(#[from] ExprError),
    #[error(transparent)]
    AlgebraicExpression(#[from] AlgebraicExpressionRootError),
    #[error(transparent)]
    AlgebraicValue(#[from] RealAlgebraicError),
}

/// Coefficients through `order` (inclusive) of `P(K) - log(2)` in `t = tanh(K)`.
///
/// The vector is indexed by the power of `t`, including zero coefficients. It
/// starts with `t² + (3/2)t⁴ + (7/3)t⁶`. The difference from the low-temperature
/// correction at the same formal weight is `-log(1-t²)` by Kramers–Wannier duality.
///
/// # Errors
/// Returns [`IsingError::SeriesOrderTooLarge`] if dense coefficient storage cannot be reserved.
pub fn high_temperature_series(order: usize) -> Result<Vec<BigRational>, IsingError> {
    let mut coefficients = low_temperature_series(order)?;
    for (n, coefficient) in coefficients.iter_mut().step_by(2).enumerate().skip(1) {
        *coefficient += BigRational::new(1.into(), BigInt::from(n));
    }
    Ok(coefficients)
}

/// Coefficients through `order` (inclusive) of `P(K) - 2K` in `u = exp(-2K)`.
///
/// The vector is indexed by the power of `u`, including zero coefficients. It
/// starts with `u⁴ + 2u⁶ + (9/2)u⁸`. The computation expands the Onsager
/// integral with exact arithmetic, using quadratically many integer operations
/// and linearly many coefficient slots in `order`.
///
/// # Errors
/// Returns [`IsingError::SeriesOrderTooLarge`] if dense coefficient storage cannot be reserved.
pub fn low_temperature_series(order: usize) -> Result<Vec<BigRational>, IsingError> {
    let len = order
        .checked_add(1)
        .ok_or(IsingError::SeriesOrderTooLarge { order })?;
    let mut coefficients = zero_coefficients(len, order)?;
    let moments = compose_lattice_moments(order)?;
    let mut prefix = BigInt::zero();
    let mut alternating_prefix = BigInt::zero();
    for (n, moment) in moments.into_iter().enumerate().skip(1) {
        // For x = u², 4x P_reg' = 4x/(1+x) - (x q'/q)(H(q)-1).
        let log_term = if n.is_multiple_of(2) { -4 } else { 4 };
        let numerator = (&prefix << 1usize) + (&alternating_prefix << 2usize) - &moment + log_term;
        coefficients[2 * n] = BigRational::new(numerator, BigInt::from(n) << 2usize);
        prefix += &moment;
        alternating_prefix = moment - alternating_prefix;
    }
    Ok(coefficients)
}

/// Dual weight `(1-w)/(1+w)` for `w = tanh(K)` or `w = exp(-2K)`.
///
/// It is an involution within either weight convention. In particular
/// `tanh(K*) = exp(-2K)`, and `sinh(2K) sinh(2K*) = 1` for `0 < K < ∞`.
/// The two endpoint weights represent the zero- and infinite-temperature limits.
///
/// # Errors
/// Returns [`IsingError::InvalidDualWeight`] if `weight` is not a rational in `[0, 1]`.
pub fn kramers_wannier_dual_weight(weight: &BigRational) -> Result<BigRational, IsingError> {
    let one = BigRational::one();
    if weight.denom().is_zero() || weight.is_negative() || weight > &one {
        return Err(IsingError::InvalidDualWeight);
    }
    Ok((&one - weight) / (&one + weight))
}

/// Exact critical coupling `K_c = asinh(1)/2 = log(1 + √2)/2`.
///
/// The Onsager logarithm first becomes singular at zero momentum when
/// `sinh(2K)/(1+sinh²(2K))` attains `1/2`, at the duality fixed point `sinh(2K)=1`.
#[must_use]
pub fn critical_coupling() -> Expr {
    Expr::mul([
        Expr::from_normalized_rational(BigRational::new(1.into(), 2.into())),
        Expr::apply("ArcSinh", [Expr::integer(1)]),
    ])
}

/// Yang's exact spontaneous magnetization in the positive pure phase.
///
/// The input is `s = sinh(2K)`, so the critical point `s = 1` is representable
/// exactly. The result is `0` for `0 <= s <= 1`, or the positive real eighth
/// root of `1 - s^(-4)` for `s > 1`.
///
/// # Errors
/// Returns [`IsingError::InvalidMagnetizationParameter`] for a negative or
/// malformed rational, or [`IsingError::Expression`] if exact power construction fails.
pub fn spontaneous_magnetization(sinh_2k: &BigRational) -> Result<Expr, IsingError> {
    if sinh_2k.denom().is_zero() || sinh_2k.is_negative() {
        return Err(IsingError::InvalidMagnetizationParameter);
    }
    let one = BigRational::one();
    if sinh_2k <= &one {
        return Ok(Expr::integer(0));
    }
    let radicand = Expr::from_normalized_rational(one - sinh_2k.recip().pow(4));
    yang_root(radicand)
}

/// Yang magnetization at a closed exact real algebraic expression.
/// The sign and critical-point comparisons are certified before selecting a branch.
///
/// # Errors
/// Rejects negative values and expressions outside the supported exact real radical
/// fragment, including inputs with unresolved domain conditions.
pub fn spontaneous_magnetization_exact(sinh_2k: &Expr) -> Result<Expr, IsingError> {
    if sinh_2k.domain_conditions().is_empty()
        && let Some(s) = sinh_2k.as_rational()
    {
        return spontaneous_magnetization(s);
    }
    let value = evaluate_real_algebraic_expression(sinh_2k)?;
    let zero = RealAlgebraic::from_rational(BigRational::zero())?;
    if value.compare(&zero)? == Ordering::Less {
        return Err(IsingError::InvalidMagnetizationParameter);
    }
    let one = RealAlgebraic::from_rational(BigRational::one())?;
    let magnetization = if value.compare(&one)? == Ordering::Greater {
        let fourth = simplify_full(&sinh_2k.pow_i64(4)?, None);
        yang_root(Expr::integer(1) - fourth.pow_i64(-1)?)?
    } else {
        Expr::integer(0)
    };
    Ok(magnetization.with_conditions(sinh_2k.domain_conditions().iter().cloned()))
}

fn yang_root(radicand: Expr) -> Result<Expr, IsingError> {
    Ok(Expr::pow_rational(
        radicand,
        BigRational::new(1.into(), 8.into()),
    )?)
}

fn zero_coefficients<C: Zero>(len: usize, order: usize) -> Result<Vec<C>, IsingError> {
    let mut coefficients = Vec::new();
    coefficients
        .try_reserve_exact(len)
        .map_err(|_| IsingError::SeriesOrderTooLarge { order })?;
    coefficients.resize_with(len, C::zero);
    Ok(coefficients)
}

// Onsager's momentum integral is P = log(2 cosh(2K)) + 1/2 <log(1 - r S)>,
// with S = cos(theta) + cos(phi), r = sinh(2K)/cosh²(2K), and the average
// uniform on the two-torus. Odd moments vanish. Counting closed square-grid
// walks (or taking the Laurent constant term) gives <S^(2m)> = binom(2m,m)^2/4^m.
// Thus the logarithmic integral is -sum_{m>=1} binom(2m,m)^2 q^m/(4m),
// where q = (r/2)^2 = x(1-x)^2/(1+x)^4 for x = u² (equally for x = t²).
// Compose H(q)-1 for H(q) = sum_{m>=0} binom(2m,m)^2 q^m. Multiplying by
// -q'/(4q) gives the derivative of the integral, so only the final
// coefficient of each degree needs a rational division.
fn compose_lattice_moments(order: usize) -> Result<Vec<BigInt>, IsingError> {
    let degree = order / 2;
    let mut moments = zero_coefficients(degree + 1, order)?;
    let mut central_binomial = BigInt::one();
    for n in 1..=degree {
        central_binomial *= BigInt::from(2 * n - 1) << 1usize;
        central_binomial /= n;
    }
    // Horner composition. Every remaining multiplication by q raises the
    // valuation by one, so only progressively longer prefixes are needed.
    for n in (1..=degree).rev() {
        moments[0] = &central_binomial * &central_binomial;
        multiply_by_moment_argument(&mut moments[..=degree + 1 - n]);
        central_binomial *= n;
        central_binomial /= BigInt::from(2 * n - 1) << 1usize;
    }
    Ok(moments)
}

fn multiply_by_moment_argument(coefficients: &mut [BigInt]) {
    // Multiply by x(1-x)^2 in descending order to preserve the input terms.
    for n in (1..coefficients.len()).rev() {
        let mut coefficient = coefficients[n - 1].clone();
        if n >= 2 {
            coefficient -= &coefficients[n - 2] << 1usize;
        }
        if n >= 3 {
            coefficient += &coefficients[n - 3];
        }
        coefficients[n] = coefficient;
    }
    coefficients[0].set_zero();
    // Divide by (1+x)^4 via four triangular solves with unit diagonal.
    for _ in 0..4 {
        for n in 2..coefficients.len() {
            let (lower, higher) = coefficients.split_at_mut(n);
            higher[0] -= &lower[n - 1];
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use symrs_core::ExprView;

    #[test]
    fn high_temperature_coefficients_match_free_boundary_spin_sums() {
        const ORDER: usize = 12;
        let mut expected = finite_lattice_log(ORDER, ORDER / 2 + 2, free_boundary_partition);
        // Restore the infinite lattice's factor cosh(K)^2 per site.
        for n in 1..=ORDER / 2 {
            expected[2 * n] += BigRational::new(1.into(), n.into());
        }
        assert_eq!(high_temperature_series(ORDER).unwrap(), expected);
    }

    #[test]
    fn low_temperature_coefficients_match_fixed_boundary_spin_sums() {
        const ORDER: usize = 12;
        let expected = finite_lattice_log(ORDER, ORDER / 2, fixed_boundary_partition);
        assert_eq!(low_temperature_series(ORDER).unwrap(), expected);
    }

    #[test]
    fn arbitrary_truncation_checks_a_coefficient_far_beyond_the_spin_sum() {
        let through_80 = low_temperature_series(80).unwrap();
        let through_81 = low_temperature_series(81).unwrap();
        assert_eq!(through_80, through_81[..81]);
        assert!(through_81[81].is_zero());
        assert_eq!(through_80[80], direct_integral_coefficient(40));
        assert_eq!(low_temperature_series(0).unwrap(), [BigRational::zero()]);
        assert_eq!(
            high_temperature_series(1).unwrap(),
            [ratio(0, 1), ratio(0, 1)]
        );
        assert!(matches!(
            low_temperature_series(usize::MAX),
            Err(IsingError::SeriesOrderTooLarge { order: usize::MAX })
        ));
        assert!(matches!(
            low_temperature_series(usize::MAX - 1),
            Err(IsingError::SeriesOrderTooLarge { .. })
        ));
    }

    #[test]
    fn dual_weight_is_an_exact_involution_with_reciprocal_sinh() {
        for weight in [ratio(1, 8), ratio(1, 3), ratio(7, 8)] {
            let dual = kramers_wannier_dual_weight(&weight).unwrap();
            assert_eq!(kramers_wannier_dual_weight(&dual).unwrap(), weight);
            let sinh = |t: &BigRational| (t + t) / (BigRational::one() - t.pow(2));
            assert_eq!(sinh(&weight) * sinh(&dual), BigRational::one());
        }
        assert_eq!(
            kramers_wannier_dual_weight(&ratio(0, 1)).unwrap(),
            ratio(1, 1)
        );
        assert_eq!(
            kramers_wannier_dual_weight(&ratio(1, 1)).unwrap(),
            ratio(0, 1)
        );
        for invalid in [
            ratio(-1, 2),
            ratio(3, 2),
            BigRational::new_raw(1.into(), 0.into()),
        ] {
            assert!(matches!(
                kramers_wannier_dual_weight(&invalid),
                Err(IsingError::InvalidDualWeight)
            ));
        }
    }

    #[test]
    fn magnetization_vanishes_up_to_the_critical_point_and_is_an_exact_root_below() {
        for s in [ratio(0, 1), ratio(9, 10), ratio(1, 1)] {
            assert_eq!(spontaneous_magnetization(&s).unwrap(), Expr::integer(0));
        }
        let magnetization = spontaneous_magnetization(&ratio(2, 1)).unwrap();
        let ExprView::RationalPow { base, exponent } = magnetization.view() else {
            panic!("expected the positive eighth root, got {magnetization}");
        };
        assert_eq!(base.as_rational(), Some(&ratio(15, 16)));
        assert_eq!(exponent, &ratio(1, 8));
        for invalid in [ratio(-1, 1), BigRational::new_raw(1.into(), 0.into())] {
            assert!(matches!(
                spontaneous_magnetization(&invalid),
                Err(IsingError::InvalidMagnetizationParameter)
            ));
        }
    }

    #[test]
    fn algebraic_magnetization_certifies_the_phase_and_preserves_input_guards()
    -> Result<(), IsingError> {
        let sqrt_two = Expr::pow_rational(Expr::integer(2), ratio(1, 2))?;
        assert_eq!(
            spontaneous_magnetization_exact(&sqrt_two)?,
            Expr::pow_rational(Expr::from_normalized_rational(ratio(3, 4)), ratio(1, 8))?,
        );
        assert_eq!(
            spontaneous_magnetization_exact(&(sqrt_two.clone() - 1))?,
            Expr::integer(0)
        );
        assert!(matches!(
            spontaneous_magnetization_exact(&(-sqrt_two.clone())),
            Err(IsingError::InvalidMagnetizationParameter)
        ));
        let guarded =
            sqrt_two.with_domain_condition(symrs_core::DomainCondition::NonZero(Expr::symbol("u")));
        assert!(spontaneous_magnetization_exact(&guarded).is_err());
        Ok(())
    }

    #[test]
    fn critical_coupling_solves_the_self_dual_condition() {
        use symrs::math::numeric::optimize_for_evaluation;

        let critical = critical_coupling();
        assert!(critical.domain_conditions().is_empty());
        let numerical = optimize_for_evaluation(&critical)
            .unwrap()
            .eval_point_f64(&[])
            .unwrap();
        assert!(((2.0 * numerical).sinh() - 1.0).abs() < 1e-14);
    }

    // The rectangular second difference of log Z in both dimensions selects
    // linked clusters with that exact bounding box, once per site. Summing the
    // second differences over w+h <= bound telescopes to the four diagonals
    // with weights [1, -3, 3, -1]. A linked cluster's union is connected.
    // Free-boundary even graphs must cross each internal cut at least twice,
    // so their lowest order is 2(w+h-2). Fixed-boundary spin droplets require
    // two walls in each occupied row and column, hence order at least 2(w+h).
    fn finite_lattice_log(
        order: usize,
        max_dimension_sum: usize,
        partition: fn(usize, usize, usize) -> Vec<i64>,
    ) -> Vec<BigRational> {
        let mut per_site = vec![BigRational::zero(); order + 1];
        for (offset, weight) in [1, -3, 3, -1].into_iter().enumerate() {
            let dimension_sum = max_dimension_sum - offset;
            for width in 1..dimension_sum {
                let height = dimension_sum - width;
                let logarithm = log_partition(&partition(width, height, order));
                for (coefficient, contribution) in per_site.iter_mut().zip(logarithm) {
                    *coefficient += contribution * BigInt::from(weight);
                }
            }
        }
        per_site
    }

    fn free_boundary_partition(width: usize, height: usize, order: usize) -> Vec<i64> {
        let bonds = height * (width - 1) + width * (height - 1);
        let mut histogram = vec![0_i64; bonds + 1];
        for spins in 0..(1 << (width * height)) {
            histogram[broken_bonds(spins, width, height, false)] += 1;
        }
        // Divide Z by 2^(sites) cosh(K)^(bonds). Each aligned bond contributes
        // 1+t and each broken bond contributes 1-t instead of a Boltzmann factor.
        let mut weights = vec![0; order + 1];
        for (broken, count) in histogram.into_iter().enumerate() {
            if count == 0 {
                continue;
            }
            let mut polynomial = vec![0; order + 1];
            polynomial[0] = count;
            for bond in 0..bonds {
                let sign = if bond < broken { -1 } else { 1 };
                for n in (1..=order).rev() {
                    polynomial[n] += sign * polynomial[n - 1];
                }
            }
            for (sum, coefficient) in weights.iter_mut().zip(polynomial) {
                *sum += coefficient;
            }
        }
        let spin_count = 1 << (width * height);
        for coefficient in &mut weights {
            assert_eq!(*coefficient % spin_count, 0);
            *coefficient /= spin_count;
        }
        weights
    }

    fn fixed_boundary_partition(width: usize, height: usize, order: usize) -> Vec<i64> {
        let mut weights = vec![0; order + 1];
        for spins in 0..(1 << (width * height)) {
            let broken = broken_bonds(spins, width, height, true);
            if broken <= order {
                weights[broken] += 1;
            }
        }
        weights
    }

    fn broken_bonds(spins: u64, width: usize, height: usize, fixed_plus: bool) -> usize {
        let down = |row, col| usize::from((spins >> (row * width + col)) & 1_u64 != 0);
        let mut broken = 0;
        for row in 0..height {
            for col in 0..width {
                let spin = down(row, col);
                if col + 1 < width {
                    broken += spin ^ down(row, col + 1);
                } else if fixed_plus {
                    broken += spin;
                }
                if row + 1 < height {
                    broken += spin ^ down(row + 1, col);
                } else if fixed_plus {
                    broken += spin;
                }
                if fixed_plus {
                    broken += spin * (usize::from(row == 0) + usize::from(col == 0));
                }
            }
        }
        broken
    }

    fn log_partition(z: &[i64]) -> Vec<BigRational> {
        assert_eq!(z[0], 1);
        let mut logarithm = vec![BigRational::zero(); z.len()];
        // Solve Z' = Z (log Z)' coefficient-by-coefficient.
        for n in 1..z.len() {
            let mut derivative = BigRational::from_integer(BigInt::from(n) * z[n]);
            for j in 1..n {
                derivative -= &logarithm[j] * (BigInt::from(j) * z[n - j]);
            }
            logarithm[n] = derivative / BigInt::from(n);
        }
        logarithm
    }

    fn direct_integral_coefficient(n: usize) -> BigRational {
        let mut coefficient =
            BigRational::new((if n.is_multiple_of(2) { -1 } else { 1 }).into(), n.into());
        for m in 1..=n {
            // Expand (1-x)^(2m)/(1+x)^(4m) using two binomial series instead of Horner/derivatives.
            let mut q_power = (0..=(n - m).min(2 * m))
                .map(|j| choose(2 * m, j) * choose(4 * m + n - m - j - 1, n - m - j))
                .sum::<BigInt>();
            if !(n - m).is_multiple_of(2) {
                q_power = -q_power;
            }
            coefficient -= BigRational::new(choose(2 * m, m).pow(2) * q_power, (4 * m).into());
        }
        coefficient
    }

    fn choose(n: usize, k: usize) -> BigInt {
        (1..=k).fold(BigInt::one(), |acc, j| acc * (n + 1 - j) / j)
    }

    fn ratio(numerator: i64, denominator: i64) -> BigRational {
        BigRational::new(numerator.into(), denominator.into())
    }
}
