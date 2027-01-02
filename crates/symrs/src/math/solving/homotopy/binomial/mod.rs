//! Exact torus solutions of square binomial systems from Smith normal form.

use std::sync::Arc;

use num_bigint::{BigInt, Sign};
use num_rational::BigRational;
use num_traits::{One, Signed, ToPrimitive, Zero};
use symrs_algebra::ball::{ComplexBall, RealBall};
use symrs_algebra::high_precision::{BinaryPrecision, MAX_BINARY_PRECISION_BITS};
use symrs_algebra::linear::normal_forms::{
    DenseMatrix, NormalFormError, integer_smith_form_with_limits,
};

use super::{HomotopyError, HomotopyLimits, Result};

/// One exact root in the complex torus, stored as positive rational powers and roots of unity.
///
/// Coordinate `i` is `exp(iπ * phase_over_pi[i]) * ∏ⱼ absolute_ratios[j]^magnitude_powers[i][j]`,
/// with positive real branches for all magnitude factors. The rational phases are in `[0, 2)`.
#[derive(Clone, Debug)]
pub struct BinomialStart {
    magnitudes: Arc<Magnitudes>,
    phase_over_pi: Vec<BigRational>,
}

impl BinomialStart {
    /// Returns the positive bases in input equation order.
    #[must_use]
    pub fn absolute_ratios(&self) -> &[BigRational] {
        &self.magnitudes.absolute_ratios
    }

    /// Returns the magnitude power rows in input variable order.
    #[must_use]
    pub fn magnitude_powers(&self) -> &[Vec<BigRational>] {
        &self.magnitudes.powers
    }

    /// Returns the arguments as exact rational multiples of π in input variable order.
    #[must_use]
    pub fn phase_over_pi(&self) -> &[BigRational] {
        &self.phase_over_pi
    }

    /// Outward-encloses this exact branch in rectangular complex balls.
    ///
    /// The precision selects the output grid, not a bound on enclosure widths.
    ///
    /// # Errors
    /// Returns a ball error if an elementary operation exceeds its arithmetic limits.
    pub fn enclose(&self, precision: BinaryPrecision) -> Result<Vec<ComplexBall>> {
        symrs_core::check_cancelled()?;
        let work = self.magnitudes.working_precision(precision);
        let logs = self.magnitudes.log_bases(work)?;
        let mut pi = None;
        self.magnitude_powers()
            .iter()
            .zip(self.phase_over_pi())
            .map(|(powers, phase)| {
                symrs_core::check_cancelled()?;
                let log_magnitude = RealBall::sum(
                    logs.iter().zip(powers).filter_map(|(log, power)| {
                        let log = log.as_ref()?;
                        (!power.is_zero()).then(|| log.mul(&RealBall::from_rational(power, work)))
                    }),
                    work,
                );
                Ok(enclose_coordinate(log_magnitude, phase, &mut pi)?.rounded(precision))
            })
            .collect()
    }
}

/// Solves `x^exponents[i] = ratios[i]` in the complex torus.
///
/// For a nonsingular integer exponent matrix `A`, this yields exactly `|det(A)|` distinct
/// branches. The Smith form `D = U A V` converts the equations into independent `d_j`-th
/// roots of `(ratios^U)_j`, with the substitution `x_i = ∏ⱼ y_j^V[i,j]`.
///
/// # Errors
/// Rejects nonsquare or singular matrices, mismatched ratio counts and invalid or zero ratios. Returns
/// a resource error when the path count exceeds `limits.max_paths` or cannot be allocated,
/// or a normal-form error when the Smith reduction exceeds its own limits.
pub fn binomial_starts(
    exponents: &[Vec<BigInt>],
    ratios: &[BigRational],
    limits: HomotopyLimits,
) -> Result<Vec<BinomialStart>> {
    symrs_core::check_cancelled()?;
    let dimension = exponents.len();
    if ratios.len() != dimension
        || exponents.iter().any(|row| row.len() != dimension)
        || ratios
            .iter()
            .any(|ratio| ratio.is_zero() || !ratio.denom().is_positive())
    {
        return Err(HomotopyError::InvalidBinomial);
    }

    let normal_forms = limits.normal_form_limits();
    normal_forms.check_shape(dimension, dimension)?;
    let matrix = DenseMatrix::from_fn(dimension, dimension, |i, j| exponents[i][j].clone())
        .map_err(NormalFormError::from)?;
    let (smith, left, right) = integer_smith_form_with_limits(&matrix, normal_forms)?;
    let diagonal: Vec<_> = (0..dimension).map(|i| &smith[(i, i)]).collect();
    let (radices, path_count) = path_sizes(&diagonal, limits.max_paths)?;
    let mut starts = Vec::new();
    starts
        .try_reserve_exact(path_count)
        .map_err(|_| HomotopyError::ResourceLimit("binomial path allocation"))?;

    let powers = inverse_powers(&left, &right, &diagonal)?;
    let base_phase: Vec<BigRational> = powers
        .iter()
        .map(|row| {
            row.iter()
                .zip(ratios)
                .filter_map(|(power, ratio)| ratio.is_negative().then_some(power))
                .sum()
        })
        .collect();
    let magnitudes = Arc::new(Magnitudes {
        absolute_ratios: ratios.iter().map(Signed::abs).collect(),
        powers,
    });
    let phase_steps: Vec<_> = radices
        .into_iter()
        .enumerate()
        .filter(|&(_, radix)| radix > 1)
        .map(|(j, radix)| {
            let steps: Vec<_> = (0..dimension)
                .map(|i| BigRational::new(&right[(i, j)] * 2, diagonal[j].clone()))
                .collect();
            (radix, steps)
        })
        .collect();

    for mut path in 0..path_count {
        symrs_core::check_cancelled()?;
        let mut phase = base_phase.clone();
        for (radix, steps) in &phase_steps {
            let digit = path % radix;
            path /= radix;
            if digit != 0 {
                let digit = BigInt::from(digit);
                for (value, step) in phase.iter_mut().zip(steps) {
                    *value += step * &digit;
                }
            }
        }
        starts.push(BinomialStart {
            magnitudes: Arc::clone(&magnitudes),
            phase_over_pi: phase.into_iter().map(reduce_phase).collect(),
        });
    }
    Ok(starts)
}

fn path_sizes(diagonal: &[&BigInt], max_paths: usize) -> Result<(Vec<usize>, usize)> {
    if diagonal.iter().any(|degree| degree.is_zero()) {
        return Err(HomotopyError::InvalidBinomial);
    }
    let limit_error = || HomotopyError::ResourceLimit("binomial path count");
    let mut count = 1_usize;
    let mut radices = Vec::with_capacity(diagonal.len());
    for degree in diagonal {
        let radix = degree.to_usize().ok_or_else(limit_error)?;
        count = count.checked_mul(radix).ok_or_else(limit_error)?;
        radices.push(radix);
    }
    if count > max_paths {
        return Err(limit_error());
    }
    Ok((radices, count))
}

fn inverse_powers(
    left: &DenseMatrix<BigInt>,
    right: &DenseMatrix<BigInt>,
    diagonal: &[&BigInt],
) -> Result<Vec<Vec<BigRational>>> {
    // A⁻¹ = V D⁻¹ U. Combining powers before evaluation also avoids cancellation
    // between large Smith transforms in the ball calculation.
    let dimension = diagonal.len();
    (0..dimension)
        .map(|i| {
            symrs_core::check_cancelled()?;
            let mut powers = vec![BigRational::zero(); dimension];
            for (j, &degree) in diagonal.iter().enumerate() {
                if right[(i, j)].is_zero() {
                    continue;
                }
                let scaled = BigRational::new(right[(i, j)].clone(), degree.clone());
                for (k, power) in powers.iter_mut().enumerate() {
                    let entry = &left[(j, k)];
                    if !entry.is_zero() {
                        *power += &scaled * entry;
                    }
                }
            }
            Ok(powers)
        })
        .collect()
}

fn reduce_phase(phase: BigRational) -> BigRational {
    let period = phase.denom() << 1_u32;
    let mut residue = phase.numer() % &period;
    if residue.sign() == Sign::Minus {
        residue += period;
    }
    BigRational::new(residue, phase.denom().clone())
}

#[derive(Debug)]
struct Magnitudes {
    absolute_ratios: Vec<BigRational>,
    powers: Vec<Vec<BigRational>>,
}

impl Magnitudes {
    fn working_precision(&self, precision: BinaryPrecision) -> BinaryPrecision {
        // Allow for error amplification by the largest power and by the log sum.
        let amplification = self
            .powers
            .iter()
            .flat_map(|row| row.iter().zip(&self.absolute_ratios))
            .filter(|(power, ratio)| !power.is_zero() && !ratio.is_one())
            .map(|(power, _)| {
                power
                    .numer()
                    .bits()
                    .saturating_sub(power.denom().bits())
                    .saturating_add(1)
            })
            .max()
            .unwrap_or(0);
        let sum_bits = u64::from(self.absolute_ratios.len().max(1).ilog2()) + 1;
        // Only extra guard bits are optional. Outward rounding always preserves the requested grid.
        let target = u64::from(precision.bits())
            .saturating_add(amplification)
            .saturating_add(sum_bits + 4);
        let bits = u32::try_from(target.min(u64::from(MAX_BINARY_PRECISION_BITS)))
            .expect("the binary precision cap is a u32");
        BinaryPrecision::new(bits).expect("precision and guard bits are within the supported range")
    }

    fn log_bases(&self, precision: BinaryPrecision) -> Result<Vec<Option<RealBall>>> {
        self.absolute_ratios
            .iter()
            .map(|ratio| {
                Ok((!ratio.is_one())
                    .then(|| RealBall::from_rational(ratio, precision).ln())
                    .transpose()?)
            })
            .collect()
    }
}

fn enclose_coordinate(
    log_magnitude: RealBall,
    phase: &BigRational,
    pi: &mut Option<RealBall>,
) -> symrs_algebra::ball::Result<ComplexBall> {
    let precision = log_magnitude.precision();
    match (phase.numer().to_u8(), phase.denom().to_u8()) {
        (Some(0), Some(1)) => Ok(ComplexBall::from_real(log_magnitude.exp()?)),
        (Some(1), Some(1)) => Ok(ComplexBall::from_real(log_magnitude.exp()?.neg())),
        (Some(1), Some(2)) => Ok(ComplexBall::new(
            RealBall::zero(precision),
            log_magnitude.exp()?,
        )),
        (Some(3), Some(2)) => Ok(ComplexBall::new(
            RealBall::zero(precision),
            log_magnitude.exp()?.neg(),
        )),
        _ => {
            let pi = match pi {
                Some(pi) => pi,
                slot @ None => slot.insert(RealBall::pi(precision)?),
            };
            let angle = pi.mul(&RealBall::from_rational(phase, precision));
            ComplexBall::new(log_magnitude, angle).exp()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nontrivial_smith_transforms_preserve_signed_laurent_equations() {
        let exponents = matrix([[-2, 1], [1, 1]]);
        let ratios = [integer(-2), integer(128)];
        let starts = binomial_starts(&exponents, &ratios, HomotopyLimits::default()).unwrap();
        assert_eq!(starts.len(), 3);

        let precision = BinaryPrecision::new(96).unwrap();
        let boxes: Vec<_> = starts
            .iter()
            .map(|start| start.enclose(precision).unwrap())
            .collect();
        for (start, domain) in starts.iter().zip(&boxes) {
            assert_eq!(start.absolute_ratios(), [integer(2), integer(128)]);
            assert_eq!(
                start.magnitude_powers(),
                [
                    vec![rational(-1, 3), rational(1, 3)],
                    vec![rational(1, 3), rational(2, 3)],
                ]
            );
            for (row, ratio) in exponents.iter().zip(&ratios) {
                let phase: BigRational = row
                    .iter()
                    .zip(start.phase_over_pi())
                    .map(|(power, phase)| phase * power)
                    .sum();
                assert_eq!(reduce_phase(phase), integer(i32::from(ratio.is_negative())));
                let value = row
                    .iter()
                    .zip(domain)
                    .fold(ComplexBall::one(precision), |acc, (power, x)| {
                        acc.mul(&x.pow_i32(power.to_i32().unwrap()).unwrap())
                    });
                assert!(value.contains(ratio, &integer(0)));
            }
        }
        assert!(boxes.iter().any(|domain| {
            domain[0].contains(&integer(-4), &integer(0))
                && domain[1].contains(&integer(-32), &integer(0))
        }));
        for (i, domain) in boxes.iter().enumerate() {
            for other in &boxes[..i] {
                assert!(domain.iter().zip(other).any(|(x, y)| x.disjoint(y)));
            }
        }
    }

    #[test]
    fn mixed_radices_enclose_every_gaussian_rational_branch() {
        let starts = binomial_starts(
            &matrix([[2, 0], [0, 2]]),
            &[integer(-4), integer(9)],
            HomotopyLimits::default(),
        )
        .unwrap();
        assert_eq!(starts.len(), 4);
        let precision = BinaryPrecision::new(64).unwrap();
        let boxes: Vec<_> = starts
            .iter()
            .map(|start| start.enclose(precision).unwrap())
            .collect();
        for imag_x in [-2, 2] {
            for real_y in [-3, 3] {
                assert_eq!(
                    boxes
                        .iter()
                        .filter(|domain| {
                            domain[0].contains(&integer(0), &integer(imag_x))
                                && domain[1].is_real()
                                && domain[1].contains(&integer(real_y), &integer(0))
                        })
                        .count(),
                    1
                );
            }
        }
    }

    #[test]
    fn large_integer_power_of_near_unit_ratio_remains_factored_and_enclosable() {
        let power = BigInt::one() << 160_u32;
        let exponents = [vec![1.into(), -&power], vec![0.into(), 1.into()]];
        let near_one = BigRational::new(&power + 1, power.clone());
        let starts = binomial_starts(
            &exponents,
            &[integer(1), near_one.clone()],
            HomotopyLimits::default(),
        )
        .unwrap();
        assert_eq!(starts.len(), 1);
        assert_eq!(
            starts[0].magnitude_powers()[0][1],
            BigRational::from_integer(power)
        );
        let domain = starts[0]
            .enclose(BinaryPrecision::new(64).unwrap())
            .unwrap();
        assert!(domain[0].real().lower() > integer(2));
        assert!(domain[0].real().upper() < integer(3));
        assert!(domain[1].contains(&near_one, &integer(0)));
    }

    #[test]
    fn invalid_systems_and_excess_path_counts_are_rejected() {
        let defaults = HomotopyLimits::default();
        for (exponents, ratios) in [
            (vec![vec![1.into(), 0.into()]], vec![integer(1)]),
            (matrix([[1]]), Vec::new()),
            (matrix([[1]]), vec![integer(0)]),
            (matrix([[1, 2], [2, 4]]), vec![integer(1), integer(1)]),
        ] {
            assert!(matches!(
                binomial_starts(&exponents, &ratios, defaults),
                Err(HomotopyError::InvalidBinomial)
            ));
        }
        let limit = defaults.with_max_paths(3);
        assert!(matches!(
            binomial_starts(&matrix([[2, 0], [0, 2]]), &[integer(1), integer(1)], limit),
            Err(HomotopyError::ResourceLimit(_))
        ));
        let huge = vec![vec![BigInt::one() << usize::BITS]];
        assert!(matches!(
            binomial_starts(&huge, &[integer(1)], defaults),
            Err(HomotopyError::ResourceLimit(_))
        ));
    }

    fn matrix<const N: usize>(entries: [[i32; N]; N]) -> Vec<Vec<BigInt>> {
        entries
            .into_iter()
            .map(|row| row.map(BigInt::from).to_vec())
            .collect()
    }

    fn rational(numerator: i32, denominator: i32) -> BigRational {
        BigRational::new(numerator.into(), denominator.into())
    }

    fn integer(value: i32) -> BigRational {
        BigRational::from_integer(value.into())
    }
}
