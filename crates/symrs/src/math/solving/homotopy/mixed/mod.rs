//! Exact regular mixed cells of Newton supports and their toric BKK volume.

use std::collections::HashSet;

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Signed, ToPrimitive, Zero};
use symrs_algebra::{
    linear::normal_forms::{DenseMatrix, NormalFormLimits, integer_row_hermite_form_with_limits},
    modular::number_theory::{integer_gcd, integer_lcm},
};

use crate::math::solving::polyhedra::{PolyhedronLimits, VPolyhedron};

use super::{HomotopyError, HomotopyLimits, Result};

/// A full-dimensional cell with one lower segment from each Newton support.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct MixedCell {
    pairs: Vec<(usize, usize)>,
    powers: Vec<Vec<u32>>,
    volume: BigInt,
}

impl MixedCell {
    /// The two minimizing term indices in each input support, in input order.
    #[must_use]
    pub fn pairs(&self) -> &[(usize, usize)] {
        &self.pairs
    }

    /// Integer powers of the homotopy parameter in the original term order.
    /// The two minimizing terms of each support have power zero; all others are positive.
    #[must_use]
    pub fn powers(&self) -> &[Vec<u32>] {
        &self.powers
    }

    /// The absolute determinant of the segment differences, in the ambient exponent lattice.
    #[must_use]
    pub fn volume(&self) -> &BigInt {
        &self.volume
    }
}

/// Constructs the exact convex hull of a nonempty monomial support.
/// Its ambient dimension is the length of one exponent vector; repeated and
/// non-extreme points do not affect the hull.
///
/// # Errors
///
/// Returns an error for an empty support, inconsistent dimensions, or exhausted
/// polyhedron limits.
pub fn newton_polytope(support: &[Vec<u32>], limits: PolyhedronLimits) -> Result<VPolyhedron> {
    let dimension = support.first().ok_or(HomotopyError::InvalidSupport)?.len();
    let points = support
        .iter()
        .map(|vector| {
            vector
                .iter()
                .map(|&x| BigRational::from_integer(x.into()))
                .collect()
        })
        .collect();
    Ok(VPolyhedron::new(dimension, points, vec![], vec![], limits)?)
}

/// Enumerates fine mixed cells for a deterministic regular lifting of a square support tuple.
/// Supports must be nonempty and contain distinct points in `supports.len()` dimensions.
/// Their input order is preserved. The candidate budget counts pair tuples across all lifts.
///
/// # Errors
///
/// Returns an error for invalid supports, exhausted work or lifting limits, or when a
/// primitive integer homotopy power does not fit in `u32`.
pub fn mixed_cells(supports: &[Vec<Vec<u32>>], limits: HomotopyLimits) -> Result<Vec<MixedCell>> {
    regular_subdivision(supports, limits, |cells: &mut Vec<_>, pairs, face| {
        cells.push(face.into_cell(pairs));
    })?
    .into_iter()
    .collect()
}

/// Computes the lattice mixed volume: the generic number of isolated roots in the
/// complex torus, counted with multiplicity. This is not an affine root count or a
/// root count for a given coefficient specialization.
///
/// # Errors
///
/// Returns an error for invalid supports or exhausted work or lifting limits. Unlike
/// [`mixed_cells`], volume does not require the homotopy powers to fit in `u32`.
pub fn mixed_volume(supports: &[Vec<Vec<u32>>], limits: HomotopyLimits) -> Result<BigInt> {
    regular_subdivision(supports, limits, |volume: &mut BigInt, _, face| {
        *volume += face.volume;
    })
}

fn regular_subdivision<T: Default>(
    supports: &[Vec<Vec<u32>>],
    limits: HomotopyLimits,
    mut visit: impl FnMut(&mut T, &[(usize, usize)], MixedFace),
) -> Result<T> {
    validate_supports(supports)?;
    if supports.iter().any(|support| support.len() == 1) {
        return Ok(T::default());
    }
    check_candidate_count(supports, limits.max_cell_candidates)?;
    let mut remaining = limits.max_cell_candidates;
    for attempt in 0..limits.max_lift_attempts {
        let lift = lifting(supports, attempt);
        let mut result = T::default();
        match enumerate_lift(supports, &lift, &mut remaining, |pairs, face| {
            visit(&mut result, pairs, face);
        }) {
            Ok(()) => return Ok(result),
            Err(HomotopyError::DegenerateLifting) => {}
            Err(error) => return Err(error),
        }
    }
    Err(HomotopyError::DegenerateLifting)
}

fn validate_supports(supports: &[Vec<Vec<u32>>]) -> Result<()> {
    let dimension = supports.len();
    if dimension == 0 {
        return Err(HomotopyError::InvalidSupport);
    }
    for support in supports {
        let mut seen = HashSet::with_capacity(support.len());
        if support.is_empty()
            || support
                .iter()
                .any(|point| point.len() != dimension || !seen.insert(point.as_slice()))
        {
            return Err(HomotopyError::InvalidSupport);
        }
    }
    Ok(())
}

const CANDIDATE_RESOURCE: &str = "mixed-cell candidates";
const MATRIX_RESOURCE: &str = "mixed-cell exact matrix reduction";

fn check_candidate_count(supports: &[Vec<Vec<u32>>], limit: u64) -> Result<()> {
    supports
        .iter()
        .try_fold(1_u128, |count, support| {
            let terms = support.len() as u128;
            count
                .checked_mul(terms * (terms - 1) / 2)
                .filter(|&next| next <= u128::from(limit))
        })
        .map(|_| ())
        .ok_or(HomotopyError::ResourceLimit(CANDIDATE_RESOURCE))
}

fn lifting(supports: &[Vec<Vec<u32>>], attempt: u32) -> Vec<Vec<i64>> {
    // Start with small integer heights to keep continuation powers small; widen the
    // deterministic SplitMix64 samples on retry, not as a substitute for checking ties.
    let bits = 4 + attempt.min(27);
    let mut state = u64::from(attempt);
    supports
        .iter()
        .map(|support| {
            support
                .iter()
                .map(|_| {
                    state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
                    let mut sample = state;
                    sample = (sample ^ (sample >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
                    sample = (sample ^ (sample >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
                    sample ^= sample >> 31;
                    i64::try_from(sample >> (64 - bits)).expect("at most 31 lift bits")
                })
                .collect()
        })
        .collect()
}

fn enumerate_lift(
    supports: &[Vec<Vec<u32>>],
    lift: &[Vec<i64>],
    remaining: &mut u64,
    mut visit: impl FnMut(&[(usize, usize)], MixedFace),
) -> Result<()> {
    let mut pairs = vec![(0, 1); supports.len()];
    loop {
        *remaining = remaining
            .checked_sub(1)
            .ok_or(HomotopyError::ResourceLimit(CANDIDATE_RESOURCE))?;
        if let Some(face) = mixed_face(supports, lift, &pairs)? {
            visit(&pairs, face);
        }
        if !advance_pairs(supports, &mut pairs) {
            return Ok(());
        }
    }
}

fn advance_pairs(supports: &[Vec<Vec<u32>>], pairs: &mut [(usize, usize)]) -> bool {
    for (support, (first, second)) in supports.iter().zip(pairs).rev() {
        *second += 1;
        if *second < support.len() {
            return true;
        }
        *first += 1;
        *second = *first + 1;
        if *second < support.len() {
            return true;
        }
        (*first, *second) = (0, 1);
    }
    false
}

fn mixed_face(
    supports: &[Vec<Vec<u32>>],
    lift: &[Vec<i64>],
    pairs: &[(usize, usize)],
) -> Result<Option<MixedFace>> {
    let dimension = supports.len();
    let limits = NormalFormLimits::default();
    limits
        .check_shape(dimension, dimension)
        .map_err(|_| HomotopyError::ResourceLimit(MATRIX_RESOURCE))?;
    let differences = DenseMatrix::from_fn(dimension, dimension, |i, j| {
        let (a, b) = pairs[i];
        BigInt::from(i64::from(supports[i][b][j]) - i64::from(supports[i][a][j]))
    })
    .expect("checked matrix shape");
    // The row Hermite reduction supplies both the determinant and a triangular solve:
    // H = U D, so the common lower covector satisfies H q = U (lift[a] - lift[b]).
    let (hermite, transform) = integer_row_hermite_form_with_limits(&differences, limits)
        .map_err(|_| HomotopyError::ResourceLimit(MATRIX_RESOURCE))?;
    if (0..dimension).any(|i| hermite[(i, i)].is_zero()) {
        return Ok(None);
    }
    let covector = solve_lower_covector(&hermite, &transform, lift, pairs);
    let Some(gaps) = lower_gaps(supports, lift, pairs, &covector)? else {
        return Ok(None);
    };
    let volume = (0..dimension).map(|i| &hermite[(i, i)]).product();
    Ok(Some(MixedFace { gaps, volume }))
}

fn lower_gaps(
    supports: &[Vec<Vec<u32>>],
    lift: &[Vec<i64>],
    pairs: &[(usize, usize)],
    covector: &[BigRational],
) -> Result<Option<Vec<Vec<BigInt>>>> {
    let denominator = covector
        .iter()
        .fold(BigInt::one(), |acc, q| integer_lcm(&acc, q.denom()));
    let numerator: Vec<_> = covector
        .iter()
        .map(|q| q.numer() * (&denominator / q.denom()))
        .collect();

    let mut tied = false;
    let mut gaps = Vec::with_capacity(supports.len());
    for ((support, heights), &(first, second)) in supports.iter().zip(lift).zip(pairs) {
        let mut support_gaps = Vec::with_capacity(support.len());
        for (index, (point, &height)) in support.iter().zip(heights).enumerate() {
            if index == first || index == second {
                support_gaps.push(BigInt::zero());
                continue;
            }
            let gap = numerator
                .iter()
                .zip(point.iter().zip(&support[first]))
                .fold(
                    &denominator * (height - heights[first]),
                    |acc, (q, (&x, &a))| acc + q * (i64::from(x) - i64::from(a)),
                );
            if gap.is_negative() {
                return Ok(None);
            }
            tied |= gap.is_zero();
            support_gaps.push(gap);
        }
        gaps.push(support_gaps);
    }
    // Only a feasible full-rank tuple with an extra minimizer can coarsen a cell
    // contributing mixed volume. Infeasible tuples with ties need not be rerolled.
    if tied {
        return Err(HomotopyError::DegenerateLifting);
    }
    Ok(Some(gaps))
}

fn solve_lower_covector(
    hermite: &DenseMatrix<BigInt>,
    transform: &DenseMatrix<BigInt>,
    lift: &[Vec<i64>],
    pairs: &[(usize, usize)],
) -> Vec<BigRational> {
    let delta: Vec<_> = lift
        .iter()
        .zip(pairs)
        .map(|(heights, &(a, b))| heights[a] - heights[b])
        .collect();
    let mut q = vec![BigRational::zero(); pairs.len()];
    for i in (0..q.len()).rev() {
        let rhs: BigInt = delta
            .iter()
            .enumerate()
            .map(|(j, &difference)| &transform[(i, j)] * difference)
            .sum();
        let remainder = (i + 1..q.len()).fold(BigRational::from_integer(rhs), |acc, j| {
            acc - &q[j] * &hermite[(i, j)]
        });
        q[i] = remainder / &hermite[(i, i)];
    }
    q
}

struct MixedFace {
    gaps: Vec<Vec<BigInt>>,
    volume: BigInt,
}

impl MixedFace {
    fn into_cell(self, pairs: &[(usize, usize)]) -> Result<MixedCell> {
        // Removing the common factor is a single reparametrization across all supports.
        let mut divisor = BigInt::zero();
        for gap in self.gaps.iter().flatten().filter(|gap| !gap.is_zero()) {
            divisor = integer_gcd(&divisor, gap);
            if divisor.is_one() {
                break;
            }
        }
        let divisor = divisor.max(BigInt::one());
        let powers = self
            .gaps
            .into_iter()
            .map(|support| {
                support
                    .into_iter()
                    .map(|gap| {
                        (gap / &divisor)
                            .to_u32()
                            .ok_or(HomotopyError::ExponentOverflow)
                    })
                    .collect::<Result<Vec<_>>>()
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(MixedCell {
            pairs: pairs.to_vec(),
            powers,
            volume: self.volume,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn newton_polytope_has_exact_extreme_points_and_volume() {
        let support = [vec![0, 0], vec![3, 0], vec![0, 3], vec![1, 1], vec![3, 0]];
        let limits = PolyhedronLimits::default();
        let hull = newton_polytope(&support, limits).unwrap();
        assert!(hull.is_bounded());
        assert_eq!(hull.dimension(), 2);
        assert_eq!(hull.points().len(), 3);
        for vertex in &support[..3] {
            let point = vertex
                .iter()
                .map(|&x| BigRational::from_integer(x.into()))
                .collect();
            assert!(hull.points().contains(&point));
        }
        assert_eq!(
            hull.volume(limits).unwrap(),
            BigRational::new(9.into(), 2.into())
        );
    }

    #[test]
    fn cyclic_four_has_toric_mixed_volume_sixteen() {
        let mut supports: Vec<_> = (1..=3)
            .map(|degree| {
                (0..4)
                    .map(|start| {
                        let mut point = vec![0; 4];
                        for offset in 0..degree {
                            point[(start + offset) % 4] = 1;
                        }
                        point
                    })
                    .collect()
            })
            .collect();
        supports.push(vec![vec![0; 4], vec![1; 4]]);
        let limits = HomotopyLimits::default();
        let cells = mixed_cells(&supports, limits).unwrap();
        // BKK counts generic coefficients on the cyclic-4 supports, not roots of
        // the positive-dimensional classical coefficient specialization.
        assert_eq!(
            cells.iter().map(MixedCell::volume).sum::<BigInt>(),
            16.into()
        );
        assert_eq!(mixed_volume(&supports, limits).unwrap(), 16.into());
        assert_eq!(mixed_cells(&supports, limits).unwrap(), cells);
        for cell in &cells {
            for (&(first, second), powers) in cell.pairs().iter().zip(cell.powers()) {
                let zeros: Vec<_> = powers
                    .iter()
                    .enumerate()
                    .filter_map(|(i, &power)| (power == 0).then_some(i))
                    .collect();
                assert_eq!(zeros, [first, second]);
            }
        }
    }

    #[test]
    fn katsura_two_toric_volume_is_smaller_than_affine_bezout() {
        let supports = [
            vec![vec![0, 0, 0], vec![1, 0, 0], vec![0, 1, 0], vec![0, 0, 1]],
            vec![vec![1, 0, 0], vec![2, 0, 0], vec![0, 2, 0], vec![0, 0, 2]],
            vec![vec![0, 1, 0], vec![1, 1, 0], vec![0, 1, 1]],
        ];
        // In the torus the third equation loses its common u1 factor. Two linear
        // equations and a quadric give generic BKK 2, not the affine degree product 4.
        assert_eq!(
            mixed_volume(&supports, HomotopyLimits::default()).unwrap(),
            2.into()
        );
    }

    #[test]
    fn binomial_cells_have_exact_determinant_and_no_positive_powers() {
        let supports = [vec![vec![6, 0], vec![0, 0]], vec![vec![0, 0], vec![3, 2]]];
        let cells = mixed_cells(&supports, HomotopyLimits::default()).unwrap();
        assert_eq!(cells.len(), 1);
        assert_eq!(cells[0].pairs(), [(0, 1), (0, 1)]);
        assert_eq!(cells[0].powers(), [vec![0, 0], vec![0, 0]]);
        assert_eq!(cells[0].volume(), &12.into());

        let supports: Vec<_> = (0..3)
            .map(|i| {
                let mut endpoint = vec![0; 3];
                endpoint[i] = u32::MAX;
                vec![vec![0; 3], endpoint]
            })
            .collect();
        assert_eq!(
            mixed_volume(&supports, HomotopyLimits::default()).unwrap(),
            BigInt::from(u32::MAX).pow(3)
        );
    }

    #[test]
    fn fractional_lower_covector_produces_primitive_gaps_in_input_order() {
        let supports = [vec![vec![2], vec![0], vec![5], vec![1]]];
        let pairs = [(0, 1)];
        let cell = mixed_face(&supports, &[vec![1, 0, 9, 4]], &pairs)
            .unwrap()
            .unwrap()
            .into_cell(&pairs)
            .unwrap();
        assert_eq!(cell.powers(), [vec![0, 0, 13, 7]]);
        assert_eq!(cell.volume(), &2.into());
    }

    #[test]
    fn infeasible_ties_are_ignored_and_feasible_ties_are_rerolled() {
        let supports = [vec![vec![0], vec![1], vec![2], vec![3]]];
        assert!(
            mixed_face(&supports, &[vec![1, 1, 1, 0]], &[(0, 1)])
                .unwrap()
                .is_none()
        );

        // The first deterministic heights are [14, 6, 0], collinear on this support.
        let supports = [vec![vec![14], vec![6], vec![0]]];
        let limits = HomotopyLimits::default();
        assert!(matches!(
            mixed_volume(&supports, limits.with_max_lift_attempts(1)),
            Err(HomotopyError::DegenerateLifting)
        ));
        assert!(matches!(
            mixed_volume(&supports, limits.with_max_cell_candidates(3)),
            Err(HomotopyError::ResourceLimit(CANDIDATE_RESOURCE))
        ));
        assert_eq!(
            mixed_volume(&supports, limits.with_max_cell_candidates(4)).unwrap(),
            14.into()
        );
    }

    #[test]
    fn mixed_volume_is_not_limited_by_the_homotopy_power_type() {
        let supports = [vec![vec![0], vec![2], vec![1], vec![u32::MAX]]];
        let limits = HomotopyLimits::default();
        assert!(matches!(
            mixed_cells(&supports, limits),
            Err(HomotopyError::ExponentOverflow)
        ));
        assert_eq!(mixed_volume(&supports, limits).unwrap(), u32::MAX.into());
    }

    #[test]
    fn malformed_supports_and_zero_mixed_volume_are_distinct() {
        let limits = HomotopyLimits::default();
        for invalid in [
            vec![],
            vec![vec![]],
            vec![vec![vec![1, 2]]],
            vec![vec![vec![1], vec![1]]],
        ] {
            assert!(matches!(
                mixed_volume(&invalid, limits),
                Err(HomotopyError::InvalidSupport)
            ));
        }
        for supports in [
            [vec![vec![0, 0]], vec![vec![1, 0], vec![2, 0]]],
            [vec![vec![0, 0], vec![1, 0]], vec![vec![1, 0], vec![2, 0]]],
        ] {
            assert!(mixed_volume(&supports, limits).unwrap().is_zero());
            assert!(mixed_cells(&supports, limits).unwrap().is_empty());
        }
    }
}
