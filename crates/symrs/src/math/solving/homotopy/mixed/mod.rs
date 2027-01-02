//! Exact regular mixed cells of Newton supports and their toric BKK volume.

use std::collections::{BTreeSet, HashSet, VecDeque};

use crate::math::solving::linear_program::{
    LinearProgramError, LinearProgramLimits, LinearProgramOutcome, StandardFormLinearProgram,
};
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
    symrs_core::check_cancelled()?;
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
/// Their input order is preserved. The candidate budget counts complete pair tuples
/// tested after pruning, across all lifts.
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
    symrs_core::check_cancelled()?;
    validate_supports(supports)?;
    if supports.iter().any(|support| support.len() == 1) {
        return Ok(T::default());
    }
    if supports.len() > 1
        && let Some(result) = single_cell(supports, limits, &mut visit)?
    {
        return Ok(result);
    }
    if limits.max_cell_candidates == 0 {
        return Err(HomotopyError::ResourceLimit(CANDIDATE_RESOURCE));
    }
    let mut remaining = limits.max_cell_candidates;
    for attempt in 0..limits.max_lift_attempts {
        symrs_core::check_cancelled()?;
        let lift = lifting(supports, attempt);
        let mut result = T::default();
        match enumerate_lift(
            supports,
            &lift,
            limits.normal_form_limits(),
            &mut remaining,
            |pairs, face| {
                visit(&mut result, pairs, face);
            },
        ) {
            Ok(()) => return Ok(result),
            Err(HomotopyError::DegenerateLifting) => {}
            Err(error) => return Err(error),
        }
    }
    Err(HomotopyError::DegenerateLifting)
}

// A triangular tuple attains the product of successive projection widths.
// A matching of full-degree axis segments attains the Bézout bound instead.
// In either case lift everything else by one: the cell at normal zero
// exhausts the mixed volume, so no other full-rank mixed cell is possible.
fn single_cell<T: Default>(
    supports: &[Vec<Vec<u32>>],
    limits: HomotopyLimits,
    visit: &mut impl FnMut(&mut T, &[(usize, usize)], MixedFace),
) -> Result<Option<T>> {
    let segments = if let Some(segments) = triangular_segments(supports)? {
        segments
    } else if let Some(segments) = degree_segments(supports)? {
        segments
    } else {
        return Ok(None);
    };
    if limits.max_cell_candidates == 0 {
        return Err(HomotopyError::ResourceLimit(CANDIDATE_RESOURCE));
    }
    if limits.max_lift_attempts == 0 {
        return Err(HomotopyError::DegenerateLifting);
    }
    let mut pairs = Vec::with_capacity(supports.len());
    let mut gaps = Vec::with_capacity(supports.len());
    let mut volume = BigInt::one();
    for (support, (a, b, width)) in supports.iter().zip(segments) {
        symrs_core::check_cancelled()?;
        volume *= width;
        pairs.push((a.min(b), a.max(b)));
        let mut heights = vec![BigInt::one(); support.len()];
        heights[a] = BigInt::zero();
        heights[b] = BigInt::zero();
        gaps.push(heights);
    }
    let mut result = T::default();
    visit(&mut result, &pairs, MixedFace { gaps, volume });
    Ok(Some(result))
}

// Term indices and the projection width of each selected segment, in input order.
type Segments = Vec<(usize, usize, u32)>;

fn triangular_segments(supports: &[Vec<Vec<u32>>]) -> Result<Option<Segments>> {
    let mut unknowns = Vec::with_capacity(supports.len());
    for support in supports {
        let mut active = BTreeSet::new();
        for point in &support[1..] {
            symrs_core::check_cancelled()?;
            for (axis, (&a, &b)) in point.iter().zip(&support[0]).enumerate() {
                if a != b {
                    active.insert(axis);
                }
            }
        }
        unknowns.push(active);
    }
    let Some(order) = super::super::pivot_order(unknowns)? else {
        return Ok(None);
    };
    let mut segments = vec![(0, 0, 0); supports.len()];
    for (row, column) in order {
        symrs_core::check_cancelled()?;
        let support = &supports[row];
        let mut min = 0;
        let mut max = 0;
        for (i, point) in support.iter().enumerate() {
            if point[column] < support[min][column] {
                min = i;
            }
            if point[column] > support[max][column] {
                max = i;
            }
        }
        segments[row] = (min, max, support[max][column] - support[min][column]);
    }
    Ok(Some(segments))
}

fn degree_segments(supports: &[Vec<Vec<u32>>]) -> Result<Option<Segments>> {
    let n = supports.len();
    let mut edges = Vec::with_capacity(n);
    let mut segments = Vec::with_capacity(n);
    for support in supports {
        // Removing the common monomial translates the Newton polytope.
        let mut origin = support[0].clone();
        for point in &support[1..] {
            symrs_core::check_cancelled()?;
            for (e, &p) in origin.iter_mut().zip(point) {
                *e = (*e).min(p);
            }
        }
        let Some(base) = support.iter().position(|p| *p == origin) else {
            return Ok(None);
        };
        let mut degree = 0;
        let mut axes = Vec::new();
        for (index, point) in support.iter().enumerate() {
            symrs_core::check_cancelled()?;
            let mut total = 0_u32;
            let mut axis = 0;
            for (column, (&e, &min)) in point.iter().zip(&origin).enumerate() {
                if e != min {
                    let Some(sum) = total.checked_add(e - min) else {
                        return Ok(None); // No pure power can reach this degree.
                    };
                    total = sum;
                    axis = column;
                }
            }
            if total > degree {
                degree = total;
                axes.clear();
            }
            if degree != 0 && point[axis] - origin[axis] == degree {
                axes.push((axis, index));
            }
        }
        if axes.is_empty() {
            return Ok(None);
        }
        axes.sort_unstable();
        edges.push(axes);
        segments.push((base, 0, degree));
    }
    // Augment the row-to-axis matching iteratively, so a flexible early
    // row cannot steal the only full-degree axis of a later row.
    let mut owners: Vec<Option<usize>> = vec![None; n];
    for root in 0..n {
        let mut queue = VecDeque::from([root]);
        let mut parent = vec![None; n];
        let (mut row, mut axis, mut point) = 'search: loop {
            symrs_core::check_cancelled()?;
            let Some(row) = queue.pop_front() else {
                return Ok(None);
            };
            for &(axis, point) in &edges[row] {
                let Some(next) = owners[axis] else {
                    break 'search (row, axis, point);
                };
                if parent[next].is_none() {
                    parent[next] = Some((row, axis, point));
                    queue.push_back(next);
                }
            }
        };
        loop {
            owners[axis] = Some(row);
            segments[row].1 = point;
            let Some(edge) = parent[row] else { break };
            (row, axis, point) = edge;
        }
    }
    Ok(Some(segments))
}

fn validate_supports(supports: &[Vec<Vec<u32>>]) -> Result<()> {
    let dimension = supports.len();
    if dimension == 0 {
        return Err(HomotopyError::InvalidSupport);
    }
    for support in supports {
        symrs_core::check_cancelled()?;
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

fn lifting(supports: &[Vec<Vec<u32>>], attempt: u32) -> Vec<Vec<i64>> {
    // Start with small integer heights to keep continuation powers small; widen the
    // deterministic SplitMix64 samples on retry, not as a substitute for checking ties.
    // This bounds the sampled heights, not the number of retries; every retry uses a fresh seed.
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
    normal_forms: NormalFormLimits,
    remaining: &mut u64,
    mut visit: impl FnMut(&[(usize, usize)], MixedFace),
) -> Result<()> {
    let n = supports.len();
    let mut order: Vec<_> = (0..n).collect();
    order.sort_by_key(|&i| supports[i].len());
    let mut pairs = vec![(0, 0); n];
    let mut bases = vec![vec![]];
    while let Some(basis) = bases.last() {
        symrs_core::check_cancelled()?;
        let depth = bases.len() - 1;
        let row = order[depth];
        let (a, b) = &mut pairs[row];
        *b += 1;
        if *b == supports[row].len() {
            *a += 1;
            *b = *a + 1;
        }
        if *b == supports[row].len() {
            pairs[row] = (0, 0);
            bases.pop();
            continue;
        }
        if depth + 1 == n {
            *remaining = remaining
                .checked_sub(1)
                .ok_or(HomotopyError::ResourceLimit(CANDIDATE_RESOURCE))?;
            if let Some(face) = mixed_face(supports, lift, &pairs, normal_forms)? {
                visit(&pairs, face);
            }
        } else if supports[row].len() == 2 {
            // There is no sibling to prune at a forced binomial row.
            bases.push(vec![]);
        } else if let Some(next) = lower_basis(supports, lift, &pairs, &order[..=depth], basis)? {
            bases.push(next);
        }
    }
    Ok(())
}

// A lower normal must satisfy (p_j - p_a)·q >= h_a - h_j for all j,
// with equality for j=b. By Farkas, these inequalities are feasible iff
// max { d·x : Aᵀ x = 0, x >= 0 } is bounded. A new pair only appends
// columns to this LP; retain the parent basis for every child.
fn lower_basis(
    supports: &[Vec<Vec<u32>>],
    lift: &[Vec<i64>],
    pairs: &[(usize, usize)],
    prefix: &[usize],
    basis: &[usize],
) -> Result<Option<Vec<usize>>> {
    let n = supports.len();
    let mut columns = vec![Vec::new(); n];
    let mut objective = Vec::new();
    for &row in prefix {
        let (a, b) = pairs[row];
        let support = &supports[row];
        for j in 0..support.len() {
            symrs_core::check_cancelled()?;
            // Replace the tautological j=a inequality by the reverse of j=b.
            let from = if j == a { b } else { a };
            for ((column, &p), &base) in columns.iter_mut().zip(&support[j]).zip(&support[from]) {
                column.push(BigRational::from_integer(
                    (i64::from(p) - i64::from(base)).into(),
                ));
            }
            objective.push(BigRational::from_integer(
                (lift[row][from] - lift[row][j]).into(),
            ));
        }
    }
    let model = StandardFormLinearProgram::new(columns, vec![BigRational::zero(); n], objective)?;
    let (outcome, next) =
        model.solve_with_basis_info(Some(basis), LinearProgramLimits::unbounded())?;
    Ok(matches!(outcome, LinearProgramOutcome::Optimal(_)).then_some(next))
}

impl From<LinearProgramError> for HomotopyError {
    fn from(error: LinearProgramError) -> Self {
        match error {
            LinearProgramError::Cancelled(e) => Self::Cancelled(e),
            other => Self::LinearProgram(other),
        }
    }
}

fn mixed_face(
    supports: &[Vec<Vec<u32>>],
    lift: &[Vec<i64>],
    pairs: &[(usize, usize)],
    limits: NormalFormLimits,
) -> Result<Option<MixedFace>> {
    let dimension = supports.len();
    limits.check_shape(dimension, dimension)?;
    let differences = DenseMatrix::from_fn(dimension, dimension, |i, j| {
        let (a, b) = pairs[i];
        BigInt::from(i64::from(supports[i][b][j]) - i64::from(supports[i][a][j]))
    })
    .expect("checked matrix shape");
    // The row Hermite reduction supplies both the determinant and a triangular solve:
    // H = U D, so the common lower covector satisfies H q = U (lift[a] - lift[b]).
    let (hermite, transform) = integer_row_hermite_form_with_limits(&differences, limits)?;
    if (0..dimension).any(|i| hermite[(i, i)].is_zero()) {
        return Ok(None);
    }
    let covector = solve_lower_covector(&hermite, &transform, lift, pairs)?;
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
            symrs_core::check_cancelled()?;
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
) -> Result<Vec<BigRational>> {
    let delta: Vec<_> = lift
        .iter()
        .zip(pairs)
        .map(|(heights, &(a, b))| heights[a] - heights[b])
        .collect();
    let mut q = vec![BigRational::zero(); pairs.len()];
    for i in (0..q.len()).rev() {
        symrs_core::check_cancelled()?;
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
    Ok(q)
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
    fn translated_degree_segments_require_an_augmenting_path() {
        // The last row can only use axis zero. Every other row offers it
        // first, but has a second degree vertex along the next axis.
        let n = 24;
        let mut volume = BigInt::one();
        let supports: Vec<_> = (0..n)
            .map(|i| {
                let d = 2 + i % 4;
                let base = vec![3; n];
                let mut first = base.clone();
                first[0] += d as u32;
                let mut cross = base.clone();
                cross[0] += 1;
                cross[1] += 1;
                volume *= d;
                let mut row = vec![cross, first, base.clone()];
                if i + 1 < n {
                    let mut other = base;
                    other[i + 1] += d as u32;
                    row.push(other);
                }
                row
            })
            .collect();
        let limits = HomotopyLimits::default().with_max_cell_candidates(1);
        let cells = mixed_cells(&supports, limits).unwrap();
        assert_eq!(cells.len(), 1);
        assert_eq!(cells[0].volume(), &volume);
        assert_eq!(cells[0].pairs()[n - 1], (1, 2));
        assert!(cells[0].pairs()[..n - 1].iter().all(|&pair| pair == (2, 3)));
        assert_eq!(mixed_volume(&supports, limits).unwrap(), volume);
    }

    #[test]
    fn lower_normal_pruning_handles_oblique_newton_segments() {
        // Invertible monomial change of coordinates of determinant 2.
        // Mixed volume is 2 times the product of the three lengths.
        for lengths in [[5, 5, 5], [6, 5, 7]] {
            let supports: Vec<_> = lengths
                .iter()
                .enumerate()
                .map(|(i, &length)| {
                    (0..=length)
                        .map(|k| {
                            let mut point = vec![k; 3];
                            point[i] = 0;
                            point
                        })
                        .collect()
                })
                .collect();
            let expected = BigInt::from(2 * lengths.iter().product::<u32>());
            let unpruned = lengths
                .iter()
                .map(|&n| u64::from(n * (n + 1) / 2))
                .product::<u64>();
            let limits = HomotopyLimits::default().with_max_cell_candidates(unpruned / 2);
            assert_eq!(mixed_volume(&supports, limits).unwrap(), expected);
        }
    }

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
    fn translated_triangular_supports_have_one_full_width_cell() {
        let n = 18;
        let supports: Vec<_> = (0..n)
            .rev()
            .map(|i| {
                let mut first = vec![2; n];
                let mut last = first.clone();
                last[(i + 5) % n] += 3;
                let mut middle = first.clone();
                middle[(i + 5) % n] += 1;
                if i != 0 {
                    first[(i + 4) % n] += 7;
                    middle[(i + 4) % n] += 3;
                }
                vec![middle, last, first]
            })
            .collect();
        let limits = HomotopyLimits::default()
            .with_max_cell_candidates(1)
            .with_max_lift_attempts(1);
        let cells = mixed_cells(&supports, limits).unwrap();
        assert_eq!(cells.len(), 1);
        let cell = &cells[0];
        assert_eq!(cell.volume(), &BigInt::from(3).pow(n as u32));
        assert_eq!(mixed_volume(&supports, limits).unwrap(), *cell.volume());
        let heights: Vec<_> = cell
            .powers()
            .iter()
            .map(|row| row.iter().map(|&h| i64::from(h)).collect())
            .collect();
        let face = mixed_face(
            &supports,
            &heights,
            cell.pairs(),
            limits.normal_form_limits(),
        )
        .unwrap()
        .unwrap();
        assert_eq!(&face.into_cell(cell.pairs()).unwrap(), cell);
        assert!(matches!(
            mixed_cells(&supports, limits.with_max_cell_candidates(0)),
            Err(HomotopyError::ResourceLimit(CANDIDATE_RESOURCE))
        ));
    }

    #[test]
    fn fractional_lower_covector_produces_primitive_gaps_in_input_order() {
        let supports = [vec![vec![2], vec![0], vec![5], vec![1]]];
        let pairs = [(0, 1)];
        let cell = mixed_face(
            &supports,
            &[vec![1, 0, 9, 4]],
            &pairs,
            NormalFormLimits::default(),
        )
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
            mixed_face(
                &supports,
                &[vec![1, 1, 1, 0]],
                &[(0, 1)],
                NormalFormLimits::default()
            )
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
