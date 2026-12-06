use std::collections::BTreeMap;

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Zero};
use rayon::prelude::*;

use super::combinatorics::{
    Characters, class_counts, cycle_type, factorial, partitions, permutations, standard_tableaux,
};
use super::rational_function::{evaluate_linear_fractions, sum_linear_fractions};
use super::{
    DimensionRational, LatticeError, MatrixEntry, check_dimension, check_entries, check_order,
    checked_cycle_type,
};

/// The O(N) Weingarten function for two pairings whose union has alternating circuits
/// of lengths twice the parts of `coset_type` (including doubled shared edges).
///
/// # Errors
/// Rejects zero parts and orders above [`MAX_WEINGARTEN_ORDER`](super::MAX_WEINGARTEN_ORDER).
pub fn orthogonal_weingarten(coset_type: &[usize]) -> Result<DimensionRational, LatticeError> {
    let coset = checked_cycle_type(coset_type)?;
    let order = coset.iter().sum();
    Ok(sum_linear_fractions(spectrum(
        order,
        BTreeMap::from([(coset, 1)]),
        order,
    )))
}

/// A numeric O(N) Weingarten value, using the Moore–Penrose inverse when the Gram matrix is singular.
///
/// # Errors
/// Rejects dimension zero, zero parts, or orders above [`MAX_WEINGARTEN_ORDER`](super::MAX_WEINGARTEN_ORDER).
pub fn orthogonal_weingarten_at(
    coset_type: &[usize],
    dimension: usize,
) -> Result<BigRational, LatticeError> {
    check_dimension(dimension)?;
    let coset = checked_cycle_type(coset_type)?;
    let order = coset.iter().sum();
    Ok(evaluate_linear_fractions(
        spectrum(order, BTreeMap::from([(coset, 1)]), dimension),
        dimension,
    ))
}

/// Zonal spherical coefficient ω^λ(μ) for the Gelfand pair (S_{2n}, H_n),
/// where H_n preserves the standard pairing. Normalized by ω^λ(1^n) = 1.
///
/// # Errors
/// Rejects zero parts, unequal partition and coset sizes, and sizes above
/// [`MAX_WEINGARTEN_ORDER`](super::MAX_WEINGARTEN_ORDER).
pub fn orthogonal_zonal_spherical(
    partition: &[usize],
    coset_type: &[usize],
) -> Result<BigRational, LatticeError> {
    let partition = checked_cycle_type(partition)?;
    let coset = checked_cycle_type(coset_type)?;
    let n = partition.iter().sum::<usize>();
    let coset_size = coset.iter().sum::<usize>();
    if n != coset_size {
        return Err(LatticeError::MismatchedPartition {
            partition: n,
            coset: coset_size,
        });
    }
    let double = double_rows(&partition);
    let mut characters = Characters::default();
    let counts = hyperoctahedral_class_counts(&coset, &permutations(n));
    Ok(BigRational::new(
        character_sum(&mut characters, &double, &counts),
        factorial(n) << n,
    ))
}

/// The normalized O(N) Haar integral of a product of entries. Odd products vanish.
///
/// # Errors
/// Rejects dimension zero, out-of-bounds indices, and more than twice
/// [`MAX_WEINGARTEN_ORDER`](super::MAX_WEINGARTEN_ORDER) entries.
pub fn orthogonal_haar_moment(
    dimension: usize,
    entries: &[MatrixEntry],
) -> Result<BigRational, LatticeError> {
    check_dimension(dimension)?;
    check_order(entries.len().div_ceil(2))?;
    check_entries(dimension, entries)?;
    if !entries.len().is_multiple_of(2) {
        return Ok(BigRational::zero());
    }
    if entries.is_empty() {
        return Ok(BigRational::one());
    }
    let rows = entries.iter().map(|entry| entry.0).collect::<Vec<_>>();
    let cols = entries.iter().map(|entry| entry.1).collect::<Vec<_>>();
    let row_pairings = compatible_pairings(&rows);
    let col_pairings = compatible_pairings(&cols);
    if row_pairings.is_empty() || col_pairings.is_empty() {
        return Ok(BigRational::zero());
    }
    // The full pairing set is permutation invariant; against it, all opposite matchings
    // have the same coset histogram.
    let counts = if rows.iter().all(|&row| row == rows[0]) {
        scaled_pairing_counts(&row_pairings, &col_pairings)
    } else if cols.iter().all(|&col| col == cols[0]) {
        scaled_pairing_counts(&col_pairings, &row_pairings)
    } else {
        class_counts(&row_pairings, &col_pairings, |left, right| {
            pairing_coset_type(left, right)
        })
    };
    Ok(evaluate_linear_fractions(
        spectrum(entries.len() / 2, counts, dimension),
        dimension,
    ))
}

fn spectrum(
    n: usize,
    cosets: BTreeMap<Vec<usize>, u64>,
    max_rows: usize,
) -> Vec<(BigRational, Vec<i32>)> {
    // The |H_n| in the inverse-Gram coefficient cancels the spherical average denominator.
    let permutation_basis = permutations(n);
    let histogram = |(coset, multiplicity): (Vec<usize>, u64)| {
        hyperoctahedral_class_counts(&coset, &permutation_basis)
            .into_iter()
            .map(|(cycles, count)| (cycles, count * multiplicity))
            .collect::<BTreeMap<_, _>>()
    };
    let merge = |mut a: BTreeMap<Vec<usize>, u64>, b| {
        for (cycles, count) in b {
            *a.entry(cycles).or_default() += count;
        }
        a
    };
    let weighted = if n >= 5 && cosets.len() > 1 {
        cosets
            .into_par_iter()
            .map(histogram)
            .reduce(BTreeMap::new, merge)
    } else {
        cosets
            .into_iter()
            .map(histogram)
            .fold(BTreeMap::new(), merge)
    };
    let mut characters = Characters::default();
    let normalization = factorial(2 * n);
    partitions(n)
        .iter()
        .filter(|shape| shape.len() <= max_rows)
        .map(|shape| {
            let double = double_rows(shape);
            let weight = BigRational::new(
                standard_tableaux(&double) * character_sum(&mut characters, &double, &weighted),
                normalization.clone(),
            );
            let shifts = (0_i32..)
                .zip(shape)
                .flat_map(|(row, &width)| (0_i32..).take(width).map(move |col| 2 * col - row))
                .collect();
            (weight, shifts)
        })
        .collect()
}

fn hyperoctahedral_class_counts(
    coset: &[usize],
    permutation_basis: &[Vec<usize>],
) -> BTreeMap<Vec<usize>, u64> {
    let n = coset.iter().sum::<usize>();
    let mut counts = BTreeMap::new();
    let mut representative = Vec::with_capacity(2 * n);
    let mut offset = 0;
    for &length in coset {
        for i in 0..length {
            // Maps the i-th standard pair onto its right endpoint and the next pair's left.
            representative.push(2 * (offset + i) + 1);
            representative.push(2 * (offset + (i + 1) % length));
        }
        offset += length;
    }
    for perm in permutation_basis {
        for flips in 0..(1 << n) {
            let class = cycle_type(2 * n, |i| {
                let pair = i / 2;
                let side = (i % 2) ^ ((flips >> pair) & 1);
                representative[2 * perm[pair] + side]
            });
            *counts.entry(class).or_default() += 1;
        }
    }
    counts
}

fn character_sum(
    characters: &mut Characters,
    shape: &[usize],
    counts: &BTreeMap<Vec<usize>, u64>,
) -> BigInt {
    counts
        .iter()
        .map(|(cycles, &count)| BigInt::from(characters.value(shape, cycles)) * count)
        .sum()
}

fn double_rows(shape: &[usize]) -> Vec<usize> {
    shape.iter().map(|width| 2 * width).collect()
}

fn compatible_pairings(labels: &[usize]) -> Vec<Vec<usize>> {
    fn collect(labels: &[usize], mask: u16, current: &mut [usize], out: &mut Vec<Vec<usize>>) {
        if mask == 0 {
            out.push(current.to_vec());
            return;
        }
        let i = mask.trailing_zeros() as usize;
        let remaining = mask & !(1 << i);
        for j in i + 1..labels.len() {
            if remaining & (1 << j) != 0 && labels[i] == labels[j] {
                current[i] = j;
                current[j] = i;
                collect(labels, remaining & !(1 << j), current, out);
            }
        }
    }
    let mut result = Vec::new();
    collect(
        labels,
        (1 << labels.len()) - 1,
        &mut vec![0; labels.len()],
        &mut result,
    );
    result
}

fn scaled_pairing_counts(
    all: &[Vec<usize>],
    restricted: &[Vec<usize>],
) -> BTreeMap<Vec<usize>, u64> {
    let mut counts = class_counts(all, &restricted[..1], |left, right| {
        pairing_coset_type(left, right)
    });
    for count in counts.values_mut() {
        *count *= u64::try_from(restricted.len()).expect("bounded pairing set fits in u64");
    }
    counts
}

fn pairing_coset_type(left: &[usize], right: &[usize]) -> Vec<usize> {
    let mut coset = Vec::new();
    let mut visited = 0u16;
    for start in 0..left.len() {
        if visited & (1 << start) != 0 {
            continue;
        }
        let mut length = 0;
        let mut cursor = start;
        while visited & (1 << cursor) == 0 {
            let opposite = left[cursor];
            visited |= (1 << cursor) | (1 << opposite);
            cursor = right[opposite];
            length += 1;
        }
        coset.push(length);
    }
    coset.sort_unstable_by(|a, b| b.cmp(a));
    coset
}
