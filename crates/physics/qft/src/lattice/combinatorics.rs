use num_bigint::BigInt;
use rayon::prelude::*;
use std::collections::BTreeMap;
use symrs::math::group_theory::{SymmetricCharacters, YoungShape};

pub(super) fn tableau_count(parts: &[usize]) -> BigInt {
    YoungShape::new(parts)
        .expect("generated partition")
        .dimension()
        .into()
}

pub(super) fn character_sum(
    characters: &mut SymmetricCharacters,
    shape: &[usize],
    counts: &BTreeMap<Vec<usize>, u64>,
) -> BigInt {
    // The infallible symbolic link API only reaches this sum for checked,
    // bounded orders; the cycle histogram and shape have the same weight.
    counts
        .iter()
        .map(|(cycles, &count)| {
            characters
                .value_with(shape, cycles, || Ok(()))
                .expect("matching cycle and diagram degrees")
                * count
        })
        .sum()
}

pub(super) fn factorial(n: usize) -> BigInt {
    (1..=n).map(BigInt::from).product()
}

pub(super) fn permutations(size: usize) -> Vec<Vec<usize>> {
    fn collect(perm: &mut [usize], fixed: usize, out: &mut Vec<Vec<usize>>) {
        if fixed == perm.len() {
            out.push(perm.to_vec());
        } else {
            for next in fixed..perm.len() {
                perm.swap(fixed, next);
                collect(perm, fixed + 1, out);
                perm.swap(fixed, next);
            }
        }
    }

    let mut out = Vec::new();
    collect(&mut (0..size).collect::<Vec<_>>(), 0, &mut out);
    out
}

pub(super) fn cycle_type(size: usize, image: impl Fn(usize) -> usize) -> Vec<usize> {
    let mut cycles = Vec::new();
    let mut visited = 0u16;
    for start in 0..size {
        if visited & (1 << start) != 0 {
            continue;
        }
        let mut length = 0;
        let mut cursor = start;
        while visited & (1 << cursor) == 0 {
            visited |= 1 << cursor;
            cursor = image(cursor);
            length += 1;
        }
        cycles.push(length);
    }
    cycles.sort_unstable_by(|a, b| b.cmp(a));
    cycles
}

pub(super) fn class_counts<T: Sync, U: Sync>(
    left: &[T],
    right: &[U],
    class: impl Fn(&T, &U) -> Vec<usize> + Sync,
) -> BTreeMap<Vec<usize>, u64> {
    let count = |mut counts: BTreeMap<Vec<usize>, u64>, value: &T| {
        for other in right {
            *counts.entry(class(value, other)).or_default() += 1;
        }
        counts
    };
    if left.len() > 1 && left.len().saturating_mul(right.len()) >= 4096 {
        left.par_iter()
            .fold(BTreeMap::new, count)
            .reduce(BTreeMap::new, |mut a, b| {
                for (cycle, count) in b {
                    *a.entry(cycle).or_default() += count;
                }
                a
            })
    } else {
        left.iter().fold(BTreeMap::new(), count)
    }
}
