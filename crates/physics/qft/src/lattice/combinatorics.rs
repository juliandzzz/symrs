use std::collections::{BTreeMap, HashMap};

use num_bigint::BigInt;
use rayon::prelude::*;

#[derive(Default)]
pub(super) struct Characters {
    values: HashMap<(Vec<usize>, Vec<usize>), i64>,
}

impl Characters {
    // Murnaghan–Nakayama: enumerate the smaller diagram after each rim-hook removal.
    pub(super) fn value(&mut self, shape: &[usize], cycles: &[usize]) -> i64 {
        let Some((&length, rest)) = cycles.split_first() else {
            return i64::from(shape.is_empty());
        };
        let key = (shape.to_vec(), cycles.to_vec());
        if let Some(&value) = self.values.get(&key) {
            return value;
        }
        let size = shape.iter().sum::<usize>();
        let value = partitions(size - length)
            .iter()
            .filter_map(|inner| {
                let sign = rim_hook_sign(shape, inner)?;
                Some(sign * self.value(inner, rest))
            })
            .sum();
        self.values.insert(key, value);
        value
    }
}

pub(super) fn partitions(size: usize) -> Vec<Vec<usize>> {
    fn collect(left: usize, maximum: usize, prefix: &mut Vec<usize>, out: &mut Vec<Vec<usize>>) {
        if left == 0 {
            out.push(prefix.clone());
        } else {
            for part in (1..=left.min(maximum)).rev() {
                prefix.push(part);
                collect(left - part, part, prefix, out);
                prefix.pop();
            }
        }
    }

    let mut out = Vec::new();
    collect(size, size, &mut Vec::new(), &mut out);
    out
}

pub(super) fn standard_tableaux(shape: &[usize]) -> BigInt {
    let hooks = shape.iter().enumerate().flat_map(|(row, &width)| {
        (0..width).map(move |col| {
            let below = shape[row + 1..].iter().take_while(|&&n| n > col).count();
            width - col + below
        })
    });
    factorial(shape.iter().sum()) / hooks.map(BigInt::from).product::<BigInt>()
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

fn rim_hook_sign(outer: &[usize], inner: &[usize]) -> Option<i64> {
    if inner.len() > outer.len() {
        return None;
    }
    let mut previous: Option<(usize, usize, usize)> = None;
    let mut sign = 1;
    for (row, &end) in outer.iter().enumerate() {
        let start = inner.get(row).copied().unwrap_or_default();
        if start > end {
            return None;
        }
        if start == end {
            continue;
        }
        if let Some((prior_row, prior_start, prior_end)) = previous {
            if row != prior_row + 1
                || end.min(prior_end).checked_sub(start.max(prior_start)) != Some(1)
            {
                return None;
            }
            sign = -sign;
        }
        previous = Some((row, start, end));
    }
    previous.map(|_| sign)
}
