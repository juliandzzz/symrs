//! Cross-blade Wick matchings and their metric contraction graph.

use std::collections::{BTreeMap, btree_map::Entry};
use std::ops::RangeInclusive;

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Zero};
use symrs_tensor::{Index, Variance};

use super::{GammaError, GammaExpansion, GammaMonomial, is_odd};

#[derive(Clone, Copy)]
pub(super) enum Grades {
    All(usize),
    Only(usize),
    ScalarOrVolume(usize),
}

type Terms = BTreeMap<GammaMonomial, BigRational>;

pub(super) fn expand(
    dimension: usize,
    match_limit: usize,
    blades: &[&[Index]],
    metrics: &[[Index; 2]],
    grades: Grades,
) -> Result<GammaExpansion, GammaError> {
    let free_indices = validate_names(blades, metrics)?;
    if blades.iter().any(|blade| blade.len() > dimension) {
        return Ok(GammaExpansion {
            terms: Terms::new(),
            free_indices,
        });
    }
    let (last, earlier) = blades
        .split_last()
        .map_or((&[][..], blades), |(last, prior)| (*last, prior));
    let identity = GammaMonomial {
        blade: Vec::new(),
        metrics: Vec::new(),
    };
    let mut terms = Terms::from([(identity, BigRational::one())]);
    let mut budget = MatchBudget {
        remaining: match_limit,
        limit: match_limit,
    };
    for right in earlier {
        terms = multiply(
            terms,
            right,
            &[],
            dimension,
            Grades::All(dimension),
            &mut budget,
        )?;
    }
    terms = multiply(terms, last, metrics, dimension, grades, &mut budget)?;
    Ok(GammaExpansion {
        terms,
        free_indices,
    })
}

pub(super) fn validate_names(
    blades: &[&[Index]],
    metrics: &[[Index; 2]],
) -> Result<Vec<Index>, GammaError> {
    let mut names = BTreeMap::<_, Option<Variance>>::new();
    for index in blades
        .iter()
        .copied()
        .flatten()
        .chain(metrics.iter().flatten())
    {
        let name = index.name().ok_or(GammaError::UnnamedIndex)?;
        match names.entry(name) {
            Entry::Vacant(entry) => {
                entry.insert(Some(index.variance()));
            }
            Entry::Occupied(mut entry)
                if entry.get().is_some_and(|first| first != index.variance()) =>
            {
                entry.insert(None);
            }
            Entry::Occupied(_) => {
                return Err(GammaError::InvalidContraction {
                    label: name.to_owned(),
                });
            }
        }
    }
    Ok(names
        .into_iter()
        .filter_map(|(name, variance)| Some(Index::new(name, variance?)))
        .collect())
}

fn multiply(
    inputs: Terms,
    right: &[Index],
    external: &[[Index; 2]],
    dimension: usize,
    grades: Grades,
    budget: &mut MatchBudget,
) -> Result<Terms, GammaError> {
    let mut output = Terms::new();
    for (left, coefficient) in inputs {
        let ranks = (left.blade.len(), right.len());
        enumerate_matchings(ranks, grades, budget, |matching, odd, right_used| {
            let mut left_pairs = matching.iter().peekable();
            let remaining_left = left.blade.iter().enumerate().filter_map(|(i, index)| {
                if left_pairs.peek().is_some_and(|(slot, _)| *slot == i) {
                    left_pairs.next();
                    None
                } else {
                    Some(index)
                }
            });
            let remaining_right = right
                .iter()
                .enumerate()
                .filter_map(|(i, index)| (!right_used[i]).then_some(index));
            let blade = remaining_left
                .chain(remaining_right)
                .cloned()
                .collect::<Vec<_>>();
            let metrics = left
                .metrics
                .iter()
                .chain(external)
                .cloned()
                .chain(
                    matching
                        .iter()
                        .map(|&(i, j)| [left.blade[i].clone(), right[j].clone()]),
                )
                .collect::<Vec<_>>();
            if let Some((monomial, factor)) = normalize(blade, &metrics, dimension) {
                let signed = if odd { -factor } else { factor };
                let value = output.entry(monomial).or_insert_with(BigRational::zero);
                *value += &coefficient * signed;
            }
        })?;
    }
    output.retain(|_, coefficient| !coefficient.is_zero());
    Ok(output)
}

impl Grades {
    fn intersects(self, min: usize, max: usize) -> bool {
        let admits = |grade| (min..=max).contains(&grade) && is_odd(max) == is_odd(grade);
        match self {
            Self::All(dimension) => min <= dimension,
            Self::Only(rank) => admits(rank),
            Self::ScalarOrVolume(dimension) => admits(0) || admits(dimension),
        }
    }
}

struct MatchBudget {
    remaining: usize,
    limit: usize,
}

impl MatchBudget {
    fn step(&mut self) -> Result<(), GammaError> {
        self.remaining = self
            .remaining
            .checked_sub(1)
            .ok_or(GammaError::MatchLimit { limit: self.limit })?;
        Ok(())
    }
}

struct Frame {
    candidates: RangeInclusive<usize>,
    selected: Option<usize>,
    odd_before: bool,
}

impl Frame {
    fn new(right_rank: usize, odd_before: bool) -> Self {
        Self {
            candidates: 0..=right_rank,
            selected: None,
            odd_before,
        }
    }
}

fn enumerate_matchings(
    (left_rank, right_rank): (usize, usize),
    grades: Grades,
    budget: &mut MatchBudget,
    mut visit: impl FnMut(&[(usize, usize)], bool, &[bool]),
) -> Result<(), GammaError> {
    if !grades.intersects(left_rank.abs_diff(right_rank), left_rank + right_rank) {
        return Ok(());
    }
    let mut used = vec![false; right_rank];
    if left_rank == 0 || right_rank == 0 {
        budget.step()?;
        visit(&[], false, &used);
        return Ok(());
    }
    let mut pairs = Vec::<(usize, usize)>::new();
    let mut stack = vec![Frame::new(right_rank, false)];
    while !stack.is_empty() {
        let i = stack.len() - 1;
        let frame = &mut stack[i];
        if let Some(previous) = frame.selected.take() {
            used[previous] = false;
            pairs.pop();
        }
        let Some(j) = frame.candidates.next() else {
            stack.pop();
            continue;
        };
        budget.step()?;
        let mut odd = frame.odd_before;
        let left_remaining = left_rank - i - 1;
        if j < right_rank {
            if used[j] {
                continue;
            }
            let consumed_before = pairs.iter().filter(|(_, chosen)| *chosen < j).count();
            // Move the matched slots together in the word with earlier pairs deleted.
            odd ^= is_odd(left_remaining) ^ is_odd(j - consumed_before);
            pairs.push((i, j));
            frame.selected = Some(j);
            used[j] = true;
        }
        let unmatched_left = i + 1 - pairs.len();
        let right_remaining = right_rank - pairs.len();
        let min_grade = unmatched_left + left_remaining.abs_diff(right_remaining);
        let max_grade = unmatched_left + left_remaining + right_remaining;
        if grades.intersects(min_grade, max_grade) {
            if left_remaining == 0 {
                visit(&pairs, odd, &used);
            } else {
                stack.push(Frame::new(right_rank, odd));
            }
        }
    }
    Ok(())
}

fn normalize(
    blade: Vec<Index>,
    metrics: &[[Index; 2]],
    dimension: usize,
) -> Option<(GammaMonomial, BigInt)> {
    let mut graph = ContractionGraph::new(&blade, metrics);
    let blade = graph.blade()?;
    let (metrics, loops) = graph.metrics();
    let (blade, odd) = sort_blade(blade);
    let dimension = BigInt::from(dimension);
    let weight = (0..loops).fold(BigInt::one(), |product, _| product * &dimension);
    Some((
        GammaMonomial { blade, metrics },
        if odd { -weight } else { weight },
    ))
}

// The first endpoints are blade slots; the rest are consecutive metric pairs.
// A dummy edge connects two occurrences of the same (pre-validated) index.
struct ContractionGraph<'a> {
    endpoints: Vec<&'a Index>,
    dummy: Vec<Option<usize>>,
    visited_metrics: Vec<bool>,
    blade_rank: usize,
}

impl<'a> ContractionGraph<'a> {
    fn new(blade: &'a [Index], metrics: &'a [[Index; 2]]) -> Self {
        let endpoints: Vec<_> = blade.iter().chain(metrics.iter().flatten()).collect();
        let mut dummy = vec![None; endpoints.len()];
        let mut first = BTreeMap::new();
        for (i, index) in endpoints.iter().enumerate() {
            match first.entry(index.name()) {
                Entry::Vacant(entry) => {
                    entry.insert(i);
                }
                Entry::Occupied(entry) => {
                    let j = *entry.get();
                    dummy[i] = Some(j);
                    dummy[j] = Some(i);
                }
            }
        }
        Self {
            endpoints,
            dummy,
            visited_metrics: vec![false; metrics.len()],
            blade_rank: blade.len(),
        }
    }

    fn blade(&mut self) -> Option<Vec<Index>> {
        let mut blade = Vec::with_capacity(self.blade_rank);
        for i in 0..self.blade_rank {
            let free = if let Some(next) = self.dummy[i] {
                let end = self.follow(next);
                if end < self.blade_rank {
                    return None;
                }
                end
            } else {
                i
            };
            blade.push(self.endpoints[free].clone());
        }
        Some(blade)
    }

    fn metrics(&mut self) -> (Vec<[Index; 2]>, usize) {
        let mut metrics = Vec::new();
        for endpoint in self.blade_rank..self.endpoints.len() {
            if self.dummy[endpoint].is_none()
                && !self.visited_metrics[(endpoint - self.blade_rank) / 2]
            {
                let end = self.follow(endpoint);
                let mut pair = [
                    self.endpoints[endpoint].clone(),
                    self.endpoints[end].clone(),
                ];
                pair.sort_unstable();
                metrics.push(pair);
            }
        }
        let mut loops = 0;
        for pair in 0..self.visited_metrics.len() {
            if !self.visited_metrics[pair] {
                self.follow(self.blade_rank + 2 * pair);
                loops += 1;
            }
        }
        metrics.sort_unstable();
        (metrics, loops)
    }

    fn follow(&mut self, mut endpoint: usize) -> usize {
        while endpoint >= self.blade_rank {
            let slot = endpoint - self.blade_rank;
            if std::mem::replace(&mut self.visited_metrics[slot / 2], true) {
                break;
            }
            let opposite = self.blade_rank + (slot ^ 1);
            let Some(next) = self.dummy[opposite] else {
                return opposite;
            };
            endpoint = next;
        }
        endpoint
    }
}

fn sort_blade(blade: Vec<Index>) -> (Vec<Index>, bool) {
    let mut ordered: Vec<_> = blade.into_iter().enumerate().collect();
    // Group variances to give every mixed-variance blade a fixed tensor-head layout.
    ordered
        .sort_unstable_by(|(_, a), (_, b)| a.variance().cmp(&b.variance()).then_with(|| a.cmp(b)));
    let (mut permutation, blade): (Vec<_>, Vec<_>) = ordered.into_iter().unzip();
    let mut odd = false;
    for i in 0..permutation.len() {
        while permutation[i] != i {
            let j = permutation[i];
            permutation.swap(i, j);
            odd = !odd;
        }
    }
    (blade, odd)
}
