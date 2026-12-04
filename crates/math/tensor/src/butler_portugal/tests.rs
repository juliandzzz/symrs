use std::collections::{BTreeSet, VecDeque};

use super::*;
use crate::TensorLimits;
use crate::group::next_permutation;

#[test]
fn prefix_search_matches_exhaustive_signed_orbits() {
    const DEGREE: usize = 8;
    for sign in [Sign::Positive, Sign::Negative] {
        let generators = [
            SignedPermutation::new([1, 0, 2, 3, 4, 5, 6, 7], sign).unwrap(),
            SignedPermutation::new([1, 2, 3, 0, 4, 5, 6, 7], sign).unwrap(),
            SignedPermutation::new([0, 1, 2, 3, 5, 6, 7, 4], Sign::Positive).unwrap(),
        ];
        let group = SignedPermutationGroup::new(DEGREE, &generators).unwrap();
        let exhaustive = enumerate(DEGREE, &generators);
        for free in [0, 2, 4] {
            let (left, mut right) = match free {
                0 => ([0, 1, 2, 3], [0, 1, 2, 3]),
                2 => ([0, 2, 3, 4], [1, 2, 3, 4]),
                4 => ([0, 1, 4, 5], [2, 3, 4, 5]),
                _ => unreachable!(),
            };
            loop {
                let labels: Vec<_> = left.into_iter().chain(right).collect();
                let expected = reference_minimum(&labels, free, &exhaustive);
                let classes = DummyClasses::new(free, &[(DEGREE - free) / 2]);
                let actual = minimum(
                    &group,
                    labels,
                    classes,
                    &mut Budget::new(TensorLimits::default()),
                )
                .unwrap();
                assert_eq!(
                    actual, expected,
                    "free axes: {free}, right slots: {right:?}"
                );
                if next_permutation(&mut right).is_none() {
                    break;
                }
            }
        }
    }
}

fn enumerate(degree: usize, generators: &[SignedPermutation]) -> BTreeSet<SignedPermutation> {
    let identity = SignedPermutation::identity(degree);
    let mut group = BTreeSet::from([identity.clone()]);
    let mut pending = VecDeque::from([identity]);
    while let Some(element) = pending.pop_front() {
        for generator in generators {
            let new = element.compose(generator);
            if group.insert(new.clone()) {
                pending.push_back(new);
            }
        }
    }
    group
}

fn reference_minimum(
    labels: &[usize],
    free: usize,
    exhaustive: &BTreeSet<SignedPermutation>,
) -> Option<(Vec<usize>, Sign)> {
    let mut reached = BTreeMap::new();
    for permutation in exhaustive {
        let mut names = BTreeMap::new();
        let relabeled: Vec<_> = permutation
            .images()
            .iter()
            .map(|&i| {
                if labels[i] < free {
                    labels[i]
                } else {
                    let id = free + names.len();
                    *names.entry(labels[i]).or_insert(id)
                }
            })
            .collect();
        let sign = permutation.sign();
        if reached
            .insert(relabeled, sign)
            .is_some_and(|other| other != sign)
        {
            return None;
        }
    }
    reached.pop_first()
}
