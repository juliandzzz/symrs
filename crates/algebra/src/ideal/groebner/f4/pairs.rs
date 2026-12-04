//! Gebauer–Möller installation, followed by deterministic minimum-sugar batches.

use std::collections::BTreeMap;

use super::{Budget, Error, Row};
use crate::PackedMonomial;
use crate::groebner::{monomial_lcm, relatively_prime};

#[derive(Clone)]
pub(super) struct Pair {
    left: usize,
    right: usize,
    lcm: PackedMonomial,
}

impl Pair {
    pub(super) fn multiples<C>(&self, basis: &[Row<C>]) -> [(usize, PackedMonomial); 2] {
        [self.left, self.right].map(|index| {
            let shift = self
                .lcm
                .div_exact(basis[index].leading())
                .expect("LCM is a multiple");
            (index, shift)
        })
    }
}

#[derive(Default)]
pub(super) struct Pairs(BTreeMap<u64, Vec<Pair>>);

impl Pairs {
    pub(super) fn install<C>(
        &mut self,
        basis: &[Row<C>],
        right: usize,
        budget: &mut Budget,
    ) -> Result<(), Error> {
        budget.pairs(right)?;
        let leading = basis[right].leading();
        // An existing pair can be replaced only by two *strictly* smaller LCMs.
        self.0.retain(|_, batch| {
            batch.retain(|pair| {
                pair.lcm.div_exact(leading).is_none()
                    || monomial_lcm(basis[pair.left].leading(), leading) == pair.lcm
                    || monomial_lcm(basis[pair.right].leading(), leading) == pair.lcm
            });
            !batch.is_empty()
        });

        let mut candidates: Vec<_> = (0..right)
            .map(|left| {
                let left_leading = basis[left].leading();
                let lcm = monomial_lcm(left_leading, leading);
                (
                    lcm.total_degree(),
                    !relatively_prime(left_leading, leading),
                    left,
                    lcm,
                )
            })
            .collect();
        candidates.sort_unstable();
        let mut minimal = Vec::<PackedMonomial>::new();
        for (_, non_product, left, lcm) in candidates {
            // A product pair can witness the chain criterion even when it is
            // itself discarded; prefer it when two new pairs have the same LCM.
            if minimal.iter().any(|m| lcm.div_exact(m).is_some()) {
                continue;
            }
            minimal.push(lcm.clone());
            if non_product {
                let sugar = basis[left]
                    .shifted_sugar(&lcm)
                    .max(basis[right].shifted_sugar(&lcm));
                self.0
                    .entry(sugar)
                    .or_default()
                    .push(Pair { left, right, lcm });
            }
        }
        Ok(())
    }

    pub(super) fn next_batch(&mut self) -> Option<(u64, Vec<Pair>)> {
        self.0.pop_first()
    }
}
