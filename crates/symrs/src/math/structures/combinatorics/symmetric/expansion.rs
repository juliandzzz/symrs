//! Sparse partition-indexed arithmetic for products and division-free determinants.

use std::collections::{BTreeMap, btree_map::Entry};

use num_rational::BigRational;
use num_traits::{One, Zero};
use symrs_algebra::linear::RingContext;

pub(super) type Expansion = BTreeMap<Vec<usize>, BigRational>;

pub(super) fn add_term(terms: &mut Expansion, shape: Vec<usize>, coefficient: BigRational) {
    if coefficient.is_zero() {
        return;
    }
    match terms.entry(shape) {
        Entry::Vacant(entry) => {
            entry.insert(coefficient);
        }
        Entry::Occupied(mut entry) => {
            *entry.get_mut() += coefficient;
            if entry.get().is_zero() {
                entry.remove();
            }
        }
    }
}

pub(super) fn multiply_indices(
    left: &Expansion,
    right: &Expansion,
) -> Result<Expansion, crate::Cancelled> {
    let mut result = Expansion::new();
    for (first, a) in left {
        for (second, b) in right {
            crate::check_cancelled()?;
            let mut shape = [first.as_slice(), second.as_slice()].concat();
            shape.sort_unstable_by(|a, b| b.cmp(a));
            add_term(&mut result, shape, a * b);
        }
    }
    Ok(result)
}

pub(super) struct BasisRing;

impl RingContext<Expansion> for BasisRing {
    type Error = crate::Cancelled;
    fn zero(&self) -> Expansion {
        Expansion::new()
    }
    fn one(&self) -> Expansion {
        Expansion::from([(Vec::new(), BigRational::one())])
    }
    fn try_is_zero(&self, x: &Expansion) -> Result<bool, Self::Error> {
        Ok(x.is_empty())
    }
    fn add(&self, x: &Expansion, y: &Expansion) -> Result<Expansion, Self::Error> {
        let mut sum = x.clone();
        for (index, value) in y {
            crate::check_cancelled()?;
            add_term(&mut sum, index.clone(), value.clone());
        }
        Ok(sum)
    }
    fn sub(&self, x: &Expansion, y: &Expansion) -> Result<Expansion, Self::Error> {
        let mut difference = x.clone();
        for (index, value) in y {
            crate::check_cancelled()?;
            add_term(&mut difference, index.clone(), -value);
        }
        Ok(difference)
    }
    fn mul(&self, x: &Expansion, y: &Expansion) -> Result<Expansion, Self::Error> {
        multiply_indices(x, y)
    }
}
