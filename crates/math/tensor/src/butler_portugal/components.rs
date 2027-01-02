//! Factor the slot action into connected contractions and graded component exchanges.

use std::collections::BTreeMap;

use crate::TensorError;
use crate::model::{Grading, Sign, TensorProduct};

/// Retain the original order within components. The sign records odd factors
/// crossing as the interleaved components are gathered into contiguous blocks.
pub(super) fn split(
    product: &TensorProduct,
) -> Result<Option<(Vec<TensorProduct>, Sign)>, TensorError> {
    if product.factors().len() < 2 {
        return Ok(None);
    }
    let mut parent: Vec<_> = (0..product.factors().len()).collect();
    let mut first = BTreeMap::new();
    for (i, factor) in product.factors().iter().enumerate() {
        symrs::check_cancelled()?;
        for index in factor.indices() {
            if let Some(j) = first.insert(index.label(), i) {
                let a = root(&mut parent, i);
                let b = root(&mut parent, j);
                parent[a.max(b)] = a.min(b);
            }
        }
    }
    if !parent.iter().enumerate().skip(1).any(|(i, &p)| i == p) {
        return Ok(None);
    }
    let mut blocks = BTreeMap::<_, Vec<_>>::new();
    let mut odd = Vec::new();
    let mut sign = Sign::Positive;
    for (i, factor) in product.factors().iter().enumerate() {
        symrs::check_cancelled()?;
        let block = root(&mut parent, i);
        if factor.head().grading() == Grading::Fermionic {
            if odd.iter().filter(|&&other| other > block).count() % 2 == 1 {
                sign = sign.times(Sign::Negative);
            }
            odd.push(block);
        }
        blocks.entry(block).or_default().push(factor.clone());
    }
    Ok(Some((
        blocks
            .into_values()
            .map(TensorProduct::from_valid_factors)
            .collect(),
        sign,
    )))
}

fn root(parent: &mut [usize], mut i: usize) -> usize {
    while parent[i] != i {
        parent[i] = parent[parent[i]];
        i = parent[i];
    }
    i
}

pub(super) fn join(
    mut blocks: Vec<TensorProduct>,
    mut sign: Sign,
) -> Result<Option<(TensorProduct, Sign)>, TensorError> {
    // Equal odd components admit an odd automorphism even when each has
    // internal contractions and none of their individual heads coincide in place.
    let mut odd = Vec::new();
    for block in &blocks {
        symrs::check_cancelled()?;
        let parity = block
            .factors()
            .iter()
            .fold(Grading::Bosonic, |g, f| g.combine(f.head().grading()));
        if parity == Grading::Fermionic {
            if odd.contains(&block) {
                return Ok(None);
            }
            if odd.iter().filter(|&&other| other > block).count() % 2 == 1 {
                sign = sign.times(Sign::Negative);
            }
            odd.push(block);
        }
    }
    blocks.sort_unstable();
    let mut next = 0;
    let factors = blocks
        .iter()
        .flat_map(|block| block.freshened_factors(&mut next))
        .collect();
    let mut product = TensorProduct::from_valid_factors(factors);
    sign = sign.times(product.sort_heads()?);
    Ok(Some((product, sign)))
}
