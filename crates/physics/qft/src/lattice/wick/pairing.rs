//! Expansion of one product: scoped indices, flavor conservation, and permutation parity.

use std::{collections::BTreeMap, sync::Arc};
use symrs_core::Expr;

use super::{
    IndexSpace, PropagatorFlavor, Side, Vertex, WickError, WickIndex, WickMonomial, WickTensor,
    canonical::{Network, canonicalize},
    check_term_size, factorial_product,
    network::{Endpoint, Factor},
};

pub(super) struct Expansion {
    pub(super) terms: BTreeMap<(Network, bool), Vec<Expr>>,
    pub(super) pairings: usize,
    pub(super) canonical_remaining: usize,
    pub(super) max: usize,
    pub(super) isospin: bool,
}

impl Expansion {
    pub(super) fn contract(
        &mut self,
        lhs: &WickMonomial,
        rhs: Option<&WickMonomial>,
    ) -> Result<(), WickError> {
        check_term_size(
            lhs.fields().len() + rhs.map_or(0, |m| m.fields().len()),
            lhs.tensors().len() + rhs.map_or(0, |m| m.tensors().len()),
        )?;
        let coefficient = rhs.map_or_else(
            || lhs.coefficient().clone(),
            |m| Expr::mul([lhs.coefficient().clone(), m.coefficient().clone()]),
        );
        if coefficient.is_zero() {
            return Ok(());
        }
        let mut word = Word::default();
        if !word.append(lhs, Side::Sink) || rhs.is_some_and(|rhs| !word.append(rhs, Side::Source)) {
            return Ok(());
        }
        let Some(counts) = flavor_counts(&word.quarks, &word.antiquarks) else {
            return Ok(());
        };
        let count = factorial_product(counts.into_values(), self.max - self.pairings)
            .ok_or(WickError::PairingLimit(self.max))?;
        self.pairings += count;
        let n = word.quarks.len();
        // Move quarks to the front, then compare q₁…qₙ q̄₁…q̄ₙ to adjacent pairs.
        let odd = word.odd ^ (n / 2 % 2 != 0);
        let signed = if odd { -coefficient } else { coefficient };
        let (positive, negative) = (signed.clone(), -signed);
        let summed = !word.dummies.is_empty();
        let mut available = (0..n).collect::<Vec<_>>();
        pair(
            &word.quarks,
            &word.antiquarks,
            &mut available,
            false,
            self.isospin,
            &mut word.factors,
            &mut |factors, odd| {
                if let Some((key, sign)) =
                    canonicalize(factors, word.dummies.len(), &mut self.canonical_remaining)?
                {
                    let weight = if odd ^ (sign < 0) {
                        &negative
                    } else {
                        &positive
                    };
                    self.terms
                        .entry((key, summed))
                        .or_default()
                        .push(weight.clone());
                }
                Ok(())
            },
        )
    }
}

#[derive(Default)]
struct Word {
    quarks: Vec<TaggedEndpoint>,
    antiquarks: Vec<TaggedEndpoint>,
    factors: Network,
    dummies: BTreeMap<(Side, IndexSpace, Arc<str>), usize>,
    odd: bool,
}

impl Word {
    fn append(&mut self, monomial: &WickMonomial, side: Side) -> bool {
        for field in monomial.fields() {
            let vertex = Vertex {
                side,
                label: field.vertex().clone(),
            };
            let endpoint = Endpoint::from_field(field, vertex, |space, index| {
                bind(&mut self.dummies, side, space, index)
            });
            let tagged = (field.flavor().clone(), endpoint);
            if field.barred() {
                self.antiquarks.push(tagged);
            } else {
                self.odd ^= !self.antiquarks.len().is_multiple_of(2);
                self.quarks.push(tagged);
            }
        }
        for tensor in monomial.tensors() {
            match tensor {
                WickTensor::Delta(_, [WickIndex::Fixed(a), WickIndex::Fixed(b)]) => {
                    if a != b {
                        return false;
                    }
                }
                WickTensor::Epsilon([a, b, c]) if a == b || a == c || b == c => return false,
                _ if tensor.component_is_scalar() => {
                    let mut factor = Factor::Tensor(tensor.clone());
                    self.odd ^= factor.canonical_slots() < 0;
                }
                _ => self.factors.push(Factor::Tensor(
                    tensor.map(|space, index| bind(&mut self.dummies, side, space, index)),
                )),
            }
        }
        true
    }
}

fn bind(
    dummies: &mut BTreeMap<(Side, IndexSpace, Arc<str>), usize>,
    side: Side,
    space: IndexSpace,
    index: &WickIndex,
) -> WickIndex<usize> {
    match index {
        WickIndex::Fixed(n) => WickIndex::Fixed(*n),
        WickIndex::Free(name) => WickIndex::Free(name.clone()),
        WickIndex::Dummy(name) => {
            let next = dummies.len();
            WickIndex::Dummy(*dummies.entry((side, space, name.clone())).or_insert(next))
        }
    }
}

type TaggedEndpoint = (Arc<str>, Endpoint<WickIndex<usize>>);

fn flavor_counts(
    quarks: &[TaggedEndpoint],
    antiquarks: &[TaggedEndpoint],
) -> Option<BTreeMap<Arc<str>, usize>> {
    fn counts(fields: &[TaggedEndpoint]) -> BTreeMap<Arc<str>, usize> {
        let mut by_flavor = BTreeMap::new();
        for (f, _) in fields {
            *by_flavor.entry(f.clone()).or_default() += 1;
        }
        by_flavor
    }
    let quarks = counts(quarks);
    (quarks == counts(antiquarks)).then_some(quarks)
}

fn pair(
    quarks: &[TaggedEndpoint],
    antiquarks: &[TaggedEndpoint],
    available: &mut Vec<usize>,
    odd: bool,
    isospin: bool,
    factors: &mut Network,
    visit: &mut impl FnMut(&Network, bool) -> Result<(), WickError>,
) -> Result<(), WickError> {
    let Some(((flavor, q), rest)) = quarks.split_first() else {
        return visit(factors, odd);
    };
    for i in 0..available.len() {
        let (other, bar) = &antiquarks[available[i]];
        if flavor != other {
            continue;
        }
        let j = available.remove(i);
        let propagator_flavor = if isospin && matches!(flavor.as_ref(), "u" | "d") {
            PropagatorFlavor::Light
        } else {
            PropagatorFlavor::Exact(flavor.clone())
        };
        factors.push(Factor::Propagator(
            propagator_flavor,
            q.clone(),
            bar.clone(),
        ));
        pair(
            rest,
            antiquarks,
            available,
            odd ^ (i % 2 != 0),
            isospin,
            factors,
            visit,
        )?;
        factors.pop();
        available.insert(i, j);
    }
    Ok(())
}
