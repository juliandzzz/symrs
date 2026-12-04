//! Bounded relation closure and exact sparse straightening.

use std::collections::{BTreeMap, BTreeSet, VecDeque, btree_map::Entry};
use std::num::NonZeroUsize;

use num_rational::BigRational;
use num_traits::One;

use super::budget::{Budget, TensorError};
use super::butler_portugal::ProductCanonicalization;
use super::group::{next_permutation, next_subset};
use super::metric::contract_metrics;
use super::model::{Label, Sign, TensorProduct, TensorTerms, Variance, add_term};

type Row = BTreeMap<RelationMonomial, BigRational>;
pub(super) type Relation = Vec<(TensorProduct, BigRational)>;

/// Lower-order commutator terms precede their sources; IBP prefers balanced derivatives.
#[derive(Clone, Eq, Ord, PartialEq, PartialOrd)]
struct RelationMonomial {
    total_order: usize,
    max_order: usize,
    product: TensorProduct,
}

pub(super) fn canonicalize<'a>(
    terms: impl IntoIterator<Item = (&'a BigRational, &'a TensorProduct)>,
    dimension: Option<NonZeroUsize>,
    budget: &mut Budget,
) -> Result<TensorTerms, TensorError> {
    let mut result = TensorTerms::new();
    let mut canonicalization = ProductCanonicalization::default();
    for (coefficient, product) in terms {
        if let Some((key, factor)) = canonicalization.metric_minimum(product, dimension, budget)? {
            add_term(&mut result, key, coefficient * factor);
        }
    }
    Ok(result)
}

pub(super) fn reduce<'a>(
    terms: impl IntoIterator<Item = (&'a BigRational, &'a TensorProduct)>,
    dimension: Option<NonZeroUsize>,
    budget: &mut Budget,
) -> Result<TensorTerms, TensorError> {
    reduce_with_relations(terms, dimension, budget, |_, _| Ok(Vec::new()))
}

pub(super) fn reduce_with_relations<'a>(
    terms: impl IntoIterator<Item = (&'a BigRational, &'a TensorProduct)>,
    dimension: Option<NonZeroUsize>,
    budget: &mut Budget,
    extra_relations: impl FnMut(&TensorProduct, &mut Budget) -> Result<Vec<Relation>, TensorError>,
) -> Result<TensorTerms, TensorError> {
    let mut closure = RelationClosure::new(dimension);
    let mut input = Row::new();
    for (coefficient, product) in terms {
        closure.collect(&mut input, product, coefficient, budget)?;
    }
    let basis = closure.straighten(budget, extra_relations)?;
    Ok(basis
        .remainder(input, budget)?
        .into_iter()
        .map(|(key, coefficient)| (key.product, coefficient))
        .collect())
}

impl RelationClosure {
    fn new(dimension: Option<NonZeroUsize>) -> Self {
        Self {
            dimension,
            canonicalization: ProductCanonicalization::default(),
            pending: VecDeque::new(),
            enqueued: BTreeSet::new(),
            normal_forms: BTreeMap::new(),
        }
    }

    fn collect(
        &mut self,
        row: &mut Row,
        product: &TensorProduct,
        coefficient: &BigRational,
        budget: &mut Budget,
    ) -> Result<(), TensorError> {
        let Some((raw, sign)) = self.canonicalization.slot_minimum(product, budget)? else {
            return Ok(());
        };
        let normalized = match self.normal_forms.entry(raw.clone()) {
            Entry::Occupied(entry) => entry.get().clone(),
            Entry::Vacant(entry) => {
                let (contracted, scalar) = contract_metrics(&raw, self.dimension);
                let normalized = if contracted == raw {
                    Some((raw.clone(), scalar))
                } else {
                    self.canonicalization
                        .slot_minimum(&contracted, budget)?
                        .map(|(key, orientation)| (key, orientation.apply(scalar)))
                };
                entry.insert(normalized.clone());
                normalized
            }
        };
        self.enqueue(raw);
        if let Some((key, factor)) = normalized {
            self.enqueue(key.clone());
            add_term(
                row,
                RelationMonomial::new(key),
                sign.apply(coefficient * factor),
            );
        }
        Ok(())
    }

    fn enqueue(&mut self, product: TensorProduct) {
        if self.enqueued.insert(product.clone()) {
            self.pending.push_back(product);
        }
    }

    fn straighten(
        mut self,
        budget: &mut Budget,
        mut extra_relations: impl FnMut(
            &TensorProduct,
            &mut Budget,
        ) -> Result<Vec<Relation>, TensorError>,
    ) -> Result<EchelonBasis, TensorError> {
        let mut basis = EchelonBasis::default();
        while let Some(product) = self.pending.pop_front() {
            let labels: Vec<_> = product
                .indices()
                .map(|index| index.label().clone())
                .collect();
            self.bianchi(&product, &labels, &mut basis, budget)?;
            if let Some(dimension) = self.dimension {
                self.schouten(&product, &labels, dimension, &mut basis, budget)?;
            }
            for relation in extra_relations(&product, budget)? {
                budget.relation_steps(relation.len())?;
                let mut row = Row::new();
                for (term, coefficient) in relation {
                    self.collect(&mut row, &term, &coefficient, budget)?;
                }
                basis.insert(row, budget)?;
            }
        }
        Ok(basis)
    }

    fn bianchi(
        &mut self,
        product: &TensorProduct,
        labels: &[Label],
        basis: &mut EchelonBasis,
        budget: &mut Budget,
    ) -> Result<(), TensorError> {
        let mut offset = 0;
        for factor in product.factors() {
            if let Some(prefix) = factor.head().bianchi_offset() {
                let start = offset + prefix;
                let mut cycles = vec![[start + 1, start + 2, start + 3]];
                // The innermost even derivative obeys differential Bianchi;
                // any outer derivatives act on this entire linear identity.
                if let Some(inner) = factor.head().differential_bianchi_slot() {
                    let inner = offset + inner;
                    cycles.push([inner, start, start + 1]);
                    cycles.push([inner, start + 2, start + 3]);
                }
                for [i, j, k] in cycles {
                    let mut row = Row::new();
                    let mut cycled = labels.to_vec();
                    for _ in 0..3 {
                        self.add_relation_term(&mut row, product, &cycled, Sign::Positive, budget)?;
                        cycled.swap(i, j);
                        cycled.swap(j, k);
                    }
                    basis.insert(row, budget)?;
                }
            }
            offset += factor.indices().len();
        }
        Ok(())
    }

    fn schouten(
        &mut self,
        product: &TensorProduct,
        labels: &[Label],
        dimension: NonZeroUsize,
        basis: &mut EchelonBasis,
        budget: &mut Budget,
    ) -> Result<(), TensorError> {
        for variance in [Variance::Covariant, Variance::Contravariant] {
            let slots: Vec<_> = product
                .indices()
                .enumerate()
                .filter_map(|(i, index)| (index.variance() == variance).then_some(i))
                .collect();
            if dimension.get() >= slots.len() {
                continue;
            }
            let mut selected: Vec<_> = (0..=dimension.get()).collect();
            loop {
                let indices: Vec<_> = selected.iter().map(|&i| slots[i]).collect();
                let mut row = Row::new();
                let mut permutation: Vec<_> = (0..indices.len()).collect();
                let mut permuted = labels.to_vec();
                let mut sign = Sign::Positive;
                loop {
                    for (i, &j) in permutation.iter().enumerate() {
                        permuted[indices[i]] = labels[indices[j]].clone();
                    }
                    self.add_relation_term(&mut row, product, &permuted, sign, budget)?;
                    let Some(step_sign) = next_permutation(&mut permutation) else {
                        break;
                    };
                    sign = sign.times(step_sign);
                }
                basis.insert(row, budget)?;
                if !next_subset(&mut selected, slots.len()) {
                    break;
                }
            }
        }
        Ok(())
    }

    fn add_relation_term(
        &mut self,
        row: &mut Row,
        product: &TensorProduct,
        labels: &[Label],
        sign: Sign,
        budget: &mut Budget,
    ) -> Result<(), TensorError> {
        budget.relation_steps(1)?;
        self.collect(
            row,
            &product.relabeled(labels.iter().cloned()),
            &sign.apply(BigRational::one()),
            budget,
        )
    }
}

impl RelationMonomial {
    fn new(product: TensorProduct) -> Self {
        let (total_order, max_order) =
            product
                .factors()
                .iter()
                .fold((0, 0), |(total, max), factor| {
                    let n = factor.derivative_slots().len();
                    (total + n, max.max(n))
                });
        Self {
            total_order,
            max_order,
            product,
        }
    }
}

struct RelationClosure {
    dimension: Option<NonZeroUsize>,
    canonicalization: ProductCanonicalization,
    pending: VecDeque<TensorProduct>,
    enqueued: BTreeSet<TensorProduct>,
    normal_forms: BTreeMap<TensorProduct, Option<(TensorProduct, BigRational)>>,
}

impl EchelonBasis {
    fn insert(&mut self, row: Row, budget: &mut Budget) -> Result<(), TensorError> {
        let mut row = self.remainder(row, budget)?;
        if let Some((pivot, scale)) = row.pop_last() {
            budget.relation_steps(row.len())?;
            for coefficient in row.values_mut() {
                *coefficient /= &scale;
            }
            assert!(self.rows.insert(pivot, row).is_none());
        }
        Ok(())
    }

    fn remainder(&self, mut row: Row, budget: &mut Budget) -> Result<Row, TensorError> {
        let mut remainder = Row::new();
        while let Some((pivot, scale)) = row.pop_last() {
            budget.relation_steps(1)?;
            if let Some(replacement) = self.rows.get(&pivot) {
                budget.relation_steps(replacement.len())?;
                for (product, coefficient) in replacement {
                    add_term(&mut row, product.clone(), -(&scale * coefficient));
                }
            } else {
                remainder.insert(pivot, scale);
            }
        }
        Ok(remainder)
    }
}

#[derive(Default)]
struct EchelonBasis {
    rows: BTreeMap<RelationMonomial, Row>,
}
