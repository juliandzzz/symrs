//! Sparse multiplication matrices of the exact grevlex quotient. A column is
//! stored once per border monomial, even when several variables reach it.

use std::collections::HashMap;

use num_bigint::BigInt;
use num_traits::{One, Zero};

use super::packed::{BasisRow, ScaledRow, check_scaled, check_term_count, gcd, record_step};
use super::{
    GroebnerBasisError, GroebnerLimits, GroebnerResource, GroebnerStats, MonomialOrder,
    record_basis_growth, resource_error,
};
use crate::sparse_zp64::{add_product, residue};
use crate::{PackedMonomial, PolynomialError, Zp64};

type Result<T> = std::result::Result<T, GroebnerBasisError>;

pub(super) struct QuotientRing {
    products: Vec<Vec<usize>>,
    columns: Vec<Column>,
    storage: usize,
    stats: GroebnerStats,
}

impl QuotientRing {
    pub(super) fn build(
        reducers: &[BasisRow],
        directions: &[PackedMonomial],
        limits: &GroebnerLimits,
    ) -> Result<Self> {
        let heads: Vec<_> = reducers.iter().map(BasisRow::leading_monomial).collect();
        // One standard coordinate and one product index per variable. The
        // walk charges retained vectors as it discovers their actual spans.
        let stride = directions.len() + 1;
        let storage_bound = limits.max_total_basis_terms / stride;
        let bound = storage_bound.min(limits.max_reduction_steps);
        let standard = staircase(&heads, directions, bound)?.ok_or_else(|| {
            if bound == storage_bound {
                resource_error(GroebnerResource::BasisTerms, limits.max_total_basis_terms)
            } else {
                resource_error(GroebnerResource::ReductionSteps, limits.max_reduction_steps)
            }
        })?;
        let d = standard.len();
        let storage = stride * d;
        let mut indices: HashMap<_, _> = standard.iter().cloned().zip(0..).collect();
        let mut border = Vec::new();
        for variable in directions {
            for m in &standard {
                symrs_core::check_cancelled()?;
                let product = m.mul(variable).ok_or(PolynomialError::ExponentOverflow)?;
                if !indices.contains_key(&product) {
                    border.push(product);
                }
            }
        }
        border.sort_unstable_by(|a, b| MonomialOrder::Grevlex.compare(a, b));
        border.dedup();
        indices.extend(border.iter().cloned().zip(d..));
        let products = directions
            .iter()
            .map(|x| {
                standard
                    .iter()
                    .map(|m| indices[&m.mul(x).expect("checked border")])
                    .collect()
            })
            .collect();
        let mut ring = Self {
            products,
            columns: (0..d).map(Column::unit).collect(),
            storage,
            stats: GroebnerStats::default(),
        };
        let mut stats = GroebnerStats::default();
        for m in &border {
            symrs_core::check_cancelled()?;
            let column = if let Some(row) = reducers.iter().find(|r| r.leading_monomial() == m) {
                // In a reduced basis every tail is already standard.
                let (denominator, mut terms) = row.monic().into_integers();
                terms.pop();
                let entries = terms.into_iter().map(|(m, c)| (indices[&m], -c)).collect();
                Column {
                    denominator,
                    entries,
                }
            } else {
                // A nonminimal border monomial m = x*b has a proper border
                // divisor b. Every x*t in x*NF(b) is grevlex-smaller than m,
                // so its column is already available.
                let (axis, parent) = directions
                    .iter()
                    .enumerate()
                    .find_map(|(axis, x)| {
                        let parent = m.div_exact(x)?;
                        let &index = indices.get(&parent)?;
                        (index >= d).then_some((axis, index))
                    })
                    .expect("nonminimal border has a border predecessor");
                ring.multiply(axis, &ring.columns[parent], limits, &mut stats)?
            };
            record_step(&mut stats, limits, true)?;
            record_basis_growth(
                &mut ring.storage,
                column.term_count().max(1),
                limits,
                &mut stats,
            )?;
            ring.columns.push(column);
        }
        ring.stats = stats;
        Ok(ring)
    }

    pub(super) fn dimension(&self) -> usize {
        self.products.first().map_or(1, Vec::len)
    }

    pub(super) fn budget(&self) -> (usize, GroebnerStats) {
        (self.storage, self.stats.clone())
    }

    pub(super) fn image(&self, field: Zp64) -> Result<Option<MultiplicationTable<'_>>> {
        let mut columns = Vec::with_capacity(self.columns.len());
        for column in &self.columns {
            symrs_core::check_cancelled()?;
            // Each primitive denominator must survive, including those from
            // the monic reducers themselves, which all occur on the border.
            let Some(inv) = field.inv(field.reduce_bigint(&column.denominator)) else {
                return Ok(None);
            };
            let entries = column
                .entries
                .iter()
                .filter_map(|(index, c)| {
                    let value = field.mul(field.reduce_bigint(c), inv);
                    (value != 0).then_some((*index, value))
                })
                .collect();
            columns.push(entries);
        }
        Ok(Some(MultiplicationTable {
            products: &self.products,
            columns,
            field,
        }))
    }

    pub(super) fn multiply(
        &self,
        axis: usize,
        source: &Column,
        limits: &GroebnerLimits,
        stats: &mut GroebnerStats,
    ) -> Result<Column> {
        let terms = source
            .entries
            .iter()
            .map(|(i, c)| (c, &self.columns[self.products[axis][*i]]));
        Column::combine(self.dimension(), &source.denominator, terms, limits, stats)
    }

    // Verify every relation in Q[x]/I in one pass through 1, t, …, t^D.
    // Each non-eliminant starts at its monic head x_i; all remaining terms
    // are pure powers of the last variable t in increasing lex order.
    pub(super) fn annihilates_shape(
        &self,
        relations: impl Iterator<Item = ScaledRow>,
        limits: &GroebnerLimits,
        stats: &mut GroebnerStats,
    ) -> Result<bool> {
        let d = self.dimension();
        let last = self.products.len() - 1;
        let mut residuals = Vec::new();
        for row in relations {
            let (denominator, mut terms) = row.into_integers();
            let (head, _) = terms.last().expect("monic relation");
            let value = if head.exponent(last) == 0 {
                let axis = head
                    .exponents()
                    .position(|e| e != 0)
                    .expect("variable head");
                terms.pop();
                self.columns[self.products[axis][0]].clone()
            } else {
                Column {
                    denominator: BigInt::one(),
                    entries: Vec::new(),
                }
            };
            residuals.push((denominator, terms.into_iter().peekable(), value));
        }
        let mut power = Column::unit(0);
        for k in 0..=d {
            symrs_core::check_cancelled()?;
            for (denominator, terms, value) in &mut residuals {
                if let Some((_, c)) = terms.next_if(|(m, _)| m.exponent(last) as usize == k) {
                    let addends = [(&*denominator, &*value), (&c, &power)];
                    *value = Column::combine(d, denominator, addends.into_iter(), limits, stats)?;
                }
            }
            if k < d {
                power = self.multiply(last, &power, limits, stats)?;
            }
        }
        Ok(residuals
            .into_iter()
            .all(|(_, mut terms, value)| terms.next().is_none() && value.entries.is_empty()))
    }
}

// Enumerate each standard monomial exactly once by appending variables in
// nondecreasing index order. No bounding box of pure powers is materialized.
pub(super) fn staircase(
    heads: &[&PackedMonomial],
    directions: &[PackedMonomial],
    bound: usize,
) -> Result<Option<Vec<PackedMonomial>>> {
    let mut pending = vec![(PackedMonomial::zero(directions.len()), 0)];
    let mut standard = Vec::new();
    while let Some((m, start)) = pending.pop() {
        symrs_core::check_cancelled()?;
        if standard.len() == bound {
            return Ok(None);
        }
        for (axis, x) in directions.iter().enumerate().skip(start) {
            let child = m.mul(x).ok_or(PolynomialError::ExponentOverflow)?;
            if !heads.iter().any(|head| child.div_exact(head).is_some()) {
                if standard.len() + pending.len() + 1 >= bound {
                    return Ok(None);
                }
                pending.push((child, axis));
            }
        }
        standard.push(m);
    }
    Ok(Some(standard))
}

pub(super) struct MultiplicationTable<'a> {
    products: &'a [Vec<usize>],
    columns: Vec<Vec<(usize, u64)>>,
    field: Zp64,
}

impl MultiplicationTable<'_> {
    pub(super) fn field(&self) -> Zp64 {
        self.field
    }

    pub(super) fn dimension(&self) -> usize {
        self.products.first().map_or(1, Vec::len)
    }

    // uᵀT applied directly to shared border columns. Standard products
    // are coordinate lookups; only reductions need a field dot product.
    pub(super) fn transpose_multiply(&self, axis: usize, row: &[u64], output: &mut [u64]) {
        for (&column, slot) in self.products[axis].iter().zip(output) {
            *slot = self.project(row, column);
        }
    }

    pub(super) fn project_variable(&self, row: &[u64], axis: usize) -> u64 {
        self.project(row, self.products[axis][0])
    }

    fn project(&self, row: &[u64], column: usize) -> u64 {
        if column < row.len() {
            return row[column];
        }
        let p = self.field.characteristic();
        let mut sum = 0;
        for &(i, c) in &self.columns[column] {
            add_product(&mut sum, row[i], c, p);
        }
        residue(sum, p)
    }

    pub(super) fn multiply(
        &self,
        axis: usize,
        start: usize,
        source: &[u64],
        scratch: &mut [u128],
    ) -> Vec<u64> {
        let p = self.field.characteristic();
        for (&scalar, &column) in source.iter().zip(&self.products[axis][start..]) {
            if scalar != 0 {
                for &(i, c) in &self.columns[column] {
                    add_product(&mut scratch[i], scalar, c, p);
                }
            }
        }
        scratch
            .iter_mut()
            .map(|v| residue(std::mem::take(v), p))
            .collect()
    }
}

#[derive(Clone)]
pub(super) struct Column {
    denominator: BigInt,
    entries: Vec<(usize, BigInt)>,
}

impl Column {
    pub(super) fn term_count(&self) -> usize {
        self.entries.len()
    }

    pub(super) fn unit(index: usize) -> Self {
        Self {
            denominator: BigInt::one(),
            entries: vec![(index, BigInt::one())],
        }
    }

    pub(super) fn annihilates(
        relation: ScaledRow,
        coordinates: &HashMap<PackedMonomial, Column>,
        dimension: usize,
        limits: &GroebnerLimits,
        stats: &mut GroebnerStats,
    ) -> Result<bool> {
        let (denominator, terms) = relation.into_integers();
        let terms = terms.iter().map(|(m, c)| (c, &coordinates[m]));
        Ok(
            Self::combine(dimension, &denominator, terms, limits, stats)?
                .entries
                .is_empty(),
        )
    }

    // A single common denominator per normal form keeps certification in
    // integer arithmetic, with no rational elimination or high-degree division.
    fn combine<'a>(
        dimension: usize,
        scale: &BigInt,
        terms: impl Iterator<Item = (&'a BigInt, &'a Column)> + Clone,
        limits: &GroebnerLimits,
        stats: &mut GroebnerStats,
    ) -> Result<Self> {
        let mut denominator = BigInt::one();
        for (_, column) in terms.clone() {
            symrs_core::check_cancelled()?;
            let d = &column.denominator;
            if !d.is_one() && d != &denominator {
                if denominator.is_one() || (d % &denominator).is_zero() {
                    denominator.clone_from(d);
                } else if !(&denominator % d).is_zero() {
                    denominator *= d / gcd(&denominator, d);
                }
            }
        }
        let mut values = vec![BigInt::zero(); dimension];
        for (factor, column) in terms {
            record_step(stats, limits, true)?;
            let scalar = if denominator == column.denominator {
                factor.clone()
            } else {
                factor * (&denominator / &column.denominator)
            };
            for (i, c) in &column.entries {
                values[*i] += &scalar * c;
            }
        }
        let mut entries: Vec<_> = values
            .into_iter()
            .enumerate()
            .filter(|(_, c)| !c.is_zero())
            .collect();
        denominator *= scale;
        if !denominator.is_one() {
            let mut common = denominator.clone();
            for (_, c) in &entries {
                common = gcd(&common, c);
                if common.is_one() {
                    break;
                }
            }
            if !common.is_one() {
                denominator /= &common;
                for (_, c) in &mut entries {
                    *c /= &common;
                }
            }
        }
        // Only pay for per-coordinate GCDs if the unreduced upper bound
        // could exceed the coefficient limit. Statistics here are private.
        if denominator.bits() > limits.max_coefficient_bits
            || entries
                .iter()
                .any(|(_, c)| c.bits() > limits.max_coefficient_bits)
        {
            check_scaled(&entries, &denominator, limits, stats)?;
        } else {
            check_term_count(entries.len(), limits, stats)?;
        }
        Ok(Self {
            denominator,
            entries,
        })
    }
}
