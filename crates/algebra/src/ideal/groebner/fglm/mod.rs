//! Certified modular FGLM with storage charged to the retained quotient vectors.

mod wiedemann;

use std::{
    cmp::{Ordering, Reverse},
    collections::{BTreeMap, BinaryHeap, HashMap},
};

use num_rational::BigRational;
use num_traits::{One, Zero};

use super::check_polynomial_bounds;
use super::lifting::{Residues, prime_batch};
use super::packed::{BasisRow, ScaledRow, check_term_count, record_step};
use super::quotient::{Column, MultiplicationTable, QuotientRing, staircase};
use super::{
    GroebnerBasisError, GroebnerLimits, GroebnerResource, GroebnerStats, MonomialOrder,
    canonical_support, record_basis_growth, resource_error,
};
use crate::Zp64;
use crate::modular::large_prime_fields;
use crate::sparse_zp64::{add_product, residue};
use crate::{Monomial, PackedMonomial, Polynomial, PolynomialError, Symbol};

pub(super) fn convert(
    grevlex_basis: &[Polynomial],
    variables: &[Symbol],
    limits: &GroebnerLimits,
) -> Result<Option<Vec<Polynomial>>, GroebnerBasisError> {
    if grevlex_basis == [Polynomial::one()] {
        return Ok(Some(vec![Polynomial::one()]));
    }
    let reducers = source_rows(grevlex_basis, variables);
    let heads: Vec<_> = reducers.iter().map(|row| row.leading_monomial()).collect();
    let Some(axis_degrees) = finite_axis_degrees(&heads, variables.len()) else {
        return Ok(None);
    };
    // The FGLM border can require a successor of a pure power after a
    // change of order. Use direct Lex reduction at the exponent limit.
    if axis_degrees.contains(&u32::MAX) {
        return Ok(None);
    }
    // Each axis contributes this many independent standard monomials even
    // before counting mixed terms. Reject a quotient that cannot fit the budget.
    let dimension_lower_bound = axis_degrees
        .iter()
        .fold(1_u64, |n, &d| n.saturating_add(u64::from(d - 1)));
    if dimension_lower_bound > u64::try_from(limits.max_reduction_steps).unwrap_or(u64::MAX) {
        return Err(resource_error(
            GroebnerResource::ReductionSteps,
            limits.max_reduction_steps,
        ));
    }

    let directions = directions(variables.len());
    let obstructions = reducers.iter().fold(0u64, |n, row| {
        n.saturating_add(row.leading_coefficient().bits().saturating_sub(1) / 62)
    });
    let attempts =
        (2 * u128::from(limits.max_coefficient_bits)).div_ceil(62) + u128::from(obstructions) + 2;
    let attempts = usize::try_from(attempts).unwrap_or(usize::MAX);
    let fields = large_prime_fields(attempts);
    modular(&reducers, &directions, variables, limits, fields)?
        .map(Some)
        .ok_or_else(|| resource_error(GroebnerResource::PrimeAttempts, attempts))
}

fn directions(arity: usize) -> Vec<PackedMonomial> {
    let mut exponents = vec![0; arity];
    (0..arity)
        .map(|index| {
            exponents[index] = 1;
            let monomial = PackedMonomial::new(&exponents);
            exponents[index] = 0;
            monomial
        })
        .collect()
}

fn source_rows(grevlex_basis: &[Polynomial], variables: &[Symbol]) -> Vec<BasisRow> {
    grevlex_basis
        .iter()
        .map(|p| {
            ScaledRow::from_polynomial(p, variables, MonomialOrder::Grevlex)
                .into_basis()
                .expect("nonzero basis row")
        })
        .collect()
}

fn modular(
    reducers: &[BasisRow],
    directions: &[PackedMonomial],
    variables: &[Symbol],
    limits: &GroebnerLimits,
    mut fields: impl Iterator<Item = Zp64>,
) -> Result<Option<Vec<Polynomial>>, GroebnerBasisError> {
    let ring = QuotientRing::build(reducers, directions, limits)?;
    let mut lift: Option<LexLift> = None;
    let mut width = if ring.dimension() >= 16 { 2 } else { 1 };
    loop {
        symrs_core::check_cancelled()?;
        let batch = prime_batch(&mut fields, width, |field| {
            image(&ring, directions, limits, field)
        });
        if batch.is_empty() {
            return Ok(None);
        }
        for (field, result) in batch {
            let Some(image) = result? else {
                continue;
            };
            if let Some(active) = &mut lift {
                // Mod p the prefix rank can only drop. At the first disagreement,
                // the lexicographically earlier independent monomial is better.
                match image.standard.cmp(&active.standard) {
                    Ordering::Greater => continue,
                    Ordering::Equal => {
                        if active.heads != image.heads {
                            continue;
                        }
                        if let Some(coefficients) =
                            active.candidate(field, &image.coefficients, limits)?
                            && let Some(basis) = active.certify(
                                &ring,
                                directions,
                                variables,
                                limits,
                                &coefficients,
                            )?
                        {
                            return Ok(Some(basis));
                        }
                        active.residues.merge(field, image.coefficients)?;
                        continue;
                    }
                    Ordering::Less => {}
                }
            }
            let residues = Residues::new(field, image.coefficients);
            lift = Some(LexLift {
                standard: image.standard,
                heads: image.heads,
                next_probe: 0,
                probe: 0,
                residues,
            });
        }
        if ring.dimension() >= 16 {
            width = (width * 2).min(8);
        }
    }
}

struct LexLift {
    standard: Vec<PackedMonomial>,
    heads: Vec<PackedMonomial>,
    residues: Residues,
    next_probe: u64,
    probe: usize,
}

impl LexLift {
    fn candidate(
        &mut self,
        field: Zp64,
        values: &[u64],
        limits: &GroebnerLimits,
    ) -> Result<Option<Vec<BigRational>>, symrs_core::Cancelled> {
        let bits = self.residues.bits();
        if bits < self.next_probe {
            return Ok(None);
        }
        // Geometric checkpoints bound the cost of unsuccessful reconstructions.
        // Do not skip the point where every permitted coefficient fits Wang.
        let bound = limits
            .max_coefficient_bits
            .saturating_mul(2)
            .saturating_add(2);
        self.next_probe = bits.saturating_add(bits.div_ceil(5));
        if bits < bound {
            self.next_probe = self.next_probe.min(bound);
        }
        self.residues
            .reconstruct_checked(self.standard.len(), field, values, &mut self.probe)
    }

    fn certify(
        &self,
        ring: &QuotientRing,
        directions: &[PackedMonomial],
        variables: &[Symbol],
        limits: &GroebnerLimits,
        coefficients: &[BigRational],
    ) -> Result<Option<Vec<Polynomial>>, GroebnerBasisError> {
        let dimension = ring.dimension();
        let heads: Vec<_> = self.heads.iter().collect();
        let Some(mut standard) = staircase(&heads, directions, dimension)? else {
            return Ok(None);
        };
        standard.sort_unstable();
        if standard.len() != dimension
            || standard != self.standard
            || !self.heads.is_sorted()
            || self
                .heads
                .iter()
                .enumerate()
                .any(|(i, m)| self.heads[..i].iter().any(|h| m.div_exact(h).is_some()))
        {
            return Ok(None);
        }
        // Each candidate belongs to I iff its exact normal-form vector is zero.
        // Then <heads> ⊆ in_lex(I); both have colength D, hence are equal.
        // Monic heads and strictly smaller standard tails give reducedness.
        let (mut storage, mut stats) = ring.budget();
        record_basis_growth(&mut storage, coefficients.len(), limits, &mut stats)?;
        let mut polynomials = Vec::with_capacity(heads.len());
        for (m, row) in self.heads.iter().zip(coefficients.chunks_exact(dimension)) {
            symrs_core::check_cancelled()?;
            let mut terms = BTreeMap::new();
            for (monomial, c) in standard.iter().zip(row) {
                if !c.is_zero() {
                    if monomial >= m {
                        return Ok(None);
                    }
                    terms.insert(Monomial(monomial.exponents().collect()), c.clone());
                }
            }
            terms.insert(Monomial(m.exponents().collect()), BigRational::one());
            let polynomial = Polynomial {
                variables: variables.to_vec(),
                terms,
            };
            check_polynomial_bounds(&polynomial, limits, &mut stats)?;
            polynomials.push(canonical_support(polynomial));
        }
        let mut relations = polynomials
            .iter()
            .map(|p| ScaledRow::from_polynomial(p, variables, MonomialOrder::Lex));
        if let Some(last) = directions.len().checked_sub(1)
            && self.heads[0].exponent(last) as usize == dimension
        {
            // One D-vector per relation plus the current power, never D².
            record_basis_growth(&mut storage, coefficients.len(), limits, &mut stats)?;
            record_basis_growth(&mut storage, dimension, limits, &mut stats)?;
            let verified = ring.annihilates_shape(relations, limits, &mut stats)?;
            return Ok(verified.then_some(polynomials));
        }

        let mut coordinates = HashMap::new();
        for (index, m) in standard.iter().chain(&self.heads).enumerate() {
            symrs_core::check_cancelled()?;
            let coordinate = if let Some((axis, x)) = directions
                .iter()
                .enumerate()
                .find(|(i, _)| m.exponent(*i) != 0)
            {
                let parent = m.div_exact(x).expect("positive exponent");
                ring.multiply(axis, &coordinates[&parent], limits, &mut stats)?
            } else {
                Column::unit(0)
            };
            let count = coordinate.term_count();
            record_basis_growth(&mut storage, count, limits, &mut stats)?;
            coordinates.insert(m.clone(), coordinate);
            if index < dimension {
                continue;
            }
            let row = relations.next().expect("one relation per head");
            if !Column::annihilates(row, &coordinates, dimension, limits, &mut stats)? {
                return Ok(None);
            }
            coordinates.remove(m);
            storage -= count;
        }
        Ok(Some(polynomials))
    }
}

#[cfg_attr(test, derive(Debug, PartialEq))]
struct LexImage {
    standard: Vec<PackedMonomial>,
    heads: Vec<PackedMonomial>,
    coefficients: Vec<u64>,
}

fn image(
    ring: &QuotientRing,
    directions: &[PackedMonomial],
    limits: &GroebnerLimits,
    field: Zp64,
) -> Result<Option<LexImage>, GroebnerBasisError> {
    symrs_core::check_cancelled()?;
    let Some(table) = ring.image(field)? else {
        return Ok(None);
    };
    let (storage, mut stats) = ring.budget();
    if ring.dimension() >= 32
        && let Some(shape) = wiedemann::shape(&table, directions, limits, storage, &mut stats)?
    {
        return Ok(Some(shape));
    }
    // A non-cyclic last variable or an unlucky projection cannot certify
    // shape position. Keep the requested lex order in the full border walk.
    walk(&table, directions, limits, storage, stats)
}

fn walk(
    table: &MultiplicationTable<'_>,
    directions: &[PackedMonomial],
    limits: &GroebnerLimits,
    mut storage: usize,
    mut stats: GroebnerStats,
) -> Result<Option<LexImage>, GroebnerBasisError> {
    let d = table.dimension();
    let mut echelon = Echelon::new(d, table.field());
    let mut image = LexImage {
        standard: Vec::with_capacity(d),
        heads: Vec::new(),
        coefficients: Vec::new(),
    };
    let mut vectors: Vec<Span> = Vec::with_capacity(d);
    let mut scratch = vec![0u128; d];
    let mut border = BinaryHeap::new();
    border.push(Reverse((
        PackedMonomial::zero(directions.len()),
        None::<(usize, usize)>,
    )));
    while let Some(Reverse((m, predecessor))) = border.pop() {
        symrs_core::check_cancelled()?;
        if image.heads.iter().any(|head| m.div_exact(head).is_some()) {
            continue;
        }
        record_step(&mut stats, limits, false)?;
        let values = match predecessor {
            Some((axis, parent)) => {
                let source = &vectors[parent];
                table.multiply(axis, source.start, &source.values, &mut scratch)
            }
            None => {
                let mut unit = vec![0; d];
                unit[0] = 1;
                unit
            }
        };
        if let Some(relation) =
            echelon.insert(&values, vectors.len(), &mut storage, limits, &mut stats)?
        {
            record_basis_growth(&mut storage, d, limits, &mut stats)?;
            image.heads.push(m);
            image.coefficients.extend(relation);
        } else {
            // Only append a variable no greater in index than the last one.
            // Every minimal border element has this unique standard predecessor.
            let count = predecessor.map_or(directions.len(), |(axis, _)| axis + 1);
            for (axis, x) in directions[..count].iter().enumerate() {
                let next = m.mul(x).ok_or(PolynomialError::ExponentOverflow)?;
                border.push(Reverse((next, Some((axis, vectors.len())))));
            }
            vectors.push(Span::store(values, &mut storage, limits, &mut stats)?);
            image.standard.push(m);
        }
    }
    if vectors.len() != d {
        return Ok(None);
    }
    Ok(Some(image))
}

struct Echelon {
    field: Zp64,
    pivots: Vec<Option<DensePivot>>,
    values: Vec<u128>,
    expression: Vec<u128>,
}

struct DensePivot {
    tail: Span,
    expression: Span,
}

impl Echelon {
    fn new(d: usize, field: Zp64) -> Self {
        Self {
            field,
            pivots: (0..d).map(|_| None).collect(),
            values: vec![0; d],
            expression: vec![0; d],
        }
    }

    fn insert(
        &mut self,
        values: &[u64],
        rank: usize,
        storage: &mut usize,
        limits: &GroebnerLimits,
        stats: &mut GroebnerStats,
    ) -> Result<Option<impl Iterator<Item = u64> + '_>, GroebnerBasisError> {
        let p = self.field.characteristic();
        for (v, &c) in self.values.iter_mut().zip(values) {
            *v = u128::from(c);
        }
        self.expression.fill(0);
        for (i, pivot) in self.pivots.iter_mut().enumerate() {
            symrs_core::check_cancelled()?;
            let factor = residue(self.values[i], p);
            if factor == 0 {
                continue;
            }
            let tail = &mut self.values[i + 1..];
            if let Some(pivot) = pivot {
                record_step(stats, limits, true)?;
                pivot.tail.add_multiple(tail, p - factor, p);
                pivot
                    .expression
                    .add_multiple(&mut self.expression, p - factor, p);
            } else {
                let inverse = self.field.inv(factor).expect("nonzero pivot");
                let normalize = |&slot: &u128| self.field.mul(residue(slot, p), inverse);
                let tail: Vec<_> = tail.iter().map(normalize).collect();
                let mut expression: Vec<_> =
                    self.expression[..rank].iter().map(normalize).collect();
                expression.push(inverse);
                check_term_count(1 + tail.iter().filter(|&&c| c != 0).count(), limits, stats)?;
                check_term_count(
                    expression.iter().filter(|&&c| c != 0).count(),
                    limits,
                    stats,
                )?;
                *pivot = Some(DensePivot {
                    tail: Span::store(tail, storage, limits, stats)?,
                    expression: Span::store(expression, storage, limits, stats)?,
                });
                return Ok(None);
            }
        }
        Ok(Some(self.expression.iter().map(move |&c| residue(c, p))))
    }
}

// Retain the occupied interval of each vector. Unit vectors in sparse
// staircases then cost one slot instead of an entire dense quotient.
struct Span {
    start: usize,
    values: Box<[u64]>,
}

impl Span {
    fn store(
        mut values: Vec<u64>,
        storage: &mut usize,
        limits: &GroebnerLimits,
        stats: &mut GroebnerStats,
    ) -> Result<Self, GroebnerBasisError> {
        let start = values.iter().position(|&x| x != 0).unwrap_or(0);
        let end = values.iter().rposition(|&x| x != 0).map_or(0, |i| i + 1);
        record_basis_growth(storage, end - start, limits, stats)?;
        values.truncate(end);
        values.drain(..start);
        Ok(Self {
            start,
            values: values.into_boxed_slice(),
        })
    }

    fn add_multiple(&self, dest: &mut [u128], factor: u64, p: u64) {
        for (slot, &c) in dest[self.start..].iter_mut().zip(&self.values) {
            add_product(slot, factor, c, p);
        }
    }
}

fn finite_axis_degrees(heads: &[&PackedMonomial], arity: usize) -> Option<Vec<u32>> {
    let mut degrees = vec![None; arity];
    for head in heads {
        let mut support = head
            .exponents()
            .enumerate()
            .filter(|&(_, exponent)| exponent != 0);
        if let Some((axis, degree)) = support.next()
            && support.next().is_none()
        {
            let d = &mut degrees[axis];
            *d = Some(d.map_or(degree, |earlier: u32| earlier.min(degree)));
        }
    }
    degrees.into_iter().collect()
}

#[cfg(test)]
mod tests;
