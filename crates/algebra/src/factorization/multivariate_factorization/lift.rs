//! Binary EEZ lift in sparse Taylor coordinates, followed by signed CRT.

use std::collections::BTreeMap;

use num_bigint::BigInt;
use num_traits::{One, Zero};

use super::{
    Failure, LiftBudget, MultivariateFactorizationResource as Resource,
    MultivariateFactorizationResourceLimit,
};
use crate::factorization::{FactorizationLimits, FactorizationResource};
use crate::modular::ff_kernel as field;
use crate::modular::{CrtPrimeStep, PrimePool, Zp64, large_prime_fields};
use crate::polynomial::{CompactPoly, PackedMonomial, SmallInt};

impl From<field::KernelError> for Failure {
    fn from(error: field::KernelError) -> Self {
        use crate::factorization::InternalFailure;
        match InternalFailure::from(error) {
            InternalFailure::Cancelled(reason) => reason.into(),
            InternalFailure::Invariant(reason) => Self::invariant(reason),
            InternalFailure::Resource(failure) => {
                Self::Exhausted(MultivariateFactorizationResourceLimit {
                    resource: Resource::Univariate(failure.resource),
                    limit: failure.limit,
                })
            }
        }
    }
}

pub(super) struct Problem<'a> {
    pub input: &'a CompactPoly,
    pub main: usize,
    pub point: &'a [i64],
    pub images: [&'a CompactPoly; 2],
    pub leading: [&'a CompactPoly; 2],
    pub scaled: bool,
}

impl Problem<'_> {
    pub(super) fn reconstruct(
        &self,
        limits: FactorizationLimits,
        pool: Option<&PrimePool>,
        work: &mut LiftBudget,
    ) -> Result<Option<CompactPoly>, Failure> {
        let mut degrees = vec![0; self.input.variables().len()];
        let mut bits = 0;
        for (m, c) in self.input.terms() {
            for (bound, power) in degrees.iter_mut().zip(m.exponents()) {
                *bound = (*bound).max(power);
            }
            bits = bits.max(c.bits());
        }
        // M(G * lc(Q)) <= M(G) M(Q) = M(F) <= ||F||_1 for F = GQ.
        // The same holds for G scaled by the integer content of lc(Q).
        // Multivariate Mignotte bounds each coefficient by 2^sum(d_i) M(F).
        // Shift back *before* CRT so the bound is independent of the point.
        let term_bits = usize::BITS - (self.input.term_count() - 1).leading_zeros();
        let twice_bound =
            degrees.iter().copied().map(u64::from).sum::<u64>() + bits + u64::from(term_bits) + 1;

        let count = limits.max_prime_candidates;
        let primes: Box<dyn Iterator<Item = Zp64> + '_> = match pool {
            Some(pool) => Box::new(pool.fields().take(count)),
            None => Box::new(large_prime_fields(count)),
        };
        let mut modulus = BigInt::one();
        let mut coefficients = BTreeMap::<PackedMonomial, BigInt>::new();
        for field in primes {
            symrs_core::check_cancelled()?;
            let mut ring = TaylorRing {
                field,
                main: self.main,
                degrees: &degrees,
                degree: total_degree(self.input),
                work,
            };
            let mut residue = match ring.lift(self)? {
                Lift::BadPrime => continue,
                Lift::Impossible => return Ok(None),
                Lift::Candidate(result) => result,
            };
            let step = CrtPrimeStep::new(&modulus, field)
                .ok_or_else(|| Failure::invariant("noncoprime CRT fields"))?;
            let next = step.combined_modulus();
            if next.bits() > limits.max_lift_modulus_bits {
                return Err(Failure::Exhausted(MultivariateFactorizationResourceLimit {
                    resource: Resource::Univariate(FactorizationResource::LiftModulusBits),
                    limit: limits.max_lift_modulus_bits,
                }));
            }
            let cells = coefficients.len().saturating_add(residue.len());
            let limbs = usize::try_from(next.bits().div_ceil(64)).unwrap_or(usize::MAX);
            work.charge(cells.saturating_mul(limbs))?;
            // A coefficient can vanish at any prime, including the first.
            for (m, c) in &mut coefficients {
                *c = step.merge(c, residue.remove(m).unwrap_or_default());
            }
            for (m, c) in residue {
                coefficients.insert(m, step.merge(&BigInt::zero(), c));
            }
            modulus = next;
            if modulus.bits() > twice_bound {
                let half = &modulus >> 1;
                let terms = coefficients
                    .into_iter()
                    .rev()
                    .filter(|(_, c)| !c.is_zero())
                    .map(|(m, c)| {
                        let signed = if c > half { c - &modulus } else { c };
                        (m, SmallInt::from(signed))
                    })
                    .collect();
                return CompactPoly::from_sorted_terms(self.input.variables().to_vec(), terms)
                    .map(Some)
                    .ok_or_else(|| Failure::invariant("invalid CRT factor"));
            }
        }
        Err(Failure::limit(
            Resource::Univariate(FactorizationResource::PrimeCandidates),
            count,
        ))
    }
}

fn total_degree(input: &CompactPoly) -> u64 {
    input
        .terms()
        .map(|(m, _)| m.total_degree())
        .max()
        .unwrap_or_default()
}

enum Lift {
    BadPrime,
    Impossible,
    Candidate(BTreeMap<PackedMonomial, u64>),
}

enum Product {
    Add,
    Subtract,
    Correction,
}

// Sparse in the secondary variables; each row is dense in the main variable.
// Lex order introduces the last secondary variable first, then the previous
// axis one Taylor power at a time. Multiplication by a nonconstant secondary
// monomial only affects later rows, including within a single Taylor power.
type Rows = BTreeMap<PackedMonomial, Vec<u64>>;

struct TaylorRing<'a> {
    field: Zp64,
    main: usize,
    degrees: &'a [u32],
    degree: u64,
    work: &'a mut LiftBudget,
}

impl TaylorRing<'_> {
    fn lift(&mut self, problem: &Problem<'_>) -> Result<Lift, Failure> {
        let field = self.field;
        let point: Vec<_> = problem
            .point
            .iter()
            .map(|&v| SmallInt::from(v).reduce_zp64(field))
            .collect();
        let mut a = self.expand(problem.leading[0], &point)?;
        let mut b = self.expand(problem.leading[1], &point)?;
        let zero = PackedMonomial::zero(point.len());
        let (Some(left), Some(right)) = (
            self.base(problem.images[0], a.get(&zero)),
            self.base(problem.images[1], b.get(&zero)),
        ) else {
            return Ok(Lift::BadPrime);
        };
        self.work.charge(left.len().saturating_mul(right.len()))?;
        let (Some(inverse_right), Some(inverse_left)) = (
            field::inverse_mod(field, &right, &left)?,
            field::inverse_mod(field, &left, &right)?,
        ) else {
            return Ok(Lift::BadPrime);
        };
        let mut residual = self.expand(problem.input, &point)?;
        let mut degree_limit = self.degree;
        if problem.scaled {
            let input = std::mem::take(&mut residual);
            for (m, row) in &a {
                self.accumulate(&mut residual, m, row, &input, Product::Add)?;
            }
            degree_limit += total_degree(problem.leading[0]);
        }
        let mut height_a = total_degree(problem.leading[0]) + (left.len() - 1) as u64;
        let mut height_b = total_degree(problem.leading[1]) + (right.len() - 1) as u64;
        if height_a + height_b > degree_limit {
            return Ok(Lift::Impossible);
        }
        self.seed(&mut a, &zero, &left)?;
        self.seed(&mut b, &zero, &right)?;
        for (m, row) in &a {
            self.accumulate(&mut residual, m, row, &b, Product::Subtract)?;
        }
        while let Some((m, mut error)) = residual.pop_first() {
            field::trim(&mut error);
            if error.is_empty() {
                continue;
            }
            if m.total_degree() == 0 || error.len() >= left.len() + right.len() - 1 {
                return Err(Failure::invariant("invalid Taylor residual degree"));
            }
            // Solve dA*B0 + dB*A0 = error with deg dA < deg A0 and
            // deg dB < deg B0. Both inverses are reused at every level.
            self.work
                .charge(error.len().saturating_mul(left.len() + right.len()))?;
            let da = field::multiply_mod(field, &error, &inverse_right, &left)?;
            let db = field::multiply_mod(field, &error, &inverse_left, &right)?;
            if !da.is_empty() {
                height_a = height_a.max(m.total_degree() + (da.len() - 1) as u64);
            }
            if !db.is_empty() {
                height_b = height_b.max(m.total_degree() + (db.len() - 1) as u64);
            }
            if height_a + height_b > degree_limit {
                return Ok(Lift::Impossible);
            }
            self.correct(&mut residual, &m, &da, &mut a, &b)?;
            self.correct(&mut residual, &m, &db, &mut b, &a)?;
        }
        let back: Vec<_> = point.into_iter().map(|v| field.neg(v)).collect();
        let rows = self.translate(a, &back)?;
        let mut terms = BTreeMap::new();
        for (m, row) in rows {
            let mut exponents: Vec<_> = m.exponents().collect();
            for (k, c) in row.into_iter().enumerate().filter(|&(_, c)| c != 0) {
                exponents[self.main] = k as u32;
                terms.insert(PackedMonomial::new(&exponents), c);
            }
        }
        Ok(Lift::Candidate(terms))
    }

    fn base(&self, atom: &CompactPoly, leading: Option<&Vec<u64>>) -> Option<Vec<u64>> {
        let &lc = leading?.first()?;
        if lc == 0 {
            return None;
        }
        let mut row = vec![0; atom.terms().next()?.0.exponent(0) as usize + 1];
        for (m, c) in atom.terms() {
            row[m.exponent(0) as usize] = c.reduce_zp64(self.field);
        }
        let scale = self.field.div(lc, *row.last()?)?;
        for c in &mut row {
            *c = self.field.mul(*c, scale);
        }
        Some(row)
    }

    fn seed(
        &mut self,
        leading: &mut Rows,
        zero: &PackedMonomial,
        base: &[u64],
    ) -> Result<(), Failure> {
        self.work.charge(leading.len().saturating_mul(base.len()))?;
        for row in leading.values_mut() {
            let value = row[0];
            row[0] = 0;
            row.resize(base.len(), 0);
            row[base.len() - 1] = value;
        }
        leading.insert(zero.clone(), base.to_vec());
        Ok(())
    }

    fn correct(
        &mut self,
        residual: &mut Rows,
        m: &PackedMonomial,
        correction: &[u64],
        factor: &mut Rows,
        other: &Rows,
    ) -> Result<(), Failure> {
        if correction.is_empty() {
            return Ok(());
        }
        // The constant contribution has just been solved. Updating one
        // factor before the other includes the cross term exactly once.
        self.accumulate(residual, m, correction, other, Product::Correction)?;
        let row = factor.entry(m.clone()).or_default();
        if row.len() < correction.len() {
            row.resize(correction.len(), 0);
        }
        for (c, &delta) in row.iter_mut().zip(correction) {
            *c = self.field.add(*c, delta);
        }
        Ok(())
    }

    fn accumulate(
        &mut self,
        output: &mut Rows,
        m: &PackedMonomial,
        row: &[u64],
        other: &Rows,
        mode: Product,
    ) -> Result<(), Failure> {
        // Even in the scaled case G*lc(F/G) has total and componentwise
        // degrees bounded by F. Higher Taylor rows cannot affect a lower one.
        self.work.charge(other.len())?;
        let degree = m.total_degree();
        for (n, rhs) in other {
            let other_degree = n.total_degree();
            if (matches!(mode, Product::Correction) && other_degree == 0)
                || degree + other_degree > self.degree
            {
                continue;
            }
            let key = m
                .mul(n)
                .ok_or_else(|| Failure::invariant("Taylor exponent overflow"))?;
            if key.exponents().zip(self.degrees).any(|(v, &d)| v > d) {
                continue;
            }
            self.work.charge(row.len().saturating_mul(rhs.len()))?;
            let width = row.len() + rhs.len() - 1;
            let dest = output.entry(key).or_default();
            if dest.len() < width {
                dest.resize(width, 0);
            }
            // Fuse the convolution into the pending row. Creating a dense
            // temporary for each pair dominates small main-variable degrees.
            for (i, &v) in row.iter().enumerate().filter(|&(_, &v)| v != 0) {
                let scale = if matches!(mode, Product::Add) {
                    v
                } else {
                    self.field.neg(v)
                };
                for (slot, &coefficient) in dest[i..].iter_mut().zip(rhs) {
                    *slot = self.field.add(*slot, self.field.mul(scale, coefficient));
                }
            }
        }
        Ok(())
    }

    fn expand(&mut self, input: &CompactPoly, point: &[u64]) -> Result<Rows, Failure> {
        let mut rows = Rows::new();
        for (m, c) in input.terms() {
            let mut powers: Vec<_> = m.exponents().collect();
            let k = powers[self.main] as usize;
            powers[self.main] = 0;
            self.work.charge(k + 1)?;
            let row = rows.entry(PackedMonomial::new(&powers)).or_default();
            if row.len() <= k {
                row.resize(k + 1, 0);
            }
            row[k] = c.reduce_zp64(self.field);
        }
        self.translate(rows, point)
    }

    fn translate(&mut self, mut rows: Rows, point: &[u64]) -> Result<Rows, Failure> {
        for (axis, &offset) in point.iter().enumerate() {
            if offset == 0 {
                continue;
            }
            let d = rows
                .keys()
                .map(|m| m.exponent(axis))
                .max()
                .unwrap_or_default() as usize;
            if d == 0 {
                continue;
            }
            self.work.charge(d.saturating_mul(d))?;
            // Pascal recurrence also works for primes <= d.
            let mut powers = vec![vec![1]];
            for k in 1..=d {
                let mut next = vec![0; k + 1];
                for (i, &v) in powers[k - 1].iter().enumerate() {
                    next[i] = self.field.add(next[i], self.field.mul(v, offset));
                    next[i + 1] = v;
                }
                powers.push(next);
            }
            let mut shifted = Rows::new();
            for (m, row) in rows {
                let mut exponents: Vec<_> = m.exponents().collect();
                let expansion = &powers[exponents[axis] as usize];
                self.work
                    .charge(expansion.len().saturating_mul(row.len()))?;
                for (i, &scale) in expansion.iter().enumerate() {
                    if scale == 0 {
                        continue;
                    }
                    exponents[axis] = i as u32;
                    let dest = shifted.entry(PackedMonomial::new(&exponents)).or_default();
                    if dest.len() < row.len() {
                        dest.resize(row.len(), 0);
                    }
                    for (c, &v) in dest.iter_mut().zip(&row) {
                        *c = self.field.add(*c, self.field.mul(scale, v));
                    }
                }
            }
            rows = shifted;
        }
        rows.retain(|_, row| {
            field::trim(row);
            !row.is_empty()
        });
        Ok(rows)
    }
}
