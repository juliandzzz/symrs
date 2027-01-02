//! Sparse Macaulay reduction over Q(t). Rows are torus characters modulo
//! the diagonal vector: X^(a + k*1) = t^k X^a. Only the reconstruction
//! of a candidate dependence needs rational functions.

use std::collections::HashMap;

use num_rational::BigRational;
use symrs_algebra::{
    ModularSolveLimits, PackedMonomial, SmallInt, SparseMatrixError, SparseMatrixLimits,
    SparseMatrixZp64, SparseRationalFunctionMatrix, UniPolynomial, Zp64, large_primes,
    solve_sparse_rational_modular_with_limits,
};

use super::{HolonomicError, HolonomicLimits, Rat, Symbol, clear_denominators};

#[derive(Default)]
pub(super) struct Macaulay {
    rows: HashMap<PackedMonomial, usize>,
    columns: Vec<Vec<Entry>>,
    entries: usize,
}

struct Entry {
    row: usize,
    degree: usize,
    coefficient: SmallInt,
}

impl Macaulay {
    pub(super) fn entries(&self) -> usize {
        self.entries
    }

    pub(super) fn push(
        &mut self,
        terms: impl Iterator<Item = Result<(PackedMonomial, SmallInt), HolonomicError>>,
        limits: HolonomicLimits,
    ) -> Result<(), HolonomicError> {
        let mut column = Vec::new();
        for term in terms {
            crate::check_cancelled()?;
            let (monomial, coefficient) = term?;
            if coefficient.is_zero() {
                continue;
            }
            self.entries = self
                .entries
                .checked_add(1)
                .ok_or(HolonomicError::SizeOverflow)?;
            limits.check_matrix(self.entries, 1)?;
            let (character, degree) = split(monomial);
            limits.check_degree(degree)?;
            let next = self.rows.len();
            let row = *self.rows.entry(character).or_insert(next);
            column.push(Entry {
                row,
                degree,
                coefficient,
            });
        }
        self.columns.push(column);
        Ok(())
    }

    /// The exact-form columns precede the scaled derivatives in increasing
    /// order. The first free derivative gives the lowest-order dependence
    /// in this pole space. A modular profile is a proposal, never a proof.
    pub(super) fn relation(
        &self,
        derivatives: usize,
        parameter: &Symbol,
        limits: HolonomicLimits,
    ) -> Result<Option<Vec<UniPolynomial>>, HolonomicError> {
        let first = self.columns.len() - derivatives;
        // Rank can drop at a bad prime or specialization. Prefer the larger
        // rank, breaking ties by the earliest leading columns.
        let pivots = large_primes(2)
            .filter_map(Zp64::new)
            .map(|field| self.pivots(field))
            .collect::<Result<Vec<_>, _>>()?
            .into_iter()
            .max_by(|a, b| a.len().cmp(&b.len()).then_with(|| b.cmp(a)))
            .expect("nonempty prime stream");
        let exact_rank = pivots.partition_point(|&j| j < first);
        for (rank, target) in (exact_rank..).zip(first..self.columns.len()) {
            crate::check_cancelled()?;
            if pivots.get(rank) != Some(&target) {
                return self.reconstruct(&pivots[..rank], target, parameter, limits);
            }
        }
        Ok(None)
    }

    fn pivots(&self, field: Zp64) -> Result<Vec<usize>, HolonomicError> {
        crate::check_cancelled()?;
        let point = field.characteristic().rotate_left(17) % field.characteristic();
        let entries = self.columns.iter().enumerate().flat_map(|(j, column)| {
            column.iter().map(move |entry| {
                let power = field.pow(point, entry.degree as u64);
                (
                    entry.row,
                    j,
                    field.mul(entry.coefficient.reduce_zp64(field), power),
                )
            })
        });
        let reduced = SparseMatrixZp64::try_from_triplets(
            field,
            self.rows.len(),
            self.columns.len(),
            entries,
        )?
        .ok_or(HolonomicError::SizeOverflow)?
        .try_rref()?;
        let mut pivots = Vec::new();
        for j in 0..self.columns.len() {
            crate::check_cancelled()?;
            if reduced.get(pivots.len(), j).is_some_and(|x| x != 0) {
                pivots.push(j);
            }
        }
        Ok(pivots)
    }

    fn reconstruct(
        &self,
        pivots: &[usize],
        target: usize,
        parameter: &Symbol,
        limits: HolonomicLimits,
    ) -> Result<Option<Vec<UniPolynomial>>, HolonomicError> {
        crate::check_cancelled()?;
        let scalar = |entry: &Entry| {
            let coefficient = BigRational::from_integer(entry.coefficient.to_bigint());
            Rat::from_polynomial(
                UniPolynomial::monomial(entry.degree, coefficient).to_polynomial(parameter),
            )
        };
        let mut rhs = vec![Rat::zero(); self.rows.len()];
        for entry in &self.columns[target] {
            crate::check_cancelled()?;
            rhs[entry.row] = rhs[entry.row].sub(&scalar(entry))?;
        }
        let entries = pivots.iter().enumerate().flat_map(|(j, &index)| {
            self.columns[index]
                .iter()
                .map(move |e| (e.row, j, scalar(e)))
        });
        // The stream is already charged to the caller’s Macaulay budget.
        // The constructor polls cancellation as it consumes each triplet.
        let matrix = SparseRationalFunctionMatrix::from_triplets_with_limits(
            self.rows.len(),
            pivots.len(),
            entries,
            SparseMatrixLimits::unbounded(),
        )
        .map_err(|error| match error {
            SparseMatrixError::Cancelled(e) => HolonomicError::Cancelled(e),
            other => other.into(),
        })?;
        let budget = ModularSolveLimits::new(
            usize::try_from(limits.coefficient_bits().div_ceil(30) + 1).unwrap_or(usize::MAX),
            u32::try_from(limits.degree().saturating_mul(2)).unwrap_or(u32::MAX),
        )
        .with_max_verification_terms(usize::MAX);
        crate::check_cancelled_now()?;
        let solution = solve_sparse_rational_modular_with_limits(&matrix, &rhs, budget);
        // The modular solver uses None for both cancellation and a bad image.
        crate::check_cancelled_now()?;
        let Some(mut solution) = solution else {
            return Ok(None);
        };
        solution.push(Rat::one());
        let lifted = clear_denominators(&solution, parameter, limits)?;
        let mut relation = vec![UniPolynomial::zero(); target + 1];
        for (column, value) in pivots.iter().copied().chain([target]).zip(lifted) {
            limits.check_polynomial(&value)?;
            relation[column] = value;
        }
        Ok(Some(relation))
    }
}

pub(super) fn split(monomial: PackedMonomial) -> (PackedMonomial, usize) {
    let degree = monomial.exponents().min().expect("nonempty variable list");
    if degree == 0 {
        return (monomial, 0);
    }
    let exponents: Vec<_> = monomial.exponents().map(|e| e - degree).collect();
    (PackedMonomial::new(&exponents), degree as usize)
}
