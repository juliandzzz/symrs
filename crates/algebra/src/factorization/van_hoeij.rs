//! Certified van Hoeij recombination of monic square-free Hensel factors.
//! A true factor has a short 0–1 incidence vector in every trace lattice.
//! Equal columns in its surviving row span therefore cannot be separated
//! by any rational factor. Exact division detects any remaining over-splits.

use std::ops::Range;

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Signed, Zero};
use symrs_core::check_cancelled;

use super::{
    FactorizationLimits, FactorizationResource, IntegerPolynomial, InternalFailure, Work,
    WorkFailure, as_u64, dense, hensel, mignotte_bound, trial_factor,
};
use crate::Zp64;
use crate::lattice::{ExactReductionError, LllRows};
use crate::modular::ff_kernel::FieldPolynomial;

pub(super) fn recombine(
    polynomial: &[BigInt],
    modular_factors: &[FieldPolynomial],
    field: Zp64,
    limits: FactorizationLimits,
    work: &mut Work,
) -> Result<Vec<IntegerPolynomial>, InternalFailure> {
    check_cancelled()?;
    let degree = polynomial.len() - 1;
    // For f = gh, ||g′h||₁ ≤ n ||g||₁ ||h||₁ ≤ n 2ⁿ M(g)M(h) ≤ n 2ⁿ ||f||₁
    // by multiplicativity of Mahler measure. Keep only the high bits above that bound.
    let bound = mignotte_bound(polynomial)? * degree;
    // Start narrow enough for a well-conditioned floating prefix. Precision
    // is not capped: a failed certificate below doubles the high-bit count.
    let mut scale = BigInt::one() << 12usize;
    let mut previous_groups = None;
    loop {
        check_cancelled()?;
        let mut lattice = TraceLattice::new(modular_factors.len())?;
        let max_degree =
            crate::MAX_DENSE_WORKSPACE_BYTES / size_of::<BigInt>() / modular_factors.len();
        if degree > max_degree {
            return Err(WorkFailure {
                resource: FactorizationResource::Degree,
                limit: as_u64(max_degree),
            }
            .into());
        }
        let scaled_bound = &bound * &scale;
        let (lifted, modulus) = hensel::lift_to_bound(
            polynomial,
            modular_factors,
            field,
            &scaled_bound,
            limits.max_lift_modulus_bits,
        )?;
        let lifted: Vec<_> = lifted.iter().map(Vec::as_slice).collect();
        let mut products = Vec::with_capacity(lifted.len());
        for factor in &lifted {
            check_cancelled()?;
            products.push(hensel::logarithmic_derivative(polynomial, factor, &modulus));
        }
        // The leading coefficient of f · g′/g is just deg(g).
        let batch = lifted.len().div_ceil(6);
        for start in (0..degree - 1).step_by(batch) {
            let end = (start + batch).min(degree - 1);
            let traces = trace_columns(&products, &modulus, &scale, start..end)?;
            lattice.refine(traces, &scale, &modulus, &scaled_bound)?;
            if let Some(groups) = lattice.groups(lifted.len())
                && previous_groups.as_ref() != Some(&groups)
            {
                if let Some(factors) =
                    verify_partition(polynomial, &lifted, &modulus, &groups, limits, work)?
                {
                    return Ok(factors);
                }
                previous_groups = Some(groups);
            }
        }
        // Once every coefficient participates, increase precision rather than
        // treating an inconclusive partition as an irreducibility certificate.
        scale = &scale * &scale;
    }
}

fn verify_partition(
    polynomial: &[BigInt],
    lifted: &[&[BigInt]],
    modulus: &BigInt,
    groups: &[Vec<usize>],
    limits: FactorizationLimits,
    work: &mut Work,
) -> Result<Option<Vec<IntegerPolynomial>>, InternalFailure> {
    let mut dividend = dense::TrialDividend::new(polynomial);
    let mut factors = Vec::with_capacity(groups.len());
    for (i, group) in groups.iter().enumerate() {
        check_cancelled()?;
        if i + 1 < groups.len() {
            work.charge_recombination_subset(limits.max_recombination_subsets)?;
        }
        let Some((factor, quotient)) = trial_factor(
            &dividend,
            lifted,
            modulus,
            group,
            limits.max_coefficient_bits,
        )?
        else {
            return Ok(None);
        };
        factors.push(factor);
        dividend = dense::TrialDividend::new(&quotient);
    }
    for _ in 1..groups.len() {
        work.charge_factorization_node(limits.max_factorization_nodes)?;
    }
    Ok(Some(factors))
}

struct TraceColumn {
    residues: Vec<BigInt>,
    positive_error: BigInt,
    negative_error: BigInt,
}

fn trace_columns(
    products: &[IntegerPolynomial],
    modulus: &BigInt,
    scale: &BigInt,
    range: Range<usize>,
) -> Result<Vec<TraceColumn>, InternalFailure> {
    let mut columns: Vec<_> = range
        .clone()
        .map(|_| TraceColumn {
            residues: Vec::with_capacity(products.len()),
            positive_error: BigInt::zero(),
            negative_error: BigInt::zero(),
        })
        .collect();
    let half = modulus >> 1usize;
    for trace in products {
        check_cancelled()?;
        for (column, coefficient) in columns.iter_mut().zip(&trace[range.clone()]) {
            let high = coefficient * scale;
            let rounded = (&high + &half) / modulus;
            let error = &rounded * modulus - high;
            if error.is_negative() {
                column.negative_error -= error;
            } else {
                column.positive_error += error;
            }
            column.residues.push(rounded);
        }
    }
    Ok(columns)
}

struct TraceLattice {
    rows: Vec<Vec<BigInt>>,
    norm_bound: BigInt,
}

impl TraceLattice {
    fn new(rank: usize) -> Result<Self, WorkFailure> {
        check_workspace(rank)?;
        let mut rows = vec![vec![BigInt::zero(); rank]; rank];
        for (i, row) in rows.iter_mut().enumerate() {
            row[i] = BigInt::one();
        }
        Ok(Self {
            rows,
            norm_bound: rank.into(),
        })
    }

    fn refine(
        &mut self,
        columns: Vec<TraceColumn>,
        scale: &BigInt,
        modulus: &BigInt,
        scaled_bound: &BigInt,
    ) -> Result<(), InternalFailure> {
        let old_rank = self.rows.len();
        for column in columns {
            check_cancelled()?;
            if column.residues.iter().all(|c| c.is_zero() || c == scale) {
                continue;
            }
            // A true subset has a trace coordinate modulo scale of absolute
            // value at most (scale · bound + sum of same-sign rounding errors) / M.
            let error = column.positive_error.max(column.negative_error);
            let radius = (scaled_bound + error) / modulus;
            self.norm_bound += &radius * &radius;
            let dimension = self.rows[0].len() + 1;
            check_workspace(dimension)?;
            for row in &mut self.rows {
                let value: BigInt = row.iter().zip(&column.residues).map(|(e, c)| e * c).sum();
                row.push(value % scale);
            }
            let mut wrap = vec![BigInt::zero(); dimension];
            wrap[dimension - 1] = scale.clone();
            self.rows.push(wrap);
        }
        if self.rows.len() == old_rank {
            return Ok(());
        }
        self.reduce()
    }

    fn reduce(&mut self) -> Result<(), InternalFailure> {
        // Distinct comparable integer weights break exact half-integer ties
        // that otherwise stop floating LLL early on symmetric polynomials.
        // Apply the same unimodular operations to the unweighted rows.
        let width = self.rows[0].len();
        let mut weighted: Vec<Vec<_>> = self
            .rows
            .iter()
            .map(|row| {
                row.iter()
                    .enumerate()
                    .map(|(i, entry)| entry * (width + i))
                    .collect()
            })
            .collect();
        let delta = BigRational::new(3.into(), 4.into());
        let (gs, _tier) = LllRows::new(&mut weighted, &mut self.rows)
            .reduce_4tier(&delta)
            .map_err(|e| match e {
                ExactReductionError::Cancelled(reason) => InternalFailure::Cancelled(reason),
                ExactReductionError::InvalidRow(_) => {
                    InternalFailure::Invariant("dependent trace lattice basis")
                }
            })?;
        // The last nonzero integer multiplier of a lattice vector contributes
        // at least that row’s exact squared GS norm. Only discard a suffix.
        let bound = &self.norm_bound * (2 * width - 1).pow(2);
        let last = gs
            .squared_norms()
            .iter()
            .rposition(|norm| *norm.numer() <= &bound * norm.denom())
            .ok_or(InternalFailure::Invariant(
                "lost the all-factors incidence vector",
            ))?;
        self.rows.truncate(last + 1);
        Ok(())
    }

    fn groups(&self, rank: usize) -> Option<Vec<Vec<usize>>> {
        let mut indices: Vec<_> = (0..rank).collect();
        let column = |i: usize| self.rows.iter().map(move |row| &row[i]);
        indices.sort_by(|&a, &b| column(a).cmp(column(b)));
        let groups: Vec<_> = indices
            .chunk_by(|&a, &b| column(a).eq(column(b)))
            .map(<[usize]>::to_vec)
            .collect();
        // A genuine singleton has every rounded trace zero modulo scale.
        if groups.len() == rank && self.rows[0].len() > rank {
            return None;
        }
        // Each true block contributes an independent incidence vector.
        (groups.len() <= self.rows.len()).then_some(groups)
    }
}

fn check_workspace(dimension: usize) -> Result<(), WorkFailure> {
    // Integer rows, scaled residuals, orthogonal vectors and GS coefficients.
    let entries =
        crate::MAX_DENSE_WORKSPACE_BYTES / (3 * size_of::<BigInt>() + 2 * size_of::<BigRational>());
    if dimension > entries.isqrt() {
        return Err(WorkFailure {
            resource: FactorizationResource::Degree,
            limit: as_u64(entries.isqrt()),
        });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::factorization::{factor_squarefree_monic, field};
    use crate::modular::ff_kernel::from_integers;

    // Minimal polynomials of ±√2 ±√3 ±√5 ±√7 (and ±√11). The prime
    // square classes are independent, so each orbit has all 2^k elements.
    fn swinnerton_dyer(k: usize) -> IntegerPolynomial {
        let mut polynomial = vec![BigInt::zero(), BigInt::one()];
        for prime in [2, 3, 5, 7, 11].into_iter().take(k) {
            // Horner over Z[√p][x], followed by the norm A² − pB².
            let mut a = vec![BigInt::one()];
            let mut b = vec![BigInt::zero()];
            for c in polynomial.iter().rev().skip(1) {
                let mut even = vec![c.clone()];
                let mut odd = vec![BigInt::zero()];
                even.extend_from_slice(&a);
                odd.extend_from_slice(&b);
                for (slot, y) in even.iter_mut().zip(&b) {
                    *slot += y * prime;
                }
                for (slot, x) in odd.iter_mut().zip(&a) {
                    *slot += x;
                }
                a = even;
                b = odd;
            }
            polynomial = dense::multiply(&a, &a, u64::MAX).unwrap();
            for (slot, y) in polynomial
                .iter_mut()
                .zip(dense::multiply(&b, &b, u64::MAX).unwrap())
            {
                *slot -= y * prime;
            }
        }
        polynomial
    }

    fn assert_recombination(mut expected: Vec<IntegerPolynomial>, prime: u64, rank: usize) {
        let field = Zp64::new(prime).unwrap();
        let input = expected.iter().fold(vec![BigInt::one()], |p, factor| {
            dense::multiply(&p, factor, u64::MAX).unwrap()
        });
        let image = from_integers(field, &input);
        let factors = field::factor_squarefree(field, image).unwrap().unwrap();
        assert_eq!(factors.len(), rank);
        let limits = FactorizationLimits::unbounded()
            .with_max_prime_candidates(1)
            .with_max_recombination_subsets(expected.len() - 1)
            .with_max_factorization_nodes(expected.len());
        let mut work = Work::default();
        let mut actual =
            factor_squarefree_monic(&input, limits, &mut work, std::iter::once(field)).unwrap();
        expected.sort();
        actual.sort();
        assert_eq!(actual, expected);
        assert_eq!(work.recombination_subsets, expected.len() - 1);
        assert_eq!(work.factorization_nodes, expected.len());
    }

    #[test]
    fn zero_column_batches_recombine_irreducible_eisenstein_polynomial() {
        // x^8 - 2 is Eisenstein, but splits as (x^4 ± 6) mod 17. Both
        // logarithmic derivatives start with three zero columns.
        let input = [-2, 0, 0, 0, 0, 0, 0, 0, 1].map(BigInt::from);
        let field = Zp64::new(17).unwrap();
        let factors = [vec![6, 0, 0, 0, 1], vec![11, 0, 0, 0, 1]];
        let actual = recombine(
            &input,
            &factors,
            field,
            FactorizationLimits::unbounded(),
            &mut Work::default(),
        )
        .unwrap();
        assert_eq!(actual, [input.to_vec()]);
    }

    #[test]
    fn cancellation_interrupts_gram_schmidt_before_dependent_row_error() {
        let mut lattice = TraceLattice::new(2).unwrap();
        lattice.rows[1] = lattice.rows[0].clone();
        let result = symrs_core::with_timeout(std::time::Duration::ZERO, || lattice.reduce());
        assert!(matches!(result, Err(InternalFailure::Cancelled(_))));
        assert!(matches!(
            lattice.reduce(),
            Err(InternalFailure::Invariant(_))
        ));
    }

    #[test]
    fn swinnerton_dyer_four_is_irreducible_with_eight_modular_factors() {
        let input = swinnerton_dyer(4);
        assert_eq!(input.len(), 17);
        assert_eq!(input[0], BigInt::from(46_225));
        assert_recombination(vec![input], 19, 8);
    }

    #[test]
    fn swinnerton_dyer_five_is_irreducible_with_sixteen_modular_factors() {
        let input = swinnerton_dyer(5);
        assert_eq!(input.len(), 33);
        assert_eq!(input[0], BigInt::from(2_000_989_041_197_056u64));
        assert_recombination(vec![input], 19, 16);
    }

    #[test]
    fn swinnerton_dyer_and_cyclotomic_factors_recombine_exactly() {
        let phi3 = vec![BigInt::one(); 3];
        let phi5 = vec![BigInt::one(); 5];
        assert_recombination(vec![swinnerton_dyer(5), phi3, phi5], 19, 20);
    }

    #[test]
    fn cyclotomic_17_stays_irreducible_over_a_completely_split_image() {
        assert_recombination(vec![vec![BigInt::one(); 17]], 103, 16);
    }

    #[test]
    fn van_hoeij_respects_resource_limits_and_cancellation() {
        // All five linear factors are already rational. Their rounded trace
        // columns vanish, but each proper group still costs an exact trial.
        let input = [-120, 274, -225, 85, -15, 1].map(BigInt::from);
        let field = Zp64::new(7).unwrap();
        let factors = field::factor_squarefree(field, from_integers(field, &input))
            .unwrap()
            .unwrap();
        assert_eq!(factors.len(), 5);
        let run = |limits| recombine(&input, &factors, field, limits, &mut Work::default());
        let limits = FactorizationLimits::unbounded().with_max_recombination_subsets(4);
        assert_eq!(run(limits).unwrap().len(), 5);
        for (limit, expected) in [
            (
                limits.with_max_recombination_subsets(3),
                FactorizationResource::RecombinationSubsets,
            ),
            (
                limits.with_max_lift_modulus_bits(3),
                FactorizationResource::LiftModulusBits,
            ),
            (
                limits.with_max_factorization_nodes(3),
                FactorizationResource::FactorizationNodes,
            ),
            (
                limits.with_max_coefficient_bits(3),
                FactorizationResource::CoefficientBits,
            ),
        ] {
            assert!(
                matches!(run(limit), Err(InternalFailure::Resource(WorkFailure {resource, limit: 3})) if resource == expected)
            );
        }
        let cancelled = symrs_core::with_timeout(std::time::Duration::ZERO, || run(limits));
        assert!(matches!(cancelled, Err(InternalFailure::Cancelled(_))));
    }
}
