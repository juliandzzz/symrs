//! Exact sparse solves by specialization, coefficient lifting, and certification.

use std::collections::{BTreeMap, HashMap};

use num_bigint::BigInt;
use num_traits::One;
use rayon::prelude::*;

use super::dense_modular::blocked::Echelon;
use super::sparse_zp64::SparseMatrixZp64;
use crate::modular::ff_kernel::splitmix64;
#[cfg(test)]
use crate::modular::large_primes;
use crate::modular::multivariate_reconstruct::{BlackBoxReconstructLimits, reconstruct_certified};
use crate::modular::{
    CrtPrimeStep, WangReconstruction, Zp64, interpolate_rational_adaptive, large_prime_fields,
};
use crate::polynomial::Polynomial;
use crate::rational::rational_function::{
    RationalFunction, exact_quotient, polynomial_gcd, subtract_polynomials,
};
use crate::rational::univariate::UniPolynomial;
use crate::{Symbol, integer_lcm};

const MIN_PARALLEL_ENTRIES: usize = 128;
const SAMPLE_BATCH_SIZE: usize = 8;
const DEFAULT_VERIFICATION_TERMS: usize = 1 << 26;

type Coefficients<T> = (Vec<T>, Vec<T>);
type RankProfile = Vec<usize>;
type ImageProfile = (RankProfile, Vec<(usize, usize)>);
type Sample = (u64, Vec<u64>);
type Image = (Vec<Coefficients<u64>>, RankProfile);

/// Search limits for the modular solver. Every returned solution is exact, regardless of these limits.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ModularSolveLimits {
    reconstruction: BlackBoxReconstructLimits,
    max_verification_terms: usize,
}

impl ModularSolveLimits {
    /// Removes prime, degree, support, sample and verification budgets.
    #[must_use]
    pub const fn unbounded() -> Self {
        Self {
            reconstruction: BlackBoxReconstructLimits::unbounded(),
            max_verification_terms: usize::MAX,
        }
    }

    /// Bounds the prime trials and the numerator-plus-denominator degree per solution coordinate.
    pub const fn new(max_primes: usize, max_total_degree: u32) -> Self {
        Self {
            reconstruction: BlackBoxReconstructLimits::new(max_primes, max_total_degree),
            max_verification_terms: DEFAULT_VERIFICATION_TERMS,
        }
    }

    /// Caps field samples (including singular probes) in multivariate solves.
    #[must_use]
    pub const fn with_max_samples_per_prime(mut self, value: usize) -> Self {
        self.reconstruction.max_samples_per_prime = value;
        self
    }

    /// Caps failed field evaluations per prime in multivariate solves.
    #[must_use]
    pub const fn with_max_singular_samples_per_prime(mut self, value: usize) -> Self {
        self.reconstruction.max_singular_samples_per_prime = value;
        self
    }

    /// Caps support per multivariate numerator or denominator.
    #[must_use]
    pub const fn with_max_terms(mut self, value: usize) -> Self {
        self.reconstruction.max_terms = value;
        self
    }

    pub(super) const fn max_primes(&self) -> usize {
        self.reconstruction.max_primes
    }

    /// Per-row work allowed for an exact solution certificate.
    pub const fn max_verification_terms(&self) -> usize {
        self.max_verification_terms
    }

    /// Caps term work per row of each exact verification attempt.
    /// Products charge all monomial pairs before expansion; sums and copies charge
    /// their input terms. Exhaustion discards the candidate, never accepting a partial check.
    #[must_use]
    pub const fn with_max_verification_terms(mut self, terms: usize) -> Self {
        self.max_verification_terms = terms;
        self
    }
}

impl Default for ModularSolveLimits {
    fn default() -> Self {
        Self {
            // Singular or inconsistent systems fail every specialization.
            // Bound the product of prime trials and failed probes before
            // falling back to exact elimination, not the useful sample count.
            reconstruction: BlackBoxReconstructLimits::default()
                .with_max_primes(256)
                .with_max_singular_samples_per_prime(64),
            max_verification_terms: DEFAULT_VERIFICATION_TERMS,
        }
    }
}

/// Borrowed nonzero coefficients in row-major order. Neither matrix storage
/// format needs to clone rational functions to run modular probes.
pub(super) struct ModularMatrix<'a> {
    pub(super) rows: usize,
    pub(super) columns: usize,
    pub(super) entries: Vec<(usize, usize, &'a RationalFunction)>,
}

/// A full-column-rank solve with a fixed, sorted parameter order.
/// Field projections are independent and can serve many concurrent probes.
pub struct SparseRationalProbePlan<'a> {
    matrix: ModularMatrix<'a>,
    rhs: &'a [RationalFunction],
    variables: Vec<Symbol>,
}

/// A sparse solve compiled once for a particular prime field.
pub struct ProjectedRationalProbe {
    system: ProjectedSystem<Horner>,
    arity: usize,
}

impl<'a> SparseRationalProbePlan<'a> {
    pub(super) fn from_input(
        matrix: ModularMatrix<'a>,
        rhs: &'a [RationalFunction],
    ) -> Option<Self> {
        if matrix.rows != rhs.len() || matrix.rows < matrix.columns {
            return None;
        }
        let variables = input_variables(&matrix, rhs);
        Some(Self {
            matrix,
            rhs,
            variables,
        })
    }

    /// Coordinates expected by each projected probe.
    pub fn variables(&self) -> &[Symbol] {
        &self.variables
    }

    /// Number of outputs in a successful solve.
    pub fn columns(&self) -> usize {
        self.matrix.columns
    }

    /// Returns `None` if an input coefficient cannot be reduced in this field.
    pub fn project(&self, field: Zp64) -> Option<ProjectedRationalProbe> {
        let system = ProjectedSystem::project(field, &self.matrix, self.rhs, |p| {
            Horner::compile(field, p, &self.variables)
        })?;
        Some(ProjectedRationalProbe {
            system,
            arity: self.variables.len(),
        })
    }

    /// Proves `A x = b` exactly, not uniqueness. A full-rank probe witnesses uniqueness.
    pub fn certifies(&self, candidate: &[RationalFunction], max_verification_terms: usize) -> bool {
        candidate.len() == self.columns()
            && certifies(&self.matrix, self.rhs, candidate, max_verification_terms) == Some(true)
    }
}

impl ProjectedRationalProbe {
    /// Requires canonical residues. Rejects poles, rank loss and inconsistent images.
    pub fn solve(&self, point: &[u64]) -> Option<Vec<u64>> {
        let field = self.system.field;
        if point.len() != self.arity || point.iter().any(|&v| v >= field.characteristic()) {
            return None;
        }
        self.system.solve_full_rank(point)
    }
}

pub(super) fn solve_with_fields(
    matrix: ModularMatrix<'_>,
    rhs: &[RationalFunction],
    limits: ModularSolveLimits,
    fields: impl Iterator<Item = Zp64>,
) -> Option<Vec<RationalFunction>> {
    symrs_core::check_cancelled().ok()?;
    if matrix.rows != rhs.len() {
        return None;
    }
    let variables = input_variables(&matrix, rhs);
    if variables.len() >= 2 {
        return solve_multivariate(matrix, rhs, variables, limits, fields);
    }
    let variable = variables.first();
    let max_samples = (limits.reconstruction.max_total_degree as usize).saturating_add(2);
    let mut lifts = BTreeMap::new();
    for field in fields {
        symrs_core::check_cancelled().ok()?;
        let Some(system) = ProjectedSystem::new(field, &matrix, rhs) else {
            continue;
        };
        let image = if variable.is_some() {
            system.interpolate(max_samples)
        } else {
            system.evaluate(0).map(|(values, pivots)| {
                let functions = values
                    .into_iter()
                    .map(|value| (vec![value], Vec::new()))
                    .collect();
                (functions, pivots)
            })
        };
        let Some((functions, pivots)) = image else {
            continue;
        };
        let profile: ImageProfile = (
            pivots,
            functions.iter().map(|(n, d)| (n.len(), d.len())).collect(),
        );
        let lift = lifts
            .entry(profile)
            .or_insert_with(|| Lift::new(&functions));
        lift.merge(field, &functions);
        if let Some(candidate) = lift.reconstruct(variable)
            && certifies(&matrix, rhs, &candidate, limits.max_verification_terms) == Some(true)
        {
            return Some(candidate);
        }
    }
    None
}

fn input_variables<'a>(
    matrix: &ModularMatrix<'a>,
    rhs: impl IntoIterator<Item = &'a RationalFunction>,
) -> Vec<Symbol> {
    let mut variables = std::collections::BTreeSet::new();
    for value in matrix
        .entries
        .iter()
        .copied()
        .map(|(_, _, value)| value)
        .chain(rhs)
    {
        for symbol in value
            .numerator()
            .variables()
            .iter()
            .chain(value.denominator().variables())
        {
            variables.insert(symbol);
        }
    }
    variables.into_iter().cloned().collect()
}

fn solve_multivariate(
    matrix: ModularMatrix<'_>,
    rhs: &[RationalFunction],
    variables: Vec<Symbol>,
    limits: ModularSolveLimits,
    fields: impl Iterator<Item = Zp64>,
) -> Option<Vec<RationalFunction>> {
    if matrix.rows < matrix.columns {
        return None;
    }
    let plan = SparseRationalProbePlan {
        matrix,
        rhs,
        variables,
    };
    reconstruct_certified(
        plan.variables(),
        limits.reconstruction,
        fields,
        |field| plan.project(field),
        ProjectedRationalProbe::solve,
        |candidate| plan.certifies(candidate, limits.max_verification_terms),
    )
}

impl ModularMatrix<'_> {
    /// Returns the solution in column-major order, as used for certification.
    pub(super) fn solve_columns(self, rhs: &ModularMatrix<'_>) -> Option<Vec<RationalFunction>> {
        symrs_core::check_cancelled().ok()?;
        let n = self.columns;
        let k = rhs.columns;
        if self.rows != rhs.rows || self.rows < n || n == 0 || k == 0 || self.entries.len() < n {
            return None;
        }
        let variables = input_variables(&self, rhs.entries.iter().map(|&(_, _, v)| v));
        if variables.len() < 2 {
            return None;
        }
        let limits = ModularSolveLimits::default();
        // Each cached sample contains n*k residues. Bound storage as well
        // as probe count when an inverse requests many simultaneous outputs.
        let outputs = n.checked_mul(k)?;
        let reconstruction = limits
            .reconstruction
            .with_max_samples_per_prime(limits.reconstruction.max_samples_per_prime / outputs);
        if reconstruction.max_samples_per_prime == 0 {
            return None;
        }
        let count = super::dense_entry_count::<RationalFunction>(self.rows, k)?;
        let mut columns = vec![RationalFunction::zero(); count];
        for &(row, column, value) in &rhs.entries {
            columns[column * self.rows + row] = value.clone();
        }
        let fields = large_prime_fields(reconstruction.max_primes);
        reconstruct_certified(
            &variables,
            reconstruction,
            fields,
            |field| {
                ProjectedSystem::project(field, &self, &columns, |p| {
                    Horner::compile(field, p, &variables)
                })
            },
            |system, point| system.solve_columns(self.rows, point),
            |values| {
                values.len() == outputs
                    && values
                        .chunks_exact(n)
                        .zip(columns.chunks_exact(self.rows))
                        .all(|(x, b)| {
                            certifies(&self, b, x, limits.max_verification_terms) == Some(true)
                        })
            },
        )
    }

    pub(super) fn determinant(&self) -> Option<RationalFunction> {
        symrs_core::check_cancelled().ok()?;
        let limits = BlackBoxReconstructLimits::default();
        if self.rows != self.columns || self.rows.checked_mul(self.rows)? > limits.max_terms {
            return None;
        }
        let variables = input_variables(self, &[]);
        if variables.len() < 2 {
            return None;
        }
        let bounds = DeterminantBounds::new(self, variables.len())?;
        let mut result = reconstruct_certified(
            &variables,
            limits,
            large_prime_fields(limits.max_primes),
            |field| self.project_coefficients(field, &variables),
            |system, point| Some(vec![system.determinant(point)?]),
            |candidate| matches!(candidate, [value] if self.certifies_determinant(&variables, value, bounds, limits) == Some(true)),
        )?;
        result.pop()
    }

    fn project_coefficients(
        &self,
        field: Zp64,
        variables: &[Symbol],
    ) -> Option<ProjectedSystem<Horner>> {
        ProjectedSystem::project(field, self, &[], |p| Horner::compile(field, p, variables))
    }

    fn certifies_determinant(
        &self,
        variables: &[Symbol],
        candidate: &RationalFunction,
        mut bounds: DeterminantBounds,
        limits: BlackBoxReconstructLimits,
    ) -> Option<bool> {
        let (num_degree, num_bits) = bounds.polynomial_bound(candidate.numerator())?;
        let (den_degree, den_bits) = bounds.polynomial_bound(candidate.denominator())?;
        bounds.degree = bounds
            .degree
            .checked_add(den_degree)?
            .max(bounds.scale_degree.checked_add(num_degree)?);
        bounds.bits = bounds.bits.checked_add(num_bits.max(den_bits))?;
        let points = simplex_size(variables.len(), bounds.degree)?;
        if points > bounds.elimination_work || points > limits.max_samples_per_prime {
            return None;
        }
        // Clear all entry denominators and compare det(A) D - N. Over each
        // field a translated degree simplex is unisolvent (Newton basis).
        // Once the modulus exceeds the absolute coefficient bound, divisibility
        // forces every integer coefficient to vanish, even for a zero candidate.
        let mut bits = 0u64;
        for field in large_prime_fields(limits.max_primes) {
            symrs_core::check_cancelled().ok()?;
            let Some(system) = self.project_coefficients(field, variables) else {
                continue;
            };
            let Some(n) = Horner::compile(field, candidate.numerator(), variables) else {
                continue;
            };
            let Some(d) = Horner::compile(field, candidate.denominator(), variables) else {
                continue;
            };
            let origin = probe_point(field, variables.len());
            match check_simplex(&origin, bounds.degree, |point| {
                let value = system.determinant(point)?;
                Some(field.mul(value, d.evaluate(field, point)) == n.evaluate(field, point))
            }) {
                None => continue,
                Some(false) => return Some(false),
                Some(true) => bits = bits.checked_add(u64::from(field.characteristic().ilog2()))?,
            }
            if bits >= bounds.bits {
                return Some(true);
            }
        }
        None
    }

    // Independent row and column sets from the SAME regular image give a
    // nonsingular minor in characteristic zero, even on a rank-dropping probe.
    pub(super) fn pivot_minor(&self) -> Option<(Vec<usize>, Vec<usize>)> {
        let variables = input_variables(self, &[]);
        // Compact absent columns before constructing the transpose. A sparse
        // input can have more columns than can be individually addressed.
        let mut occupied = BTreeMap::new();
        for &(_, col, value) in &self.entries {
            symrs_core::check_cancelled().ok()?;
            *occupied.entry(col).or_insert(false) |= !value.numerator().variables().is_empty()
                || !value.denominator().variables().is_empty();
        }
        // Prefer constant columns to avoid removable specialization guards.
        let mut permutation: Vec<_> = occupied.keys().copied().collect();
        permutation.sort_by_key(|col| occupied[col]);
        let index = permutation
            .iter()
            .enumerate()
            .map(|(i, &col)| (col, i))
            .collect::<BTreeMap<_, _>>();
        large_prime_fields(3)
            .filter_map(|field| {
                symrs_core::check_cancelled().ok()?;
                let system = self.project_coefficients(field, &variables)?;
                let point = probe_point(field, variables.len());
                let values = system.residues(|p| p.evaluate(field, &point))?;
                let matrix = SparseMatrixZp64::from_triplets(
                    field,
                    self.rows,
                    permutation.len(),
                    system.triplets(&values).map(|(i, j, v)| (i, index[&j], v)),
                )?;
                let columns = matrix
                    .column_profile()?
                    .into_iter()
                    .map(|j| permutation[j])
                    .collect::<Vec<_>>();
                let rows = if columns.len() == self.rows {
                    (0..self.rows).collect()
                } else {
                    SparseMatrixZp64::from_triplets(
                        field,
                        permutation.len(),
                        self.rows,
                        system.triplets(&values).map(|(i, j, v)| (index[&j], i, v)),
                    )?
                    .column_profile()?
                };
                Some((rows, columns))
            })
            .max_by_key(|(_, columns)| columns.len())
    }

    pub(super) fn has_full_rank(&self) -> bool {
        let rank = self.rows.min(self.columns);
        if rank == 0 || self.entries.len() < rank {
            return rank == 0;
        }
        let variables = input_variables(self, &[]);
        large_prime_fields(3)
            .take_while(|_| symrs_core::check_cancelled().is_ok())
            .any(|field| {
                let Some(system) = self.project_coefficients(field, &variables) else {
                    return false;
                };
                let point = probe_point(field, variables.len());
                let Some(values) = system.residues(|p| p.evaluate(field, &point)) else {
                    return false;
                };
                SparseMatrixZp64::from_triplets(
                    field,
                    self.rows,
                    self.columns,
                    system.triplets(&values),
                )
                .is_some_and(|matrix| matrix.try_rank() == Ok(rank))
            })
    }
}

// Bound det(A) = det(B) / S, where each row of B is cleared by its
// polynomial LCM and S is the product of those LCMs. The product of row
// 1-norms dominates every coefficient, including the sum over permutations.
#[derive(Clone, Copy)]
struct DeterminantBounds {
    degree: usize,
    scale_degree: usize,
    bits: u64,
    elimination_work: usize,
}

impl DeterminantBounds {
    fn new(matrix: &ModularMatrix<'_>, arity: usize) -> Option<Self> {
        // Price direct elimination at one pass over the input terms per pivot.
        // Even a single simplex point requires an entire field determinant.
        let terms = matrix
            .entries
            .iter()
            .try_fold(0usize, |total, (_, _, value)| {
                symrs_core::check_cancelled().ok()?;
                total
                    .checked_add(value.numerator().term_count())?
                    .checked_add(value.denominator().term_count())
            })?;
        let mut bounds = Self {
            degree: 0,
            scale_degree: 0,
            bits: 1,
            elimination_work: matrix.rows.checked_mul(terms)?,
        };
        for row in matrix.entries.chunk_by(|a, b| a.0 == b.0) {
            bounds.include_row(row.iter().map(|&(_, _, v)| v), arity)?;
            // A reduced answer has numerator degree <= deg det(B) and denominator
            // degree <= deg S. Decline here, not inside the retrying CRT loop.
            let degree = bounds.degree.checked_add(bounds.scale_degree)?;
            if simplex_size(arity, degree)? > bounds.elimination_work {
                return None;
            }
        }
        Some(bounds)
    }

    fn include_row<'a>(
        &mut self,
        values: impl ExactSizeIterator<Item = &'a RationalFunction> + Clone,
        arity: usize,
    ) -> Option<()> {
        let mut degrees = HashMap::new();
        let mut factors = Vec::new();
        for value in values.clone() {
            let denominator = value.denominator();
            if let std::collections::hash_map::Entry::Vacant(slot) = degrees.entry(denominator) {
                let degree = total_degree(denominator)?;
                // Each nonconstant factor also contributes at least one degree.
                // Test both lower bounds before dividing sparse high powers.
                if simplex_size(arity, degree.max(factors.len()))? > self.elimination_work {
                    return None;
                }
                slot.insert(degree);
                extend_row_lcm(&mut factors, denominator)?;
            }
        }
        let mut scale = 0usize;
        for factor in &factors {
            let (degree, bits) = self.polynomial_bound(factor)?;
            scale = scale.checked_add(degree)?;
            self.bits = self.bits.checked_add(bits)?;
        }
        self.scale_degree = self.scale_degree.checked_add(scale)?;
        self.bits = self
            .bits
            .checked_add(u64::from(values.len().checked_next_power_of_two()?.ilog2()))?;
        let mut max_degree = 0;
        let mut max_bits = 0;
        for value in values {
            let (degree, bits) = self.polynomial_bound(value.numerator())?;
            let cofactor = scale.checked_sub(degrees[value.denominator()])?;
            max_degree = max_degree.max(degree.checked_add(cofactor)?);
            max_bits = max_bits.max(bits);
        }
        self.degree = self.degree.checked_add(max_degree)?;
        self.bits = self.bits.checked_add(max_bits)?;
        Some(())
    }

    fn polynomial_bound(&mut self, polynomial: &Polynomial) -> Option<(usize, u64)> {
        let mut scalar = BigInt::one();
        let mut bits = 0;
        for (_, coefficient) in polynomial.terms() {
            symrs_core::check_cancelled().ok()?;
            if !coefficient.denom().is_one() {
                scalar = integer_lcm(&scalar, coefficient.denom());
            }
            let width = coefficient.numer().bits();
            if width > 1 {
                bits = bits.max(width);
            }
        }
        if !scalar.is_one() {
            self.bits = self.bits.checked_add(scalar.bits())?;
        }
        let count = polynomial.term_count().checked_next_power_of_two()?;
        Some((
            total_degree(polynomial)?,
            bits.checked_add(u64::from(count.ilog2()))?,
        ))
    }
}

// Keep the LCM factored: multiplying independent denominators can produce
// exponentially many terms. Split shared factors so each denominator (and
// each clearing cofactor) is a subproduct, also for the coefficient bound.
fn extend_row_lcm(factors: &mut Vec<Polynomial>, denominator: &Polynomial) -> Option<()> {
    if denominator.variables().is_empty() {
        return Some(());
    }
    let mut remaining = denominator.clone();
    let mut splits = Vec::new();
    for factor in factors.iter_mut() {
        symrs_core::check_cancelled().ok()?;
        let common = polynomial_gcd(factor, &remaining).ok()?;
        if common.variables().is_empty() {
            continue;
        }
        if common != *factor {
            splits.push(exact_quotient(factor, &common).ok()?);
            *factor = common;
        }
        remaining = exact_quotient(&remaining, factor).ok()?;
        if remaining.variables().is_empty() {
            break;
        }
    }
    factors.extend(splits);
    if !remaining.variables().is_empty() {
        factors.push(remaining);
    }
    Some(())
}

fn total_degree(polynomial: &Polynomial) -> Option<usize> {
    polynomial.terms().try_fold(0, |degree, (powers, _)| {
        symrs_core::check_cancelled().ok()?;
        let total = powers
            .iter()
            .try_fold(0usize, |d, &e| d.checked_add(e as usize))?;
        Some(degree.max(total))
    })
}

// C(arity + degree, degree); widen before the exact division so an
// intermediate product cannot overflow when the point count still fits.
fn simplex_size(arity: usize, degree: usize) -> Option<usize> {
    (1..=arity.min(degree)).try_fold(1usize, |size, i| {
        let factor = arity.max(degree).checked_add(i)?;
        usize::try_from(size as u128 * factor as u128 / i as u128).ok()
    })
}

fn probe_point(field: Zp64, arity: usize) -> Vec<u64> {
    let mut seed = field.characteristic();
    // Leave room to translate the verification simplex without wraparound.
    (0..arity)
        .map(|_| splitmix64(&mut seed) % (field.characteristic() / 2))
        .collect()
}

fn check_simplex(
    origin: &[u64],
    degree: usize,
    check: impl Fn(&[u64]) -> Option<bool>,
) -> Option<bool> {
    let mut point = origin.to_vec();
    let mut remaining = degree as u64;
    'points: loop {
        symrs_core::check_cancelled().ok()?;
        if !check(&point)? {
            return Some(false);
        }
        for (coordinate, &start) in point.iter_mut().zip(origin) {
            if remaining > 0 {
                *coordinate += 1;
                remaining -= 1;
                continue 'points;
            }
            remaining += *coordinate - start;
            *coordinate = start;
        }
        return Some(true);
    }
}

impl ProjectedSystem<Horner> {
    fn determinant(&self, point: &[u64]) -> Option<u64> {
        let field = self.field;
        let values = self.residues(|p| p.evaluate(field, point))?;
        let n = self.columns;
        let len = super::dense_entry_count::<u64>(n, n)?;
        let mut matrix = vec![0; len];
        for (row, column, value) in self.triplets(&values) {
            matrix[row * n + column] = value;
        }
        Echelon::compute_residues(&matrix, n, n, field)
            .ok()?
            .determinant()
    }

    fn solve_full_rank(&self, point: &[u64]) -> Option<Vec<u64>> {
        let (values, pivots) = self.solve(|poly| poly.evaluate(self.field, point))?;
        (pivots.len() == self.columns).then_some(values)
    }

    fn solve_columns(&self, rows: usize, point: &[u64]) -> Option<Vec<u64>> {
        if self.rhs.len() == rows {
            return self.solve_full_rank(point);
        }
        let values = self.residues(|poly| poly.evaluate(self.field, point))?;
        let (a, b) = values.split_at(self.entries.len());
        let n = self.columns;
        let k = b.len() / rows;
        let entries = self.triplets(a).chain(
            b.iter()
                .enumerate()
                .map(|(i, &v)| (i % rows, n + i / rows, v)),
        );
        // The canonical RREF must be [I X; 0 0]. A pivot in B signals
        // inconsistency; a missing diagonal pivot in A signals rank loss.
        let reduced =
            SparseMatrixZp64::from_triplets(self.field, rows, n.checked_add(k)?, entries)?
                .try_rref()
                .ok()?;
        if (0..n).any(|i| reduced.get(i, i) != Some(1))
            || (rows > n && (n..n + k).any(|j| reduced.get(n, j) != Some(0)))
        {
            return None;
        }
        (n..n + k)
            .flat_map(|j| (0..n).map(move |i| (i, j)))
            .map(|(i, j)| reduced.get(i, j))
            .collect()
    }
}

struct ProjectedSystem<P> {
    field: Zp64,
    columns: usize,
    entries: Vec<(usize, usize, ProjectedFraction<P>)>,
    rhs: Vec<ProjectedFraction<P>>,
}

struct ProjectedFraction<P> {
    numerator: P,
    denominator: P,
}

impl<P> ProjectedSystem<P> {
    fn project(
        field: Zp64,
        matrix: &ModularMatrix<'_>,
        rhs: &[RationalFunction],
        compile: impl Fn(&Polynomial) -> Option<P>,
    ) -> Option<Self> {
        let project = |value: &RationalFunction| {
            symrs_core::check_cancelled().ok()?;
            Some(ProjectedFraction {
                numerator: compile(value.numerator())?,
                denominator: compile(value.denominator())?,
            })
        };
        let entries = matrix
            .entries
            .iter()
            .copied()
            .map(|(row, col, value)| Some((row, col, project(value)?)))
            .collect::<Option<_>>()?;
        let rhs = rhs.iter().map(project).collect::<Option<_>>()?;
        Some(Self {
            field,
            columns: matrix.columns,
            entries,
            rhs,
        })
    }

    fn residues(&self, evaluate: impl Fn(&P) -> u64) -> Option<Vec<u64>> {
        let mut values = Vec::with_capacity(self.entries.len() + self.rhs.len());
        let mut denominators = Vec::new();
        let mut positions = Vec::new();
        for fraction in self
            .entries
            .iter()
            .map(|(_, _, value)| value)
            .chain(&self.rhs)
        {
            let numerator = evaluate(&fraction.numerator);
            let denominator = evaluate(&fraction.denominator);
            if denominator == 0 {
                return None;
            }
            if denominator != 1 {
                positions.push(values.len());
                denominators.push(denominator);
            }
            values.push(numerator);
        }
        if !denominators.is_empty() {
            self.field.batch_inv(&mut denominators)?;
            for (position, inverse) in positions.into_iter().zip(denominators) {
                values[position] = self.field.mul(values[position], inverse);
            }
        }
        Some(values)
    }

    fn triplets<'a>(&'a self, values: &'a [u64]) -> impl Iterator<Item = (usize, usize, u64)> + 'a {
        self.entries
            .iter()
            .zip(values)
            .map(|(&(row, column, _), &value)| (row, column, value))
    }

    fn solve(&self, evaluate: impl Fn(&P) -> u64) -> Option<(Vec<u64>, RankProfile)> {
        let mut values = self.residues(evaluate)?;
        let (coefficients, rhs) = values.split_at_mut(self.entries.len());
        SparseMatrixZp64::from_triplets(
            self.field,
            rhs.len(),
            self.columns,
            self.triplets(coefficients),
        )?
        .solve_with_profile(rhs)
    }
}

impl ProjectedSystem<Vec<(u32, u64)>> {
    fn new(field: Zp64, matrix: &ModularMatrix<'_>, rhs: &[RationalFunction]) -> Option<Self> {
        Self::project(field, matrix, rhs, |poly| {
            project_terms(field, poly, |exponents, value| {
                (exponents.first().copied().unwrap_or(0), value)
            })
        })
    }

    fn evaluate(&self, x: u64) -> Option<(Vec<u64>, RankProfile)> {
        self.solve(|terms| horner(self.field, terms, x, |&value| value))
    }

    fn interpolate(&self, max_samples: usize) -> Option<Image> {
        if max_samples >= 4
            && self.entries.len() >= MIN_PARALLEL_ENTRIES
            && rayon::current_num_threads() > 1
        {
            // Keep the ordered fitting loop on the pool between sample windows.
            let active = symrs_core::ActiveCancellation::snapshot();
            rayon::scope(|_| active.enter(|| self.interpolate_ordered(max_samples, true)))
        } else {
            self.interpolate_ordered(max_samples, false)
        }
    }

    fn interpolate_ordered(&self, max_samples: usize, parallel: bool) -> Option<Image> {
        let mut samples = Vec::new();
        let mut best = Vec::new();
        let mut next_fit = max_samples.min(4);
        let mut last_fit = 0;
        let mut points =
            evaluation_points(self.field).take(max_samples.saturating_mul(2).saturating_add(32));
        let mut pending = Vec::new().into_iter();
        loop {
            symrs_core::check_cancelled().ok()?;
            let sample = pending.next().or_else(|| {
                if parallel && next_fit - samples.len() > 1 {
                    // Bound lookahead by the next fit for the current rank profile.
                    let batch: Vec<_> = points
                        .by_ref()
                        .take((next_fit - samples.len()).min(SAMPLE_BATCH_SIZE))
                        .collect();
                    let active = symrs_core::ActiveCancellation::snapshot();
                    pending = batch
                        .par_iter()
                        .map(|&point| active.enter(|| (point, self.evaluate(point))))
                        .collect::<Vec<_>>()
                        .into_iter();
                    pending.next()
                } else {
                    points.next().map(|point| (point, self.evaluate(point)))
                }
            });
            let Some((point, evaluation)) = sample else {
                break;
            };
            let Some((values, pivots)) = evaluation else {
                continue;
            };
            if pivots.len() > best.len() || (pivots.len() == best.len() && pivots < best) {
                best = pivots;
                samples.clear();
                last_fit = 0;
                next_fit = max_samples.min(4);
            } else if pivots != best {
                continue;
            }
            samples.push((point, values));
            if samples.len() == next_fit {
                last_fit = samples.len();
                if let Some(functions) = interpolate_columns(self.field, self.columns, &samples) {
                    return Some((functions, best));
                }
                if next_fit == max_samples {
                    return None;
                }
                next_fit = max_samples.min((next_fit - 1).saturating_mul(2));
            }
        }
        // A finite field or its non-pole points can run out between fit sizes.
        // Use the last distinct samples before declining the image.
        if samples.len() > last_fit {
            return interpolate_columns(self.field, self.columns, &samples)
                .map(|functions| (functions, best));
        }
        None
    }
}

fn evaluation_points(field: Zp64) -> impl Iterator<Item = u64> {
    let start = field.normalize(0x9e37_79b9_7f4a_7c15 ^ field.characteristic().rotate_left(21));
    let step = field.normalize(0xd134_2543_de82_ef95).max(1);
    (0..field.characteristic()).scan(start, move |point, _| {
        *point = field.add(*point, step);
        Some(*point)
    })
}

fn interpolate_columns(
    field: Zp64,
    columns: usize,
    samples: &[Sample],
) -> Option<Vec<Coefficients<u64>>> {
    let ((x, values), fit) = samples.split_last()?;
    let mut points = Vec::with_capacity(fit.len());
    (0..columns)
        .map(|column| {
            symrs_core::check_cancelled().ok()?;
            points.clear();
            points.extend(fit.iter().map(|(x, values)| (*x, values[column])));
            interpolate_rational_adaptive(field, &points, (*x, values[column]))
        })
        .collect()
}

fn project_terms<'a, T>(
    field: Zp64,
    poly: &'a Polynomial,
    term: impl Fn(&'a [u32], u64) -> T,
) -> Option<Vec<T>> {
    let mut terms = Vec::with_capacity(poly.term_count());
    for (exponents, coefficient) in poly.terms() {
        symrs_core::check_cancelled().ok()?;
        let value = field.reduce_rational(coefficient)?;
        if value != 0 {
            terms.push(term(exponents, value));
        }
    }
    Some(terms)
}

// Compile the lexicographically sorted sparse stream into nested Horner form.
// Each polynomial may involve a different subset of the system's parameters.
enum Horner {
    Constant(u64),
    Axis(usize, Vec<(u32, Self)>),
}

impl Horner {
    fn compile(field: Zp64, polynomial: &Polynomial, variables: &[Symbol]) -> Option<Self> {
        let slots = polynomial
            .variables()
            .iter()
            .map(|v| variables.binary_search(v).ok())
            .collect::<Option<Vec<_>>>()?;
        let terms = project_terms(field, polynomial, |powers, c| (powers, c))?;
        Some(Self::group(&terms, &slots, 0))
    }

    fn group(terms: &[(&[u32], u64)], slots: &[usize], axis: usize) -> Self {
        if terms.is_empty() {
            return Self::Constant(0);
        }
        let Some(&slot) = slots.get(axis) else {
            return Self::Constant(terms[0].1);
        };
        let groups = terms.chunk_by(|a, b| a.0[axis] == b.0[axis]);
        Self::Axis(
            slot,
            groups
                .map(|group| (group[0].0[axis], Self::group(group, slots, axis + 1)))
                .collect(),
        )
    }

    fn evaluate(&self, field: Zp64, point: &[u64]) -> u64 {
        match self {
            Self::Constant(c) => *c,
            Self::Axis(slot, terms) => {
                horner(field, terms, point[*slot], |p| p.evaluate(field, point))
            }
        }
    }
}

fn horner<T>(field: Zp64, terms: &[(u32, T)], point: u64, coefficient: impl Fn(&T) -> u64) -> u64 {
    let Some(((degree, last), rest)) = terms.split_last() else {
        return 0;
    };
    let mut degree = *degree;
    let mut value = coefficient(last);
    for (next, c) in rest.iter().rev() {
        value = field.add(
            field.mul(value, field.pow(point, u64::from(degree - next))),
            coefficient(c),
        );
        degree = *next;
    }
    if degree == 0 {
        value
    } else {
        field.mul(value, field.pow(point, u64::from(degree)))
    }
}

struct Lift {
    modulus: BigInt,
    functions: Vec<Coefficients<BigInt>>,
}

impl Lift {
    fn new(functions: &[Coefficients<u64>]) -> Self {
        Self {
            modulus: BigInt::one(),
            functions: functions
                .iter()
                .map(|(n, d)| {
                    (
                        vec![BigInt::default(); n.len()],
                        vec![BigInt::default(); d.len()],
                    )
                })
                .collect(),
        }
    }

    fn merge(&mut self, field: Zp64, functions: &[Coefficients<u64>]) {
        let step =
            CrtPrimeStep::new(&self.modulus, field).expect("each prime is used at most once");
        for ((num, den), (new_num, new_den)) in self.functions.iter_mut().zip(functions) {
            for (current, &next) in num.iter_mut().chain(den).zip(new_num.iter().chain(new_den)) {
                *current = step.merge(current, next);
            }
        }
        self.modulus = step.combined_modulus();
    }

    fn reconstruct(&self, variable: Option<&Symbol>) -> Option<Vec<RationalFunction>> {
        let wang = WangReconstruction::new(&self.modulus)?;
        self.functions
            .iter()
            .map(|(n, d)| {
                if let Some(variable) = variable {
                    let polynomial = |residues: &[BigInt]| {
                        let coefficients = residues
                            .iter()
                            .map(|r| wang.recover(r))
                            .collect::<Option<Vec<_>>>()?;
                        Some(UniPolynomial::from_coefficients(coefficients))
                    };
                    polynomial(n)?
                        .to_rational_function(&polynomial(d)?, variable)
                        .ok()
                } else {
                    Some(RationalFunction::from_rational(wang.recover(&n[0])?))
                }
            })
            .collect()
    }
}

struct VerificationBudget {
    remaining: usize,
}

impl VerificationBudget {
    fn charge(&mut self, terms: usize) -> Option<()> {
        symrs_core::check_cancelled().ok()?;
        self.remaining = self.remaining.checked_sub(terms)?;
        Some(())
    }

    fn product(&mut self, a: &Polynomial, b: &Polynomial, one: &Polynomial) -> Option<Polynomial> {
        self.charge(a.term_count().checked_mul(b.term_count())?)?;
        if a == one {
            Some(b.clone())
        } else if b == one {
            Some(a.clone())
        } else {
            a.mul(b).ok()
        }
    }

    fn difference(&mut self, a: &Polynomial, b: &Polynomial) -> Option<Polynomial> {
        self.charge(a.term_count().checked_add(b.term_count())?)?;
        subtract_polynomials(a, b).ok()
    }
}

fn certifies(
    matrix: &ModularMatrix<'_>,
    rhs: &[RationalFunction],
    candidate: &[RationalFunction],
    max_terms: usize,
) -> Option<bool> {
    let mut nonzeros = matrix.entries.iter().copied().peekable();
    let one = Polynomial::one();
    let mut groups = HashMap::<Polynomial, usize>::new();
    let mut fractions: Vec<(Polynomial, Polynomial)> = Vec::new();
    for (row, expected) in rhs.iter().enumerate() {
        let mut budget = VerificationBudget {
            remaining: max_terms,
        };
        budget.charge(expected.numerator().term_count())?;
        budget.charge(expected.denominator().term_count())?;
        let mut residual = expected.numerator().clone();
        let mut denominator = expected.denominator().clone();
        // Cancel equal-denominator terms before expanding products. Keep first-column
        // order for reproducible budget decisions regardless of hash iteration order.
        groups.clear();
        while nonzeros.peek().is_some_and(|entry| entry.0 == row) {
            let (_, col, a) = nonzeros.next()?;
            let x = &candidate[col];
            if x.is_zero() {
                continue;
            }
            let n = budget.product(a.numerator(), x.numerator(), &one)?;
            let d = budget.product(a.denominator(), x.denominator(), &one)?;
            if denominator == d {
                residual = budget.difference(&residual, &n)?;
            } else if let Some(&index) = groups.get(&d) {
                let (sum, _) = &mut fractions[index];
                budget.charge(sum.term_count().checked_add(n.term_count())?)?;
                *sum = sum.add(&n);
            } else {
                budget.charge(d.term_count())?;
                groups.insert(d.clone(), fractions.len());
                fractions.push((n, d));
            }
        }
        for (n, d) in fractions.drain(..) {
            if n.is_zero() {
                continue;
            }
            if residual.is_zero() {
                residual = budget.difference(&residual, &n)?;
                denominator = d;
            } else {
                let left = budget.product(&residual, &d, &one)?;
                let right = budget.product(&n, &denominator, &one)?;
                residual = budget.difference(&left, &right)?;
                denominator = budget.product(&denominator, &d, &one)?;
            }
        }
        if !residual.is_zero() {
            return Some(false);
        }
    }
    Some(true)
}

#[cfg(test)]
mod tests {
    use num_rational::BigRational;

    use super::super::{
        solve_sparse_rational_modular, solve_sparse_rational_modular_with_limits,
        solve_sparse_rational_modular_with_primes,
    };
    use super::*;
    use crate::{SparseRationalFunctionMatrix, modular::PrimePool};

    fn integer(value: i64) -> RationalFunction {
        RationalFunction::from_rational(BigRational::from_integer(value.into()))
    }

    #[test]
    fn pivot_minor_survives_bad_primes_and_huge_column_gaps() {
        let p = BigInt::from(large_primes(1).next().unwrap());
        let multiple = RationalFunction::from_rational(BigRational::from_integer(p));
        let last = usize::MAX - 1;
        let matrix = SparseRationalFunctionMatrix::from_triplets_with_limits(
            3,
            usize::MAX,
            [(0, last, multiple), (1, 0, integer(2)), (2, 0, integer(1))],
            crate::SparseMatrixLimits::unbounded(),
        )
        .unwrap();
        assert_eq!(
            matrix.try_modular_pivot_minor(),
            Some((vec![0, 1], vec![0, last]))
        );
        let token = symrs_core::CancellationToken::new();
        token.cancel();
        assert_eq!(
            symrs_core::with_cancellation(&token, || matrix.try_modular_pivot_minor()),
            None
        );
    }

    #[test]
    fn pivot_minor_prefers_constant_columns_over_a_parameter() {
        let x = RationalFunction::variable(Symbol::new("x"));
        let matrix = SparseRationalFunctionMatrix::from_rows(vec![
            vec![x, integer(1), integer(0)],
            vec![integer(0), integer(1), integer(2)],
        ])
        .unwrap();
        assert_eq!(
            matrix.try_modular_pivot_minor(),
            Some((vec![0, 1], vec![1, 2]))
        );
    }

    #[test]
    fn unbounded_interpolation_is_lazy_and_observes_cancellation() {
        let a = SparseRationalFunctionMatrix::identity(1).unwrap();
        let rhs = [RationalFunction::variable(Symbol::new("x"))];
        let solve =
            || solve_sparse_rational_modular_with_limits(&a, &rhs, ModularSolveLimits::unbounded());
        assert_eq!(solve(), Some(rhs.to_vec()));
        let token = symrs_core::CancellationToken::new();
        token.cancel();
        assert_eq!(symrs_core::with_cancellation(&token, solve), None);
    }

    fn scaled_rank_one_update(
        variables: usize,
        scaled_row: usize,
        scale: &RationalFunction,
    ) -> (SparseRationalFunctionMatrix, RationalFunction) {
        let sum = (0..variables).fold(integer(0), |sum, i| {
            sum.add(&RationalFunction::variable(Symbol::new(format!("x{i}"))))
                .unwrap()
        });
        let mut entries = Vec::new();
        for (i, u) in [sum.clone(), integer(1), integer(1), integer(1)]
            .into_iter()
            .enumerate()
        {
            for j in 0..4 {
                let mut value = if i == j {
                    u.add(&integer(1)).unwrap()
                } else {
                    u.clone()
                };
                if i == scaled_row {
                    value = value.div(scale).unwrap();
                }
                entries.push((i, j, value));
            }
        }
        let matrix = SparseRationalFunctionMatrix::from_triplets(4, 4, entries).unwrap();
        (matrix, sum)
    }

    #[test]
    fn determinant_certifies_a_shared_row_denominator_once() {
        let t = RationalFunction::variable(Symbol::new("t"));
        let scale = t.pow(2).unwrap().add(&integer(1)).unwrap();
        let (unscaled, _) = scaled_rank_one_update(6, 1, &integer(1));
        let base = DeterminantBounds::new(&unscaled.modular_input(), 6).unwrap();
        for row in [0, 1] {
            let (matrix, sum) = scaled_rank_one_update(6, row, &scale);
            let expected = sum.add(&integer(4)).unwrap().div(&scale).unwrap();
            let view = matrix.modular_input();
            let variables = input_variables(&view, &[]);
            let bounds = DeterminantBounds::new(&view, variables.len()).unwrap();
            assert_eq!((bounds.degree, bounds.scale_degree), (1, 2));
            assert_eq!(bounds.bits, base.bits + 1);
            let limits = BlackBoxReconstructLimits::default().with_max_samples_per_prime(120);
            assert_eq!(
                view.certifies_determinant(&variables, &expected, bounds, limits),
                Some(true)
            );
            assert_eq!(matrix.try_modular_determinant(), Some(expected));
        }
    }

    #[test]
    fn determinant_handles_partial_overlap_and_repeated_lcm_factors() {
        let x = RationalFunction::variable(Symbol::new("x"))
            .add(&integer(1))
            .unwrap();
        let y = RationalFunction::variable(Symbol::new("y"))
            .add(&integer(3).reciprocal().unwrap())
            .unwrap();
        let z = RationalFunction::variable(Symbol::new("z"))
            .add(&integer(1))
            .unwrap();
        let mut denominators = [
            x.mul(&y).unwrap(),
            y.mul(&z).unwrap(),
            x.mul(&z).unwrap(),
            y.pow(2).unwrap(),
        ];
        for _ in 0..2 {
            let mut entries = Vec::new();
            let mut expected = integer(0);
            for (j, d) in denominators.iter().enumerate() {
                let value = d.reciprocal().unwrap();
                expected = expected.add(&value).unwrap();
                entries.push((0, j, value));
                if j != 0 {
                    entries.extend([(j, 0, integer(-1)), (j, j, integer(1))]);
                }
            }
            let matrix = SparseRationalFunctionMatrix::from_triplets(4, 4, entries).unwrap();
            let bounds = DeterminantBounds::new(&matrix.modular_input(), 3).unwrap();
            assert_eq!((bounds.degree, bounds.scale_degree), (2, 4));
            assert_eq!(matrix.try_modular_determinant(), Some(expected));
            denominators.reverse();
        }
    }

    #[test]
    fn determinant_declines_large_simplices_before_reconstruction() {
        let t = RationalFunction::variable(Symbol::new("t"));
        for (variables, row, power) in [(64, 1, 2), (64, 2, 1), (96, 3, 3)] {
            let scale = t.pow(power).unwrap().add(&integer(1)).unwrap();
            let (matrix, _) = scaled_rank_one_update(variables, row, &scale);
            assert!(DeterminantBounds::new(&matrix.modular_input(), variables + 1).is_none());
            assert_eq!(matrix.try_modular_determinant(), None);
        }
    }

    #[test]
    fn simplex_counts_are_exact_until_the_result_overflows() {
        assert_eq!(simplex_size(65, 3), Some(50_116));
        assert_eq!(simplex_size(usize::MAX, 1), None);
        assert_eq!(simplex_size(100, 100), None);
        #[cfg(target_pointer_width = "64")]
        {
            assert_eq!(simplex_size(34, 33), Some(14_226_520_737_620_288_370));
            assert_eq!(simplex_size(34, 34), None);
        }
    }

    #[test]
    fn determinant_certificate_rejects_an_entire_false_prime_image() {
        let x = RationalFunction::variable(Symbol::new("x"));
        let y = RationalFunction::variable(Symbol::new("y"));
        let p = BigInt::from(large_primes(1).next().unwrap());
        let scale = RationalFunction::from_rational(BigRational::new(p, 3.into()));
        let a = SparseRationalFunctionMatrix::from_triplets(
            4,
            4,
            [
                (1, 0, scale.clone()),
                (0, 1, x.clone()),
                (2, 2, y.reciprocal().unwrap()),
                (3, 3, integer(1)),
            ],
        )
        .unwrap();
        let expected = scale.mul(&x).unwrap().div(&y).unwrap().neg();
        let view = a.modular_input();
        let variables = input_variables(&view, &[]);
        let bounds = DeterminantBounds::new(&view, variables.len()).unwrap();
        let certify = |value: &RationalFunction, limits| {
            view.certifies_determinant(&variables, value, bounds, limits)
        };
        assert_eq!(
            certify(&integer(0), BlackBoxReconstructLimits::new(1, 8)),
            None
        );
        assert_eq!(
            certify(&integer(0), BlackBoxReconstructLimits::default()),
            Some(false)
        );
        assert_eq!(
            certify(
                &expected,
                BlackBoxReconstructLimits::default().with_max_samples_per_prime(2)
            ),
            None
        );
        assert_eq!(a.try_modular_determinant(), Some(expected.clone()));
        assert_eq!(a.to_dense().unwrap().determinant(), Ok(expected));
    }

    #[test]
    fn probe_plan_rejects_malformed_points_and_uncertified_candidates() {
        let x = RationalFunction::variable(Symbol::new("x"));
        let a = SparseRationalFunctionMatrix::from_triplets(1, 1, [(0, 0, x.clone())]).unwrap();
        let rhs = [x];
        let plan = SparseRationalProbePlan::new(&a, &rhs).unwrap();
        let projected = plan.project(Zp64::new(7).unwrap()).unwrap();
        assert_eq!(projected.solve(&[]), None);
        assert_eq!(projected.solve(&[7]), None);
        assert_eq!(projected.solve(&[0]), None);
        assert_eq!(projected.solve(&[1]), Some(vec![1]));
        assert!(!plan.certifies(&[], 100));
        assert!(!plan.certifies(&[integer(1)], 0));
        assert!(plan.certifies(&[integer(1)], 100));
    }

    #[test]
    fn certification_cancels_distant_denominators_before_expanding() {
        let t = RationalFunction::variable(Symbol::new("t"));
        let k = 29;
        let size = 2 * k;
        let mut entries: Vec<_> = (0..size).map(|i| (i + 1, i, integer(1))).collect();
        for i in 0..k {
            let d = t.pow(1_u32 << (i + 1)).unwrap().add(&integer(1)).unwrap();
            let a = d.reciprocal().unwrap();
            entries.push((0, i, a.clone()));
            entries.push((0, i + k, a.neg()));
        }
        let matrix = SparseRationalFunctionMatrix::from_triplets(size + 1, size, entries).unwrap();
        let mut rhs = vec![integer(1); size + 1];
        rhs[0] = integer(0);
        let primes = PrimePool::new(&[7]).unwrap();
        let limits = ModularSolveLimits::new(1, 0).with_max_verification_terms(512);
        assert_eq!(
            solve_sparse_rational_modular_with_primes(&matrix, &rhs, limits, &primes),
            Some(vec![integer(1); size])
        );
        // This change vanishes in the supplied field but not in the exact row.
        rhs[0] = integer(7);
        assert!(
            solve_sparse_rational_modular_with_primes(&matrix, &rhs, limits, &primes).is_none()
        );
    }

    #[test]
    fn certification_checks_term_bounds_before_multiplication() {
        let t = RationalFunction::variable(Symbol::new("t"));
        let a = t.add(&integer(1)).unwrap().reciprocal().unwrap();
        let b = t.add(&integer(2)).unwrap().reciprocal().unwrap();
        let rhs = [a.add(&b).unwrap(), integer(1), integer(1)];
        let matrix = SparseRationalFunctionMatrix::from_triplets(
            3,
            2,
            [(0, 0, a), (0, 1, b), (1, 0, integer(1)), (2, 1, integer(1))],
        )
        .unwrap();
        let primes = PrimePool::new(&[7]).unwrap();
        let solve = |terms| {
            let limits = ModularSolveLimits::new(1, 0).with_max_verification_terms(terms);
            solve_sparse_rational_modular_with_primes(&matrix, &rhs, limits, &primes)
        };
        assert_eq!(solve(0), None);
        assert_eq!(solve(15), None);
        assert_eq!(solve(128), Some(vec![integer(1); 2]));
    }

    #[test]
    fn never_accepts_a_solution_that_only_holds_modulo_a_prime() {
        let a = SparseRationalFunctionMatrix::identity(1).unwrap();
        let prime = large_primes(1).next().unwrap();
        let rhs =
            RationalFunction::from_rational(BigRational::from_integer(BigInt::from(prime) + 1));
        assert_eq!(
            solve_sparse_rational_modular_with_limits(
                &a,
                std::slice::from_ref(&rhs),
                ModularSolveLimits::new(1, 0)
            ),
            None,
        );
        assert_eq!(
            solve_sparse_rational_modular(&a, std::slice::from_ref(&rhs)),
            Some(vec![rhs.clone()])
        );
        let rhs = RationalFunction::from_rational(BigRational::new(1.into(), prime.into()));
        assert_eq!(
            solve_sparse_rational_modular(&a, std::slice::from_ref(&rhs)),
            Some(vec![rhs.clone()])
        );
    }

    #[test]
    fn handles_consistent_rectangular_and_rank_deficient_systems() {
        let prime = large_primes(1).next().unwrap();
        let q = RationalFunction::from_rational(BigRational::from_integer(prime.into()));
        let a = SparseRationalFunctionMatrix::from_triplets(
            2,
            3,
            [(0, 0, q.clone()), (0, 1, integer(1))],
        )
        .unwrap();
        assert_eq!(
            solve_sparse_rational_modular(&a, &[q, integer(0)]),
            Some(vec![integer(1), integer(0), integer(0)]),
        );
        assert!(solve_sparse_rational_modular(&a, &[integer(0), integer(1)]).is_none());
        assert!(solve_sparse_rational_modular(&a, &[]).is_none());
    }

    #[test]
    fn lifts_nontrivial_parameter_coefficients_across_multiple_primes() {
        let t = RationalFunction::variable(Symbol::new("t"));
        let wide = BigInt::one() << 100u32;
        let rational =
            RationalFunction::from_rational(BigRational::new(wide.clone() + 1, wide + 3));
        let expected = t
            .pow(6)
            .unwrap()
            .add(&rational)
            .unwrap()
            .div(&t.add(&integer(7)).unwrap())
            .unwrap();
        let a = SparseRationalFunctionMatrix::identity(1).unwrap();
        let rhs = std::slice::from_ref(&expected);
        assert!(
            solve_sparse_rational_modular_with_limits(&a, rhs, ModularSolveLimits::new(3, 10))
                .is_none()
        );
        assert!(
            solve_sparse_rational_modular_with_limits(&a, rhs, ModularSolveLimits::new(8, 6))
                .is_none()
        );
        assert_eq!(solve_sparse_rational_modular(&a, rhs), Some(vec![expected]));
    }

    #[test]
    fn skips_a_singular_point_and_certifies_rational_function_rows() {
        let t = RationalFunction::variable(Symbol::new("t"));
        let field = Zp64::new(large_primes(1).next().unwrap()).unwrap();
        let first = evaluation_points(field).next().unwrap();
        let factor = t.sub(&integer(first as i64)).unwrap();
        let expected = t.add(&integer(2)).unwrap().reciprocal().unwrap();
        let a =
            SparseRationalFunctionMatrix::from_triplets(1, 1, [(0, 0, factor.clone())]).unwrap();
        let rhs = factor.mul(&expected).unwrap();
        assert_eq!(
            solve_sparse_rational_modular(&a, &[rhs]),
            Some(vec![expected])
        );

        let with_pole = factor.reciprocal().unwrap();
        let identity = SparseRationalFunctionMatrix::identity(1).unwrap();
        assert_eq!(
            solve_sparse_rational_modular(&identity, std::slice::from_ref(&with_pole)),
            Some(vec![with_pole.clone()]),
        );

        let y = RationalFunction::variable(Symbol::new("y"));
        let mixed = y.div(&factor).unwrap();
        assert_eq!(solve_sparse_rational_modular(&a, &[y]), Some(vec![mixed]));
    }

    #[test]
    fn parallel_samples_preserve_poles_rank_changes_and_fit_limits() {
        let t = RationalFunction::variable(Symbol::new("t"));
        let field = Zp64::new(large_primes(1).next().unwrap()).unwrap();
        let mut points = evaluation_points(field);
        let at =
            |point: u64| RationalFunction::from_rational(BigRational::from_integer(point.into()));
        let pole = t.sub(&at(points.next().unwrap())).unwrap();
        let rank_drop = t.sub(&at(points.next().unwrap())).unwrap();
        let expected = t.pow(6).unwrap().div(&pole).unwrap();
        let size = MIN_PARALLEL_ENTRIES;
        let matrix = SparseRationalFunctionMatrix::from_triplets(
            size,
            size,
            (0..size).map(|i| {
                (
                    i,
                    i,
                    if i == 0 {
                        rank_drop.clone()
                    } else {
                        integer(1)
                    },
                )
            }),
        )
        .unwrap();
        let mut rhs = vec![expected.clone(); size];
        rhs[0] = rank_drop.mul(&expected).unwrap();

        for threads in [1, 4] {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap();
            pool.install(|| {
                assert_eq!(
                    solve_sparse_rational_modular_with_limits(
                        &matrix,
                        &rhs,
                        ModularSolveLimits::new(1, 3)
                    ),
                    None,
                );
                assert_eq!(
                    solve_sparse_rational_modular_with_limits(
                        &matrix,
                        &rhs,
                        ModularSolveLimits::new(6, 10)
                    ),
                    Some(vec![expected.clone(); size]),
                );
            });
        }
    }

    #[test]
    fn tiny_field_final_fit_is_deterministic_across_thread_counts() {
        let t = RationalFunction::variable(Symbol::new("t"));
        let size = MIN_PARALLEL_ENTRIES;
        let matrix = SparseRationalFunctionMatrix::identity(size).unwrap();
        let expected = vec![t.pow(3).unwrap().add(&t).unwrap(); size];
        let primes = PrimePool::new(&[5]).unwrap();
        let limits = ModularSolveLimits::new(1, 8);
        for threads in [1, 4] {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap();
            assert_eq!(
                pool.install(|| solve_sparse_rational_modular_with_primes(
                    &matrix, &expected, limits, &primes
                )),
                Some(expected.clone())
            );
        }
    }

    #[test]
    fn multivariate_cyclic_system_recovers_nonconstant_determinant() {
        let x: Vec<_> = (0..4)
            .map(|i| RationalFunction::variable(Symbol::new(format!("p{i}"))))
            .collect();
        let entries = x
            .iter()
            .enumerate()
            .flat_map(|(i, v)| [(i, i, v.clone()), (i, (i + 1) % 4, integer(1))]);
        let matrix = SparseRationalFunctionMatrix::from_triplets(4, 4, entries).unwrap();
        let rhs = vec![integer(0), integer(0), integer(0), integer(1)];
        let solution = solve_sparse_rational_modular(&matrix, &rhs).unwrap();
        let determinant = x
            .iter()
            .fold(integer(1), |p, v| p.mul(v).unwrap())
            .sub(&integer(1))
            .unwrap();
        assert_eq!(solution[0], determinant.reciprocal().unwrap().neg());
        assert_eq!(
            certifies(&matrix.modular_input(), &rhs, &solution, 10_000),
            Some(true)
        );
        for limits in [
            ModularSolveLimits::new(1, 6),
            ModularSolveLimits::new(1, 7).with_max_terms(1),
            ModularSolveLimits::new(1, 7).with_max_samples_per_prime(3),
            ModularSolveLimits::new(1, 7).with_max_verification_terms(1),
        ] {
            assert_eq!(
                solve_sparse_rational_modular_with_limits(&matrix, &rhs, limits),
                None
            );
        }
    }

    #[test]
    fn multivariate_rational_systems_scale_and_certify_exactly() {
        for (size, arity) in [(4, 3), (6, 4), (8, 5)] {
            let vars: Vec<_> = (0..arity)
                .map(|i| RationalFunction::variable(Symbol::new(format!("u{i}"))))
                .collect();
            let x = |i: usize| &vars[i % arity];
            let denominator = x(0).mul(x(1)).unwrap().add(x(2)).unwrap();
            let expected: Vec<_> = (0..size)
                .map(|i| {
                    x(i).pow(3)
                        .unwrap()
                        .add(&x(i + 1).mul(x(i + 2)).unwrap())
                        .unwrap()
                        .add(&integer(i as i64 + 1))
                        .unwrap()
                        .div(&denominator)
                        .unwrap()
                })
                .collect();
            let mut rows = Vec::new();
            let mut rhs = vec![integer(0); size];
            for (i, b) in rhs.iter_mut().enumerate() {
                for (col, value) in [
                    (i, x(i).add(&integer(3)).unwrap()),
                    (
                        (i + 1) % size,
                        x(i + 2).add(&integer(1)).unwrap().reciprocal().unwrap(),
                    ),
                    ((i + size - 1) % size, x(i + 1).mul(x(i + 3)).unwrap()),
                ] {
                    *b = b.add(&value.mul(&expected[col]).unwrap()).unwrap();
                    rows.push((i, col, value));
                }
            }
            let matrix = SparseRationalFunctionMatrix::from_triplets(size, size, rows).unwrap();
            let start = std::time::Instant::now();
            let result = solve_sparse_rational_modular(&matrix, &rhs).unwrap();
            eprintln!("{size}x{size}, {arity} variables: {:?}", start.elapsed());
            assert_eq!(result, expected);
            assert_eq!(
                certifies(&matrix.modular_input(), &rhs, &result, 1_000_000),
                Some(true)
            );
        }
    }

    #[test]
    fn multivariate_rank_loss_and_false_prime_identity() {
        let x = RationalFunction::variable(Symbol::new("x"));
        let y = RationalFunction::variable(Symbol::new("y"));
        let matrix =
            SparseRationalFunctionMatrix::from_triplets(1, 1, [(0, 0, x.clone())]).unwrap();
        let primes = PrimePool::new(&[1_000_003]).unwrap();
        let solve = |rhs: RationalFunction| {
            solve_sparse_rational_modular_with_primes(
                &matrix,
                &[rhs],
                ModularSolveLimits::new(1, 5),
                &primes,
            )
        };
        // The zero anchor loses rank, but a shifted line recovers the generic solution.
        assert_eq!(solve(x.mul(&y).unwrap()), Some(vec![y.clone()]));
        assert_eq!(
            solve(x.mul(&y).unwrap().add(&integer(1_000_003)).unwrap()),
            None
        );
        let deficient =
            SparseRationalFunctionMatrix::from_triplets(2, 2, [(0, 0, x.clone()), (0, 1, y)])
                .unwrap();
        assert_eq!(
            solve_sparse_rational_modular(&deficient, &[x, integer(0)]),
            None
        );
    }
}
