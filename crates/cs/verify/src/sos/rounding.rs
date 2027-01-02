//! Exact recovery of a positive semidefinite Gram form from a numerical candidate.

use std::collections::{BTreeMap, BTreeSet};

use num_bigint::BigInt;
use num_rational::BigRational as Q;
use num_traits::{One, Signed, Zero};
use symrs::math::solving::real_geometry::{CadLimits, sos::SosCertificate as ExactGram};
use symrs::{Polynomial, Symbol};

use crate::polynomial::{PolynomialLimits, Work};

use super::affine::{reduce, round_rational};
use super::basis::{Terms, add_powers, terms_in};
use super::{Result, SosCertificate, SosError, validate_polynomial, validate_variables};

/// Bounds Gram dimension, dyadic precision and rational row-space reconstruction.
#[derive(Clone, Copy, Debug)]
pub struct GramRoundingLimits {
    max_dimension: usize,
    max_precision_bits: u32,
    polynomial: PolynomialLimits,
}

impl GramRoundingLimits {
    /// Remove search budgets; rounding stops once the input is represented exactly.
    #[must_use]
    pub const fn unbounded() -> Self {
        Self {
            max_dimension: usize::MAX,
            max_precision_bits: u32::MAX,
            polynomial: PolynomialLimits::unbounded(),
        }
    }

    #[must_use]
    pub const fn with_polynomial_limits(mut self, limits: PolynomialLimits) -> Self {
        self.polynomial = limits;
        self
    }

    #[must_use]
    pub const fn with_max_dimension(mut self, value: usize) -> Self {
        self.max_dimension = value;
        self
    }

    #[must_use]
    pub const fn with_max_precision_bits(mut self, value: u32) -> Self {
        self.max_precision_bits = value;
        self
    }
}

impl Default for GramRoundingLimits {
    fn default() -> Self {
        Self {
            max_dimension: 2048,
            polynomial: super::SosOptions::default().polynomial_limits(),
            max_precision_bits: 128,
        }
    }
}

/// Monomial basis input for rounding a Gram matrix of a polynomial matrix.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum MatrixGramBasis<'a> {
    /// Exponent vectors in `[variables..., aux_coords...]` or in base `variables` only.
    Exponents(&'a [Vec<u32>]),
    /// Explicit `(realified_component_index, base_exponents)` pairs.
    Indexed(&'a [(usize, Vec<u32>)]),
}

/// Recover an exact SOS for a symmetric or Hermitian polynomial matrix from an
/// approximate Gram matrix, supporting both natural base variables (e.g., `[r]`)
/// and explicitly lifted coordinate variables. A full set of caller-named vector
/// coordinates absent from the matrix is interpreted in the supplied order.
///
/// # Errors
/// Returns an error for malformed or nonfinite input, non-Hermitian matrices,
/// inconsistent basis/variable dimensions, or exhausted work limits.
pub fn round_matrix_gram(
    matrix: &symrs::SymbolicExprMatrix,
    variables: &[Symbol],
    basis: MatrixGramBasis<'_>,
    approximate: &[Vec<f64>],
    limits: GramRoundingLimits,
) -> Result<Option<SosCertificate>> {
    validate_variables(variables)?;
    let (form, aux_coords) = super::matrix::quadratic_form_with_coordinates(matrix, &[], &[])?;
    let aux_present = aux_coords.iter().filter(|c| variables.contains(c)).count();
    if aux_present == aux_coords.len() {
        return match basis {
            MatrixGramBasis::Exponents(exps) => {
                round_gram(&form, variables, exps, approximate, limits)
            }
            MatrixGramBasis::Indexed(_) => Err(SosError::Input(
                "indexed matrix basis requires base variables without lifted coordinates",
            )),
        };
    }
    if aux_present != 0 {
        return Err(SosError::Input(
            "inconsistent Gram basis, matrix, or variables",
        ));
    }
    // Explicit vector coordinates are bound names. Normalize them to the same
    // fresh symbols used by matrix replay, regardless of the caller’s spelling.
    if let MatrixGramBasis::Exponents(exps) = basis
        && exps.first().is_some_and(|row| row.len() == variables.len())
    {
        let mut normalized = variables.to_vec();
        let slots: Vec<_> = normalized
            .iter_mut()
            .filter(|v| !form.variables().contains(v))
            .collect();
        if slots.len() == aux_coords.len() {
            for (slot, coord) in slots.into_iter().zip(aux_coords) {
                *slot = coord;
            }
            return round_gram(&form, &normalized, exps, approximate, limits);
        }
    }
    let base_len = variables.len();
    let dim = aux_coords.len();
    let mut lifted_vars = Vec::with_capacity(base_len + dim);
    lifted_vars.extend_from_slice(variables);
    lifted_vars.extend_from_slice(&aux_coords);
    match basis {
        MatrixGramBasis::Indexed(pairs) => {
            let lifted = lift_indexed_basis(pairs, base_len, dim)?;
            round_gram(&form, &lifted_vars, &lifted, approximate, limits)
        }
        MatrixGramBasis::Exponents(exps) => round_matrix_exponents(
            &form,
            &lifted_vars,
            base_len,
            dim,
            exps,
            approximate,
            limits,
        ),
    }
}

fn lift_indexed_basis(
    pairs: &[(usize, Vec<u32>)],
    base_len: usize,
    dim: usize,
) -> Result<Vec<Vec<u32>>> {
    super::check_workspace::<u32>(pairs.len(), base_len + dim)?;
    let mut lifted = Vec::with_capacity(pairs.len());
    for (component, powers) in pairs {
        if *component >= dim || powers.len() != base_len {
            return Err(SosError::Input(
                "inconsistent Gram basis, matrix, or variables",
            ));
        }
        lifted.push(lift_monomial(powers, *component, dim));
    }
    Ok(lifted)
}

fn round_matrix_exponents(
    form: &Polynomial,
    lifted_vars: &[Symbol],
    base_len: usize,
    dim: usize,
    exps: &[Vec<u32>],
    approximate: &[Vec<f64>],
    limits: GramRoundingLimits,
) -> Result<Option<SosCertificate>> {
    let Some(first) = exps.first() else {
        return Err(SosError::Input(
            "inconsistent Gram basis, matrix, or variables",
        ));
    };
    let row_len = first.len();
    if exps.iter().any(|row| row.len() != row_len) {
        return Err(SosError::Input(
            "inconsistent Gram basis, matrix, or variables",
        ));
    }
    if row_len == base_len + dim {
        return round_gram(form, lifted_vars, exps, approximate, limits);
    }
    if row_len != base_len {
        return Err(SosError::Input(
            "inconsistent Gram basis, matrix, or variables",
        ));
    }
    let gram_dim = approximate.len();
    super::check_workspace::<u32>(gram_dim, lifted_vars.len())?;
    if exps.len() == gram_dim && exps.len() == dim {
        let lifted: Vec<_> = exps
            .iter()
            .enumerate()
            .map(|(comp, powers)| lift_monomial(powers, comp, dim))
            .collect();
        return round_gram(form, lifted_vars, &lifted, approximate, limits);
    }
    if exps.len().checked_mul(dim) == Some(gram_dim) {
        let mut by_component = Vec::with_capacity(gram_dim);
        for comp in 0..dim {
            for powers in exps {
                by_component.push(lift_monomial(powers, comp, dim));
            }
        }
        if let Some(cert) = round_gram(form, lifted_vars, &by_component, approximate, limits)? {
            return Ok(Some(cert));
        }
        if dim > 1 && exps.len() > 1 {
            let mut by_monomial = Vec::with_capacity(gram_dim);
            for powers in exps {
                for comp in 0..dim {
                    by_monomial.push(lift_monomial(powers, comp, dim));
                }
            }
            return round_gram(form, lifted_vars, &by_monomial, approximate, limits);
        }
        return Ok(None);
    }
    Err(SosError::Input(
        "inconsistent Gram basis, matrix, or variables",
    ))
}

fn lift_monomial(powers: &[u32], component: usize, dim: usize) -> Vec<u32> {
    let mut row = Vec::with_capacity(powers.len() + dim);
    row.extend_from_slice(powers);
    row.resize(powers.len() + dim, 0);
    row[powers.len() + component] = 1;
    row
}

/// Round the symmetric part of an approximate Gram matrix, project onto
/// `mᵀ Q m = polynomial` in the Frobenius metric, and certify `Q ⪰ 0` exactly.
/// If dyadic rounding misses a singular solution, use diagonal pivoting to
/// propose a rational row space and solve the coefficient equations there.
///
/// The basis consists of distinct monomials in `variables` order. `Ok(None)`
/// means no certificate was recovered within the search limits, not that
/// the polynomial has no SOS representation.
///
/// # Errors
/// Returns an error for malformed or nonfinite input or exhausted work limits.
pub fn round_gram(
    polynomial: &Polynomial,
    variables: &[Symbol],
    basis: &[Vec<u32>],
    approximate: &[Vec<f64>],
    limits: GramRoundingLimits,
) -> Result<Option<SosCertificate>> {
    let mut work = Work::new(limits.polynomial);
    validate_polynomial(polynomial, &mut work)?;
    validate_variables(variables)?;
    validate_basis(polynomial, variables, basis, limits)?;
    check_gram_workspace(basis.len(), variables.len())?;
    let candidate = pack_candidate(basis.len(), approximate, &mut work)?;
    let target = terms_in(polynomial, variables);
    let Some(projection) = Projection::for_basis(basis, &target)? else {
        return Ok(None);
    };
    projection.recover_checked(
        polynomial,
        variables,
        basis,
        &candidate,
        limits.max_precision_bits,
        &mut work,
    )
}

pub(super) fn check_gram_workspace(n: usize, variables: usize) -> Result<()> {
    super::check_workspace::<Q>(n, n)?;
    super::check_workspace::<u32>(super::gram_columns(n)?, variables)
}

pub(super) fn pack_candidate(
    n: usize,
    approximate: &[Vec<f64>],
    work: &mut Work,
) -> Result<Vec<Q>> {
    if approximate.len() != n || approximate.iter().any(|row| row.len() != n) {
        return Err(SosError::Input("inconsistent Gram matrix dimensions"));
    }
    work.charge(n.saturating_mul(n))?;
    let dyadic = |i: usize, j: usize| -> Result<Q> {
        symrs_core::check_cancelled()?;
        Q::from_float(approximate[i][j]).ok_or(SosError::Input("nonfinite Gram entry"))
    };
    upper_triangle(n)
        .map(|(i, j)| Ok((dyadic(i, j)? + dyadic(j, i)?) / Q::from_integer(2.into())))
        .collect()
}

/// In packed order a column comprises the monomial it contributes to and
/// its Frobenius multiplicity (one diagonal / two symmetric entries).
pub(super) struct Projection {
    rows: Vec<ProjectionRow>,
    size: usize,
}

struct ProjectionRow {
    indices: Vec<(usize, u32)>,
    total_weight: Q,
    target: Q,
}

impl Projection {
    pub(super) fn for_basis(basis: &[Vec<u32>], target: &Terms) -> Result<Option<Self>> {
        let columns = upper_triangle(basis.len())
            .map(|(i, j)| (add_powers(&basis[i], &basis[j]), weight(i, j)));
        Self::new(columns, target)
    }

    pub(super) fn new(
        columns: impl IntoIterator<Item = (Vec<u32>, u32)>,
        target: &Terms,
    ) -> Result<Option<Self>> {
        let mut groups = BTreeMap::<_, Vec<_>>::new();
        let mut size = 0;
        for (powers, weight) in columns {
            symrs_core::check_cancelled()?;
            groups.entry(powers).or_default().push((size, weight));
            size += 1;
        }
        if target
            .iter()
            .any(|(powers, c)| !c.is_zero() && !groups.contains_key(powers))
        {
            return Ok(None);
        }
        let rows = groups
            .into_iter()
            .map(|(powers, indices)| ProjectionRow {
                total_weight: Q::from_integer(indices.iter().map(|&(_, w)| w).sum::<u32>().into()),
                target: target.get(&powers).cloned().unwrap_or_default(),
                indices,
            })
            .collect();
        Ok(Some(Self { rows, size }))
    }

    pub(super) fn equations(&self) -> impl ExactSizeIterator<Item = (&Q, &[(usize, u32)])> {
        self.rows
            .iter()
            .map(|row| (&row.target, row.indices.as_slice()))
    }

    pub(super) fn recover_checked(
        &self,
        polynomial: &Polynomial,
        variables: &[Symbol],
        basis: &[Vec<u32>],
        candidate: &[Q],
        max_bits: u32,
        work: &mut Work,
    ) -> Result<Option<SosCertificate>> {
        let Some(certificate) = self.recover(variables, basis, candidate, max_bits, work)? else {
            return Ok(None);
        };
        let expanded = super::expand_sos(&certificate, work)?;
        Ok(super::same_polynomial(polynomial, &expanded, work)?.then_some(certificate))
    }

    pub(super) fn recover(
        &self,
        variables: &[Symbol],
        basis: &[Vec<u32>],
        candidate: &[Q],
        max_bits: u32,
        work: &mut Work,
    ) -> Result<Option<SosCertificate>> {
        assert_eq!(candidate.len(), self.size);
        let mut bits = 0u32;
        loop {
            work.charge(self.size)?;
            let mut rounded = candidate
                .iter()
                .map(|x| {
                    symrs_core::check_cancelled()?;
                    Ok(round_dyadic(x, bits))
                })
                .collect::<Result<Vec<_>>>()?;
            // A finer dyadic grid cannot change an exactly represented candidate.
            let exact = rounded == candidate;
            self.project(&mut rounded, work)?;
            if let Some(certificate) = factor(variables, basis, &rounded, work)? {
                return Ok(Some(certificate));
            }
            if self.rows.len() == self.size || max_bits == 0 {
                return Ok(None);
            }
            if exact || bits == max_bits {
                return self.recover_face(variables, basis, &rounded, max_bits, work);
            }
            bits = bits.saturating_mul(2).max(1).min(max_bits);
        }
    }

    // Pivoting leaves the active Schur complement and transforms the pivot
    // rows into a basis of the row space, with identity on the pivot columns.
    // The rank threshold only proposes a face; it never certifies positivity.
    fn recover_face(
        &self,
        variables: &[Symbol],
        basis: &[Vec<u32>],
        projected: &[Q],
        max_bits: u32,
        work: &mut Work,
    ) -> Result<Option<SosCertificate>> {
        let n = basis.len();
        let original = unpack(n, projected, work)?;
        let mut matrix = original.clone();
        let mut active: Vec<_> = (0..n).collect();
        let mut pivots = Vec::new();
        let mut previous = Vec::new();
        let mut threshold = (0..n)
            .map(|i| matrix[i][i].abs())
            .max()
            .expect("nonempty Gram basis")
            / BigInt::from(2);
        // Distinct fractions of denominator ≤ B are separated by at least
        // 1/B². Do not infer more precision than the input mantissa carries.
        for bits in 1..=max_bits.min(f64::MANTISSA_DIGITS / 2) {
            threshold /= BigInt::from(4);
            while let Some(&pivot) = active.iter().max_by_key(|&&i| &matrix[i][i]) {
                if matrix[pivot][pivot] <= threshold {
                    break;
                }
                pivot_row(&mut matrix, pivot, work)?;
                active.retain(|&i| i != pivot);
                pivots.push(pivot);
            }
            if active.is_empty() || pivots.is_empty() {
                return Ok(None);
            }
            work.charge(active.len() * active.len())?;
            if active
                .iter()
                .any(|&i| active.iter().any(|&j| matrix[i][j].abs() > threshold))
            {
                continue;
            }
            work.charge(n * pivots.len())?;
            let span: Vec<Vec<_>> = pivots
                .iter()
                .map(|&i| {
                    matrix[i]
                        .iter()
                        .map(|x| round_rational(x, 1 << bits))
                        .collect()
                })
                .collect();
            if span == previous {
                continue;
            }
            let principal = upper_triangle(pivots.len())
                .map(|(i, j)| original[pivots[i]][pivots[j]].clone())
                .collect();
            if let Some(entries) = self.fit_face(&span, principal, work)?
                && let Some(certificate) = factor(variables, basis, &entries, work)?
            {
                return Ok(Some(certificate));
            }
            previous = span;
        }
        Ok(None)
    }

    // Write Q = Cᵀ G C for the proposed row basis C. Solve the coefficient
    // equations for a correction to G, retaining its free entries.
    fn fit_face(
        &self,
        span: &[Vec<Q>],
        mut principal: Vec<Q>,
        work: &mut Work,
    ) -> Result<Option<Vec<Q>>> {
        let rank = span.len();
        let cols = principal.len();
        work.charge(self.size.saturating_mul(cols + 1).saturating_mul(4))?;
        super::check_workspace::<Q>(self.size, cols + 1)?;
        let lift: Vec<Vec<_>> = upper_triangle(span[0].len())
            .map(|(i, j)| {
                upper_triangle(rank)
                    .map(|(a, b)| {
                        let value = &span[a][i] * &span[b][j];
                        if a == b {
                            value
                        } else {
                            value + &span[b][i] * &span[a][j]
                        }
                    })
                    .collect()
            })
            .collect();
        let mut equations = Vec::with_capacity(self.rows.len());
        for row in &self.rows {
            symrs_core::check_cancelled()?;
            let mut eq = vec![Q::zero(); cols];
            for &(i, w) in &row.indices {
                for (entry, c) in eq.iter_mut().zip(&lift[i]) {
                    *entry += c * BigInt::from(w);
                    work.check_coefficient(entry)?;
                }
            }
            eq.push(&row.target - dot(&eq, &principal, work)?);
            equations.push(eq);
        }
        let Some(correction) = reduce(&equations, cols, work)? else {
            return Ok(None);
        };
        for (entry, delta) in principal.iter_mut().zip(correction.origin) {
            *entry += delta;
            work.check_coefficient(entry)?;
        }
        lift.iter()
            .map(|row| dot(row, &principal, work))
            .collect::<Result<_>>()
            .map(Some)
    }

    fn project(&self, entries: &mut [Q], work: &mut Work) -> Result<()> {
        // Groups have disjoint support. In each group minimize Σ wᵢ δᵢ²
        // subject to Σ wᵢ δᵢ = target − Σ wᵢ qᵢ: all δᵢ are equal.
        work.charge(self.size.saturating_mul(2))?;
        for row in &self.rows {
            symrs_core::check_cancelled()?;
            let mut residual = row.target.clone();
            for &(i, w) in &row.indices {
                residual -= &entries[i] * BigInt::from(w);
                work.check_coefficient(&residual)?;
            }
            let correction = residual / &row.total_weight;
            for &(i, _) in &row.indices {
                entries[i] += &correction;
                work.check_coefficient(&entries[i])?;
            }
        }
        Ok(())
    }
}

fn pivot_row(matrix: &mut [Vec<Q>], pivot: usize, work: &mut Work) -> Result<()> {
    work.charge(matrix.len() * matrix.len())?;
    let (before, tail) = matrix.split_at_mut(pivot);
    let (normalized, after) = tail.split_first_mut().expect("active pivot");
    let divisor = normalized[pivot].clone();
    for entry in normalized.iter_mut() {
        *entry /= &divisor;
        work.check_coefficient(entry)?;
    }
    for row in before.iter_mut().chain(after) {
        symrs_core::check_cancelled()?;
        if row[pivot].is_zero() {
            continue;
        }
        let scale = row[pivot].clone();
        for (entry, c) in row.iter_mut().zip(normalized.iter()) {
            *entry -= c * &scale;
            work.check_coefficient(entry)?;
        }
    }
    Ok(())
}

fn dot(row: &[Q], values: &[Q], work: &Work) -> Result<Q> {
    let mut result = Q::zero();
    for (coefficient, value) in row.iter().zip(values) {
        result += coefficient * value;
        work.check_coefficient(&result)?;
    }
    Ok(result)
}

fn unpack(n: usize, coordinates: &[Q], work: &mut Work) -> Result<Vec<Vec<Q>>> {
    super::check_workspace::<Q>(n, n)?;
    work.charge(n * n)?;
    assert_eq!(coordinates.len(), n * (n + 1) / 2);
    let mut matrix = vec![vec![Q::zero(); n]; n];
    for ((i, j), entry) in upper_triangle(n).zip(coordinates) {
        matrix[i][j] = entry.clone();
        if i != j {
            matrix[j][i] = entry.clone();
        }
    }
    Ok(matrix)
}

pub(super) fn factor(
    variables: &[Symbol],
    basis: &[Vec<u32>],
    coordinates: &[Q],
    work: &mut Work,
) -> Result<Option<SosCertificate>> {
    let n = basis.len();
    let matrix = unpack(n, coordinates, work)?;
    let limits = CadLimits::unbounded();
    let exact = ExactGram::from_gram(variables.to_vec(), basis.to_vec(), matrix, limits)?;
    exact.factor(limits).map_err(SosError::Gram)
}

pub(super) fn upper_triangle(n: usize) -> impl Iterator<Item = (usize, usize)> {
    (0..n).flat_map(move |i| (i..n).map(move |j| (i, j)))
}

pub(super) fn weight(i: usize, j: usize) -> u32 {
    if i == j { 1 } else { 2 }
}

fn validate_basis(
    polynomial: &Polynomial,
    variables: &[Symbol],
    basis: &[Vec<u32>],
    limits: GramRoundingLimits,
) -> Result<()> {
    if basis.len() > limits.max_dimension {
        return Err(SosError::Input(
            "Gram basis exceeds the rounding dimension limit",
        ));
    }
    if basis.is_empty()
        || basis.iter().collect::<BTreeSet<_>>().len() != basis.len()
        || basis.iter().any(|powers| powers.len() != variables.len())
        || polynomial
            .variables()
            .iter()
            .any(|v| !variables.contains(v))
    {
        return Err(SosError::Input("inconsistent Gram basis or variables"));
    }
    if basis
        .iter()
        .any(|powers| powers.iter().any(|&p| p > u32::MAX / 2))
    {
        return Err(SosError::DegreeLimit);
    }
    Ok(())
}

fn round_dyadic(value: &Q, bits: u32) -> Q {
    let grid = BigInt::one() << bits;
    let rounded = (value * &grid).round().to_integer();
    Q::new(rounded, grid)
}

#[cfg(test)]
mod tests {
    use super::super::new_work;
    use super::*;

    use crate::test_support::{n, names, p, pow, sub, v};
    use symrs::Expr;

    #[test]
    fn affine_projection_uses_frobenius_multiplicities() {
        let basis = [vec![0], vec![1], vec![2]];
        let target = Terms::from([(vec![2], Q::one())]);
        let projection = Projection::new(
            upper_triangle(3).map(|(i, j)| (add_powers(&basis[i], &basis[j]), weight(i, j))),
            &target,
        )
        .unwrap()
        .unwrap();
        let mut entries = vec![Q::zero(); 6];
        entries[2] = Q::new(1.into(), 8.into());
        entries[3] = Q::new(1.into(), 2.into());
        projection.project(&mut entries, &mut new_work()).unwrap();
        assert_eq!(entries[2], Q::new(5.into(), 24.into()));
        assert_eq!(entries[3], Q::new(7.into(), 12.into()));
    }

    #[test]
    fn singular_gram_recovers_the_difference_square() {
        let target = p(pow(sub(v("t"), v("r")), 2));
        let certificate = round_gram(
            &target,
            &names(["t", "r"]),
            &[vec![1, 0], vec![0, 1]],
            &[vec![1.0, -1.0], vec![-1.0, 1.0]],
            GramRoundingLimits::default(),
        )
        .unwrap()
        .expect("rank-one Gram");
        assert_eq!(certificate.basis_size(), 2);
        assert_eq!(certificate.weighted_squares().len(), 1);
        assert!(certificate.verify(&target).unwrap());
        assert!(!certificate.verify(&p(pow(v("t"), 2))).unwrap());
    }

    #[test]
    fn accepts_a_singular_coarse_projection_with_a_zero_middle_pivot() {
        let target = p(Expr::add([n(1), pow(v("x"), 4)]));
        let certificate = round_gram(
            &target,
            target.variables(),
            &[vec![0], vec![1], vec![2]],
            &[
                vec![1.0, 0.0, -0.03],
                vec![0.0, 0.06, 0.0],
                vec![-0.03, 0.0, 1.0],
            ],
            GramRoundingLimits::default().with_max_precision_bits(0),
        )
        .unwrap()
        .expect("the coarsest grid already certifies 1 + x⁴");
        assert_eq!(certificate.weighted_squares().len(), 2);
        assert!(certificate.verify(&target).unwrap());
    }

    #[test]
    fn recovers_noisy_rational_faces_with_non_dyadic_gram_entries() {
        // Each polynomial has a real zero, so every PSD Gram kills the
        // corresponding evaluation vector. The resulting unique Gram has
        // Q₀₂ − Q₁₁ non-dyadic, a difference preserved by projection.
        for (formula, gram, rank) in [
            (
                "(1/11)*(1 + 2*x - 3*x^2)^2",
                [[1, 2, -3], [2, 4, -6], [-3, -6, 9]],
                1,
            ),
            (
                "(1/11)*(1 - 3*x)^2 * (1 + x^2)",
                [[1, -3, 0], [-3, 10, -3], [0, -3, 9]],
                2,
            ),
        ] {
            let target = p(symrs::parse_expr(formula).unwrap());
            let mut approximate = gram.map(|row| row.map(|x| f64::from(x) / 11.0).to_vec());
            approximate[0][2] += 3e-6;
            approximate[1][1] -= 2e-6;
            let recover = |limits| {
                round_gram(
                    &target,
                    target.variables(),
                    &[vec![0], vec![1], vec![2]],
                    &approximate,
                    limits,
                )
                .unwrap()
            };
            let limits = GramRoundingLimits::default();
            assert!(recover(limits.with_max_precision_bits(0)).is_none());
            let certificate = recover(limits).expect("rational singular face");
            assert_eq!(certificate.weighted_squares().len(), rank);
            assert!(certificate.verify(&target).unwrap());
        }
    }

    #[test]
    fn rank_zero_certifies_only_the_zero_polynomial() {
        let certificate = round_gram(
            &Polynomial::zero(),
            &[],
            &[vec![]],
            &[vec![0.0]],
            GramRoundingLimits::default(),
        )
        .unwrap()
        .expect("zero Gram");
        assert!(certificate.weighted_squares().is_empty());
        assert!(certificate.verify(&Polynomial::zero()).unwrap());
        assert!(!certificate.verify(&p(n(1))).unwrap());
    }

    #[test]
    fn a_tiny_negative_value_at_a_root_must_not_be_rounded_away() {
        let target = p(symrs::parse_expr("(1/11)*(1 - x^2)^2 - 1/1000000000000").unwrap());
        let value = 1.0 / 11.0;
        let candidate = [
            vec![value, 0.0, -value],
            vec![0.0; 3],
            vec![-value, 0.0, value],
        ];
        let result = round_gram(
            &target,
            target.variables(),
            &[vec![0], vec![1], vec![2]],
            &candidate,
            GramRoundingLimits::default(),
        )
        .unwrap();
        assert!(result.is_none());
    }

    #[test]
    fn rejects_nonfinite_and_nonrepresentable_candidates() {
        let p = p(Expr::add([pow(v("x"), 2), n(1)]));
        let limits = GramRoundingLimits::default();
        assert!(
            round_gram(
                &p,
                p.variables(),
                &[vec![0], vec![1]],
                &[vec![1.0, f64::NAN], vec![0.0, 1.0]],
                limits
            )
            .is_err()
        );
        assert!(
            round_gram(&p, p.variables(), &[vec![1]], &[vec![1.0]], limits)
                .unwrap()
                .is_none()
        );
    }

    #[test]
    fn larger_valid_basis_respects_the_configured_dimension() {
        let n = 33;
        let target = p(Expr::add(
            std::iter::once(Expr::integer(1))
                .chain((1..n).map(|i| pow(v("x"), 2 * u32::try_from(i).unwrap()))),
        ));
        let basis: Vec<_> = (0..n).map(|i| vec![u32::try_from(i).unwrap()]).collect();
        let mut matrix = vec![vec![0.0; n]; n];
        for (i, row) in matrix.iter_mut().enumerate() {
            row[i] = 1.0;
        }
        let limits = GramRoundingLimits::default();
        assert!(
            round_gram(
                &target,
                target.variables(),
                &basis,
                &matrix,
                limits.with_max_dimension(n - 1)
            )
            .is_err()
        );
        let certificate = round_gram(&target, target.variables(), &basis, &matrix, limits)
            .unwrap()
            .expect("strictly positive diagonal Gram");
        assert_eq!(certificate.weighted_squares().len(), n);
        assert!(certificate.verify(&target).unwrap());
    }

    #[test]
    fn exact_factorization_does_not_certify_an_indefinite_projection() {
        let target = p(Expr::add([pow(v("x"), 2), n(-1)]));
        let approximate = vec![vec![0.01, 0.0], vec![0.0, 1.0]];
        let result = round_gram(
            &target,
            target.variables(),
            &[vec![0], vec![1]],
            &approximate,
            GramRoundingLimits::default(),
        )
        .unwrap();
        assert!(result.is_none());
    }

    #[test]
    fn rounds_matrix_gram_from_natural_base_variables() {
        use symrs::SymbolicExprMatrix;
        let r = v("r");
        let matrix = SymbolicExprMatrix::from_rows(vec![
            vec![n(1), Expr::mul([n(-1), r.clone()])],
            vec![Expr::mul([n(-1), r.clone()]), pow(r, 2)],
        ])
        .unwrap();
        let form = super::super::matrix::quadratic_form(&matrix, &[], &[]).unwrap();
        let limits = GramRoundingLimits::default();
        let vars = names(["r"]);
        // Per-component base monomials [[0], [1]] -> [v0, r*v1] with 2x2 Gram.
        let cert = round_matrix_gram(
            &matrix,
            &vars,
            MatrixGramBasis::Exponents(&[vec![0], vec![1]]),
            &[vec![1.0, -1.0], vec![-1.0, 1.0]],
            limits,
        )
        .unwrap()
        .expect("2x2 matrix Gram");
        assert!(cert.verify(&form).unwrap());

        // Kronecker lift I_2 (x) [1, r] with 4x4 Gram.
        let gram4 = vec![
            vec![1.0, 0.0, 0.0, -1.0],
            vec![0.0, 0.0, 0.0, 0.0],
            vec![0.0, 0.0, 0.0, 0.0],
            vec![-1.0, 0.0, 0.0, 1.0],
        ];
        let cert4 = round_matrix_gram(
            &matrix,
            &vars,
            MatrixGramBasis::Exponents(&[vec![0], vec![1]]),
            &gram4,
            limits,
        )
        .unwrap()
        .expect("4x4 Kronecker matrix Gram");
        assert!(cert4.verify(&form).unwrap());

        // Explicit indexed pairs [(0, [0]), (1, [1])] with 2x2 Gram.
        let cert_idx = round_matrix_gram(
            &matrix,
            &vars,
            MatrixGramBasis::Indexed(&[(0, vec![0]), (1, vec![1])]),
            &[vec![1.0, -1.0], vec![-1.0, 1.0]],
            limits,
        )
        .unwrap()
        .expect("indexed matrix Gram");
        assert!(cert_idx.verify(&form).unwrap());

        // Lifted exponents with base variables only (no internal aux var names required).
        let cert_lifted_exp = round_matrix_gram(
            &matrix,
            &vars,
            MatrixGramBasis::Exponents(&[vec![0, 1, 0], vec![1, 0, 1]]),
            &[vec![1.0, -1.0], vec![-1.0, 1.0]],
            limits,
        )
        .unwrap()
        .expect("lifted-exponent matrix Gram");
        assert!(cert_lifted_exp.verify(&form).unwrap());

        for lifted in [
            names(["r", "__sos_v0", "__sos_v1"]),
            names(["r", "zz_sos_v0", "zz_sos_v1"]),
        ] {
            let explicit = round_matrix_gram(
                &matrix,
                &lifted,
                MatrixGramBasis::Exponents(&[vec![0, 1, 0], vec![1, 0, 1]]),
                &[vec![1.0, -1.0], vec![-1.0, 1.0]],
                limits,
            )
            .unwrap()
            .expect("explicit lifted vector coordinates");
            assert!(explicit.verify(&form).unwrap());
        }
    }
}
