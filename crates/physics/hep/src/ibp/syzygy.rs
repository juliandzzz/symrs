//! Polynomial IBP vector fields tangent to selected propagator hypersurfaces.

use std::borrow::Cow;
use std::collections::BTreeMap;

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Zero};
use symrs_algebra::modular::{large_primes, reconstruct_rational};
use symrs_algebra::{
    RationalFunction, RationalFunctionError, SparseMatrixError, SparseMatrixLimits,
    SparseMatrixResource, SparseMatrixZp64, SparseRationalFunctionMatrix, Zp64,
};

use super::family::{IntegralFamily, IntegralId, Momentum, integer};
use super::generator::{IbpRelation, add_coefficient};
use super::modular::project;
use super::{ReductionError, linear};

/// A sparse polynomial in the independent family lines. A key gives the
/// nonnegative exponents of all base lines, in family order.
pub type IbpPolynomial = BTreeMap<Vec<u32>, RationalFunction>;

/// A vector field `v` satisfying `v · ∂D_i = f_i D_i` on every protected line.
#[derive(Debug)]
pub struct IbpSyzygy {
    coefficients: BTreeMap<usize, IbpPolynomial>,
    divergence: IbpPolynomial,
    derivatives: BTreeMap<usize, IbpPolynomial>,
    protected: u64,
}

/// Generates IBP identities without increasing any selected physical power.
#[derive(Debug)]
pub struct SyzygyIbpGenerator<'a> {
    family: Cow<'a, IntegralFamily>,
    vector_fields: Vec<IbpSyzygy>,
}

/// Errors while constructing a bounded syzygy basis.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum SyzygyError {
    /// The caller interrupted computation or its deadline elapsed.
    #[error(transparent)]
    Cancelled(#[from] symrs_core::Cancelled),
    /// Exact polynomial coefficient arithmetic failed.
    #[error(transparent)]
    Rational(#[from] RationalFunctionError),
    /// The protection mask includes a nonexistent or numerator-only line.
    #[error("invalid physical-line syzygy mask {0:#x}")]
    InvalidMask(u64),
    #[error("syzygy degree plus one exceeds the u32 exponent range")]
    DegreeOverflow,
    /// The sparse coefficient match or exact nullspace calculation failed.
    #[error(transparent)]
    Sparse(#[from] SparseMatrixError),
}

/// Resource bounds for bounded-degree syzygy IBP vector-field construction.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SyzygyIbpLimits {
    /// Maximum number of sparse coefficient-matching columns.
    pub max_columns: usize,
    /// Maximum number of sparse coefficient-matching rows.
    pub max_rows: usize,
    /// Maximum number of stored nonzeros and input terms in the sparse system.
    pub max_terms: usize,
    /// Maximum number of exact scalar field operations during nullspace elimination.
    pub max_field_operations: usize,
}

impl Default for SyzygyIbpLimits {
    fn default() -> Self {
        Self {
            max_columns: 1_000_000,
            max_rows: 1_000_000,
            max_terms: 10_000_000,
            max_field_operations: 100_000_000,
        }
    }
}

impl SyzygyIbpLimits {
    /// Removes work budgets while retaining representation and overflow checks.
    #[must_use]
    pub const fn unbounded() -> Self {
        Self {
            max_columns: usize::MAX,
            max_rows: usize::MAX,
            max_terms: usize::MAX,
            max_field_operations: usize::MAX,
        }
    }

    /// Sets the maximum number of sparse coefficient-matching columns.
    #[must_use]
    pub const fn with_max_columns(mut self, max_columns: usize) -> Self {
        self.max_columns = max_columns;
        self
    }

    /// Sets the maximum number of sparse coefficient-matching rows.
    #[must_use]
    pub const fn with_max_rows(mut self, max_rows: usize) -> Self {
        self.max_rows = max_rows;
        self
    }

    /// Sets the maximum number of stored nonzeros and input terms.
    #[must_use]
    pub const fn with_max_terms(mut self, max_terms: usize) -> Self {
        self.max_terms = max_terms;
        self
    }

    /// Sets the maximum number of exact scalar field operations during elimination.
    #[must_use]
    pub const fn with_max_field_operations(mut self, max_field_operations: usize) -> Self {
        self.max_field_operations = max_field_operations;
        self
    }

    fn to_sparse_limits(self) -> SparseMatrixLimits {
        SparseMatrixLimits {
            max_rows: self.max_rows,
            max_columns: self.max_columns,
            max_nonzeros: self.max_terms,
            max_input_entries: self.max_terms,
            max_field_operations: self.max_field_operations,
            max_dense_entries: usize::MAX,
        }
    }
}

impl SyzygyIbpGenerator<'static> {
    /// Constructs a generator that owns its family using default resource limits.
    pub fn new_owned(
        family: IntegralFamily,
        protected: u64,
        max_degree: u32,
    ) -> Result<Self, SyzygyError> {
        Self::new_owned_with_limits(family, protected, max_degree, SyzygyIbpLimits::default())
    }

    /// Constructs a generator that owns its family with explicit resource limits.
    pub fn new_owned_with_limits(
        family: IntegralFamily,
        protected: u64,
        max_degree: u32,
        limits: SyzygyIbpLimits,
    ) -> Result<Self, SyzygyError> {
        Self::build(Cow::Owned(family), protected, max_degree, limits)
    }
}

impl<'a> SyzygyIbpGenerator<'a> {
    /// Finds a basis over the rational kinematic coefficient field for the
    /// momentum coefficients of total degree at most `max_degree` in the
    /// independent line coordinates. This is a bounded ansatz in the span of
    /// the loop and external momenta, not an unbounded module generating set.
    /// For an affine, nonconstant propagator, its cofactor has degree at most
    /// `max_degree` as well. Matching the coefficients of `v · ∂D_i - f_i D_i`
    /// therefore imposes the full divisibility constraints within this bound.
    ///
    /// Each set bit in `protected` selects a physical propagator by its original
    /// family line index, including dependent propagators. Uses
    /// [`SyzygyIbpLimits::default`].
    pub fn new(
        family: &'a IntegralFamily,
        protected: u64,
        max_degree: u32,
    ) -> Result<Self, SyzygyError> {
        Self::with_limits(family, protected, max_degree, SyzygyIbpLimits::default())
    }

    /// Constructs a bounded syzygy generator with explicit resource limits.
    pub fn with_limits(
        family: &'a IntegralFamily,
        protected: u64,
        max_degree: u32,
        limits: SyzygyIbpLimits,
    ) -> Result<Self, SyzygyError> {
        Self::build(Cow::Borrowed(family), protected, max_degree, limits)
    }

    fn build(
        family: Cow<'a, IntegralFamily>,
        protected: u64,
        max_degree: u32,
        limits: SyzygyIbpLimits,
    ) -> Result<Self, SyzygyError> {
        symrs_core::check_cancelled()?;
        let family_ref = family.as_ref();
        let physical = (0..family_ref.line_count())
            .filter(|&line| !family_ref.is_scalar_product_line(line))
            .fold(0, |mask, line| mask | (1 << line));
        if protected & !physical != 0 {
            return Err(SyzygyError::InvalidMask(protected));
        }

        let gram = GramDerivatives::new(family_ref)?;
        let mut equations = Vec::new();
        for line in (0..family_ref.line_count()).filter(|&line| protected & (1 << line) != 0) {
            let (coefficients, constant) = family_ref.line_expansion(line)?;
            let terms = affine_terms(coefficients, constant);
            // Constant lines have zero directional derivative; use f_i = 0.
            if terms.iter().any(|(axis, _)| axis.is_some()) {
                equations.push((line, terms));
            }
        }
        let columns = gram.directions.len() + equations.len();
        let vector_fields = if columns == 0 {
            Vec::new()
        } else {
            let sparse_limits = limits.to_sparse_limits();
            let monomials = bounded_monomials(
                family_ref.base_line_count(),
                max_degree,
                columns,
                sparse_limits,
            )?;
            let basis = coefficient_kernel(&gram, &equations, &monomials, sparse_limits)?;
            decode_basis(family_ref, &gram, &equations, &monomials, &basis, protected)?
        };

        Ok(Self {
            family,
            vector_fields,
        })
    }

    /// Returns the family whose line indices appear in the relations.
    pub fn family(&self) -> &IntegralFamily {
        &self.family
    }

    /// Returns the exact polynomial vector fields used to generate identities.
    pub fn vector_fields(&self) -> &[IbpSyzygy] {
        &self.vector_fields
    }

    /// Specializes the vector fields to a seed, omitting identically empty rows.
    ///
    /// Integral IDs retain the original line labels, without symmetry rewriting
    /// or zero-sector removal. Every protected power is at most the corresponding
    /// seed power in these coordinates.
    pub fn identities(&self, seed: &IntegralId) -> Result<Vec<IbpRelation>, ReductionError> {
        self.identities_with(seed, Some)
    }

    pub(super) fn sector_identities(
        &self,
        seed: &IntegralId,
    ) -> Result<Vec<IbpRelation>, ReductionError> {
        self.identities_with(seed, |id| {
            (!self.family.is_zero_sector(&id)).then(|| self.family.canonical(&id))
        })
    }

    fn identities_with(
        &self,
        seed: &IntegralId,
        select: impl Fn(IntegralId) -> Option<IntegralId>,
    ) -> Result<Vec<IbpRelation>, ReductionError> {
        symrs_core::check_cancelled()?;
        if seed.len() != self.family.line_count() {
            return Err(ReductionError::MissingTarget(seed.clone()));
        }
        let mut relations = Vec::new();
        for field in &self.vector_fields {
            symrs_core::check_cancelled()?;
            let relation = field.identity(seed, &select)?;
            if !relation.is_empty() {
                relations.push(relation);
            }
        }
        Ok(relations)
    }
}

impl IbpSyzygy {
    /// Nonzero coefficients as `(direction, polynomial)` pairs. Directions are
    /// numbered by differentiated loop, then by loop followed by external momentum.
    pub fn coefficients(&self) -> impl Iterator<Item = (usize, &IbpPolynomial)> {
        self.coefficients
            .iter()
            .map(|(&direction, poly)| (direction, poly))
    }

    /// The quotient `f_i` for a protected line; `None` for other line indices.
    pub fn cofactor(&self, line: usize) -> Option<&IbpPolynomial> {
        static ZERO: IbpPolynomial = BTreeMap::new();
        if line < u64::BITS as usize && self.protected & (1 << line) != 0 {
            Some(self.derivatives.get(&line).unwrap_or(&ZERO))
        } else {
            None
        }
    }

    fn identity(
        &self,
        seed: &IntegralId,
        select: &impl Fn(IntegralId) -> Option<IntegralId>,
    ) -> Result<IbpRelation, ReductionError> {
        let mut relation = IbpRelation::new();
        add_shifted(
            &mut relation,
            select,
            seed,
            &self.divergence,
            None,
            &RationalFunction::one(),
        )?;
        for (&line, polynomial) in &self.derivatives {
            let power = seed.powers()[line];
            if power == 0 {
                continue;
            }
            let raised = (self.protected & (1 << line) == 0).then_some(line);
            add_shifted(
                &mut relation,
                select,
                seed,
                polynomial,
                raised,
                &integer(-i64::from(power)),
            )?;
        }
        Ok(relation)
    }
}

type AffineTerms = Vec<(Option<usize>, RationalFunction)>;

struct GramDerivatives {
    directions: Vec<(usize, Momentum)>,
    contractions: Vec<Vec<AffineTerms>>,
}

impl GramDerivatives {
    fn new(family: &IntegralFamily) -> Result<Self, RationalFunctionError> {
        let momenta = (0..family.loop_count())
            .map(Momentum::Loop)
            .chain((0..family.external_count()).map(Momentum::External))
            .collect::<Vec<_>>();
        let directions = (0..family.loop_count())
            .flat_map(|loop_index| momenta.iter().map(move |&momentum| (loop_index, momentum)))
            .collect::<Vec<_>>();
        let contractions = (0..family.line_count())
            .map(|line| {
                directions
                    .iter()
                    .map(|&(loop_index, momentum)| {
                        let form = family.contraction(line, loop_index, momentum)?;
                        Ok(affine_terms(form.coefficients, form.constant))
                    })
                    .collect::<Result<_, RationalFunctionError>>()
            })
            .collect::<Result<_, _>>()?;
        Ok(Self {
            directions,
            contractions,
        })
    }
}

fn affine_terms(coefficients: Vec<RationalFunction>, constant: RationalFunction) -> AffineTerms {
    coefficients
        .into_iter()
        .enumerate()
        .map(|(axis, value)| (Some(axis), value))
        .chain(std::iter::once((None, constant)))
        .filter(|(_, value)| !value.is_zero())
        .collect()
}

fn bounded_monomials(
    axes: usize,
    degree: u32,
    blocks: usize,
    limits: SparseMatrixLimits,
) -> Result<Vec<Vec<u32>>, SyzygyError> {
    let limit = (limits.max_columns / blocks) as u128;
    let mut count = 1_u128;
    for axis in 1..=axes as u128 {
        count = count * (u128::from(degree) + axis) / axis;
        if count > limit {
            return Err(resource_limit(SparseMatrixResource::Columns, limits.max_columns).into());
        }
    }
    // Multiplication by a line can raise a monomial exponent by one.
    if degree == u32::MAX {
        return Err(SyzygyError::DegreeOverflow);
    }
    let count = count as usize;
    if !crate::fits_dense_buffer::<Vec<u32>>(&[count])
        || !crate::fits_dense_buffer::<u32>(&[count, axes])
    {
        return Err(SparseMatrixError::DimensionOverflow {
            rows: count,
            columns: axes,
        }
        .into());
    }
    let mut monomials = Vec::new();
    monomials
        .try_reserve_exact(count)
        .map_err(|_| SparseMatrixError::DimensionOverflow {
            rows: count,
            columns: axes,
        })?;
    enumerate_monomials(&mut monomials, &mut Vec::with_capacity(axes), axes, degree)?;
    Ok(monomials)
}

fn enumerate_monomials(
    monomials: &mut Vec<Vec<u32>>,
    prefix: &mut Vec<u32>,
    remaining_axes: usize,
    available_degree: u32,
) -> Result<(), symrs_core::Cancelled> {
    symrs_core::check_cancelled()?;
    if remaining_axes == 0 {
        monomials.push(prefix.clone());
        return Ok(());
    }
    for degree in 0..=available_degree {
        prefix.push(degree);
        enumerate_monomials(
            monomials,
            prefix,
            remaining_axes - 1,
            available_degree - degree,
        )?;
        prefix.pop();
    }
    Ok(())
}

fn coefficient_kernel(
    gram: &GramDerivatives,
    equations: &[(usize, AffineTerms)],
    monomials: &[Vec<u32>],
    mut limits: SparseMatrixLimits,
) -> Result<SparseRationalFunctionMatrix, SyzygyError> {
    let mut rows = BTreeMap::new();
    let mut entries = Vec::new();
    // Keep cofactor columns last: pure tangent rotations must remain basis
    // vectors, rather than mixtures with fields divisible by a propagator.
    for (equation, (line, divisor)) in equations.iter().enumerate() {
        let direction_blocks = gram.contractions[*line].iter().enumerate();
        let cofactor_block = (gram.directions.len() + equation, divisor);
        for (block, terms) in direction_blocks.chain(std::iter::once(cofactor_block)) {
            for (monomial, exponents) in monomials.iter().enumerate() {
                symrs_core::check_cancelled()?;
                let column = block * monomials.len() + monomial;
                for (axis, coefficient) in terms {
                    if entries.len() == limits.max_input_entries {
                        return Err(resource_limit(
                            SparseMatrixResource::InputEntries,
                            limits.max_input_entries,
                        )
                        .into());
                    }
                    let next_row = rows.len();
                    let row = *rows
                        .entry((equation, times_axis(exponents, *axis)))
                        .or_insert(next_row);
                    if row >= limits.max_rows {
                        return Err(
                            resource_limit(SparseMatrixResource::Rows, limits.max_rows).into()
                        );
                    }
                    let value = if block == cofactor_block.0 {
                        coefficient.neg()
                    } else {
                        coefficient.clone()
                    };
                    entries.push((row, column, value));
                }
            }
        }
    }
    let columns = (gram.directions.len() + equations.len()) * monomials.len();
    symrs_core::check_cancelled()?;
    let matrix = SparseRationalFunctionMatrix::from_triplets_with_limits(
        rows.len(),
        columns,
        entries,
        limits,
    )?;
    if let Some(basis) = rational_kernel(&matrix, &mut limits)? {
        return Ok(basis);
    }
    symrs_core::check_cancelled()?;
    Ok(matrix.nullspace_basis_with_limits(limits)?)
}

// A regular reduction gives a lower bound r on rational rank. The free
// identity block and the exact residual give n-r independent null vectors,
// hence equality. A bad image or an insufficient lift proves nothing.
fn rational_kernel(
    matrix: &SparseRationalFunctionMatrix,
    limits: &mut SparseMatrixLimits,
) -> Result<Option<SparseRationalFunctionMatrix>, SyzygyError> {
    let (rows, columns) = matrix.shape();
    if matrix.nonzeros() == 0 {
        return Ok(None);
    }
    let prime = large_primes(1).next().expect("large prime");
    let field = Zp64::new(prime).expect("prime field");
    let mut entries = Vec::with_capacity(matrix.nonzeros());
    for (row, column, value) in matrix.iter_nonzero() {
        symrs_core::check_cancelled()?;
        let Some(residue) = value.as_rational().and_then(|q| project(field, &q)) else {
            return Ok(None);
        };
        entries.push((row, column, residue));
    }
    let Some(image) = SparseMatrixZp64::try_from_triplets(field, rows, columns, entries)? else {
        return Ok(None);
    };
    let reduced = image
        .try_structured_rref(0, true)?
        .expect("empty triangular prefix");
    let pivots = (0..rows)
        .map_while(|i| reduced.row(i)?.first().map(|t| t.0))
        .collect::<Vec<_>>();
    let nullity = columns - pivots.len();
    if nullity > limits.max_nonzeros {
        return Ok(None);
    }
    let mut free = vec![None; columns];
    let mut basis = vec![Vec::new(); columns];
    let mut index = 0;
    for col in 0..columns {
        if pivots.binary_search(&col).is_err() {
            free[col] = Some(index);
            basis[col].push((index, BigRational::one()));
            index += 1;
        }
    }
    let mut nonzeros = nullity;
    let modulus = BigInt::from(prime);
    for (row, &pivot) in pivots.iter().enumerate() {
        symrs_core::check_cancelled()?;
        let tail = &reduced.row(row).expect("pivot row")[1..];
        if tail.len() > limits.max_nonzeros - nonzeros {
            return Ok(None);
        }
        nonzeros += tail.len();
        for &(col, value) in tail {
            let Some(lift) = reconstruct_rational(&BigInt::from(field.neg(value)), &modulus) else {
                symrs_core::check_cancelled_now()?;
                return Ok(None);
            };
            basis[pivot].push((free[col].expect("nonpivot column"), lift));
        }
    }
    if !annihilates(matrix, &basis, limits)? {
        return Ok(None);
    }
    let entries = basis.into_iter().enumerate().flat_map(|(i, row)| {
        row.into_iter()
            .map(move |(j, value)| (i, j, RationalFunction::from_rational(value)))
    });
    Ok(Some(
        SparseRationalFunctionMatrix::from_triplets_with_limits(
            columns, nullity, entries, *limits,
        )?,
    ))
}

fn annihilates(
    matrix: &SparseRationalFunctionMatrix,
    basis: &[linear::SparseRow<BigRational>],
    limits: &mut SparseMatrixLimits,
) -> Result<bool, SyzygyError> {
    let mut residual = BTreeMap::<usize, BigRational>::new();
    let mut current = 0;
    for (row, column, value) in matrix.iter_nonzero() {
        symrs_core::check_cancelled()?;
        if row != current {
            if residual.values().any(|q| !q.is_zero()) {
                return Ok(false);
            }
            residual.clear();
            current = row;
        }
        let scalar = value.as_rational().expect("rational projection");
        for (index, weight) in &basis[column] {
            let Some(remaining) = limits.max_field_operations.checked_sub(2) else {
                return Ok(false);
            };
            limits.max_field_operations = remaining;
            *residual.entry(*index).or_default() += &scalar * weight;
        }
    }
    Ok(residual.values().all(Zero::is_zero))
}

fn resource_limit(resource: SparseMatrixResource, limit: usize) -> SparseMatrixError {
    SparseMatrixError::ResourceLimit { resource, limit }
}

fn decode_basis(
    family: &IntegralFamily,
    gram: &GramDerivatives,
    equations: &[(usize, AffineTerms)],
    monomials: &[Vec<u32>],
    basis: &SparseRationalFunctionMatrix,
    protected: u64,
) -> Result<Vec<IbpSyzygy>, SyzygyError> {
    symrs_core::check_cancelled()?;
    let mut fields = (0..basis.columns())
        .map(|_| IbpSyzygy {
            coefficients: BTreeMap::new(),
            divergence: IbpPolynomial::new(),
            derivatives: BTreeMap::new(),
            protected,
        })
        .collect::<Vec<_>>();
    for (coefficient_index, field, coefficient) in basis.iter_nonzero() {
        symrs_core::check_cancelled()?;
        let block = coefficient_index / monomials.len();
        let monomial = &monomials[coefficient_index % monomials.len()];
        let field = &mut fields[field];
        let terms = if block < gram.directions.len() {
            field.coefficients.entry(block)
        } else {
            field
                .derivatives
                .entry(equations[block - gram.directions.len()].0)
        };
        terms
            .or_default()
            .insert(monomial.clone(), coefficient.clone());
    }
    for field in &mut fields {
        symrs_core::check_cancelled()?;
        field.divergence = divergence(family, gram, &field.coefficients)?;
        for (line, contractions) in gram.contractions.iter().enumerate() {
            if protected & (1 << line) != 0 {
                continue;
            }
            let mut derivative = IbpPolynomial::new();
            for (&direction, poly) in &field.coefficients {
                for (exponents, coefficient) in poly {
                    symrs_core::check_cancelled()?;
                    add_affine_product(
                        &mut derivative,
                        &contractions[direction],
                        exponents,
                        coefficient,
                    )?;
                }
            }
            if !derivative.is_empty() {
                field.derivatives.insert(line, derivative);
            }
        }
    }
    Ok(fields)
}

fn divergence(
    family: &IntegralFamily,
    gram: &GramDerivatives,
    polys: &BTreeMap<usize, IbpPolynomial>,
) -> Result<IbpPolynomial, SyzygyError> {
    let dimension = RationalFunction::variable(family.dimension());
    let mut divergence = IbpPolynomial::new();
    for (&direction, poly) in polys {
        let (loop_index, momentum) = gram.directions[direction];
        for (exponents, coefficient) in poly {
            symrs_core::check_cancelled()?;
            if momentum == Momentum::Loop(loop_index) {
                add_coefficient(
                    &mut divergence,
                    exponents.clone(),
                    coefficient.mul(&dimension)?,
                )?;
            }
            for (line, &power) in exponents
                .iter()
                .enumerate()
                .filter(|&(_, &power)| power != 0)
            {
                let mut lowered = exponents.clone();
                lowered[line] -= 1;
                let factor = coefficient.mul(&integer(i64::from(power)))?;
                add_affine_product(
                    &mut divergence,
                    &gram.contractions[line][direction],
                    &lowered,
                    &factor,
                )?;
            }
        }
    }
    Ok(divergence)
}

fn add_affine_product(
    target: &mut IbpPolynomial,
    affine: &AffineTerms,
    exponents: &[u32],
    coefficient: &RationalFunction,
) -> Result<(), RationalFunctionError> {
    for (axis, other) in affine {
        add_coefficient(
            target,
            times_axis(exponents, *axis),
            coefficient.mul(other)?,
        )?;
    }
    Ok(())
}

fn times_axis(exponents: &[u32], axis: Option<usize>) -> Vec<u32> {
    let mut product = exponents.to_vec();
    if let Some(axis) = axis {
        product[axis] += 1;
    }
    product
}

fn add_shifted(
    relation: &mut IbpRelation,
    select: &impl Fn(IntegralId) -> Option<IntegralId>,
    seed: &IntegralId,
    polynomial: &IbpPolynomial,
    raised: Option<usize>,
    factor: &RationalFunction,
) -> Result<(), ReductionError> {
    for (monomial, coefficient) in polynomial {
        symrs_core::check_cancelled()?;
        let powers = seed
            .powers()
            .iter()
            .enumerate()
            .map(|(line, &power)| {
                let exponent = monomial.get(line).copied().unwrap_or(0);
                let shifted =
                    i64::from(power) + i64::from(raised == Some(line)) - i64::from(exponent);
                i32::try_from(shifted).map_err(|_| ReductionError::IndexOverflow)
            })
            .collect::<Result<Vec<_>, _>>()?;
        if let Some(integral) = select(IntegralId::new(powers)) {
            add_coefficient(relation, integral, factor.mul(coefficient)?)?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ibp::family::fraction;

    #[test]
    fn projected_kernel_rejects_lost_rank_and_wrong_rational_lifts() {
        let prime = large_primes(1).next().unwrap() as i64;
        let mut limits = SparseMatrixLimits::default();
        for row in [
            vec![(0, 0, integer(prime))],
            vec![(0, 0, integer(1)), (0, 1, integer(prime + 1))],
            vec![(0, 0, fraction(1, prime))],
        ] {
            let matrix = SparseRationalFunctionMatrix::from_triplets(1, 2, row).unwrap();
            assert_eq!(rational_kernel(&matrix, &mut limits).unwrap(), None);
        }
    }

    #[test]
    fn lifted_sparse_directions_match_exact_nullspaces_at_increasing_rank() {
        for n in [8, 32, 128] {
            let entries = (0..n).flat_map(|i| [(i, i, fraction(3, 5)), (i, i + n, integer(-2))]);
            let matrix = SparseRationalFunctionMatrix::from_triplets(n, n * 2, entries).unwrap();
            let mut limits = SparseMatrixLimits::default();
            let lifted = rational_kernel(&matrix, &mut limits).unwrap().unwrap();
            assert_eq!(lifted.shape(), (n * 2, n));
            assert_eq!(lifted.nonzeros(), 2 * n);
            assert_eq!(lifted, matrix.nullspace_basis().unwrap());
        }
    }
}
