//! Polynomial IBP vector fields tangent to selected propagator hypersurfaces.

use std::borrow::Cow;
use std::collections::BTreeMap;

use symrs_algebra::{
    RationalFunction, SparseMatrixError, SparseMatrixLimits, SparseMatrixResource,
    SparseRationalFunctionMatrix,
};

use super::family::{IntegralFamily, IntegralId, Momentum, integer};
use super::generator::{IbpRelation, add_coefficient};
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
    /// The protection mask includes a nonexistent or numerator-only line.
    #[error("invalid physical-line syzygy mask {0:#x}")]
    InvalidMask(u64),
    /// The sparse coefficient match or exact nullspace calculation failed.
    #[error(transparent)]
    Sparse(#[from] SparseMatrixError),
}

impl SyzygyIbpGenerator<'static> {
    /// Constructs a generator that owns its family.
    pub fn new_owned(
        family: IntegralFamily,
        protected: u64,
        max_degree: u32,
    ) -> Result<Self, SyzygyError> {
        Self::build(Cow::Owned(family), protected, max_degree)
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
    /// family line index, including dependent propagators. The calculation uses
    /// the algebra crate's default sparse matrix resource limits.
    pub fn new(
        family: &'a IntegralFamily,
        protected: u64,
        max_degree: u32,
    ) -> Result<Self, SyzygyError> {
        Self::build(Cow::Borrowed(family), protected, max_degree)
    }

    fn build(
        family: Cow<'a, IntegralFamily>,
        protected: u64,
        max_degree: u32,
    ) -> Result<Self, SyzygyError> {
        let family_ref = family.as_ref();
        let physical = (0..family_ref.line_count())
            .filter(|&line| !family_ref.is_scalar_product_line(line))
            .fold(0, |mask, line| mask | (1 << line));
        if protected & !physical != 0 {
            return Err(SyzygyError::InvalidMask(protected));
        }

        let gram = GramDerivatives::new(family_ref);
        let equations = (0..family_ref.line_count())
            .filter(|&line| protected & (1 << line) != 0)
            .filter_map(|line| {
                let (coefficients, constant) = family_ref.line_expansion(line);
                let terms = affine_terms(coefficients, constant);
                // Constant lines have zero directional derivative; use f_i = 0.
                terms
                    .iter()
                    .any(|(axis, _)| axis.is_some())
                    .then_some((line, terms))
            })
            .collect::<Vec<_>>();
        let columns = gram.directions.len() + equations.len();
        let vector_fields = if columns == 0 {
            Vec::new()
        } else {
            let limits = SparseMatrixLimits::default();
            let monomials =
                bounded_monomials(family_ref.base_line_count(), max_degree, columns, limits)?;
            let basis = coefficient_kernel(&gram, &equations, &monomials, limits)?;
            decode_basis(family_ref, &gram, &equations, &monomials, &basis, protected)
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
        if seed.len() != self.family.line_count() {
            return Err(ReductionError::MissingTarget(seed.clone()));
        }
        let mut relations = Vec::new();
        for field in &self.vector_fields {
            let relation = field.identity(seed)?;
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

    fn identity(&self, seed: &IntegralId) -> Result<IbpRelation, ReductionError> {
        let mut relation = IbpRelation::new();
        add_shifted(
            &mut relation,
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
    fn new(family: &IntegralFamily) -> Self {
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
                        let form = family.contraction(line, loop_index, momentum);
                        affine_terms(form.coefficients, form.constant)
                    })
                    .collect()
            })
            .collect();
        Self {
            directions,
            contractions,
        }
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
) -> Result<Vec<Vec<u32>>, SparseMatrixError> {
    let limit = (limits.max_columns.min(limits.max_rows) / blocks) as u64;
    let mut count = 1;
    for axis in 1..=axes as u64 {
        count = count * (u64::from(degree) + axis) / axis;
        if count > limit {
            return Err(resource_limit(
                SparseMatrixResource::Columns,
                limits.max_columns,
            ));
        }
    }
    let mut monomials = Vec::with_capacity(count as usize);
    enumerate_monomials(&mut monomials, &mut Vec::with_capacity(axes), axes, degree);
    Ok(monomials)
}

fn enumerate_monomials(
    monomials: &mut Vec<Vec<u32>>,
    prefix: &mut Vec<u32>,
    remaining_axes: usize,
    available_degree: u32,
) {
    if remaining_axes == 0 {
        monomials.push(prefix.clone());
        return;
    }
    for degree in 0..=available_degree {
        prefix.push(degree);
        enumerate_monomials(
            monomials,
            prefix,
            remaining_axes - 1,
            available_degree - degree,
        );
        prefix.pop();
    }
}

fn coefficient_kernel(
    gram: &GramDerivatives,
    equations: &[(usize, AffineTerms)],
    monomials: &[Vec<u32>],
    limits: SparseMatrixLimits,
) -> Result<SparseRationalFunctionMatrix, SparseMatrixError> {
    let mut rows = BTreeMap::new();
    let mut entries = Vec::new();
    for (equation, (line, divisor)) in equations.iter().enumerate() {
        let direction_blocks = gram.contractions[*line].iter().enumerate();
        let cofactor_block = (gram.directions.len() + equation, divisor);
        for (block, terms) in direction_blocks.chain(std::iter::once(cofactor_block)) {
            for (monomial, exponents) in monomials.iter().enumerate() {
                let column = block * monomials.len() + monomial;
                for (axis, coefficient) in terms {
                    if entries.len() == limits.max_input_entries {
                        return Err(resource_limit(
                            SparseMatrixResource::InputEntries,
                            limits.max_input_entries,
                        ));
                    }
                    let next_row = rows.len();
                    let row = *rows
                        .entry((equation, times_axis(exponents, *axis)))
                        .or_insert(next_row);
                    if row >= limits.max_rows {
                        return Err(resource_limit(SparseMatrixResource::Rows, limits.max_rows));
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
    SparseRationalFunctionMatrix::from_triplets_with_limits(rows.len(), columns, entries, limits)?
        .nullspace_basis_with_limits(limits)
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
) -> Vec<IbpSyzygy> {
    let mut fields = (0..basis.columns())
        .map(|_| IbpSyzygy {
            coefficients: BTreeMap::new(),
            divergence: IbpPolynomial::new(),
            derivatives: BTreeMap::new(),
            protected,
        })
        .collect::<Vec<_>>();
    for (coefficient_index, field, coefficient) in basis.iter_nonzero() {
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
        field.divergence = divergence(family, gram, &field.coefficients);
        for (line, contractions) in gram.contractions.iter().enumerate() {
            if protected & (1 << line) != 0 {
                continue;
            }
            let mut derivative = IbpPolynomial::new();
            for (&direction, poly) in &field.coefficients {
                for (exponents, coefficient) in poly {
                    add_affine_product(
                        &mut derivative,
                        &contractions[direction],
                        exponents,
                        coefficient,
                    );
                }
            }
            if !derivative.is_empty() {
                field.derivatives.insert(line, derivative);
            }
        }
    }
    fields
}

fn divergence(
    family: &IntegralFamily,
    gram: &GramDerivatives,
    polys: &BTreeMap<usize, IbpPolynomial>,
) -> IbpPolynomial {
    let dimension = RationalFunction::variable(family.dimension());
    let mut divergence = IbpPolynomial::new();
    for (&direction, poly) in polys {
        let (loop_index, momentum) = gram.directions[direction];
        for (exponents, coefficient) in poly {
            if momentum == Momentum::Loop(loop_index) {
                add_coefficient(
                    &mut divergence,
                    exponents.clone(),
                    linear::mul(coefficient, &dimension),
                );
            }
            for (line, &power) in exponents
                .iter()
                .enumerate()
                .filter(|&(_, &power)| power != 0)
            {
                let mut lowered = exponents.clone();
                lowered[line] -= 1;
                let factor = linear::mul(coefficient, &integer(i64::from(power)));
                add_affine_product(
                    &mut divergence,
                    &gram.contractions[line][direction],
                    &lowered,
                    &factor,
                );
            }
        }
    }
    divergence
}

fn add_affine_product(
    target: &mut IbpPolynomial,
    affine: &AffineTerms,
    exponents: &[u32],
    coefficient: &RationalFunction,
) {
    for (axis, other) in affine {
        add_coefficient(
            target,
            times_axis(exponents, *axis),
            linear::mul(coefficient, other),
        );
    }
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
    seed: &IntegralId,
    polynomial: &IbpPolynomial,
    raised: Option<usize>,
    factor: &RationalFunction,
) -> Result<(), ReductionError> {
    for (monomial, coefficient) in polynomial {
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
        add_coefficient(
            relation,
            IntegralId::new(powers),
            linear::mul(factor, coefficient),
        );
    }
    Ok(())
}
