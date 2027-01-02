//! Exact one-parameter differential equations for loop-integral master bases.
//!
//! A [`DifferentialEquationSystem`] stores a coefficient matrix `M(rho, eps)` for
//! the flow parameter `rho` and the regulator `eps` (with `d = 4 - 2*eps`) such
//! that `d I_i / d rho = sum_j M_ij I_j` for the rows of [`matrix`].
//!
//! [`DifferentialEquationSystem::from_family`] differentiates every denominator
//! line through the inverse affine map between scalar products and denominator
//! lines, expands each derivative in the basis of denominator lines, and reduces
//! the resulting integrals with the exact IBP engine.  The derivative of the
//! external Gram matrix is handled through the rotation
//! `X = (1/2) G' G^-1`, so that `dG/drho = X G + G X^T`; when `G'` vanishes the
//! rotation is zero and the Gram matrix is not inverted.

use std::collections::{BTreeMap, BTreeSet, HashMap, btree_map::Entry};

use num_bigint::BigInt;
use num_rational::BigRational;
use symrs_algebra::{RationalFunction, RationalFunctionError, RationalFunctionMatrix, Symbol};

use crate::ibp::{
    CacheReductionOptions, CacheStats, IbpReductionCache, IntegralFamily, IntegralId,
    ScalarProduct, SeedBounds,
};

use super::FlowError;
use spectator::spectator_symbols;

mod basis;
pub(super) mod spectator;

pub(super) use basis::FamilyReduction;

type FlowMatrix = Vec<Vec<RationalFunction>>;

/// An exact matrix differential equation in one kinematic flow parameter.
///
/// All free symbols other than the flow parameter and regulator are inert
/// spectators. The physical dimension is `d = 4 - 2*eps`. A nonzero
/// imaginary part encodes complex coefficients as exact real/imaginary
/// rational-function pairs.
#[derive(Clone, Debug)]
pub struct DifferentialEquationSystem {
    parameter: Symbol,
    epsilon: Symbol,
    matrix: Vec<Vec<RationalFunction>>,
    imaginary: Option<Vec<Vec<RationalFunction>>>,
    basis: Option<Vec<IntegralId>>,
    cache_stats: Option<CacheStats>,
}

impl DifferentialEquationSystem {
    /// Wraps an already assembled square coefficient matrix.
    ///
    /// The flow symbol and regulator must be distinct. Specialize any
    /// spectators with [`Self::substitute`] before numerical evaluation.
    pub fn from_matrix(
        parameter: Symbol,
        epsilon: Symbol,
        matrix: Vec<Vec<RationalFunction>>,
    ) -> Result<Self, FlowError> {
        validate_flow_symbols(&parameter, &epsilon)?;
        validate_flow_matrix(&matrix)?;
        Ok(Self {
            parameter,
            epsilon,
            matrix,
            imaginary: None,
            basis: None,
            cache_stats: None,
        })
    }

    /// Wraps a complex coefficient matrix as exact real and imaginary parts.
    ///
    /// The matrix is `M = Re + i Im` in `dI/drho = M I`.  A zero imaginary
    /// part is normalized to `None`, so a purely real system keeps exactly
    /// the semantics of [`Self::from_matrix`].  Both parts must be square,
    /// equally shaped, and may depend on inert spectators.
    pub fn from_complex_matrices(
        parameter: Symbol,
        epsilon: Symbol,
        real: Vec<Vec<RationalFunction>>,
        imaginary: Vec<Vec<RationalFunction>>,
    ) -> Result<Self, FlowError> {
        validate_flow_symbols(&parameter, &epsilon)?;
        let order = validate_flow_matrix(&real)?;
        if imaginary.len() != order || imaginary.iter().any(|row| row.len() != order) {
            return Err(FlowError::InvalidInput(
                "imaginary flow matrix must match the real matrix shape".into(),
            ));
        }
        let imaginary =
            (!imaginary.iter().flatten().all(RationalFunction::is_zero)).then_some(imaginary);
        Ok(Self {
            parameter,
            epsilon,
            matrix: real,
            imaginary,
            basis: None,
            cache_stats: None,
        })
    }

    /// Builds the flow matrix for `basis` from an integral family.
    ///
    /// `basis` must list linearly independent integrals that span
    /// the reduced master space and fixes the order of matrix rows and columns.
    /// It need not be the default Laporta master set: the exact reduction of the
    /// supplied rows defines a change of basis, and the returned matrix is
    /// conjugated by that change.  `bounds` controls the exact IBP seed box used
    /// to reduce the basis and its differentiated integrals.  Integrals may carry
    /// nonzero powers only on the inversion lines
    /// (`line < family.base_line_count()`).
    pub fn from_family(
        family: &IntegralFamily,
        basis: &[IntegralId],
        parameter: Symbol,
        epsilon: Symbol,
        bounds: SeedBounds,
    ) -> Result<Self, FlowError> {
        Self::from_family_using(
            family,
            basis,
            parameter,
            epsilon,
            FamilyReduction::Direct(bounds),
        )
    }

    /// Builds an exact flow from an integral family using a shared IBP cache.
    ///
    /// One cache request covers the supplied basis and every differentiated
    /// integral. A warm cache can skip the Laporta solve entirely; see
    /// [`Self::cache_stats`].
    /// The cache can reuse valid reductions from different seed windows; the
    /// resulting masters must still be spanned by the supplied basis.
    ///
    /// Specialization fixes non-flow symbols at values independent of the flow
    /// parameter. Neither the regulator nor the family dimension may be replaced.
    pub fn from_family_cached(
        family: &IntegralFamily,
        basis: &[IntegralId],
        parameter: Symbol,
        epsilon: Symbol,
        cache: &IbpReductionCache,
        options: &CacheReductionOptions,
    ) -> Result<Self, FlowError> {
        Self::from_family_using(
            family,
            basis,
            parameter,
            epsilon,
            FamilyReduction::Cached(cache, options),
        )
    }

    /// The flow parameter symbol.
    pub fn parameter(&self) -> Symbol {
        self.parameter.clone()
    }

    /// The regulator symbol, with `d = 4 - 2*epsilon`.
    pub fn epsilon(&self) -> Symbol {
        self.epsilon.clone()
    }

    /// The square coefficient matrix, one row per basis integral.
    pub fn matrix(&self) -> &[Vec<RationalFunction>] {
        &self.matrix
    }

    /// The exact imaginary part of the coefficient matrix, when present.
    pub fn imaginary_matrix(&self) -> Option<&[Vec<RationalFunction>]> {
        self.imaginary.as_deref()
    }

    /// Iterates over real entries paired with their optional imaginary part.
    ///
    /// The imaginary component is `None` when the system is purely real.
    pub fn entries_with_imaginary(
        &self,
    ) -> impl Iterator<Item = (&RationalFunction, Option<&RationalFunction>)> {
        let imaginary = self.imaginary.as_deref();
        self.matrix
            .iter()
            .enumerate()
            .flat_map(move |(row, entries)| {
                entries
                    .iter()
                    .enumerate()
                    .map(move |(column, real)| (real, imaginary.map(|matrix| &matrix[row][column])))
            })
    }

    /// Free coefficient symbols, excluding the flow direction and regulator.
    pub fn spectator_symbols(&self) -> Result<BTreeSet<Symbol>, symrs_core::Cancelled> {
        spectator_symbols(
            self.matrix
                .iter()
                .flatten()
                .chain(self.imaginary.iter().flatten().flatten()),
            std::slice::from_ref(&self.parameter),
            &self.epsilon,
        )
    }

    /// Simultaneously substitute inert parameters without changing the IBP basis.
    pub fn substitute(
        &self,
        replacements: &HashMap<Symbol, RationalFunction>,
    ) -> Result<Self, FlowError> {
        validate_substitution(
            replacements,
            std::slice::from_ref(&self.parameter),
            &self.epsilon,
        )?;
        let mut result = self.clone();
        substitute_entries(
            result
                .matrix
                .iter_mut()
                .flatten()
                .chain(result.imaginary.iter_mut().flatten().flatten()),
            replacements,
        )?;
        result.imaginary = result
            .imaginary
            .filter(|m| m.iter().flatten().any(|e| !e.is_zero()));
        Ok(result)
    }

    pub(super) fn require_specialized(&self) -> Result<(), FlowError> {
        if let Some(symbol) = self.spectator_symbols()?.first() {
            return Err(FlowError::InvalidInput(format!(
                "specialize spectator symbol {} with substitute before numerical flow",
                symbol.name()
            )));
        }
        Ok(())
    }

    pub(super) fn with_basis(
        mut self,
        basis: Option<&[IntegralId]>,
        stats: Option<CacheStats>,
    ) -> Self {
        self.basis = basis.map(<[_]>::to_vec);
        self.cache_stats = stats;
        self
    }

    /// Number of master integrals, equal to the matrix order.
    pub fn dimension(&self) -> usize {
        self.matrix.len()
    }

    /// The integral basis used to build the system, in matrix order.
    ///
    /// Returns `None` for systems assembled directly with
    /// [`DifferentialEquationSystem::from_matrix`].
    pub fn basis(&self) -> Option<&[IntegralId]> {
        self.basis.as_deref()
    }

    /// Work reported by the IBP cache, or `None` for uncached construction.
    pub fn cache_stats(&self) -> Option<CacheStats> {
        self.cache_stats
    }

    fn from_family_using(
        family: &IntegralFamily,
        basis: &[IntegralId],
        parameter: Symbol,
        epsilon: Symbol,
        reduction: FamilyReduction<'_>,
    ) -> Result<Self, FlowError> {
        let (mut matrices, cache_stats) = family_matrices(
            family,
            basis,
            std::slice::from_ref(&parameter),
            &epsilon,
            reduction,
        )?;
        let matrix = matrices
            .pop()
            .expect("one parameter yields one coefficient matrix");
        Ok(Self::from_matrix(parameter, epsilon, matrix)?.with_basis(Some(basis), cache_stats))
    }
}

/// Extracts one exact coefficient matrix per flow parameter with one shared IBP reduction.
///
/// Each target contributes a separate seed window; the union shares one basis
/// transformation across all parameters without combining unrelated line shifts.
pub(super) fn family_matrices(
    family: &IntegralFamily,
    basis: &[IntegralId],
    parameters: &[Symbol],
    epsilon: &Symbol,
    reduction: FamilyReduction<'_>,
) -> Result<(Vec<FlowMatrix>, Option<CacheStats>), FlowError> {
    symrs_core::check_cancelled()?;
    validate_parameters(parameters, epsilon)?;
    let dimension = family.dimension();
    if dimension == *epsilon || parameters.contains(&dimension) {
        return Err(FlowError::InvalidInput(
            "the family dimension symbol must differ from the flow and regulator symbols".into(),
        ));
    }
    validate_basis(family, basis)?;
    let specialization = flow_specialization(&reduction, parameters, epsilon, &dimension)?;

    let mut differentiated = Vec::with_capacity(parameters.len());
    for parameter in parameters {
        symrs_core::check_cancelled()?;
        let derivatives = DenominatorDerivatives::new(family, parameter.clone())?;
        let expansions = derivatives
            .scalar_products
            .iter()
            .map(|&scalar_product| family.scalar_product_expansion(scalar_product))
            .collect::<Vec<_>>();
        let mut rows = differentiate_basis(family, basis, &derivatives, &expansions)?;
        if !specialization.is_empty() {
            for row in &mut rows {
                for weight in row.values_mut() {
                    *weight = weight.substitute(&specialization)?;
                }
                row.retain(|_, weight| !weight.is_zero());
            }
        }
        differentiated.push(rows);
    }

    let mut targets = basis.to_vec();
    for rows in &differentiated {
        for terms in rows {
            symrs_core::check_cancelled()?;
            targets.extend(terms.keys().cloned());
        }
    }
    targets.sort();
    targets.dedup();
    let (mut matrices, cache_stats) =
        reduction.assemble_matrices(family, basis, &targets, &differentiated)?;
    for matrix in &mut matrices {
        substitute_dimension(matrix, &dimension, epsilon)?;
    }
    Ok((matrices, cache_stats))
}

fn flow_specialization(
    reduction: &FamilyReduction<'_>,
    parameters: &[Symbol],
    epsilon: &Symbol,
    dimension: &Symbol,
) -> Result<HashMap<Symbol, RationalFunction>, FlowError> {
    let FamilyReduction::Cached(_, options) = reduction else {
        return Ok(HashMap::new());
    };
    if options.specialization.contains_key(dimension) {
        return Err(FlowError::InvalidInput(format!(
            "cannot specialize dimension symbol {}",
            dimension.name()
        )));
    }
    validate_substitution(&options.specialization, parameters, epsilon)?;
    Ok(options
        .specialization
        .iter()
        .map(|(symbol, value)| (symbol.clone(), value.clone()))
        .collect())
}

pub(super) fn validate_parameters(
    parameters: &[Symbol],
    epsilon: &Symbol,
) -> Result<(), FlowError> {
    if parameters.is_empty() {
        return Err(FlowError::InvalidInput(
            "a multi-parameter flow requires at least one parameter".into(),
        ));
    }
    let mut seen = BTreeSet::new();
    for parameter in parameters {
        validate_flow_symbols(parameter, epsilon)?;
        if !seen.insert(parameter.clone()) {
            return Err(FlowError::InvalidInput(format!(
                "flow parameter {} appears twice",
                parameter.name()
            )));
        }
    }
    Ok(())
}

/// Derivatives of the inversion denominators, expanded in scalar products.
struct DenominatorDerivatives {
    scalar_products: Vec<ScalarProduct>,
    forms: Vec<QuadraticForm>,
}

/// `sum_s coefficients[s] * x_s + constant` in the canonical scalar products.
struct QuadraticForm {
    coefficients: Vec<RationalFunction>,
    constant: RationalFunction,
}

impl DenominatorDerivatives {
    fn new(family: &IntegralFamily, parameter: Symbol) -> Result<Self, FlowError> {
        let size = family.base_line_count();
        let scalar_products =
            canonical_scalar_products(family.loop_count(), family.external_count());

        let mut inverse_map = vec![vec![RationalFunction::zero(); size]; size];
        let mut constants = vec![RationalFunction::zero(); size];
        for (row, &scalar_product) in scalar_products.iter().enumerate() {
            symrs_core::check_cancelled()?;
            let (coefficients, constant) = family.scalar_product_expansion(scalar_product);
            inverse_map[row] = coefficients;
            constants[row] = constant;
        }

        let inverse_derivative = derivative_matrix(&inverse_map, &parameter)?;
        let constant_derivative = constants
            .iter()
            .map(|constant| derivative_rational(constant, &parameter))
            .collect::<Result<Vec<_>, _>>()?;
        let map_derivative = invert_matrix(inverse_map.clone(), "scalar-product inversion")?;
        let core = multiply_matrices(
            &multiply_matrices(&map_derivative, &inverse_derivative, "derivative core")?,
            &map_derivative,
            "derivative core",
        )?;

        let rotation = external_rotation(family, &parameter)?;
        let scalar_derivative = scalar_product_derivative(&scalar_products, &rotation)?;
        let mixed = multiply_matrices(&map_derivative, &scalar_derivative, "scalar derivative")?;

        let mut forms = Vec::with_capacity(size);
        for line in 0..size {
            symrs_core::check_cancelled()?;
            let mut coefficients = vec![RationalFunction::zero(); size];
            for scalar in 0..size {
                coefficients[scalar] = mixed[line][scalar].sub(&core[line][scalar])?;
            }
            let mut constant = RationalFunction::zero();
            for (scalar, value) in constant_derivative.iter().enumerate() {
                constant = constant.sub(&map_derivative[line][scalar].mul(value)?)?;
            }
            for (scalar, value) in constants.iter().enumerate() {
                constant = constant.add(&core[line][scalar].mul(value)?)?;
            }
            forms.push(QuadraticForm {
                coefficients,
                constant,
            });
        }

        Ok(Self {
            scalar_products,
            forms,
        })
    }
}

/// Rejects repeated symmetry orbits without changing the user’s basis order.
fn validate_basis(family: &IntegralFamily, basis: &[IntegralId]) -> Result<(), FlowError> {
    let line_count = family.line_count();
    let supported = family.base_line_count();
    if basis.is_empty() {
        return Err(FlowError::InvalidInput(
            "flow matrix must contain at least one master integral".into(),
        ));
    }
    let mut seen = BTreeSet::new();
    for integral in basis {
        symrs_core::check_cancelled()?;
        if integral.len() != line_count {
            return Err(FlowError::InvalidInput(format!(
                "basis integral {integral} has {} lines, expected {line_count}",
                integral.len()
            )));
        }
        if family.is_zero_sector(integral) {
            return Err(FlowError::InvalidInput(format!(
                "basis integral {integral} is a zero sector"
            )));
        }
        if !seen.insert(family.canonical(integral)) {
            return Err(FlowError::InvalidInput(format!(
                "basis integral {integral} repeats a symmetry orbit"
            )));
        }
        for (line, &power) in integral.powers().iter().enumerate() {
            if power != 0 && line >= supported {
                return Err(FlowError::InvalidInput(format!(
                    "basis integral {integral} uses line {line}, which is outside the inversion basis"
                )));
            }
        }
    }
    Ok(())
}

/// Differentiates every basis integral and accumulates the resulting integrals.
fn differentiate_basis(
    family: &IntegralFamily,
    basis: &[IntegralId],
    derivatives: &DenominatorDerivatives,
    expansions: &[(Vec<RationalFunction>, RationalFunction)],
) -> Result<Vec<BTreeMap<IntegralId, RationalFunction>>, FlowError> {
    let mut result = Vec::with_capacity(basis.len());
    for integral in basis {
        symrs_core::check_cancelled()?;
        let powers = integral.powers();
        let mut terms = BTreeMap::new();
        for (line, &power) in powers.iter().enumerate() {
            if power == 0 {
                continue;
            }
            let factor = integer(-i64::from(power));
            let form = &derivatives.forms[line];
            let mut raised = powers.to_vec();
            raised[line] = power
                .checked_add(1)
                .ok_or(crate::ibp::ReductionError::IndexOverflow)?;
            for (scalar, coefficient) in form.coefficients.iter().enumerate() {
                symrs_core::check_cancelled()?;
                if coefficient.is_zero() {
                    continue;
                }
                let scaled = coefficient.mul(&factor)?;
                let (expansion, constant) = &expansions[scalar];
                for (shifted_line, denominator) in expansion.iter().enumerate() {
                    if denominator.is_zero() {
                        continue;
                    }
                    let mut shifted = raised.clone();
                    shifted[shifted_line] = shifted[shifted_line]
                        .checked_sub(1)
                        .ok_or(crate::ibp::ReductionError::IndexOverflow)?;
                    add_term(
                        family,
                        &mut terms,
                        IntegralId::new(shifted),
                        &scaled.mul(denominator)?,
                    )?;
                }
                add_term(
                    family,
                    &mut terms,
                    IntegralId::new(raised.clone()),
                    &scaled.mul(constant)?,
                )?;
            }
            add_term(
                family,
                &mut terms,
                IntegralId::new(raised),
                &factor.mul(&form.constant)?,
            )?;
        }
        result.push(terms);
    }
    Ok(result)
}

/// Replaces the IBP dimension symbol by `4 - 2*epsilon`.
fn substitute_dimension(
    matrix: &mut [Vec<RationalFunction>],
    dimension: &Symbol,
    epsilon: &Symbol,
) -> Result<(), FlowError> {
    if !matrix
        .iter()
        .flatten()
        .any(|entry| contains_symbol(entry, dimension))
    {
        return Ok(());
    }
    let replacement =
        integer(4).sub(&integer(2).mul(&RationalFunction::variable(epsilon.clone()))?)?;
    let replacements = HashMap::from([(dimension.clone(), replacement)]);
    substitute_entries(matrix.iter_mut().flatten(), &replacements)
}

pub(super) fn validate_substitution<'a>(
    replacements: impl IntoIterator<Item = (&'a Symbol, &'a RationalFunction)>,
    parameters: &[Symbol],
    epsilon: &Symbol,
) -> Result<(), FlowError> {
    for (symbol, value) in replacements {
        symrs_core::check_cancelled()?;
        if parameters.contains(symbol) || symbol == epsilon {
            return Err(FlowError::InvalidInput(format!(
                "cannot substitute flow or regulator symbol {}",
                symbol.name()
            )));
        }
        if parameters.iter().any(|p| contains_symbol(value, p)) {
            return Err(FlowError::InvalidInput(format!(
                "substitution for {} must be independent of the flow parameters",
                symbol.name()
            )));
        }
    }
    Ok(())
}

pub(super) fn substitute_entries<'a>(
    entries: impl Iterator<Item = &'a mut RationalFunction>,
    replacements: &HashMap<Symbol, RationalFunction>,
) -> Result<(), FlowError> {
    for entry in entries {
        symrs_core::check_cancelled()?;
        if replacements
            .keys()
            .any(|symbol| contains_symbol(entry, symbol))
        {
            *entry = entry.substitute(replacements)?;
        }
    }
    Ok(())
}

/// Rejects coincident flow and regulator symbols.
fn validate_flow_symbols(parameter: &Symbol, epsilon: &Symbol) -> Result<(), FlowError> {
    if parameter == epsilon {
        return Err(FlowError::InvalidInput(
            "flow parameter and regulator symbol must differ".into(),
        ));
    }
    Ok(())
}

/// Validates a square matrix shape, returning its order.
pub(super) fn validate_flow_matrix(matrix: &[Vec<RationalFunction>]) -> Result<usize, FlowError> {
    symrs_core::check_cancelled()?;
    if matrix.is_empty() {
        return Err(FlowError::InvalidInput(
            "flow matrix must contain at least one master integral".into(),
        ));
    }
    let width = matrix.first().map_or(0, Vec::len);
    if width == 0 || matrix.len() != width || matrix.iter().any(|row| row.len() != width) {
        return Err(FlowError::InvalidInput(
            "flow matrix must be square with equal row lengths".into(),
        ));
    }
    Ok(width)
}

pub(super) fn contains_symbol(entry: &RationalFunction, symbol: &Symbol) -> bool {
    entry
        .numerator()
        .variables()
        .iter()
        .chain(entry.denominator().variables())
        .any(|candidate| candidate == symbol)
}

/// Canonical scalar-product order used by [`IntegralFamily`].
fn canonical_scalar_products(loop_count: usize, external_count: usize) -> Vec<ScalarProduct> {
    let mut products = Vec::new();
    for first in 0..loop_count {
        for second in first..loop_count {
            products.push(ScalarProduct::loop_loop(first, second));
        }
    }
    for loop_index in 0..loop_count {
        for external_index in 0..external_count {
            products.push(ScalarProduct::loop_external(loop_index, external_index));
        }
    }
    products
}

/// Rotation `X` of the external momenta with `dG/drho = X G + G X^T`.
fn external_rotation(
    family: &IntegralFamily,
    parameter: &Symbol,
) -> Result<Vec<Vec<RationalFunction>>, FlowError> {
    let count = family.external_count();
    let mut gram = vec![vec![RationalFunction::zero(); count]; count];
    let mut derivative = vec![vec![RationalFunction::zero(); count]; count];
    for first in 0..count {
        symrs_core::check_cancelled()?;
        for second in 0..count {
            gram[first][second] = family.external_product(first, second).clone();
            derivative[first][second] = derivative_rational(&gram[first][second], parameter)?;
        }
    }
    if derivative.iter().flatten().all(RationalFunction::is_zero) {
        return Ok(vec![vec![RationalFunction::zero(); count]; count]);
    }
    let inverse = invert_matrix(gram, "external Gram matrix")?;
    let half = RationalFunction::from_rational(BigRational::new(BigInt::from(1), BigInt::from(2)));
    let mut rotation = vec![vec![RationalFunction::zero(); count]; count];
    for first in 0..count {
        symrs_core::check_cancelled()?;
        for second in 0..count {
            let mut entry = RationalFunction::zero();
            for middle in 0..count {
                entry = entry.add(&derivative[first][middle].mul(&inverse[middle][second])?)?;
            }
            rotation[first][second] = half.mul(&entry)?;
        }
    }
    Ok(rotation)
}

/// Matrix of `d x_s / d rho` in the scalar-product basis.
fn scalar_product_derivative(
    scalar_products: &[ScalarProduct],
    rotation: &[Vec<RationalFunction>],
) -> Result<Vec<Vec<RationalFunction>>, FlowError> {
    let size = scalar_products.len();
    let mut derivative = vec![vec![RationalFunction::zero(); size]; size];
    for (row, product) in scalar_products.iter().enumerate() {
        symrs_core::check_cancelled()?;
        let ScalarProduct::LoopExternal {
            loop_index,
            external_index,
        } = *product
        else {
            continue;
        };
        for (column, candidate) in scalar_products.iter().enumerate() {
            let ScalarProduct::LoopExternal {
                loop_index: candidate_loop,
                external_index: candidate_external,
            } = *candidate
            else {
                continue;
            };
            if loop_index == candidate_loop {
                derivative[row][column] = rotation[external_index][candidate_external].clone();
            }
        }
    }
    Ok(derivative)
}

/// Differentiates every entry of a rational-function matrix.
fn derivative_matrix(
    matrix: &[Vec<RationalFunction>],
    parameter: &Symbol,
) -> Result<Vec<Vec<RationalFunction>>, FlowError> {
    matrix
        .iter()
        .map(|row| {
            row.iter()
                .map(|entry| derivative_rational(entry, parameter))
                .collect::<Result<Vec<_>, _>>()
        })
        .collect::<Result<Vec<_>, _>>()
        .map_err(FlowError::from)
}

/// Differentiates one rational function with respect to `parameter`.
pub(super) fn derivative_rational(
    value: &RationalFunction,
    parameter: &Symbol,
) -> Result<RationalFunction, RationalFunctionError> {
    value.partial_derivative(parameter)
}

/// Inverts a square rational-function matrix.
fn invert_matrix(
    rows: Vec<Vec<RationalFunction>>,
    context: &str,
) -> Result<Vec<Vec<RationalFunction>>, FlowError> {
    let matrix = RationalFunctionMatrix::from_rows(rows)
        .map_err(|error| FlowError::InvalidInput(format!("{context}: {error}")))?;
    let inverse = matrix
        .inverse()
        .map_err(|error| FlowError::InvalidInput(format!("{context}: {error}")))?;
    Ok(matrix_rows(&inverse))
}

/// Multiplies two rational-function matrices.
fn multiply_matrices(
    left: &[Vec<RationalFunction>],
    right: &[Vec<RationalFunction>],
    context: &str,
) -> Result<Vec<Vec<RationalFunction>>, FlowError> {
    let left = RationalFunctionMatrix::from_rows(left.to_vec())
        .map_err(|error| FlowError::InvalidInput(format!("{context}: {error}")))?;
    let right = RationalFunctionMatrix::from_rows(right.to_vec())
        .map_err(|error| FlowError::InvalidInput(format!("{context}: {error}")))?;
    let product = left
        .mul(&right)
        .map_err(|error| FlowError::InvalidInput(format!("{context}: {error}")))?;
    Ok(matrix_rows(&product))
}

/// Converts a matrix back to owned row vectors.
fn matrix_rows(matrix: &RationalFunctionMatrix) -> Vec<Vec<RationalFunction>> {
    matrix.iter_rows().map(<[_]>::to_vec).collect()
}

/// Accumulates one term of the differentiated integrand.
fn add_term(
    family: &IntegralFamily,
    terms: &mut BTreeMap<IntegralId, RationalFunction>,
    integral: IntegralId,
    coefficient: &RationalFunction,
) -> Result<(), FlowError> {
    if coefficient.is_zero() {
        return Ok(());
    }
    let integral = family.canonical(&integral);
    if family.is_zero_sector(&integral) {
        return Ok(());
    }
    match terms.entry(integral) {
        Entry::Vacant(entry) => {
            entry.insert(coefficient.clone());
        }
        Entry::Occupied(mut entry) => {
            let updated = entry.get().add(coefficient)?;
            if updated.is_zero() {
                entry.remove();
            } else {
                *entry.get_mut() = updated;
            }
        }
    }
    Ok(())
}

/// Builds a rational constant.
fn integer(value: i64) -> RationalFunction {
    RationalFunction::from_rational(BigRational::from_integer(BigInt::from(value)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ibp::IbpSystem;

    fn rational(numerator: i64, denominator: i64) -> RationalFunction {
        RationalFunction::from_rational(BigRational::new(
            BigInt::from(numerator),
            BigInt::from(denominator),
        ))
    }

    #[test]
    fn from_matrix_validates_shape_and_symbols() {
        let rho = Symbol::new("rho");
        let epsilon = Symbol::new("eps");
        assert!(
            DifferentialEquationSystem::from_matrix(
                rho.clone(),
                epsilon.clone(),
                vec![vec![rational(1, 2)]]
            )
            .is_ok()
        );
        assert!(
            DifferentialEquationSystem::from_matrix(
                rho.clone(),
                epsilon.clone(),
                vec![vec![rational(1, 2)], Vec::new()]
            )
            .is_err()
        );
        assert!(
            DifferentialEquationSystem::from_matrix(rho.clone(), rho, vec![vec![rational(1, 2)]])
                .is_err()
        );
    }

    #[test]
    fn spectator_projection_and_ibp_specialization_commute() {
        use crate::flow::MultiParameterDifferentialEquation;
        let y = Symbol::new("y");
        let t = Symbol::new("t");
        let e = Symbol::new("e");
        let invariant = RationalFunction::variable(y.clone())
            .sub(&RationalFunction::variable(t.clone()))
            .unwrap();
        let family = IntegralFamily::massless_bubble(invariant.clone()).unwrap();
        let basis = [IntegralId::new(vec![1, 1])];
        let bounds = SeedBounds::new(2, 0);
        let pfaffian = MultiParameterDifferentialEquation::from_family(
            &family,
            &basis,
            vec![y.clone(), t.clone()],
            e.clone(),
            bounds,
        )
        .unwrap();
        pfaffian.verify_integrability().unwrap();
        let direction = pfaffian.project(&y).unwrap();
        let direct =
            DifferentialEquationSystem::from_family(&family, &basis, y.clone(), e.clone(), bounds)
                .unwrap();
        assert_eq!(direction.basis(), Some(basis.as_slice()));
        assert_eq!(direction.matrix(), direct.matrix());
        assert_eq!(
            direction.matrix()[0][0],
            RationalFunction::variable(e.clone())
                .neg()
                .div(&invariant)
                .unwrap()
        );
        assert_eq!(
            direction.spectator_symbols().unwrap(),
            BTreeSet::from([t.clone()])
        );
        let fixed = direction
            .substitute(&HashMap::from([(t.clone(), rational(3, 2))]))
            .unwrap();
        let options = CacheReductionOptions {
            bounds,
            specialization: BTreeMap::from([(t, rational(3, 2))]),
            ..CacheReductionOptions::default()
        };
        let cached = DifferentialEquationSystem::from_family_cached(
            &family,
            &basis,
            y,
            e,
            &IbpReductionCache::new(),
            &options,
        )
        .unwrap();
        assert_eq!(fixed.matrix(), cached.matrix());
        assert_eq!(fixed.basis(), direct.basis());
        assert!(fixed.spectator_symbols().unwrap().is_empty());
    }

    #[test]
    fn spectator_in_imaginary_part_cannot_reach_numeric_compilers() {
        use crate::flow::{EvaluationOptions, IntegralEvaluator, MpIntegralEvaluator};
        use symrs_algebra::high_precision::BinaryPrecision;
        let t = Symbol::new("t");
        let system = DifferentialEquationSystem::from_complex_matrices(
            Symbol::new("y"),
            Symbol::new("eps"),
            vec![vec![RationalFunction::zero()]],
            vec![vec![RationalFunction::variable(t.clone())]],
        )
        .unwrap();
        assert!(
            matches!(system.singular_poles(), Err(FlowError::InvalidInput(message)) if message.contains("spectator symbol t"))
        );
        assert!(
            matches!(IntegralEvaluator::new(&system, EvaluationOptions::default()), Err(FlowError::InvalidInput(message)) if message.contains("spectator symbol t"))
        );
        assert!(
            matches!(MpIntegralEvaluator::new(&system, BinaryPrecision::new(96).unwrap(), EvaluationOptions::default()), Err(FlowError::InvalidInput(message)) if message.contains("spectator symbol t"))
        );
        let fixed = system
            .substitute(&HashMap::from([(t, RationalFunction::zero())]))
            .unwrap();
        assert!(fixed.imaginary_matrix().is_none());
        assert!(fixed.singular_poles().unwrap().is_empty());
    }

    #[test]
    fn spectator_symbols_are_not_captured_by_canonicalization() {
        let y = Symbol::new("y");
        let e = Symbol::new("eps");
        let t = RationalFunction::variable(Symbol::new("__canonical_0"));
        let shift = RationalFunction::variable(y.clone()).sub(&t).unwrap();
        let coefficient = RationalFunction::variable(e.clone()).mul(&t).unwrap();
        let entry = coefficient
            .add(&RationalFunction::one())
            .unwrap()
            .div(&shift)
            .unwrap();
        let system = DifferentialEquationSystem::from_matrix(y, e, vec![vec![entry]]).unwrap();
        let canonical = system.canonicalize().unwrap();
        let transformed = system.gauge_transform(canonical.gauge().to_vec()).unwrap();
        assert!(transformed.is_epsilon_form().unwrap());
        assert_eq!(
            transformed.singular_points().unwrap(),
            std::slice::from_ref(&t)
        );
        assert_eq!(
            transformed.residue_matrix(&t).unwrap(),
            vec![vec![coefficient]]
        );
        assert_eq!(canonical.residues(), &[(t.clone(), vec![vec![t]])]);
    }

    #[test]
    fn spectator_residue_includes_higher_order_laurent_terms() {
        let y = Symbol::new("y");
        let e = Symbol::new("eps");
        let t = RationalFunction::variable(Symbol::new("t"));
        let x = RationalFunction::variable(y.clone());
        let shift = x.sub(&t).unwrap();
        let denominator = shift.pow(3).unwrap().mul(&x).unwrap();
        let entry = denominator.reciprocal().unwrap();
        let system = DifferentialEquationSystem::from_matrix(y, e, vec![vec![entry]]).unwrap();
        assert_eq!(
            system.singular_points().unwrap(),
            [RationalFunction::zero(), t.clone()]
        );
        let residue = t.pow(3).unwrap().reciprocal().unwrap();
        assert_eq!(system.residue_matrix(&t).unwrap()[0][0], residue);
        assert_eq!(
            system.residue_matrix(&RationalFunction::zero()).unwrap()[0][0],
            residue.neg()
        );
    }

    #[test]
    fn massless_bubble_flow_is_minus_epsilon_over_rho() {
        let rho = Symbol::new("rho");
        let epsilon = Symbol::new("eps");
        let family =
            IntegralFamily::massless_bubble(RationalFunction::variable(rho.clone())).unwrap();
        let basis = [IntegralId::new(vec![1, 1])];
        let system = DifferentialEquationSystem::from_family(
            &family,
            &basis,
            rho.clone(),
            epsilon.clone(),
            SeedBounds::new(2, 0),
        )
        .expect("massless bubble flow");
        let expected = RationalFunction::variable(epsilon)
            .neg()
            .div(&RationalFunction::variable(rho))
            .unwrap();
        assert_eq!(system.matrix(), &[vec![expected]]);
    }

    #[test]
    fn dotted_bubble_basis_flow_matches_analytic_derivative() {
        let rho = Symbol::new("rho");
        let epsilon = Symbol::new("eps");
        let family =
            IntegralFamily::massless_bubble(RationalFunction::variable(rho.clone())).unwrap();
        let dotted = [IntegralId::new(vec![2, 1])];
        let bounds = SeedBounds::new(3, 0);
        // I(2,1) reduces to -(1 - 2 eps)/rho * I(1,1); the reduction
        // coefficient is rho-dependent, so the dotted flow is -(1 + eps)/rho.
        let expected = RationalFunction::one()
            .add(&RationalFunction::variable(epsilon.clone()))
            .unwrap()
            .neg()
            .div(&RationalFunction::variable(rho.clone()))
            .unwrap();
        let alternative =
            DifferentialEquationSystem::from_family(&family, &dotted, rho, epsilon, bounds)
                .expect("dotted bubble flow");
        assert_eq!(alternative.matrix(), &[vec![expected]]);
    }

    #[test]
    fn equal_mass_bubble_flow_matches_closed_form() {
        let rho = Symbol::new("rho");
        let epsilon = Symbol::new("eps");
        let r = RationalFunction::variable(rho.clone());
        let e = RationalFunction::variable(epsilon.clone());
        let family = IntegralFamily::equal_mass_bubble(rational(1, 1), r.neg()).unwrap();
        let basis = [IntegralId::new(vec![1, 0]), IntegralId::new(vec![1, 1])];
        let system = DifferentialEquationSystem::from_family(
            &family,
            &basis,
            rho,
            epsilon,
            SeedBounds::new(2, 1),
        )
        .expect("equal-mass bubble flow");
        let denominator = r.mul(&r.add(&rational(4, 1)).unwrap()).unwrap();
        let tadpole = rational(2, 1)
            .sub(&rational(2, 1).mul(&e).unwrap())
            .unwrap()
            .div(&denominator)
            .unwrap();
        let bubble = e
            .mul(&r)
            .unwrap()
            .add(&rational(2, 1))
            .unwrap()
            .neg()
            .div(&denominator)
            .unwrap();
        assert_eq!(
            system.matrix(),
            &[
                vec![RationalFunction::zero(), RationalFunction::zero()],
                vec![tadpole, bubble]
            ]
        );
    }

    #[test]
    fn massless_sunrise_flow_is_single_master() {
        let rho = Symbol::new("rho");
        let epsilon = Symbol::new("eps");
        let family =
            IntegralFamily::massless_sunrise(RationalFunction::variable(rho.clone())).unwrap();
        let basis = [IntegralId::new(vec![1, 1, 1, 0, 0])];
        let expected = RationalFunction::one()
            .sub(
                &integer(2)
                    .mul(&RationalFunction::variable(epsilon.clone()))
                    .unwrap(),
            )
            .unwrap()
            .div(&RationalFunction::variable(rho.clone()))
            .unwrap();
        let system = DifferentialEquationSystem::from_family(
            &family,
            &basis,
            rho,
            epsilon,
            SeedBounds::new(2, 1),
        )
        .expect("massless sunrise flow");
        assert_eq!(system.dimension(), 1);
        assert_eq!(system.basis(), Some(&basis[..]));
        assert_eq!(system.matrix(), &[vec![expected]]);
    }
    #[test]
    fn flow_preserves_noncanonical_basis_order_and_rejects_repeated_orbits() {
        let x = Symbol::new("x");
        let family =
            IntegralFamily::equal_mass_bubble(integer(1), RationalFunction::variable(x.clone()))
                .unwrap();
        let build = |basis: &[IntegralId]| {
            DifferentialEquationSystem::from_family(
                &family,
                basis,
                x.clone(),
                Symbol::new("eps"),
                SeedBounds::new(1, 0),
            )
        };
        let canonical = [IntegralId::new(vec![1, 0]), IntegralId::new(vec![1, 1])];
        let reflected = [IntegralId::new(vec![0, 1]), canonical[1].clone()];
        let alternate = build(&reflected).unwrap();
        assert_eq!(alternate.basis(), Some(reflected.as_slice()));
        assert_eq!(alternate.matrix(), build(&canonical).unwrap().matrix());
        assert!(matches!(
            build(&[reflected[0].clone(), canonical[0].clone()]),
            Err(FlowError::InvalidInput(_))
        ));
    }

    #[test]
    fn equal_mass_dotted_tadpole_basis_gives_same_flow() {
        let rho = Symbol::new("rho");
        let epsilon = Symbol::new("eps");
        let r = RationalFunction::variable(rho.clone());
        let family = IntegralFamily::equal_mass_bubble(rational(1, 1), r.neg()).unwrap();
        let canonical = [IntegralId::new(vec![1, 0]), IntegralId::new(vec![1, 1])];
        let dotted = [IntegralId::new(vec![2, 0]), IntegralId::new(vec![1, 1])];
        let bounds = SeedBounds::new(3, 1);
        let expected = DifferentialEquationSystem::from_family(
            &family,
            &canonical,
            rho.clone(),
            epsilon.clone(),
            bounds,
        )
        .expect("canonical equal-mass flow");
        let alternative =
            DifferentialEquationSystem::from_family(&family, &dotted, rho, epsilon.clone(), bounds)
                .expect("dotted equal-mass flow");
        let targets = [
            dotted[0].clone(),
            dotted[1].clone(),
            canonical[0].clone(),
            canonical[1].clone(),
        ];
        let system = IbpSystem::generate(&family, &targets, bounds).unwrap();
        let reduction = system.reduce_direct(&targets).unwrap();
        let coefficient = reduction.solutions[&dotted[0]][&canonical[0]].clone();
        let dimension = family.dimension();
        let replacement = integer(4)
            .sub(
                &integer(2)
                    .mul(&RationalFunction::variable(epsilon))
                    .unwrap(),
            )
            .unwrap();
        let replacements = HashMap::from([(dimension, replacement)]);
        let coefficient = coefficient.substitute(&replacements).unwrap();
        let zero = RationalFunction::zero();
        let transformation = vec![
            vec![coefficient, zero.clone()],
            vec![zero, RationalFunction::one()],
        ];
        let left = multiply_matrices(alternative.matrix(), &transformation, "dot test").unwrap();
        let right = multiply_matrices(&transformation, expected.matrix(), "dot test").unwrap();
        assert_eq!(left, right);
    }

    #[test]
    fn cached_dotted_bubble_flow_matches_exact_uncached_matrix() {
        let rho = Symbol::new("rho");
        let epsilon = Symbol::new("eps");
        let family =
            IntegralFamily::massless_bubble(RationalFunction::variable(rho.clone())).unwrap();
        let basis = [IntegralId::new(vec![2, 1])];
        let options = CacheReductionOptions {
            bounds: SeedBounds::new(3, 0),
            ..CacheReductionOptions::default()
        };
        let uncached = DifferentialEquationSystem::from_family(
            &family,
            &basis,
            rho.clone(),
            epsilon.clone(),
            options.bounds,
        )
        .unwrap();
        let cached = DifferentialEquationSystem::from_family_cached(
            &family,
            &basis,
            rho,
            epsilon,
            &IbpReductionCache::new(),
            &options,
        )
        .unwrap();
        assert_eq!(cached.matrix(), uncached.matrix());
        assert_eq!(cached.basis(), uncached.basis());
        assert_eq!(uncached.cache_stats(), None);
        assert!(cached.cache_stats().unwrap().laporta_targets > 0);
    }

    #[test]
    fn cached_flow_specializes_the_derivative_as_well_as_ibp() {
        let scale = Symbol::new("scale");
        let rho = Symbol::new("rho");
        let epsilon = Symbol::new("eps");
        let flow = RationalFunction::variable(rho.clone());
        let mass =
            |scale: RationalFunction| scale.mul(&flow).unwrap().add(&rational(1, 1)).unwrap();
        let family =
            IntegralFamily::massive_tadpole(mass(RationalFunction::variable(scale.clone())))
                .unwrap();
        let fixed_family = IntegralFamily::massive_tadpole(mass(rational(3, 2))).unwrap();
        let basis = [IntegralId::new(vec![1])];
        let options = CacheReductionOptions {
            bounds: SeedBounds::new(2, 0),
            specialization: BTreeMap::from([(scale, rational(3, 2))]),
            ..CacheReductionOptions::default()
        };
        let expected = DifferentialEquationSystem::from_family(
            &fixed_family,
            &basis,
            rho.clone(),
            epsilon.clone(),
            options.bounds,
        )
        .unwrap();
        let cached = DifferentialEquationSystem::from_family_cached(
            &family,
            &basis,
            rho,
            epsilon,
            &IbpReductionCache::new(),
            &options,
        )
        .unwrap();
        assert_eq!(cached.matrix(), expected.matrix());
    }

    #[test]
    fn cached_flow_rejects_flow_dependent_specialization() {
        let rho = Symbol::new("rho");
        let flow = RationalFunction::variable(rho.clone());
        let family = IntegralFamily::massless_bubble(flow.clone()).unwrap();
        let options = CacheReductionOptions {
            specialization: BTreeMap::from([(Symbol::new("m2"), flow)]),
            ..CacheReductionOptions::default()
        };
        let cache = IbpReductionCache::new();
        let result = DifferentialEquationSystem::from_family_cached(
            &family,
            &[IntegralId::new(vec![1, 1])],
            rho,
            Symbol::new("eps"),
            &cache,
            &options,
        );
        assert!(matches!(result, Err(FlowError::InvalidInput(_))));
        assert!(cache.is_empty());
    }

    #[test]
    fn cached_flow_prefix_reuse_closes_enlarged_basis_and_keeps_cache_clean_on_failure() {
        let s = Symbol::new("s");
        let epsilon = Symbol::new("eps");
        let family = IntegralFamily::equal_mass_bubble(
            rational(1, 1),
            RationalFunction::variable(s.clone()),
        )
        .unwrap();
        let tadpole = IntegralId::new(vec![1, 0]);
        let bubble = IntegralId::new(vec![1, 1]);
        let options = CacheReductionOptions {
            bounds: SeedBounds::new(0, 0),
            ..CacheReductionOptions::default()
        };

        // Incomplete basis fails without publishing partial entries into an empty cache.
        let empty_cache = IbpReductionCache::new();
        let incomplete = DifferentialEquationSystem::from_family_cached(
            &family,
            std::slice::from_ref(&bubble),
            s.clone(),
            epsilon.clone(),
            &empty_cache,
            &options,
        );
        assert!(matches!(incomplete, Err(FlowError::MissingMaster(_))));
        assert!(empty_cache.is_empty());

        // Prime cache with a smaller prefix basis, then expand to the full basis.
        let full_basis = [tadpole.clone(), bubble.clone()];
        let expected = DifferentialEquationSystem::from_family(
            &family,
            &full_basis,
            s.clone(),
            epsilon.clone(),
            options.bounds,
        )
        .unwrap();
        let cache = IbpReductionCache::new();
        let prefix = DifferentialEquationSystem::from_family_cached(
            &family,
            std::slice::from_ref(&tadpole),
            s.clone(),
            epsilon.clone(),
            &cache,
            &options,
        )
        .unwrap();
        assert_eq!(prefix.dimension(), 1);
        // Also inject an under-reduced identity for a dotted integral to simulate
        // a stale small-window cache entry before expanding the basis.
        let dotted = IntegralId::new(vec![2, 1]);
        cache
            .insert(
                &family,
                &BTreeMap::new(),
                &dotted,
                BTreeMap::from([(dotted.clone(), RationalFunction::one())]),
            )
            .unwrap();
        let enlarged = DifferentialEquationSystem::from_family_cached(
            &family,
            &full_basis,
            s.clone(),
            epsilon.clone(),
            &cache,
            &options,
        )
        .unwrap();
        assert_eq!(enlarged.matrix(), expected.matrix());
        // After closure upgrades the cache, a repeated full call is warm.
        let warm = DifferentialEquationSystem::from_family_cached(
            &family,
            &full_basis,
            s,
            epsilon,
            &cache,
            &options,
        )
        .unwrap();
        assert_eq!(warm.matrix(), expected.matrix());
        assert_eq!(warm.cache_stats().unwrap().laporta_targets, 0);
    }

    #[test]
    fn cached_flow_double_box_prefix_reuse_matches_fresh_cache() {
        use crate::graph::FeynmanGraph;
        use symrs_core::Expr;

        let x = Symbol::new("x");
        let epsilon = Symbol::new("eps");
        let graph = FeynmanGraph::planar_double_box();
        let gram = graph
            .external_gram(Some([Expr::integer(1), Expr::symbol("x")]))
            .unwrap();
        let family = graph
            .to_ibp_family(gram, vec![], Symbol::new("d"))
            .unwrap()
            .unwrap();

        // Closed 8-master basis of massless planar double box (discovered from the top sector).
        // Closed 3-master sub-basis of planar double box: s-sunrise, t-sunrise, double-bubble.
        let basis = vec![
            IntegralId::new(vec![1, 0, 0, 1, 0, 0, 1, 0, 0]),
            IntegralId::new(vec![0, 0, 1, 0, 0, 1, 1, 0, 0]),
            IntegralId::new(vec![1, 1, 0, 1, 1, 0, 0, 0, 0]),
        ];
        let options = CacheReductionOptions {
            bounds: SeedBounds::new(0, 0),
            ..CacheReductionOptions::default()
        };
        let fresh = DifferentialEquationSystem::from_family(
            &family,
            &basis,
            x.clone(),
            epsilon.clone(),
            options.bounds,
        )
        .unwrap();
        let cache = IbpReductionCache::new();
        let prefix = DifferentialEquationSystem::from_family_cached(
            &family,
            &basis[..2],
            x.clone(),
            epsilon.clone(),
            &cache,
            &options,
        )
        .unwrap();
        assert_eq!(prefix.dimension(), 2);
        let full = DifferentialEquationSystem::from_family_cached(
            &family,
            &basis,
            x.clone(),
            epsilon.clone(),
            &cache,
            &options,
        )
        .unwrap();
        assert_eq!(full.matrix(), fresh.matrix());
        let warm = DifferentialEquationSystem::from_family_cached(
            &family, &basis, x, epsilon, &cache, &options,
        )
        .unwrap();
        assert_eq!(warm.matrix(), fresh.matrix());
        assert_eq!(warm.cache_stats().unwrap().laporta_targets, 0);
    }
}
