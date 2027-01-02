//! Macaulay’s resultant of a square system of homogeneous forms over `Q[parameters]`.

use std::collections::{BTreeMap, BTreeSet};

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Signed, Zero};
use rayon::prelude::*;
use symrs_core::{ActiveCancellation, Symbol};

use super::coordinates::{CoordinateOrder, homogeneous_degree};
use super::fraction_free;
use crate::curves::CurveError;
use crate::ideal::{AlgebraicCoefficients, commutative::CommutativeAlgebraError};
use crate::linear::{dense_modular::blocked::Echelon, exact_field::FieldError};
use crate::modular::{
    CrtPrimeStep, Zp64, ff_kernel::splitmix64, large_prime_fields,
    reconstruct_univariate_rational_zp64,
};
use crate::polynomial::{CompactPoly, PackedMonomial, Polynomial, SmallInt};
use crate::{Expr, ExtensionError, PolynomialError, RationalFunctionError};

/// Bounds the order of the Macaulay matrix.
#[derive(Clone, Copy, Debug)]
pub struct MacaulayLimits {
    max_matrix_order: usize,
}

impl Default for MacaulayLimits {
    fn default() -> Self {
        Self::unbounded()
    }
}

impl MacaulayLimits {
    /// Removes work budgets, subject to representation and allocation limits.
    #[must_use]
    pub const fn unbounded() -> Self {
        Self {
            max_matrix_order: usize::MAX,
        }
    }

    /// Sets the maximum number of rows (and columns) in the Macaulay matrix.
    #[must_use]
    pub const fn with_max_matrix_order(mut self, limit: usize) -> Self {
        self.max_matrix_order = limit;
        self
    }
}

/// Computes the homogeneous resultant of as many forms as projective coordinates.
///
/// Form `i` is paired with variable `i`. For pure powers `c_i x_i^d_i` the
/// sign is normalized so the result is `∏ c_i^(∏_{j≠i} d_j)`. The resultant is
/// zero exactly when the forms have a common point over the algebraic closure,
/// including points in the hyperplane at infinity of any affine chart.
/// Use [`parametric_macaulay_resultant`] for polynomial coefficients.
///
/// # Errors
///
/// Returns an error for an empty or nonsquare system, repeated or undeclared
/// coordinates, nonhomogeneous forms, zero or constant forms, or exceeded bounds.
pub fn macaulay_resultant(
    forms: &[Polynomial],
    variables: &[Symbol],
) -> Result<BigRational, CurveError> {
    macaulay_resultant_with_limits(forms, variables, MacaulayLimits::default())
}

/// Computes [`macaulay_resultant`] with an explicit matrix order limit.
///
/// # Errors
///
/// Returns the same errors as [`macaulay_resultant`].
pub fn macaulay_resultant_with_limits(
    forms: &[Polynomial],
    variables: &[Symbol],
    limits: MacaulayLimits,
) -> Result<BigRational, CurveError> {
    let forms = split_forms(forms, variables)?;
    if forms.iter().any(|form| !form.parameters.is_empty()) {
        return Err(CurveError::InvalidInput(
            "polynomial uses an undeclared coordinate",
        ));
    }
    let value = resultant(&forms, limits)?;
    Ok(value.terms.into_values().next().unwrap_or_default())
}

/// Computes the homogeneous resultant over the polynomial ring in all symbols
/// outside `variables`. Only powers of the ordered projective coordinates
/// count toward homogeneity. The normalization is that of [`macaulay_resultant`].
///
/// The result has no denominators in the parameters, including at parameter
/// values where the extraneous Macaulay minor vanishes.
///
/// # Errors
///
/// As for [`macaulay_resultant`], except that extra symbols are parameters.
pub fn parametric_macaulay_resultant(
    forms: &[Polynomial],
    variables: &[Symbol],
) -> Result<Polynomial, CurveError> {
    parametric_macaulay_resultant_with_limits(forms, variables, MacaulayLimits::default())
}

/// Computes [`parametric_macaulay_resultant`] with an explicit matrix order limit.
///
/// # Errors
///
/// Returns the same errors as [`parametric_macaulay_resultant`].
pub fn parametric_macaulay_resultant_with_limits(
    forms: &[Polynomial],
    variables: &[Symbol],
    limits: MacaulayLimits,
) -> Result<Polynomial, CurveError> {
    let forms = split_forms(forms, variables)?;
    resultant(&forms, limits)
}

/// Homogeneous resultant with exact algebraic coefficients and no free parameters.
pub fn macaulay_resultant_exprs(forms: &[Expr], variables: &[Symbol]) -> Result<Expr, CurveError> {
    macaulay_resultant_exprs_with_limits(forms, variables, MacaulayLimits::default())
}

/// As [`macaulay_resultant_exprs`], with an explicit matrix order limit.
pub fn macaulay_resultant_exprs_with_limits(
    forms: &[Expr],
    variables: &[Symbol],
    limits: MacaulayLimits,
) -> Result<Expr, CurveError> {
    if forms
        .iter()
        .flat_map(Expr::free_symbols_iter)
        .any(|s| !variables.contains(s))
    {
        return Err(CurveError::InvalidInput(
            "polynomial uses an undeclared coordinate",
        ));
    }
    parametric_macaulay_resultant_exprs_with_limits(forms, variables, limits)
}

/// Homogeneous resultant over a common number field with polynomial parameters.
pub fn parametric_macaulay_resultant_exprs(
    forms: &[Expr],
    variables: &[Symbol],
) -> Result<Expr, CurveError> {
    parametric_macaulay_resultant_exprs_with_limits(forms, variables, MacaulayLimits::default())
}

/// As [`parametric_macaulay_resultant_exprs`], with an explicit matrix order limit.
pub fn parametric_macaulay_resultant_exprs_with_limits(
    forms: &[Expr],
    variables: &[Symbol],
    limits: MacaulayLimits,
) -> Result<Expr, CurveError> {
    let field = AlgebraicCoefficients::discover(forms, variables).map_err(extension_error)?;
    let forms = forms
        .iter()
        .map(|form| {
            field.polynomial(form).map_err(|error| match error {
                CommutativeAlgebraError::Cancelled(e)
                | CommutativeAlgebraError::Polynomial(PolynomialError::Cancelled(e))
                | CommutativeAlgebraError::RationalFunction(RationalFunctionError::Polynomial(
                    PolynomialError::Cancelled(e),
                )) => CurveError::Cancelled(e),
                CommutativeAlgebraError::Polynomial(PolynomialError::DomainRestricted) => {
                    CurveError::InvalidInput(
                        "domain-restricted expressions are not plain polynomials",
                    )
                }
                CommutativeAlgebraError::Extension(e) => extension_error(e),
                _ => CurveError::InvalidInput("form is not a polynomial over algebraic constants"),
            })
        })
        .collect::<Result<Vec<_>, _>>()?;
    // The resultant is polynomial in the coefficients, so specializing the
    // generator commutes with the exact quotient, even at a singular minor.
    let value = parametric_macaulay_resultant_with_limits(&forms, variables, limits)?;
    field.lower(&value).map_err(extension_error)
}

fn extension_error(error: ExtensionError) -> CurveError {
    match error {
        ExtensionError::Cancelled(e) => CurveError::Cancelled(e),
        ExtensionError::ResourceLimit => CurveError::LimitExceeded("coefficient field"),
        ExtensionError::DivisionByZero | ExtensionError::NotPolynomial => {
            CurveError::InvalidInput("invalid algebraic coefficient")
        }
        _ => CurveError::Arithmetic("algebraic coefficient field"),
    }
}

struct Form {
    degree: usize,
    parameters: Vec<Symbol>,
    coefficients: BTreeMap<Vec<u32>, CompactPoly>,
    denominator: BigInt,
}

fn split_forms(forms: &[Polynomial], variables: &[Symbol]) -> Result<Vec<Form>, CurveError> {
    symrs_core::check_cancelled()?;
    if forms.is_empty() || forms.len() != variables.len() {
        return Err(CurveError::InvalidInput(
            "one form per coordinate is required",
        ));
    }
    let coordinates = CoordinateOrder::new(variables)?;
    forms
        .iter()
        .map(|form| Form::split(form, &coordinates, variables.len()))
        .collect()
}

impl Form {
    fn split(
        form: &Polynomial,
        coordinates: &CoordinateOrder<'_>,
        arity: usize,
    ) -> Result<Self, CurveError> {
        let mut parameters = Vec::new();
        let positions: Vec<_> = form
            .variables()
            .iter()
            .map(|variable| {
                let position = coordinates.position(variable);
                if position.is_none() {
                    parameters.push(variable.clone());
                }
                position
            })
            .collect();
        let (integral, denominator) = CompactPoly::from_polynomial(form);
        let mut groups = BTreeMap::new();
        for (monomial, coefficient) in integral.terms() {
            symrs_core::check_cancelled()?;
            let mut powers = vec![0; arity];
            let mut parameter_powers = Vec::with_capacity(parameters.len());
            for (position, exponent) in positions.iter().zip(monomial.exponents()) {
                if let Some(i) = position {
                    powers[*i] = exponent;
                } else {
                    parameter_powers.push(exponent);
                }
            }
            groups
                .entry(powers)
                .or_insert_with(Vec::new)
                .push((PackedMonomial::new(&parameter_powers), coefficient.clone()));
        }
        let degree = homogeneous_degree(groups.keys().map(Vec::as_slice))?;
        // Fixing the coordinate powers preserves descending parameter order.
        let coefficients = groups
            .into_iter()
            .map(|(powers, terms)| {
                let coefficient = CompactPoly::from_sorted_terms(parameters.clone(), terms)
                    .ok_or(CurveError::InvalidInput("noncanonical coefficient ring"))?;
                Ok((powers, coefficient.trim_unused_variables()))
            })
            .collect::<Result<_, CurveError>>()?;
        Ok(Self {
            degree,
            parameters,
            coefficients,
            denominator,
        })
    }

    fn pure_powers(&self) -> impl Iterator<Item = (usize, &CompactPoly)> {
        self.coefficients
            .iter()
            .filter_map(|(powers, coefficient)| {
                let axis = powers
                    .iter()
                    .position(|&power| power as usize == self.degree)?;
                Some((axis, coefficient))
            })
    }
}

fn resultant(forms: &[Form], limits: MacaulayLimits) -> Result<Polynomial, CurveError> {
    let degrees: Vec<_> = forms.iter().map(|form| form.degree).collect();
    let (degree, order) = matrix_shape(&degrees, limits.max_matrix_order)?;
    let monomials = degree_monomials(degree, forms.len(), order)?;
    let parameters: Vec<_> = forms
        .iter()
        .flat_map(|form| &form.parameters)
        .cloned()
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();
    let all: Vec<_> = (0..order).collect();
    let field = probe_field(order);
    let point = sample_origin(field, parameters.len());
    let mut choices = Vec::new();
    // Linear and binary systems never have multiply divisible monomials.
    if degree > 1 && forms.len() > 2 {
        let structural = Assignment::structural(forms)?;
        if dense_bytes(forms.len()) <= crate::MAX_DENSE_WORKSPACE_BYTES {
            let pivoted = structural.pivoted(forms, &parameters, field, &point)?;
            if pivoted != structural {
                choices.push(pivoted);
            }
        }
        choices.push(structural);
    }
    let identity = Assignment::identity(forms.len());
    if !choices.contains(&identity) {
        choices.push(identity);
    }

    // A nonzero probe certifies a regular minor. A zero probe does not
    // certify singularity: test the candidate minors exactly before deforming.
    for probe in [Some((field, point.as_slice())), None] {
        for assignment in &choices {
            let matrix = MacaulayMatrix::assemble(
                forms,
                &monomials,
                &assignment.priority,
                &assignment.axes,
            )?;
            if let Some(value) = matrix.quotient(forms, &parameters, &all, probe)? {
                // Priority permutes forms and coordinates together; only the
                // coordinate assignment contributes det(P)^(product d_i).
                let negate = degrees.iter().all(|d| d % 2 == 1) && assignment.odd();
                return Ok(matrix.normalize(if negate { -value } else { value }));
            }
        }
    }
    let identity = Assignment::identity(forms.len());
    let matrix = MacaulayMatrix::assemble(forms, &monomials, &identity.priority, &identity.axes)?;
    let value = matrix.specialize(&all)?;
    Ok(matrix.normalize(value))
}

#[derive(PartialEq)]
struct Assignment {
    priority: Vec<usize>,
    axes: Vec<usize>,
}

impl Assignment {
    fn identity(n: usize) -> Self {
        Self {
            priority: (0..n).collect(),
            axes: (0..n).collect(),
        }
    }

    fn structural(forms: &[Form]) -> Result<Self, CurveError> {
        let mut order = Self::identity(forms.len());
        // Reserve scarce pure powers first. A form without any pure powers
        // should own as few multiply divisible monomials as possible.
        order.priority.sort_by_cached_key(|&i| {
            let count = forms[i].pure_powers().count();
            (count == 0, count)
        });
        let mut free = vec![true; forms.len()];
        for &i in &order.priority {
            symrs_core::check_cancelled()?;
            let axis = forms[i]
                .pure_powers()
                .map(|(axis, _)| axis)
                .filter(|&axis| free[axis])
                .min_by_key(|&axis| axis != i)
                .or_else(|| {
                    forms[i]
                        .coefficients
                        .keys()
                        .flat_map(|powers| powers.iter().enumerate())
                        .filter(|&(axis, _)| free[axis])
                        .max_by_key(|&(axis, power)| (*power, axis == i))
                        .map(|(axis, _)| axis)
                })
                .expect("a nonempty form and a free axis");
            order.axes[i] = axis;
            free[axis] = false;
        }
        Ok(order)
    }

    fn pivoted(
        &self,
        forms: &[Form],
        parameters: &[Symbol],
        field: Zp64,
        point: &[u64],
    ) -> Result<Self, CurveError> {
        // Pivot on the pure-power coefficients, not arbitrary rows of the
        // Macaulay matrix: the quotient identity requires a single owner order.
        let n = forms.len();
        let mut columns = vec![0; n];
        for (j, &i) in self.priority.iter().enumerate() {
            columns[self.axes[i]] = j;
        }
        let mut entries = vec![0; n * n];
        let mut local = Vec::new();
        for (row, &i) in self.priority.iter().enumerate() {
            symrs_core::check_cancelled()?;
            for (axis, coefficient) in forms[i].pure_powers() {
                entries[row * n + columns[axis]] =
                    evaluate_coefficient(coefficient, parameters, field, point, &mut local);
            }
        }
        let pivots = echelon(&entries, n, field)?;
        let complete = |indices: &[usize]| {
            let mut used = vec![false; n];
            for &i in indices {
                used[i] = true;
            }
            indices
                .iter()
                .copied()
                .chain((0..n).filter(|&i| !used[i]))
                .map(|i| self.priority[i])
                .collect::<Vec<_>>()
        };
        let priority = complete(pivots.pivot_rows());
        let mut axes = vec![0; n];
        for (&owner, column) in priority.iter().zip(complete(pivots.pivot_columns())) {
            axes[owner] = self.axes[column];
        }
        Ok(Self { priority, axes })
    }

    fn odd(&self) -> bool {
        let mut visited = vec![false; self.axes.len()];
        let mut odd = false;
        for start in 0..self.axes.len() {
            if !visited[start] {
                let mut i = start;
                visited[i] = true;
                while self.axes[i] != start {
                    i = self.axes[i];
                    visited[i] = true;
                    odd = !odd;
                }
            }
        }
        odd
    }
}

fn evaluate_coefficient(
    coefficient: &CompactPoly,
    parameters: &[Symbol],
    field: Zp64,
    point: &[u64],
    local: &mut Vec<u64>,
) -> u64 {
    local.clear();
    for variable in coefficient.variables() {
        local.push(point[parameters.binary_search(variable).expect("known parameter")]);
    }
    coefficient
        .eval_zp64(field, local)
        .expect("one value per variable")
}

fn echelon(entries: &[u64], n: usize, field: Zp64) -> Result<Echelon, CurveError> {
    Echelon::compute_residues(entries, n, n, field).map_err(|error| match error {
        FieldError::Cancelled(e) => CurveError::Cancelled(e),
        _ => CurveError::Arithmetic("Macaulay residue matrix shape"),
    })
}

// A reproducible pseudorandom witness only affects pivot selection.
fn probe_field(order: usize) -> Zp64 {
    let mut seed = order as u64;
    loop {
        let p = (splitmix64(&mut seed) >> 2) | (1 << 62) | 1;
        if let Some(field) = Zp64::new(p) {
            return field;
        }
    }
}

fn sample_origin(field: Zp64, arity: usize) -> Vec<u64> {
    let mut seed = field.characteristic();
    (0..arity)
        .map(|_| field.normalize(splitmix64(&mut seed)))
        .collect()
}

fn dense_bytes(order: usize) -> usize {
    order.saturating_pow(2).saturating_mul(2 * size_of::<u64>())
}

struct MacaulayMatrix<'a> {
    coefficients: Vec<&'a CompactPoly>,
    rows: Vec<Vec<(usize, usize)>>,
    extraneous: Vec<usize>,
    denominator: BigInt,
}

impl<'a> MacaulayMatrix<'a> {
    fn assemble(
        forms: &'a [Form],
        monomials: &[Vec<usize>],
        priority: &[usize],
        axes: &[usize],
    ) -> Result<Self, CurveError> {
        let mut coefficients = Vec::new();
        let mut offsets = Vec::with_capacity(forms.len());
        for form in forms {
            offsets.push(coefficients.len());
            coefficients.extend(form.coefficients.values());
        }
        let mut rows = Vec::with_capacity(monomials.len());
        let mut extraneous = Vec::new();
        let mut denominator = BigInt::one();
        for monomial in monomials {
            symrs_core::check_cancelled()?;
            let mut owners = priority
                .iter()
                .copied()
                .filter(|&i| monomial[axes[i]] >= forms[i].degree);
            let owner = owners.next().expect("every Macaulay monomial has an owner");
            let form = &forms[owner];
            // Denominator clearing scales the extraneous rows of both determinants equally.
            if owners.next().is_some() {
                extraneous.push(rows.len());
            } else {
                denominator *= &form.denominator;
            }
            let mut multiplier = monomial.clone();
            multiplier[axes[owner]] -= form.degree;
            let mut entries = Vec::with_capacity(form.coefficients.len());
            for (index, powers) in form.coefficients.keys().enumerate() {
                let product: Vec<_> = multiplier
                    .iter()
                    .zip(powers)
                    .map(|(&m, &p)| m + p as usize)
                    .collect();
                let column = monomials
                    .binary_search_by(|probe| product.cmp(probe))
                    .map_err(|_| CurveError::Arithmetic("product outside Macaulay degree"))?;
                entries.push((column, offsets[owner] + index));
            }
            rows.push(entries);
        }
        Ok(Self {
            coefficients,
            rows,
            extraneous,
            denominator,
        })
    }

    fn quotient(
        &self,
        forms: &[Form],
        parameters: &[Symbol],
        all: &[usize],
        probe: Option<(Zp64, &[u64])>,
    ) -> Result<Option<CompactPoly>, CurveError> {
        if let Some((field, point)) = probe {
            if dense_bytes(self.extraneous.len()) > crate::MAX_DENSE_WORKSPACE_BYTES {
                return Ok(None);
            }
            if !self.extraneous.is_empty() {
                let values = self.evaluate(parameters, field, point);
                if self.det_mod(&self.extraneous, &values, field)? == 0 {
                    return Ok(None);
                }
            }
        }
        let grid = self.interpolation_grid(forms, parameters);
        if probe.is_some()
            && let Some(grid) = grid
        {
            return grid.lift(self, all);
        }
        let divisor = self.determinant(&self.extraneous, None)?;
        if divisor.is_zero() {
            return Ok(None);
        }
        if let Some(grid) = grid
            && let Some(value) = grid.lift(self, all)?
        {
            return Ok(Some(value));
        }
        fraction_free::exact_quotient(&self.determinant(all, None)?, &divisor).map(Some)
    }

    fn normalize(self, integral: CompactPoly) -> Polynomial {
        let mut result = integral.trim_unused_variables().to_polynomial();
        if !self.denominator.is_one() {
            for coefficient in result.terms.values_mut() {
                *coefficient /= &self.denominator;
            }
        }
        result
    }

    fn interpolation_grid<'p>(
        &self,
        forms: &[Form],
        parameters: &'p [Symbol],
    ) -> Option<ParameterGrid<'p>> {
        if parameters.is_empty() || dense_bytes(self.rows.len()) > crate::MAX_DENSE_WORKSPACE_BYTES
        {
            return None;
        }
        let degrees = parameter_degrees(forms, parameters)?;
        let mut axes = Vec::with_capacity(parameters.len());
        let mut size = 1usize;
        let mut bound_bits = 0u64;
        for (degree, step) in degrees.into_iter().rev() {
            // If all coefficients use x only through x^s, interpolate in x^s.
            // This preserves the torus measure and avoids filling exponent gaps.
            let step = u32::try_from(step.to_bigint()).ok()?.max(1);
            let degree = u32::try_from(degree).ok()? / step;
            bound_bits = bound_bits.checked_add(u64::from(degree))?;
            // One extra point per line for the univariate kernel’s holdout.
            let length = (degree as usize).checked_add(2)?;
            axes.push(Axis {
                stride: size,
                step,
                length,
            });
            size = size.checked_mul(length)?;
        }
        axes.reverse();
        // det(M) = Res * det(E) over Z[parameters]. Mahler measure is
        // multiplicative, and M(det(E)) >= 1 for a nonzero integral minor.
        // Each coefficient of Res is bounded by 2^sum(degrees) M(det(M)),
        // and the product of row 1-norms bounds M(det(M)) on the unit torus.
        let norms: Vec<BigInt> = self
            .coefficients
            .iter()
            .map(|p| p.terms().map(|(_, c)| c.to_bigint().abs()).sum())
            .collect();
        for row in &self.rows {
            let norm: BigInt = row.iter().map(|&(_, i)| &norms[i]).sum();
            bound_bits = bound_bits.checked_add(norm.bits())?;
        }
        let bytes = usize::try_from(bound_bits.div_ceil(8))
            .ok()?
            .checked_add(size_of::<BigInt>())?;
        if size.checked_mul(bytes)? > crate::MAX_DENSE_WORKSPACE_BYTES {
            return None;
        }
        Some(ParameterGrid {
            parameters,
            axes,
            size,
            bound_bits,
        })
    }

    fn sample(
        &self,
        all: &[usize],
        parameters: &[Symbol],
        field: Zp64,
        point: &[u64],
    ) -> Result<Option<u64>, CurveError> {
        let values = self.evaluate(parameters, field, point);
        let divisor = self.det_mod(&self.extraneous, &values, field)?;
        if divisor == 0 {
            return Ok(None);
        }
        Ok(field.div(self.det_mod(all, &values, field)?, divisor))
    }

    fn evaluate(&self, parameters: &[Symbol], field: Zp64, point: &[u64]) -> Vec<u64> {
        let mut local = Vec::new();
        self.coefficients
            .iter()
            .map(|coefficient| {
                evaluate_coefficient(coefficient, parameters, field, point, &mut local)
            })
            .collect()
    }

    fn det_mod(&self, indices: &[usize], values: &[u64], field: Zp64) -> Result<u64, CurveError> {
        let n = indices.len();
        let mut entries = vec![0; n * n];
        for (i, &row) in indices.iter().enumerate() {
            symrs_core::check_cancelled()?;
            for &(column, coefficient) in &self.rows[row] {
                if n == self.rows.len() {
                    entries[i * n + column] = values[coefficient];
                } else if let Ok(j) = indices.binary_search(&column) {
                    entries[i * n + j] = values[coefficient];
                }
            }
        }
        let image = echelon(&entries, n, field)?;
        Ok(image.determinant().expect("square principal minor"))
    }

    fn specialize(&self, all: &[usize]) -> Result<CompactPoly, CurveError> {
        // Adding t*x_i^d_i to each integral form makes both determinants monic
        // in t. For det(M+tI) = Res(t)*det(E+tI), compare coefficients at
        // the lowest nonzero power of the latter determinant to recover Res(0).
        let mut name = String::from("symrs::macaulay::t");
        let t = loop {
            let symbol = Symbol::new(&name);
            if self
                .coefficients
                .iter()
                .all(|p| !p.variables().contains(&symbol))
            {
                break symbol;
            }
            name.push('_');
        };
        let shift = CompactPoly::from_sorted_terms(
            vec![t.clone()],
            vec![(PackedMonomial::new(&[1]), SmallInt::from(1))],
        )
        .expect("a single variable is canonical");
        let divisor = self.determinant(&self.extraneous, Some(&shift))?;
        let numerator = self.determinant(all, Some(&shift))?;
        let (order, denominator) = leading_at_zero(&divisor, &t)?;
        let (numerator_order, coefficient) = leading_at_zero(&numerator, &t)?;
        match numerator_order.cmp(&order) {
            std::cmp::Ordering::Equal => fraction_free::exact_quotient(&coefficient, &denominator),
            std::cmp::Ordering::Greater => Ok(CompactPoly::default()),
            std::cmp::Ordering::Less => Err(CurveError::Arithmetic("Macaulay quotient has a pole")),
        }
    }

    fn determinant(
        &self,
        indices: &[usize],
        shift: Option<&CompactPoly>,
    ) -> Result<CompactPoly, CurveError> {
        let mut rows = Vec::with_capacity(indices.len());
        for (diagonal, &index) in indices.iter().enumerate() {
            symrs_core::check_cancelled()?;
            let mut row = BTreeMap::new();
            for &(column, value) in &self.rows[index] {
                if let Ok(position) = indices.binary_search(&column) {
                    row.insert(position, self.coefficients[value].clone());
                }
            }
            if let Some(t) = shift {
                *row.entry(diagonal).or_default() += t;
            }
            rows.push(row);
        }
        fraction_free::determinant(rows)
    }
}

fn parameter_degrees(forms: &[Form], parameters: &[Symbol]) -> Option<Vec<(usize, SmallInt)>> {
    // The resultant is homogeneous of degree product_{j != i} d_j in
    // form i. Weight each parameter by its actual degree in that form.
    let mut degrees = vec![(0usize, SmallInt::from(0)); parameters.len()];
    for (i, form) in forms.iter().enumerate() {
        let weight = forms
            .iter()
            .enumerate()
            .filter(|(j, _)| *j != i)
            .try_fold(1usize, |n, (_, f)| n.checked_mul(f.degree))?;
        let mut local = vec![0; parameters.len()];
        for p in form.coefficients.values() {
            for (j, variable) in p.variables().iter().enumerate() {
                let axis = parameters.binary_search(variable).ok()?;
                for (monomial, _) in p.terms() {
                    let exponent = monomial.exponent(j);
                    local[axis] = local[axis].max(exponent as usize);
                    let step = &mut degrees[axis].1;
                    if !step.is_one() {
                        *step = step.gcd(&SmallInt::from(i64::from(exponent)));
                    }
                }
            }
        }
        for ((degree, _), power) in degrees.iter_mut().zip(local) {
            *degree = degree.checked_add(weight.checked_mul(power)?)?;
        }
    }
    Some(degrees)
}

struct ParameterGrid<'a> {
    parameters: &'a [Symbol],
    axes: Vec<Axis>,
    size: usize,
    bound_bits: u64,
}

struct Axis {
    step: u32,
    stride: usize,
    length: usize,
}

impl<'a> ParameterGrid<'a> {
    fn lift(
        &self,
        matrix: &MacaulayMatrix<'_>,
        all: &[usize],
    ) -> Result<Option<CompactPoly>, CurveError> {
        let mut residues = vec![BigInt::zero(); self.size];
        let mut modulus = BigInt::one();
        for field in large_prime_fields(usize::MAX) {
            symrs_core::check_cancelled()?;
            let Some(values) = self.image(matrix, all, field)? else {
                // A regular minor was certified before lifting. A 0/0 fiber
                // invalidates only this grid; the next prime also reseeds its nodes.
                continue;
            };
            let step = CrtPrimeStep::new(&modulus, field).expect("distinct prime");
            for (residue, value) in residues.iter_mut().zip(values) {
                symrs_core::check_cancelled()?;
                *residue = step.merge(residue, value);
            }
            modulus = step.combined_modulus();
            if modulus.bits() > self.bound_bits + 1 {
                return self.center(residues, &modulus).map(Some);
            }
        }
        Ok(None)
    }

    fn center(&self, residues: Vec<BigInt>, modulus: &BigInt) -> Result<CompactPoly, CurveError> {
        let half = modulus >> 1;
        let mut terms = Vec::new();
        for (i, mut coefficient) in residues.into_iter().enumerate().rev() {
            symrs_core::check_cancelled()?;
            if coefficient.is_zero() {
                continue;
            }
            if coefficient > half {
                coefficient -= modulus;
            }
            let powers: Vec<_> = self
                .axes
                .iter()
                .map(|axis| {
                    u32::try_from(axis.coordinate(i)).expect("bounded parameter degree") * axis.step
                })
                .collect();
            terms.push((PackedMonomial::new(&powers), SmallInt::from(coefficient)));
        }
        CompactPoly::from_sorted_terms(self.parameters.to_vec(), terms).ok_or(
            CurveError::Arithmetic("noncanonical resultant interpolation"),
        )
    }

    fn image(
        &self,
        matrix: &MacaulayMatrix<'_>,
        all: &[usize],
        field: Zp64,
    ) -> Result<Option<Vec<u64>>, CurveError> {
        let origin = sample_origin(field, self.axes.len());
        let sample = |i| -> Result<Option<u64>, CurveError> {
            symrs_core::check_cancelled()?;
            let point: Vec<_> = self
                .axes
                .iter()
                .zip(&origin)
                .map(|(axis, &start)| field.add(start, axis.coordinate(i) as u64))
                .collect();
            matrix.sample(all, self.parameters, field, &point)
        };
        let parallel = self.size >= 16
            && dense_bytes(all.len()).saturating_mul(rayon::current_num_threads())
                <= crate::MAX_DENSE_WORKSPACE_BYTES;
        let samples = if parallel {
            let active = ActiveCancellation::snapshot();
            (0..self.size)
                .into_par_iter()
                .map(|i| active.enter(|| sample(i)))
                .collect::<Result<Vec<_>, _>>()?
        } else {
            (0..self.size).map(sample).collect::<Result<Vec<_>, _>>()?
        };
        let Some(mut values) = samples.into_iter().collect::<Option<Vec<_>>>() else {
            return Ok(None);
        };
        for (axis, start) in self.axes.iter().zip(origin) {
            let nodes: Vec<_> = (0..axis.length)
                .map(|k| field.pow(field.add(start, k as u64), u64::from(axis.step)))
                .collect();
            if axis.step > 1 && nodes.iter().collect::<BTreeSet<_>>().len() != axis.length {
                return Ok(None);
            }
            axis.interpolate(field, &nodes, &mut values)?;
        }
        Ok(Some(values))
    }
}

impl Axis {
    fn coordinate(&self, index: usize) -> usize {
        index / self.stride % self.length
    }

    fn interpolate(
        &self,
        field: Zp64,
        nodes: &[u64],
        values: &mut [u64],
    ) -> Result<(), CurveError> {
        let mut samples = Vec::with_capacity(self.length);
        for block in values.chunks_exact_mut(self.stride * self.length) {
            for offset in 0..self.stride {
                symrs_core::check_cancelled()?;
                samples.clear();
                for (k, &value) in block[offset..].iter().step_by(self.stride).enumerate() {
                    samples.push((nodes[k], value));
                }
                let (&holdout, fit) = samples.split_last().expect("nonempty grid line");
                let Some((coefficients, _)) =
                    reconstruct_univariate_rational_zp64(field, fit, self.length - 2, 0, holdout)
                else {
                    symrs_core::check_cancelled_now()?;
                    return Err(CurveError::Arithmetic("Macaulay interpolation failed"));
                };
                for (k, value) in block[offset..].iter_mut().step_by(self.stride).enumerate() {
                    *value = coefficients.get(k).copied().unwrap_or_default();
                }
            }
        }
        Ok(())
    }
}

fn leading_at_zero(poly: &CompactPoly, t: &Symbol) -> Result<(u32, CompactPoly), CurveError> {
    let error = CurveError::Arithmetic("shifted determinant lost its monic term");
    let axis = poly
        .variables()
        .binary_search(t)
        .map_err(|_| error.clone())?;
    let order = poly
        .terms()
        .map(|(m, _)| m.exponent(axis))
        .min()
        .ok_or(error)?;
    Ok((order, poly.coefficient_in(axis, order)))
}

fn matrix_shape(degrees: &[usize], max_order: usize) -> Result<(usize, usize), CurveError> {
    let limit = CurveError::LimitExceeded("Macaulay matrix order");
    let degree = degrees
        .iter()
        .try_fold(1usize, |sum, &d| sum.checked_add(d - 1))
        .ok_or_else(|| limit.clone())?;
    let variables_minus_one = degrees.len() - 1;
    let top = degree
        .checked_add(variables_minus_one)
        .ok_or_else(|| limit.clone())?;
    let mut order = 1u128;
    for k in 1..=degree.min(variables_minus_one) {
        order = order * (top - k + 1) as u128 / k as u128;
        if order > max_order as u128 {
            return Err(limit);
        }
    }
    let order = usize::try_from(order).map_err(|_| limit.clone())?;
    if order > max_order
        || order
            .checked_mul(order)
            .is_none_or(|entries| std::alloc::Layout::array::<usize>(entries).is_err())
    {
        return Err(limit);
    }
    Ok((degree, order))
}

fn degree_monomials(
    degree: usize,
    variables: usize,
    order: usize,
) -> Result<Vec<Vec<usize>>, CurveError> {
    let last = variables - 1;
    let mut powers = vec![0; variables];
    powers[0] = degree;
    let mut monomials = Vec::with_capacity(order);
    loop {
        symrs_core::check_cancelled()?;
        monomials.push(powers.clone());
        let Some(pivot) = (0..last).rfind(|&index| powers[index] != 0) else {
            break;
        };
        let tail = std::mem::take(&mut powers[last]);
        powers[pivot] -= 1;
        powers[pivot + 1] = tail + 1;
    }
    Ok(monomials)
}

#[cfg(test)]
mod tests {
    use super::*;

    use symrs_core::Expr;

    #[test]
    fn permuted_coordinate_systems_match_at_large_arity() {
        for (n, degree) in [(12, 2), (10, 3)] {
            let coordinates: Vec<_> = (0..n).map(|i| Symbol::new(format!("x{i}"))).collect();
            let mut forms: Vec<_> = coordinates
                .iter()
                .map(|x| Polynomial::from_expr(&Expr::symbol(x)).unwrap())
                .collect();
            forms[n - 1] = Polynomial::from_expr(
                &Expr::pow(Expr::symbol(&coordinates[n - 1]), degree).unwrap(),
            )
            .unwrap();
            forms.swap(n - 3, n - 2);
            let expected = if degree == 2 {
                BigRational::one()
            } else {
                -BigRational::one()
            };
            assert_eq!(macaulay_resultant(&forms, &coordinates).unwrap(), expected);

            // Two further form swaps and a 4-cycle of coordinates.
            forms.swap(0, n - 1);
            forms.swap(2, n - 4);
            let mut axes = coordinates;
            axes[1..5].rotate_right(1);
            let split = split_forms(&forms, &axes).unwrap();
            let assignment = Assignment::structural(&split).unwrap();
            for (i, form) in split.iter().enumerate() {
                assert_eq!(form.pure_powers().next().unwrap().0, assignment.axes[i]);
            }
            assert_eq!(
                macaulay_resultant(&forms, &axes).unwrap(),
                BigRational::one()
            );
        }
    }

    #[test]
    fn modular_pivots_repair_dependent_leading_coefficients() {
        let coordinates = ["x", "y", "z", "w"].map(Symbol::new);
        let [x, y, z, w] = coordinates.each_ref().map(Expr::symbol);
        let forms = [&x + &y + &z, &x + &y + 2 * &z, &x + 2 * &y + &z, &w * &w]
            .map(|form| Polynomial::from_expr(&form).unwrap());
        let split = split_forms(&forms, &coordinates).unwrap();
        let order = Assignment::structural(&split).unwrap();
        let field = probe_field(10);
        let regular = order.pivoted(&split, &[], field, &[]).unwrap();
        let monomials = degree_monomials(2, 4, 10).unwrap();
        let minor = |assignment: &Assignment| {
            let matrix = MacaulayMatrix::assemble(
                &split,
                &monomials,
                &assignment.priority,
                &assignment.axes,
            )
            .unwrap();
            matrix
                .det_mod(&matrix.extraneous, &matrix.evaluate(&[], field, &[]), field)
                .unwrap()
        };
        assert_eq!(minor(&order), 0);
        assert_ne!(minor(&regular), 0);
        assert_eq!(
            macaulay_resultant(&forms, &coordinates).unwrap(),
            BigRational::one()
        );
    }

    #[test]
    fn sparse_tensor_grid_skips_a_bad_prime_and_a_bad_node() {
        let coordinates = ["x", "y", "z"].map(Symbol::new);
        let [x, y, z] = coordinates.each_ref().map(Expr::symbol);
        let parameters = ["p", "q"].map(Symbol::new);
        let [p, q] = parameters.each_ref().map(Expr::symbol);
        let mut fields = large_prime_fields(2);
        let first = fields.next().unwrap();
        let second = fields.next().unwrap();
        let root = second.add(sample_origin(second, 2)[0], 1);
        let scale = Expr::integer(first.characteristic())
            * (&p - Expr::integer(root))
            * (Expr::pow(p, 7).unwrap() + Expr::pow(q, 100_003).unwrap());
        let forms = [&scale * &x, y, &z * &z].map(|form| Polynomial::from_expr(&form).unwrap());
        let split = split_forms(&forms, &coordinates).unwrap();
        let monomials = degree_monomials(2, 3, 6).unwrap();
        let matrix = MacaulayMatrix::assemble(&split, &monomials, &[0, 1, 2], &[0, 1, 2]).unwrap();
        let grid = matrix.interpolation_grid(&split, &parameters).unwrap();
        let all: Vec<_> = (0..6).collect();
        assert_eq!(grid.size, 18 * 4);
        assert!(grid.size > matrix.rows.iter().map(Vec::len).sum());
        for field in [first, second] {
            assert!(grid.image(&matrix, &all, field).unwrap().is_none());
        }
        let lifted = grid.lift(&matrix, &all).unwrap().unwrap();
        let expected = Polynomial::from_expr(&Expr::pow(scale, 2).unwrap()).unwrap();
        assert_eq!(matrix.normalize(lifted), expected);
        assert_eq!(
            parametric_macaulay_resultant(&forms, &coordinates).unwrap(),
            expected
        );
    }

    #[test]
    fn odd_coordinate_pivot_recovers_the_sign_even_at_an_unlucky_prime() {
        let coordinates = ["x", "y", "z"].map(Symbol::new);
        let [x, y, z] = coordinates.each_ref().map(Expr::symbol);
        // All the probe images vanish, but the exact minor after x <-> y is regular.
        let p = BigInt::from(probe_field(36).characteristic());
        let forms = [y, x, z].map(|v| {
            let cube = Expr::pow(v, 3).unwrap();
            Polynomial::from_expr(&(Expr::integer(p.clone()) * cube)).unwrap()
        });
        assert_eq!(
            macaulay_resultant(&forms, &coordinates).unwrap(),
            BigRational::from_integer(-p.pow(27))
        );
    }

    #[test]
    fn identically_singular_minors_still_use_the_exact_limit() {
        let coordinates = ["x", "y", "z"].map(Symbol::new);
        let [x, y, z] = coordinates.each_ref().map(Expr::symbol);
        let t = Expr::symbol("symrs::macaulay::t");
        // Only the first form has pure squares, so every extraneous minor
        // is singular. The four intersections of x(y+z) and yz give t,1,1,1.
        let forms = [&x * &x + &y * &y + &t * &z * &z, &x * (&y + &z), &y * &z]
            .map(|form| Polynomial::from_expr(&form).unwrap());
        assert_eq!(
            parametric_macaulay_resultant(&forms, &coordinates).unwrap(),
            Polynomial::from_expr(&t).unwrap()
        );
    }

    #[test]
    fn tensor_interpolation_recovers_signed_wide_rational_coefficients() {
        let coordinates = ["x", "y", "z"].map(Symbol::new);
        let [x, y, z] = coordinates.each_ref().map(Expr::symbol);
        let [p, q] = ["p", "q"].map(Expr::symbol);
        let half = Expr::from_rational(BigRational::new(1.into(), 2.into())).unwrap();
        let scale = half + p - Expr::integer(BigInt::one() << 100usize) * q;
        let square = |e| Expr::pow(e, 2).unwrap();
        let forms = [
            &scale * square(&x + &y + &z),
            square(&x - 2 * &y + &z),
            square(&x + &y - 2 * &z),
        ]
        .map(|form| Polynomial::from_expr(&form).unwrap());
        let expected = 9_i64.pow(8) * Expr::pow(scale, 4).unwrap();
        assert_eq!(
            parametric_macaulay_resultant(&forms, &coordinates).unwrap(),
            Polynomial::from_expr(&expected).unwrap()
        );
    }

    #[test]
    fn quintic_gradient_avoids_the_singular_minor_in_default_order() {
        // Plane quintic for the squared-spacing family S = X^6 - t X^4.
        let parameters = ["a", "b", "d", "t"].map(Symbol::new);
        let terms = [
            ([5, 0, 0, 0], 30),
            ([4, 0, 1, 1], 38),
            ([4, 0, 1, 0], 130),
            ([3, 2, 0, 1], -20),
            ([3, 2, 0, 0], -100),
            ([3, 0, 2, 2], 12),
            ([3, 0, 2, 1], 88),
            ([3, 0, 2, 0], 76),
            ([2, 2, 1, 1], -48),
            ([2, 2, 1, 0], -36),
            ([2, 0, 3, 2], 4),
            ([2, 0, 3, 1], -44),
            ([2, 0, 3, 0], -156),
            ([1, 4, 0, 1], 20),
            ([1, 4, 0, 0], 30),
            ([1, 2, 2, 2], -12),
            ([1, 2, 2, 1], -20),
            ([1, 2, 2, 0], -12),
            ([1, 0, 4, 2], -12),
            ([1, 0, 4, 1], -72),
            ([1, 0, 4, 0], -74),
            ([0, 4, 1, 1], -6),
            ([0, 4, 1, 0], -6),
            ([0, 2, 3, 2], 4),
            ([0, 2, 3, 1], 24),
            ([0, 2, 3, 0], 20),
            ([0, 0, 5, 2], -4),
            ([0, 0, 5, 1], -10),
            ([0, 0, 5, 0], -6),
        ]
        .into_iter()
        .map(|(exps, c)| (PackedMonomial::new(&exps), SmallInt::from(c)))
        .collect();
        let plane = CompactPoly::from_sorted_terms(parameters.to_vec(), terms).unwrap();
        let [g, h, j] = [0, 1, 2].map(|i| plane.partial_derivative(i).to_polynomial());
        let [a, b, d, t] = parameters;
        let forms = [g, h, j];
        let variables = [a.clone(), b.clone(), d.clone()];
        let system = split_forms(&forms, &variables).unwrap();
        let monomials = degree_monomials(10, 3, 66).unwrap();
        let identity = [0, 1, 2];
        let original = MacaulayMatrix::assemble(&system, &monomials, &identity, &identity).unwrap();
        assert_eq!(original.extraneous.len(), 18);
        assert!(
            original
                .determinant(&original.extraneous, None)
                .unwrap()
                .is_zero()
        );

        let result = parametric_macaulay_resultant(&forms, &variables).unwrap();
        assert_eq!(result.variables(), &[t]);
        assert_eq!(result.terms().next_back().unwrap().0, &[78]);
        assert!(result.terms().all(|(_, c)| c.is_positive()));
        let [g, h, j] = forms;
        let permuted = parametric_macaulay_resultant(&[g, j, h], &[a, d, b]).unwrap();
        assert_eq!(result, permuted);
    }

    #[test]
    fn macaulay_default_accepts_large_addressable_matrix_orders() {
        let limits = MacaulayLimits::default();
        assert_eq!(
            matrix_shape(&[1024, 1025], limits.max_matrix_order).unwrap(),
            (2048, 2049)
        );
    }
}
