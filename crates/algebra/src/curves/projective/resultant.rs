//! Macaulay’s resultant of a square system of homogeneous forms over Q.

use std::collections::BTreeMap;

use num_rational::BigRational;
use num_traits::{One, Zero};
use symrs_core::Symbol;

use super::coordinates::{CoordinateOrder, homogeneous_degree};
use crate::curves::CurveError;
use crate::linear::matrix::RationalFunctionMatrix;
use crate::polynomial::{Monomial, Polynomial};
use crate::rational::rational_function::RationalFunction;

/// Bounds the order of the dense Macaulay matrix.
#[derive(Clone, Copy, Debug)]
pub struct MacaulayLimits {
    max_matrix_order: usize,
}

impl Default for MacaulayLimits {
    fn default() -> Self {
        Self {
            max_matrix_order: 128,
        }
    }
}

impl MacaulayLimits {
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
/// The default matrix order limit is 128.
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
    if forms.is_empty() || forms.len() != variables.len() {
        return Err(CurveError::InvalidInput(
            "one form per coordinate is required",
        ));
    }
    let coordinates = CoordinateOrder::new(variables)?;
    let degrees = forms
        .iter()
        .map(homogeneous_degree)
        .collect::<Result<Vec<_>, _>>()?;
    let positions = forms
        .iter()
        .map(|form| coordinates.positions(form))
        .collect::<Result<Vec<_>, _>>()?;
    let (degree, order) = matrix_shape(&degrees, limits.max_matrix_order)?;
    let matrix = MacaulayMatrix::assemble(forms, &positions, &degrees, degree, order)?;
    matrix.resultant()
}

struct MacaulayMatrix {
    rows: Vec<BTreeMap<usize, BigRational>>,
    extraneous: Vec<usize>,
}

impl MacaulayMatrix {
    fn assemble(
        forms: &[Polynomial],
        positions: &[Vec<usize>],
        degrees: &[usize],
        degree: usize,
        order: usize,
    ) -> Result<Self, CurveError> {
        let monomials = degree_monomials(degree, forms.len(), order);
        let mut rows = Vec::with_capacity(order);
        let mut extraneous = Vec::new();
        for monomial in &monomials {
            let row = rows.len();
            let mut owners = monomial
                .iter()
                .zip(degrees)
                .enumerate()
                .filter_map(|(i, (&exponent, &degree))| (exponent >= degree).then_some(i));
            let owner = owners.next().expect("every Macaulay monomial has an owner");
            if owners.next().is_some() {
                extraneous.push(row);
            }
            let mut multiplier = monomial.clone();
            multiplier[owner] -= degrees[owner];
            let entries = forms[owner]
                .terms()
                .map(|(powers, coefficient)| {
                    let mut product = multiplier.clone();
                    for (&position, &power) in positions[owner].iter().zip(powers) {
                        product[position] += power as usize;
                    }
                    let column = monomials
                        .binary_search_by(|probe| product.cmp(probe))
                        .map_err(|_| CurveError::Arithmetic("product outside Macaulay degree"))?;
                    Ok((column, coefficient.clone()))
                })
                .collect::<Result<_, CurveError>>()?;
            rows.push(entries);
        }
        Ok(Self { rows, extraneous })
    }

    fn resultant(&self) -> Result<BigRational, CurveError> {
        let all: Vec<_> = (0..self.rows.len()).collect();
        let extraneous = self.determinant(&self.extraneous, None)?;
        if let Some(unit) = extraneous.terms().next().map(|(_, c)| c) {
            let numerator = self.determinant(&all, None)?;
            return Ok(numerator
                .terms()
                .next()
                .map_or_else(BigRational::zero, |(_, c)| c / unit));
        }

        // Perturbing each form by t*x_i^d_i adds t to both matrix diagonals.
        // The divisor is then monic and the first nonzero terms give the limit at t=0.
        let t = Symbol::new("symrs::macaulay::t");
        let denominator = self.determinant(&self.extraneous, Some(&t))?;
        let numerator = self.determinant(&all, Some(&t))?;
        let (divisor_order, divisor_coefficient) = lowest_term(&denominator);
        let (numerator_order, numerator_coefficient) = lowest_term(&numerator);
        match numerator_order.cmp(&divisor_order) {
            std::cmp::Ordering::Equal => Ok(numerator_coefficient / divisor_coefficient),
            std::cmp::Ordering::Greater => Ok(BigRational::zero()),
            std::cmp::Ordering::Less => Err(CurveError::Arithmetic("Macaulay quotient has a pole")),
        }
    }

    fn determinant(
        &self,
        indices: &[usize],
        perturbation: Option<&Symbol>,
    ) -> Result<Polynomial, CurveError> {
        let mut entries = Vec::with_capacity(indices.len() * indices.len());
        for &row in indices {
            for &column in indices {
                let value = self.rows[row].get(&column).cloned().unwrap_or_default();
                let entry = if let Some(t) = perturbation.filter(|_| row == column) {
                    let mut terms = BTreeMap::from([(Monomial(Box::new([1])), BigRational::one())]);
                    if !value.is_zero() {
                        terms.insert(Monomial(Box::new([0])), value);
                    }
                    RationalFunction::from_polynomial(Polynomial {
                        variables: vec![t.clone()],
                        terms,
                    })
                } else {
                    RationalFunction::from_rational(value)
                };
                entries.push(entry);
            }
        }
        RationalFunctionMatrix::new(indices.len(), indices.len(), entries)
            .and_then(|matrix| matrix.determinant())
            .and_then(|determinant| Ok(determinant.to_polynomial()?))
            .map_err(|_| CurveError::Arithmetic("Macaulay determinant failed"))
    }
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
    if order > max_order || order.checked_mul(order).is_none() {
        return Err(limit);
    }
    Ok((degree, order))
}

fn degree_monomials(degree: usize, variables: usize, order: usize) -> Vec<Vec<usize>> {
    let last = variables - 1;
    let mut powers = vec![0; variables];
    powers[0] = degree;
    let mut monomials = Vec::with_capacity(order);
    loop {
        monomials.push(powers.clone());
        let Some(pivot) = (0..last).rfind(|&index| powers[index] != 0) else {
            break;
        };
        let tail = std::mem::take(&mut powers[last]);
        powers[pivot] -= 1;
        powers[pivot + 1] = tail + 1;
    }
    monomials
}

fn lowest_term(polynomial: &Polynomial) -> (u32, &BigRational) {
    let (powers, coefficient) = polynomial
        .terms()
        .next()
        .expect("shifted determinant is monic");
    (powers.first().copied().unwrap_or_default(), coefficient)
}
