//! Cyclic modules for differential and shift closure.

use std::collections::HashMap;

use num_rational::BigRational;
use num_traits::Zero;
use symrs_algebra::linear::exact_field::FieldError;
use symrs_algebra::linear::online_basis::{OnlineBasis, PivotDirection};
use symrs_algebra::{RationalFunctionField, UniPolynomial};

use crate::Symbol;
use crate::math::rational_function::RationalFunction as Rat;

use super::super::ore::{DifferentialOreOperator, extend_coefficients};
use super::support::{HolonomicError, HolonomicLimits, integer, order};

pub(super) fn shift_product(
    left: Vec<UniPolynomial>,
    right: Vec<UniPolynomial>,
    limits: HolonomicLimits,
) -> Result<Vec<UniPolynomial>, HolonomicError> {
    let variable = Symbol::new("n");
    let left = companion(left, &variable, limits)?;
    let right = companion(right, &variable, limits)?;
    let size = left
        .len()
        .checked_mul(right.len())
        .ok_or(HolonomicError::SizeOverflow)?;
    limits.check_dense_system(size)?;
    let system = tensor_system(&left, &right, false)?;
    let replacements = HashMap::from([(
        variable.clone(),
        Rat::variable(variable.clone()).add(&Rat::one())?,
    )]);
    dependence(basis(size, 0), &variable, limits, |row| {
        let shifted = row
            .iter()
            .map(|c| c.substitute(&replacements))
            .collect::<Result<Vec<_>, _>>()?;
        apply_system(&system, &shifted, vec![Rat::zero(); size])
    })
}

pub(super) fn cover_singular_shifts(
    relation: &mut [UniPolynomial],
    terms: &[BigRational],
    exceptions: usize,
    limits: HolonomicLimits,
) -> Result<(), HolonomicError> {
    let mut factor = UniPolynomial::one();
    for n in 0..exceptions {
        crate::check_cancelled()?;
        let index = integer(n);
        let residual: BigRational = relation
            .iter()
            .zip(&terms[n..])
            .map(|(p, value)| p.evaluate(&index) * value)
            .sum();
        if !residual.is_zero() {
            factor = factor.mul(&UniPolynomial::from_coefficients([-index, integer(1)]));
            limits.check_polynomial(&factor)?;
        }
    }
    for coefficient in relation {
        crate::check_cancelled()?;
        *coefficient = coefficient.mul(&factor);
    }
    Ok(())
}

pub(super) fn differential_annihilator(
    system: &[Vec<Rat>],
    start: Vec<Rat>,
    variable: &Symbol,
    limits: HolonomicLimits,
) -> Result<DifferentialOreOperator, HolonomicError> {
    let coefficients = dependence(start, variable, limits, |row| {
        let diff = row
            .iter()
            .map(|c| differentiate_field(c, variable, limits))
            .collect::<Result<_, _>>()?;
        apply_system(system, row, diff)
    })?;
    Ok(DifferentialOreOperator::from_terms(
        coefficients.into_iter().enumerate().flat_map(|(j, p)| {
            (0..=p.degree().unwrap_or(0)).map(move |i| (i, j, p.coefficient(i)))
        }),
    )?)
}

fn dependence(
    start: Vec<Rat>,
    variable: &Symbol,
    limits: HolonomicLimits,
    step: impl Fn(&[Rat]) -> Result<Vec<Rat>, HolonomicError>,
) -> Result<Vec<UniPolynomial>, HolonomicError> {
    let dim = start.len();
    limits.check_dense_system(dim)?;
    let mut orbit = OnlineBasis::new(RationalFunctionField, PivotDirection::Ascending);
    let mut current = start;
    for j in 0..=dim {
        crate::check_cancelled()?;
        let vector = current
            .iter()
            .enumerate()
            .filter(|(_, c)| !c.is_zero())
            .map(|(i, c)| (i, c.clone()))
            .collect();
        let coordinates = orbit
            .insert_with_coordinates(vector)
            .map_err(|error| match error {
                FieldError::Cancelled(e) => HolonomicError::Cancelled(e),
                FieldError::Arithmetic(e) => e.into(),
                FieldError::Shape(_) | FieldError::NonUnit => HolonomicError::InvalidAnnihilator,
            })?;
        if let Some(coordinates) = coordinates {
            let mut relation = basis(j + 1, j);
            for (i, coefficient) in coordinates {
                relation[i] = coefficient.neg();
            }
            return clear_denominators(&relation, variable, limits);
        }
        current = step(&current)?;
        for c in current.iter().filter(|v| !v.is_zero()) {
            limits.univariate(c, variable)?;
        }
    }
    Err(HolonomicError::InvalidAnnihilator)
}

pub(super) fn clear_denominators<'a>(
    vector: impl IntoIterator<Item = &'a Rat>,
    variable: &Symbol,
    limits: HolonomicLimits,
) -> Result<Vec<UniPolynomial>, HolonomicError> {
    let pairs = vector
        .into_iter()
        .map(|c| limits.univariate(c, variable))
        .collect::<Result<Vec<_>, _>>()?;
    let common = pairs
        .iter()
        .try_fold(UniPolynomial::one(), |common, (_, d)| {
            let gcd = common.gcd(d);
            let next = common.mul(
                &d.exact_quotient(&gcd)
                    .ok_or(HolonomicError::InvalidAnnihilator)?,
            );
            limits.check_degree(next.degree().unwrap_or(0))?;
            Ok::<_, HolonomicError>(next)
        })?;
    let result: Vec<_> = pairs
        .iter()
        .map(|(n, d)| {
            Ok(n.mul(
                &common
                    .exact_quotient(d)
                    .ok_or(HolonomicError::InvalidAnnihilator)?,
            ))
        })
        .collect::<Result<_, HolonomicError>>()?;
    let primitive = result
        .iter()
        .fold(UniPolynomial::zero(), |gcd, p| gcd.gcd(p));
    result
        .iter()
        .map(|p| {
            p.exact_quotient(&primitive)
                .ok_or(HolonomicError::InvalidAnnihilator)
        })
        .collect()
}

pub(super) fn differential_system(
    operator: &DifferentialOreOperator,
    variable: &Symbol,
    limits: HolonomicLimits,
) -> Result<Vec<Vec<Rat>>, HolonomicError> {
    crate::check_cancelled()?;
    let dim = order(operator)?;
    limits.check_dense_system(dim)?;
    // A common power of x cancels in every companion coefficient over Q(x).
    let (shift, _, _) = operator
        .terms()
        .next()
        .ok_or(HolonomicError::ZeroOperator)?;
    let mut coefficients = vec![Vec::new(); dim + 1];
    for (i, j, c) in operator.terms() {
        crate::check_cancelled()?;
        let degree = i - shift;
        limits.check_degree(degree)?;
        // UniPolynomial::to_polynomial stores exponents as u32.
        u32::try_from(degree).map_err(|_| HolonomicError::SizeOverflow)?;
        let length = degree.checked_add(1).ok_or(HolonomicError::SizeOverflow)?;
        extend_coefficients(&mut coefficients[j], length)?;
        coefficients[j][degree] = c.clone();
    }
    let powers = coefficients
        .into_iter()
        .map(UniPolynomial::from_coefficients)
        .collect();
    companion(powers, variable, limits)
}

fn companion(
    mut powers: Vec<UniPolynomial>,
    variable: &Symbol,
    limits: HolonomicLimits,
) -> Result<Vec<Vec<Rat>>, HolonomicError> {
    let leading = powers.pop().ok_or(HolonomicError::ZeroOperator)?;
    let dim = powers.len();
    limits.check_dense_system(dim)?;
    if dim == 0 {
        return Ok(Vec::new());
    }
    let mut system = Vec::with_capacity(dim);
    for j in 1..dim {
        crate::check_cancelled()?;
        system.push(basis(dim, j));
    }
    let last = powers
        .into_iter()
        .map(|p| p.neg().to_rational_function(&leading, variable))
        .collect::<Result<_, _>>()?;
    system.push(last);
    Ok(system)
}

pub(super) fn tensor_system(
    left: &[Vec<Rat>],
    right: &[Vec<Rat>],
    differential: bool,
) -> Result<Vec<Vec<Rat>>, HolonomicError> {
    let dim = left.len() * right.len();
    let mut result = Vec::with_capacity(dim);
    for (i, a) in left.iter().enumerate() {
        for (j, b) in right.iter().enumerate() {
            crate::check_cancelled()?;
            let mut row = vec![Rat::zero(); dim];
            if differential {
                for (p, ca) in a.iter().enumerate() {
                    row[p * right.len() + j] = ca.clone();
                }
                for (q, cb) in b.iter().enumerate().filter(|(_, c)| !c.is_zero()) {
                    let entry = &mut row[i * right.len() + q];
                    *entry = entry.add(cb)?;
                }
            } else {
                for (p, ca) in a.iter().enumerate().filter(|(_, c)| !c.is_zero()) {
                    for (q, cb) in b.iter().enumerate().filter(|(_, c)| !c.is_zero()) {
                        row[p * right.len() + q] = ca.mul(cb)?;
                    }
                }
            }
            result.push(row);
        }
    }
    Ok(result)
}

pub(super) fn direct_sum(left: Vec<Vec<Rat>>, right: Vec<Vec<Rat>>) -> Vec<Vec<Rat>> {
    let a = left.len();
    let b = right.len();
    left.into_iter()
        .map(|mut row| {
            row.resize(a + b, Rat::zero());
            row
        })
        .chain(right.into_iter().map(|row| {
            let mut result = vec![Rat::zero(); a];
            result.extend(row);
            result
        }))
        .collect()
}

pub(super) fn basis(dim: usize, index: usize) -> Vec<Rat> {
    (0..dim)
        .map(|i| if i == index { Rat::one() } else { Rat::zero() })
        .collect()
}

fn apply_system(
    system: &[Vec<Rat>],
    row: &[Rat],
    mut out: Vec<Rat>,
) -> Result<Vec<Rat>, HolonomicError> {
    for (c, images) in row.iter().zip(system).filter(|(c, _)| !c.is_zero()) {
        crate::check_cancelled()?;
        for (value, image) in out.iter_mut().zip(images).filter(|(_, im)| !im.is_zero()) {
            *value = value.add(&c.mul(image)?)?;
        }
    }
    Ok(out)
}

pub(super) fn differentiate_field(
    value: &Rat,
    variable: &Symbol,
    limits: HolonomicLimits,
) -> Result<Rat, HolonomicError> {
    if value.as_rational().is_some() {
        return Ok(Rat::zero());
    }
    limits.univariate(value, variable)?;
    Ok(value.partial_derivative(variable)?)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sparse_companion_removes_common_powers_before_densifying() {
        let variable = Symbol::new("x");
        for shift in [0, 8192, usize::MAX - 1] {
            let op = DifferentialOreOperator::from_terms([
                (shift, 1, integer(1)),
                (shift, 0, -integer(1)),
                (shift + 1, 0, -integer(1)),
            ])
            .unwrap();
            let system = differential_system(&op, &variable, HolonomicLimits::unbounded()).unwrap();
            let expected = Rat::variable(variable.clone()).add(&Rat::one()).unwrap();
            assert_eq!(system, [vec![expected]]);
        }
    }

    #[test]
    fn unrepresentable_companion_shapes_fail_before_allocation() {
        let variable = Symbol::new("x");
        for (x, d) in [(0, usize::MAX), (usize::MAX, 0)] {
            let op = DifferentialOreOperator::from_terms([(x, d, integer(1)), (0, 1, integer(1))])
                .unwrap();
            assert!(matches!(
                differential_system(&op, &variable, HolonomicLimits::unbounded()),
                Err(HolonomicError::SizeOverflow)
            ));
        }
    }
}
