//! Cyclic modules for differential and shift closure.

use std::collections::HashMap;

use num_rational::BigRational;
use num_traits::Zero;
use symrs_algebra::{RationalFunctionMatrix, univariate::UniPolynomial};

use crate::Symbol;
use crate::math::rational_function::RationalFunction as Rat;

use super::super::ore::DifferentialOreOperator;
use super::support::{HolonomicError, HolonomicLimits, integer, order};

pub(super) fn shift_product(
    left: Vec<UniPolynomial>,
    right: Vec<UniPolynomial>,
    limits: HolonomicLimits,
) -> Result<Vec<UniPolynomial>, HolonomicError> {
    let variable = Symbol::new("n");
    let left = companion(left, &variable)?;
    let right = companion(right, &variable)?;
    let size = left.len() * right.len();
    limits.check_matrix(size, size + 1)?;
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
    if start.iter().all(Rat::is_zero) {
        return Ok(vec![UniPolynomial::one()]);
    }
    let dim = start.len();
    limits.check_matrix(dim, dim + 1)?;
    let mut columns = vec![start];
    for j in 1..=dim {
        let next = step(&columns[j - 1])?;
        for c in &next {
            limits.univariate(c, variable)?;
        }
        columns.push(next);
    }
    let matrix = RationalFunctionMatrix::from_rows(columns).and_then(|m| m.transpose())?;
    let kernel = matrix.nullspace_basis()?;
    let vector = (0..=dim)
        .map(|i| kernel.get(i, 0).ok_or(HolonomicError::InvalidAnnihilator))
        .collect::<Result<Vec<_>, _>>()?;
    clear_denominators(&vector, variable, limits)
}

pub(super) fn clear_denominators(
    vector: &[&Rat],
    variable: &Symbol,
    limits: HolonomicLimits,
) -> Result<Vec<UniPolynomial>, HolonomicError> {
    let pairs = vector
        .iter()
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
) -> Result<Vec<Vec<Rat>>, HolonomicError> {
    let mut coefficients = vec![UniPolynomial::zero(); order(operator)? + 1];
    for (i, j, c) in operator.terms() {
        coefficients[j] = coefficients[j].sub(&UniPolynomial::monomial(i, -c));
    }
    companion(coefficients, variable)
}

fn companion(
    mut powers: Vec<UniPolynomial>,
    variable: &Symbol,
) -> Result<Vec<Vec<Rat>>, HolonomicError> {
    let leading = powers.pop().ok_or(HolonomicError::ZeroOperator)?;
    let dim = powers.len();
    if dim == 0 {
        return Ok(Vec::new());
    }
    let mut system = (1..dim).map(|j| basis(dim, j)).collect::<Vec<_>>();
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
            let mut row = vec![Rat::zero(); dim];
            for (p, ca) in a.iter().enumerate() {
                for (q, cb) in b.iter().enumerate() {
                    row[p * right.len() + q] = if differential {
                        match (q == j, p == i) {
                            (true, true) => ca.add(cb)?,
                            (true, false) => ca.clone(),
                            (false, true) => cb.clone(),
                            (false, false) => Rat::zero(),
                        }
                    } else {
                        ca.mul(cb)?
                    };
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
    let (a, b) = limits.univariate(value, variable)?;
    Ok(a.derivative()
        .mul(&b)
        .sub(&a.mul(&b.derivative()))
        .to_rational_function(&b.mul(&b), variable)?)
}

pub(super) fn quotient_series(
    num: &UniPolynomial,
    den: &UniPolynomial,
    count: usize,
) -> Vec<BigRational> {
    let mut terms = Vec::<BigRational>::with_capacity(count);
    let constant = den.coefficient(0);
    let degree = den.degree().expect("regular denominator");
    for i in 0..count {
        let mut value = num.coefficient(i);
        for j in 1..=degree.min(i) {
            value -= den.coefficient(j) * &terms[i - j];
        }
        terms.push(value / &constant);
    }
    terms
}

pub(super) fn compose_series(outer: Vec<BigRational>, inner: &[BigRational]) -> Vec<BigRational> {
    let count = inner.len();
    let mut result = vec![BigRational::zero(); count];
    for coeff in outer.into_iter().rev() {
        result = convolution(&result, inner, count);
        result[0] += coeff;
    }
    result
}

pub(super) fn convolution(a: &[BigRational], b: &[BigRational], count: usize) -> Vec<BigRational> {
    let mut out = vec![BigRational::zero(); count];
    for (i, a) in a.iter().take(count).enumerate() {
        if !a.is_zero() {
            for (out, b) in out[i..].iter_mut().zip(b) {
                *out += a * b;
            }
        }
    }
    out
}
