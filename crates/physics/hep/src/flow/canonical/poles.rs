//! Exact fixed pole support and the first two Laurent coefficient matrices.

use std::collections::{BTreeMap, BTreeSet, HashSet};

use num_rational::BigRational;
use num_traits::{One, Zero};
use symrs_algebra::{
    FactorizationOutcome, Monomial, Polynomial, RationalFunction, factor_univariate_polynomial,
};
use symrs_core::Symbol;

use super::{CanonicalError, Matrix, Pole};

pub(super) fn finite_poles(
    matrix: &Matrix,
    x: &Symbol,
    epsilon: &Symbol,
) -> Result<BTreeSet<BigRational>, CanonicalError> {
    let mut poles = BTreeSet::new();
    let mut seen = HashSet::new();
    for entry in matrix.entries() {
        if !entry.denominator().variables().contains(x) {
            continue;
        }
        // Over Q[ε][x], a fixed-pole denominator has proportional coefficients
        // when viewed as a polynomial in ε. Factor only the common x shape.
        let mut shapes = coefficients(entry.denominator(), epsilon)
            .into_values()
            .map(monic);
        let shape = shapes.next().expect("nonzero denominator");
        if shapes.any(|candidate| candidate != shape) {
            return Err(CanonicalError::Unsupported(
                "regulator-dependent pole locations".into(),
            ));
        }
        if !seen.insert(shape.clone()) {
            continue;
        }
        let factorization = factor_univariate_polynomial(&shape)
            .map_err(|error| CanonicalError::Algebra(error.to_string()))?;
        let FactorizationOutcome::Complete(factors) = factorization else {
            return Err(CanonicalError::Algebra(format!(
                "pole factorization: {factorization:?}"
            )));
        };
        for factor in factors.factors() {
            let polynomial = factor.polynomial();
            let degree = polynomial
                .terms()
                .map(|(m, _)| m[0])
                .max()
                .expect("nonzero factor");
            if degree != 1 {
                return Err(CanonicalError::Unsupported(
                    "non-rational pole location".into(),
                ));
            }
            let constant = polynomial
                .terms()
                .find(|(m, _)| m[0] == 0)
                .map_or_else(BigRational::zero, |(_, c)| -c);
            poles.insert(constant);
        }
    }
    Ok(poles)
}

pub(super) struct Leading {
    order: i64,
    first: Matrix,
    second: Matrix,
}

impl Leading {
    pub(super) fn order(&self) -> i64 {
        self.order
    }

    pub(super) fn matrices(&self) -> (&Matrix, &Matrix) {
        (&self.first, &self.second)
    }

    pub(super) fn residue(self) -> Result<Matrix, CanonicalError> {
        if self.order == 1 {
            Ok(self.first)
        } else {
            Ok(Matrix::zeros(self.first.rows(), self.first.columns())?)
        }
    }
}

pub(super) fn leading(matrix: &Matrix, x: &Symbol, pole: &Pole) -> Result<Leading, CanonicalError> {
    let entries = matrix
        .entries()
        .iter()
        .map(|entry| leading_entry(entry, x, pole))
        .collect::<Result<Vec<_>, _>>()?;
    let order = entries
        .iter()
        .filter_map(|entry| entry.as_ref().map(|(order, _, _)| *order))
        .max()
        .unwrap_or(0)
        .max(0);
    let mut first = Vec::with_capacity(entries.len());
    let mut second = Vec::with_capacity(entries.len());
    for entry in entries {
        match entry {
            Some((degree, a, b)) if degree == order => {
                first.push(a);
                second.push(b);
            }
            Some((degree, a, _)) if degree == order - 1 => {
                first.push(RationalFunction::zero());
                second.push(a);
            }
            _ => {
                first.push(RationalFunction::zero());
                second.push(RationalFunction::zero());
            }
        }
    }
    let (n, m) = matrix.shape();
    Ok(Leading {
        order,
        first: Matrix::new(n, m, first)?,
        second: Matrix::new(n, m, second)?,
    })
}

fn leading_entry(
    entry: &RationalFunction,
    x: &Symbol,
    pole: &Pole,
) -> Result<Option<(i64, RationalFunction, RationalFunction)>, CanonicalError> {
    if entry.is_zero() {
        return Ok(None);
    }
    let numerator = coefficients(entry.numerator(), x);
    let denominator = coefficients(entry.denominator(), x);
    let (power, n0, n1, d0, d1) = match pole {
        Pole::Finite(a) => {
            let (n, n0, n1) = finite_coefficients(&numerator, a)?;
            let (d, d0, d1) = finite_coefficients(&denominator, a)?;
            (i64::from(d) - i64::from(n), n0, n1, d0, d1)
        }
        Pole::Infinity => {
            let (n, n0, n1) = edge_coefficients(&numerator, true);
            let (d, d0, d1) = edge_coefficients(&denominator, true);
            // d(1/z)/dz = −z⁻².
            (i64::from(n) - i64::from(d) + 2, n0.neg(), n1.neg(), d0, d1)
        }
    };
    let first = n0.div(&d0)?;
    let second = n1.sub(&first.mul(&d1)?)?.div(&d0)?;
    Ok(Some((power, first, second)))
}

fn finite_coefficients(
    polynomial: &BTreeMap<u32, Polynomial>,
    point: &BigRational,
) -> Result<(u32, RationalFunction, RationalFunction), CanonicalError> {
    if point.is_zero() {
        return Ok(edge_coefficients(polynomial, false));
    }
    // The kth Taylor coefficient of x^d at a ≠ 0 is binom(d,k) a^(d−k).
    let mut monomials = polynomial
        .iter()
        .map(|(&degree, coefficient)| {
            let power = BigRational::new(point.numer().pow(degree), point.denom().pow(degree));
            (
                degree,
                RationalFunction::from_polynomial(coefficient.clone()),
                power,
            )
        })
        .collect::<Vec<_>>();
    let mut first = None;
    for k in 0.. {
        let mut sum = RationalFunction::zero();
        for (degree, coefficient, weight) in &mut monomials {
            if *degree < k {
                continue;
            }
            sum = sum.add(&coefficient.mul(&RationalFunction::from_rational(weight.clone()))?)?;
            let ratio = BigRational::new((*degree - k).into(), (i64::from(k) + 1).into());
            *weight *= &ratio / point;
        }
        if let Some((order, leading)) = first {
            return Ok((order, leading, sum));
        }
        if !sum.is_zero() {
            first = Some((k, sum));
        }
    }
    unreachable!("a translated nonzero polynomial has a leading coefficient")
}

fn edge_coefficients(
    polynomial: &BTreeMap<u32, Polynomial>,
    reverse: bool,
) -> (u32, RationalFunction, RationalFunction) {
    let (first, second) = if reverse {
        let first = polynomial.last_key_value();
        (first, first.and_then(|(degree, _)| degree.checked_sub(1)))
    } else {
        let first = polynomial.first_key_value();
        (first, first.and_then(|(degree, _)| degree.checked_add(1)))
    };
    let (&degree, first) = first.expect("nonzero polynomial");
    let next = second
        .and_then(|k| polynomial.get(&k))
        .cloned()
        .map_or_else(RationalFunction::zero, RationalFunction::from_polynomial);
    (
        degree,
        RationalFunction::from_polynomial(first.clone()),
        next,
    )
}

pub(super) fn coefficients(
    polynomial: &Polynomial,
    variable: &Symbol,
) -> BTreeMap<u32, Polynomial> {
    let Some(index) = polynomial.variables().iter().position(|v| v == variable) else {
        return if polynomial.is_zero() {
            BTreeMap::new()
        } else {
            BTreeMap::from([(0, polynomial.clone())])
        };
    };
    let mut variables = polynomial.variables().to_vec();
    variables.remove(index);
    let mut by_degree = BTreeMap::new();
    for (monomial, coefficient) in polynomial.terms() {
        let mut powers = monomial.to_vec();
        let degree = powers.remove(index);
        let part = by_degree.entry(degree).or_insert_with(|| Polynomial {
            variables: variables.clone(),
            terms: BTreeMap::new(),
        });
        part.terms
            .insert(Monomial(powers.into_boxed_slice()), coefficient.clone());
    }
    by_degree
}

fn monic(mut polynomial: Polynomial) -> Polynomial {
    let leading = polynomial
        .terms
        .last_key_value()
        .expect("nonzero polynomial")
        .1
        .clone();
    if !leading.is_one() {
        for coefficient in polynomial.terms.values_mut() {
            *coefficient /= &leading;
        }
    }
    polynomial
}
