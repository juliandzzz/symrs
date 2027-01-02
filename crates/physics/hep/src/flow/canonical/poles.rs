//! Exact rational pole locations and local Laurent coefficients over the spectator field.

use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use crate::flow::de_system::spectator::polynomial_jet;
use symrs_algebra::multivariate_factorization::{
    MultivariateFactorizationError, MultivariateFactorizationLimits,
    MultivariateFactorizationOutcome, MultivariatePolynomialFactorization,
    factor_multivariate_polynomial_with_limits,
};
use symrs_algebra::parametric::sparse::split_variable;
use symrs_algebra::{Polynomial, RationalFunction};
use symrs_core::Symbol;

use super::{CanonicalError, Matrix};

#[derive(Clone, Debug, Eq, PartialEq)]
pub(super) enum Pole {
    Finite(RationalFunction),
    Infinity,
}

impl std::fmt::Display for Pole {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Finite(point) => write!(f, "{point}"),
            Self::Infinity => f.write_str("infinity"),
        }
    }
}

impl Ord for Pole {
    fn cmp(&self, other: &Self) -> Ordering {
        match (self, other) {
            (Self::Infinity, Self::Infinity) => Ordering::Equal,
            (Self::Infinity, _) => Ordering::Greater,
            (_, Self::Infinity) => Ordering::Less,
            (Self::Finite(a), Self::Finite(b)) => {
                // Preserve numerical ordering on Q. Spectator-dependent points have
                // no numerical order; compare their reduced polynomial supports.
                let compare = |p: &Polynomial, q: &Polynomial| {
                    p.variables
                        .cmp(&q.variables)
                        .then_with(|| p.terms.cmp(&q.terms))
                };
                match (a.as_rational(), b.as_rational()) {
                    (Some(a), Some(b)) => a.cmp(&b),
                    (Some(_), None) => Ordering::Less,
                    (None, Some(_)) => Ordering::Greater,
                    (None, None) => compare(a.numerator(), b.numerator())
                        .then_with(|| compare(a.denominator(), b.denominator())),
                }
            }
        }
    }
}

impl PartialOrd for Pole {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

pub(super) enum FinitePoles {
    Split(BTreeSet<Pole>),
    Nonlinear(Polynomial),
}

pub(super) fn finite_poles<'a>(
    entries: impl Iterator<Item = &'a RationalFunction>,
    x: &Symbol,
) -> Result<FinitePoles, CanonicalError> {
    let mut poles = BTreeSet::new();
    let mut seen = HashSet::new();
    for entry in entries {
        symrs_core::check_cancelled()?;
        let denominator = entry.denominator();
        if !denominator.variables().contains(x) || !seen.insert(denominator) {
            continue;
        }
        let parts = split_variable::<u32>(denominator, x)?;
        if parts.len() == 1 {
            poles.insert(Pole::Finite(RationalFunction::zero()));
        } else if parts
            .last_key_value()
            .is_some_and(|(&degree, _)| degree == 1)
        {
            poles.insert(linear_pole(parts)?);
        } else {
            for factor in factor_polynomial(denominator)?.factors() {
                symrs_core::check_cancelled()?;
                let polynomial = factor.polynomial();
                if polynomial.variables().contains(x) {
                    let parts = split_variable::<u32>(polynomial, x)?;
                    if parts
                        .last_key_value()
                        .is_some_and(|(&degree, _)| degree > 1)
                    {
                        return Ok(FinitePoles::Nonlinear(polynomial.clone()));
                    }
                    poles.insert(linear_pole(parts)?);
                }
            }
        }
    }
    Ok(FinitePoles::Split(poles))
}

fn linear_pole(mut parts: BTreeMap<u32, Polynomial>) -> Result<Pole, CanonicalError> {
    let (_, lead) = parts.pop_last().expect("nonzero linear denominator factor");
    let constant = parts
        .remove(&0)
        .map_or_else(RationalFunction::zero, RationalFunction::from_polynomial);
    Ok(Pole::Finite(
        constant
            .neg()
            .div(&RationalFunction::from_polynomial(lead))?,
    ))
}

pub(super) fn factor_polynomial(
    polynomial: &Polynomial,
) -> Result<MultivariatePolynomialFactorization, CanonicalError> {
    match factor_multivariate_polynomial_with_limits(
        polynomial,
        MultivariateFactorizationLimits::unbounded(),
    ) {
        Ok(MultivariateFactorizationOutcome::Complete(result)) => Ok(result),
        Ok(outcome) => Err(CanonicalError::Algebra(format!(
            "polynomial factorization: {outcome:?}"
        ))),
        Err(MultivariateFactorizationError::Cancelled(e)) => Err(e.into()),
        Err(error) => Err(CanonicalError::Algebra(error.to_string())),
    }
}

/// Extract the coefficient of (x-a)^-1 even at a higher-order pole.
pub(super) fn residue(
    entry: &RationalFunction,
    x: &Symbol,
    point: &RationalFunction,
) -> Result<RationalFunction, CanonicalError> {
    symrs_core::check_cancelled()?;
    if !entry.denominator().variables().contains(x) {
        return Ok(RationalFunction::zero());
    }
    if !point.is_zero() {
        match leading_entry(entry, x, &Pole::Finite(point.clone()))? {
            Some((1, first, _)) => return Ok(first),
            Some((2, _, second)) => return Ok(second),
            Some((order, _, _)) if order > 2 => (),
            _ => return Ok(RationalFunction::zero()),
        }
    }
    let shifted = if point.is_zero() {
        entry.clone()
    } else {
        let translated = RationalFunction::variable(x.clone()).add(point)?;
        entry.substitute(&HashMap::from([(x.clone(), translated)]))?
    };
    let mut denominator = split_variable::<u32>(shifted.denominator(), x)?;
    let (order, leading) = denominator.pop_first().expect("nonzero denominator");
    if order == 0 {
        return Ok(RationalFunction::zero());
    }
    let leading = RationalFunction::from_polynomial(leading);
    let tail: Vec<_> = denominator
        .into_iter()
        .map(|(degree, c)| (degree - order, RationalFunction::from_polynomial(c)))
        .collect();
    // Divide only through order-1; a sparse remainder skips gaps in lacunary poles.
    let mut remainder: BTreeMap<_, _> = split_variable::<u32>(shifted.numerator(), x)?
        .into_iter()
        .take_while(|(d, _)| *d < order)
        .map(|(degree, c)| (degree, RationalFunction::from_polynomial(c)))
        .collect();
    while let Some((degree, term)) = remainder.pop_first() {
        symrs_core::check_cancelled()?;
        let quotient = term.div(&leading)?;
        if degree == order - 1 {
            return Ok(quotient);
        }
        for (shift, coefficient) in &tail {
            if *shift >= order - degree {
                break;
            }
            let target = remainder.entry(degree + shift).or_default();
            *target = target.sub(&coefficient.mul(&quotient)?)?;
        }
    }
    Ok(RationalFunction::zero())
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
    symrs_core::check_cancelled()?;
    if entry.is_zero() {
        return Ok(None);
    }
    let numerator = split_variable::<u32>(entry.numerator(), x)?;
    let denominator = split_variable::<u32>(entry.denominator(), x)?;
    let point = match pole {
        Pole::Finite(a) => Some(a),
        Pole::Infinity => None,
    };
    let (n, n0, n1) = polynomial_jet(&numerator, point)?;
    let (d, d0, d1) = polynomial_jet(&denominator, point)?;
    let (power, n0, n1) = match pole {
        Pole::Finite(_) => (i64::from(d) - i64::from(n), n0, n1),
        // d(1/z)/dz = −z⁻².
        Pole::Infinity => (i64::from(n) - i64::from(d) + 2, n0.neg(), n1.neg()),
    };
    let first = n0.div(&d0)?;
    let second = n1.sub(&first.mul(&d1)?)?.div(&d0)?;
    Ok(Some((power, first, second)))
}
