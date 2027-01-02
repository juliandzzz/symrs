use std::collections::BTreeMap;

use num_rational::BigRational;
use num_traits::{One, Zero};

use crate::curves::CurveError;
use crate::rational::univariate::UniPolynomial;
use crate::{Polynomial, Symbol, polynomial::Monomial};

pub(super) type Exponents = [usize; 2];

/// A bivariate polynomial with mathematical rather than lexical coordinate order.
#[derive(Clone, Debug)]
pub(super) struct Coordinates(BTreeMap<Exponents, BigRational>);

impl Coordinates {
    pub(super) fn new(terms: impl IntoIterator<Item = (Exponents, BigRational)>) -> Self {
        let mut collected: BTreeMap<_, BigRational> = BTreeMap::new();
        for (powers, coefficient) in terms {
            *collected.entry(powers).or_default() += coefficient;
        }
        collected.retain(|_, coefficient| !coefficient.is_zero());
        Self(collected)
    }

    pub(super) fn from_polynomial(
        polynomial: &Polynomial,
        x: &Symbol,
        y: &Symbol,
        max_degree: usize,
    ) -> Result<Self, CurveError> {
        let mut axes = Vec::new();
        for symbol in polynomial.variables() {
            if symbol == x {
                axes.push(0);
            } else if symbol == y {
                axes.push(1);
            } else {
                return Err(CurveError::InvalidInput("unexpected plane coordinate"));
            }
        }
        let mut terms = Vec::new();
        for (exponents, coefficient) in polynomial.terms() {
            let mut powers = [0; 2];
            for (&axis, &exponent) in axes.iter().zip(exponents) {
                powers[axis] = exponent as usize;
            }
            // Rational powers take signed 32-bit exponents.
            if powers[0]
                .checked_add(powers[1])
                .is_none_or(|degree| degree > max_degree || i32::try_from(degree).is_err())
            {
                return Err(CurveError::LimitExceeded("plane polynomial degree"));
            }
            terms.push((powers, coefficient.clone()));
        }
        Ok(Self::new(terms))
    }

    pub(super) fn to_polynomial(&self, x: &Symbol, y: &Symbol) -> Polynomial {
        let variables = if x < y {
            vec![x.clone(), y.clone()]
        } else {
            vec![y.clone(), x.clone()]
        };
        let terms = self
            .terms()
            .map(|([i, j], coefficient)| {
                let (i, j) = (i as u32, j as u32);
                let powers = if x < y { [i, j] } else { [j, i] };
                (Monomial(Box::new(powers)), coefficient.clone())
            })
            .collect();
        Polynomial { variables, terms }
    }

    pub(super) fn terms(&self) -> impl Iterator<Item = (Exponents, &BigRational)> {
        self.0
            .iter()
            .map(|(powers, coefficient)| (*powers, coefficient))
    }

    pub(super) fn leading_monomial(&self) -> Option<Exponents> {
        self.0.keys().copied().max_by_key(|[i, j]| (i + j, *j))
    }

    pub(super) fn derivative(&self, axis: usize) -> Self {
        Self::new(self.terms().filter_map(|(mut powers, coefficient)| {
            let exponent = powers[axis];
            powers[axis] = exponent.checked_sub(1)?;
            Some((
                powers,
                coefficient * BigRational::from_integer(exponent.into()),
            ))
        }))
    }

    pub(super) fn restrict(&self, x: &BigRational) -> UniPolynomial {
        self.terms()
            .map(|([i, j], coefficient)| UniPolynomial::monomial(j, coefficient * x.pow(i as i32)))
            .sum()
    }

    pub(super) fn shear(&self, slope: &BigRational) -> Self {
        if slope.is_zero() {
            return self.clone();
        }
        Self::new(self.terms().flat_map(|([i, j], coefficient)| {
            let mut term = coefficient.clone();
            (0..=i).map(move |k| {
                let result = ([i - k, j + k], term.clone());
                if k < i {
                    term *= slope * BigRational::new((i - k).into(), (k + 1).into());
                }
                result
            })
        }))
    }

    pub(super) fn blow_up(&self, x: &BigRational, y: &BigRational) -> Self {
        let translated = self.translate_axis(0, x).translate_axis(1, y);
        Self::new(
            translated
                .terms()
                .map(|([i, j], coefficient)| ([i + j - 2, j], coefficient.clone())),
        )
    }

    fn translate_axis(&self, axis: usize, amount: &BigRational) -> Self {
        if amount.is_zero() {
            return self.clone();
        }
        Self::new(self.terms().flat_map(|(powers, coefficient)| {
            let exponent = powers[axis];
            let mut coefficient = coefficient.clone();
            (0..=exponent).rev().map(move |k| {
                let mut powers = powers;
                powers[axis] = k;
                let result = (powers, coefficient.clone());
                if k > 0 {
                    coefficient *= amount * BigRational::new(k.into(), (exponent - k + 1).into());
                }
                result
            })
        }))
    }

    pub(super) fn infinity_chart(&self, degree: usize, y_weight: usize) -> Self {
        Self::new(
            self.terms()
                .map(|([i, j], coefficient)| ([degree - i - y_weight * j, j], coefficient.clone())),
        )
    }
}

pub(super) fn monomial([i, j]: Exponents) -> Coordinates {
    Coordinates::new([([i, j], BigRational::one())])
}
