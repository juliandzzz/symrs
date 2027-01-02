use std::collections::BTreeMap;

use num_rational::BigRational;
use num_traits::{Zero, pow};
use symrs_algebra::Polynomial;

use crate::{Expr, Symbol};

use super::super::polynomial::{compact, partial};
use super::{EdsError, Result, WorkGuard, matrix};

/// A homogeneous polynomial differential form. A wedge `[i,j]`, `i < j`,
/// represents `dx_i ∧ dx_j` in the system's ambient coordinate order.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PolynomialForm {
    degree: usize,
    terms: BTreeMap<Vec<usize>, Polynomial>,
}

impl PolynomialForm {
    /// Constructs a form from exact coefficients and strictly increasing wedges.
    pub fn new(degree: usize, terms: impl IntoIterator<Item = (Vec<usize>, Expr)>) -> Result<Self> {
        let mut form = Self {
            degree,
            terms: BTreeMap::new(),
        };
        for (wedge, coefficient) in terms {
            if wedge.len() != degree || !wedge.windows(2).all(|pair| pair[0] < pair[1]) {
                return Err(EdsError::Wedge { degree, wedge });
            }
            form.add(wedge, Polynomial::from_expr(&coefficient)?);
        }
        Ok(form)
    }

    pub const fn degree(&self) -> usize {
        self.degree
    }

    pub fn coefficients(&self) -> impl ExactSizeIterator<Item = (&[usize], &Polynomial)> {
        self.terms
            .iter()
            .map(|(wedge, coefficient)| (wedge.as_slice(), coefficient))
    }

    pub fn is_zero(&self) -> bool {
        self.terms.is_empty()
    }

    pub(super) fn validate(&self, positions: &BTreeMap<Symbol, usize>) -> Result<()> {
        for (wedge, coefficient) in self.coefficients() {
            if wedge.last().is_some_and(|&index| index >= positions.len()) {
                return Err(EdsError::Wedge {
                    degree: self.degree,
                    wedge: wedge.to_vec(),
                });
            }
            if let Some(symbol) = coefficient
                .variables()
                .iter()
                .find(|s| !positions.contains_key(*s))
            {
                return Err(EdsError::UnknownCoordinate(symbol.clone()));
            }
        }
        Ok(())
    }

    pub(super) fn exterior_derivative(&self, positions: &BTreeMap<Symbol, usize>) -> Self {
        let mut derivative = Self {
            degree: self.degree + 1,
            terms: BTreeMap::new(),
        };
        for (wedge, coefficient) in self.coefficients() {
            for (index, variable) in coefficient.variables().iter().enumerate() {
                let axis = positions[variable];
                if let Err(insertion) = wedge.binary_search(&axis) {
                    let mut target = wedge.to_vec();
                    target.insert(insertion, axis);
                    let partial = partial(coefficient, index);
                    derivative.add(
                        target,
                        if insertion.is_multiple_of(2) {
                            partial
                        } else {
                            -partial
                        },
                    );
                }
            }
        }
        derivative
    }

    pub(super) fn at(&self, point: &BTreeMap<Symbol, &BigRational>) -> PointForm {
        let terms = self
            .coefficients()
            .filter_map(|(wedge, coefficient)| {
                let value = evaluate(coefficient, point);
                (!value.is_zero()).then(|| (wedge.to_vec(), value))
            })
            .collect();
        PointForm {
            degree: self.degree,
            terms,
        }
    }

    fn add(&mut self, wedge: Vec<usize>, coefficient: Polynomial) {
        let entry = self.terms.entry(wedge);
        match entry {
            std::collections::btree_map::Entry::Vacant(slot) => {
                if !coefficient.is_zero() {
                    slot.insert(compact(coefficient));
                }
            }
            std::collections::btree_map::Entry::Occupied(mut slot) => {
                let sum = compact(slot.get() + coefficient);
                if sum.is_zero() {
                    slot.remove();
                } else {
                    slot.insert(sum);
                }
            }
        }
    }
}

pub(super) struct PointForm {
    pub(super) degree: usize,
    pub(super) terms: Vec<(Vec<usize>, BigRational)>,
}

impl PointForm {
    pub(super) fn polar_row(
        &self,
        indices: &[usize],
        plane: &[Vec<BigRational>],
        dimension: usize,
        work: &mut WorkGuard,
    ) -> Result<Vec<BigRational>> {
        let mut row = vec![BigRational::zero(); dimension];
        let k = indices.len();
        for (wedge, coefficient) in &self.terms {
            for (skip, &axis) in wedge.iter().enumerate() {
                work.charge(k.saturating_mul(k).saturating_add(1))?;
                let values = wedge
                    .iter()
                    .enumerate()
                    .filter(|(i, _)| *i != skip)
                    .flat_map(|(_, &a)| indices.iter().map(move |&i| &plane[i][a]));
                let det = matrix(k, k, values)?
                    .determinant()?
                    .as_rational()
                    .expect("rational input");
                let cofactor = coefficient * det;
                if (skip + k).is_multiple_of(2) {
                    row[axis] += cofactor;
                } else {
                    row[axis] -= cofactor;
                }
            }
        }
        Ok(row)
    }
}

pub(super) fn evaluate(
    polynomial: &Polynomial,
    values: &BTreeMap<Symbol, &BigRational>,
) -> BigRational {
    let values: Vec<_> = polynomial.variables().iter().map(|v| values[v]).collect();
    polynomial
        .terms()
        .map(|(powers, coefficient)| {
            powers
                .iter()
                .zip(&values)
                .fold(coefficient.clone(), |acc, (&power, &value)| {
                    if power == 0 {
                        acc
                    } else {
                        acc * pow(value.clone(), power as usize)
                    }
                })
        })
        .sum()
}
