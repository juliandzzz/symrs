use std::cmp::Ordering;
use std::collections::BTreeMap;

use num_rational::BigRational;
use symrs_algebra::{Monomial, Polynomial};

use crate::{Expr, Symbol};

use super::super::variational::{JetSpace, VariationalError};
use super::{Result, Work};

/// An admissible ranking of symmetric jet variables. Later fields rank higher.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Ranking {
    /// Compares total order, field, then lexicographic multi-index.
    Orderly,
    /// Compares field, total order, then lexicographic multi-index.
    Elimination,
}

/// A dependent field index and a symmetric multi-index in the ring's axis order.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Jet {
    field: usize,
    orders: Vec<usize>,
    order: usize,
}

impl Jet {
    pub const fn field(&self) -> usize {
        self.field
    }

    pub fn orders(&self) -> &[usize] {
        &self.orders
    }

    pub const fn order(&self) -> usize {
        self.order
    }

    pub(super) fn successor(&self, axis: usize) -> Result<Self> {
        let mut jet = self.clone();
        jet.order = jet
            .order
            .checked_add(1)
            .ok_or(VariationalError::OrderOverflow)?;
        jet.orders[axis] += 1;
        Ok(jet)
    }

    pub(super) fn shift_from(&self, base: &Self) -> Option<Vec<usize>> {
        (self.field == base.field && self.orders.len() == base.orders.len()).then_some(())?;
        self.orders
            .iter()
            .zip(&base.orders)
            .map(|(&n, &m)| n.checked_sub(m))
            .collect()
    }
}

/// Sparse differential polynomials over Q, with optional explicit dependence on the
/// independent coordinates. Each axis satisfies `D_i(x_j) = δ_ij`; coefficients for
/// differential elimination belong to Q(x). No independent-coordinate specialization
/// (or choice of real, analytic, or boundary-value solution space) is implied.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct DifferentialRing {
    space: JetSpace,
    ranks: BTreeMap<Symbol, Role>,
    ranking: Ranking,
}

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
enum Role {
    Axis(usize),
    Field(usize),
}

impl DifferentialRing {
    /// Declares ordered axes and fields; rejects duplicate or reserved symbols.
    pub fn new(axes: Vec<Symbol>, fields: Vec<Symbol>, ranking: Ranking) -> Result<Self> {
        let ranks = axes
            .iter()
            .cloned()
            .zip((0..).map(Role::Axis))
            .chain(fields.iter().cloned().zip((0..).map(Role::Field)))
            .collect();
        Ok(Self {
            space: JetSpace::new(axes, fields, Vec::new())?,
            ranks,
            ranking,
        })
    }

    /// Ambient graph order is axis rank followed by dependent-field rank.
    pub fn graph_layout(&self) -> Vec<Symbol> {
        let mut variables: Vec<_> = self.ranks.iter().collect();
        variables.sort_unstable_by_key(|(_, role)| **role);
        variables.into_iter().map(|(x, _)| x.clone()).collect()
    }

    pub fn dimension(&self) -> usize {
        self.space.dimension()
    }

    /// Returns the expression coordinate corresponding to a symmetric derivative.
    pub fn coordinate(&self, field: &Symbol, orders: &[usize]) -> Result<Expr> {
        Ok(self.space.coordinate(field, orders)?)
    }

    /// Converts an exact polynomial expression and rejects foreign symbols or domain guards.
    pub fn polynomial(&self, expression: &Expr) -> Result<Polynomial> {
        let polynomial = compact(Polynomial::from_expr(expression)?);
        self.leader_entry(&polynomial, None)?;
        Ok(polynomial)
    }

    /// Finds the highest ranked jet actually occurring in this polynomial.
    pub fn leader(&self, polynomial: &Polynomial) -> Result<Option<Jet>> {
        Ok(self.leader_entry(polynomial, None)?.map(|(_, jet)| jet))
    }

    /// Returns the leading coefficient in the leader, if a jet occurs.
    pub fn initial(&self, polynomial: &Polynomial) -> Result<Option<Polynomial>> {
        Ok(self
            .leader_entry(polynomial, None)?
            .map(|(index, _)| coefficient(polynomial, index, degree(polynomial, index))))
    }

    /// Returns the partial derivative with respect to the leader, if a jet occurs.
    pub fn separant(&self, polynomial: &Polynomial) -> Result<Option<Polynomial>> {
        Ok(self
            .leader_entry(polynomial, None)?
            .map(|(index, _)| partial(polynomial, index)))
    }

    /// Applies a mixed total derivative using exact polynomial arithmetic.
    pub fn total_derivative(
        &self,
        polynomial: &Polynomial,
        orders: &[usize],
    ) -> Result<Polynomial> {
        self.order(orders)?;
        let mut current = compact(polynomial.clone());
        self.leader_entry(&current, None)?;
        for (axis, &count) in orders.iter().enumerate() {
            for _ in 0..count {
                if current.is_zero() {
                    return Ok(current);
                }
                symrs_core::check_cancelled()?;
                current = self.derivative_axis(&current, axis)?;
            }
        }
        Ok(current)
    }

    pub(super) fn derivative_axis(
        &self,
        polynomial: &Polynomial,
        axis: usize,
    ) -> Result<Polynomial> {
        let mut result = Polynomial::zero();
        for (index, symbol) in polynomial.variables().iter().enumerate() {
            match self.resolve(symbol)? {
                Coordinate::Axis(coordinate) if coordinate == axis => {
                    result += partial(polynomial, index);
                }
                Coordinate::Axis(_) => {}
                Coordinate::Dependent(jet, field) => {
                    let mut orders = jet.orders;
                    orders[axis] = orders[axis]
                        .checked_add(1)
                        .ok_or(VariationalError::OrderOverflow)?;
                    let next = self.symbol(field, &orders)?;
                    result += partial(polynomial, index).mul(&monomial(&next, 1))?;
                }
            }
        }
        Ok(compact(result))
    }

    pub(super) fn prolong(
        &self,
        polynomial: &Polynomial,
        orders: &[usize],
        work: &mut Work,
    ) -> Result<Polynomial> {
        let mut current = polynomial.clone();
        for (axis, &count) in orders.iter().enumerate() {
            for _ in 0..count {
                work.step()?;
                current = self.derivative_axis(&current, axis)?;
                self.leader_entry(&current, Some(work))?;
            }
        }
        Ok(current)
    }

    pub(super) fn compare(&self, a: &Jet, b: &Jet) -> Ordering {
        match self.ranking {
            Ranking::Orderly => (a.order, a.field).cmp(&(b.order, b.field)),
            Ranking::Elimination => (a.field, a.order).cmp(&(b.field, b.order)),
        }
        .then_with(|| a.orders.cmp(&b.orders))
    }

    pub(super) fn jet(&self, symbol: &Symbol) -> Result<Option<Jet>> {
        Ok(match self.resolve(symbol)? {
            Coordinate::Axis(_) => None,
            Coordinate::Dependent(jet, _) => Some(jet),
        })
    }

    fn resolve(&self, symbol: &Symbol) -> Result<Coordinate<'_>> {
        let invalid = || VariationalError::UnknownVariable(symbol.clone());
        let (name, suffix) = match symbol.name().split_once("__jet_") {
            Some((name, suffix)) => (name, Some(suffix)),
            None => (symbol.name(), None),
        };
        let (base, field) = match self.ranks.get_key_value(name) {
            Some((_, Role::Axis(axis))) if suffix.is_none() => return Ok(Coordinate::Axis(*axis)),
            Some((base, Role::Field(field))) => (base, *field),
            _ => return Err(invalid().into()),
        };
        let orders = match suffix {
            Some(suffix) => suffix
                .split('_')
                .map(|part| part.parse().map_err(|_| invalid()))
                .collect::<std::result::Result<Vec<usize>, _>>()?,
            None => vec![0; self.space.dimension()],
        };
        let order = self.order(&orders)?;
        if self.symbol(base, &orders)? != *symbol {
            return Err(invalid().into());
        }
        Ok(Coordinate::Dependent(
            Jet {
                field,
                orders,
                order,
            },
            base,
        ))
    }

    fn order(&self, orders: &[usize]) -> Result<usize> {
        let dimension = self.space.dimension();
        if orders.len() != dimension {
            return Err(VariationalError::Dimension {
                role: "jet multi-index",
                expected: dimension,
                actual: orders.len(),
            }
            .into());
        }
        Ok(orders
            .iter()
            .try_fold(0_usize, |a, b| a.checked_add(*b))
            .ok_or(VariationalError::OrderOverflow)?)
    }

    pub(super) fn first_jet(&self, field: &Symbol, axis: usize) -> Result<Symbol> {
        let mut orders = vec![0; self.space.dimension()];
        orders[axis] = 1;
        self.symbol(field, &orders)
    }

    pub(super) fn symbol(&self, field: &Symbol, orders: &[usize]) -> Result<Symbol> {
        let coordinate = self.coordinate(field, orders)?;
        Ok(coordinate
            .as_symbol()
            .expect("a jet coordinate is a symbol")
            .clone())
    }

    pub(super) fn leader_entry(
        &self,
        polynomial: &Polynomial,
        work: Option<&Work>,
    ) -> Result<Option<(usize, Jet)>> {
        let mut result = None;
        for (index, symbol) in polynomial.variables().iter().enumerate() {
            if degree(polynomial, index) == 0 {
                continue;
            }
            if let Some(jet) = self.jet(symbol)? {
                if let Some(work) = work {
                    work.check_order(jet.order)?;
                }
                if result
                    .as_ref()
                    .is_none_or(|(_, previous)| self.compare(&jet, previous).is_gt())
                {
                    result = Some((index, jet));
                }
            }
        }
        Ok(result)
    }
}

enum Coordinate<'a> {
    Axis(usize),
    Dependent(Jet, &'a Symbol),
}

pub(super) fn degree(polynomial: &Polynomial, index: usize) -> u32 {
    polynomial
        .terms()
        .map(|(exps, _)| exps[index])
        .max()
        .unwrap_or(0)
}

pub(super) fn coefficient(polynomial: &Polynomial, index: usize, exponent: u32) -> Polynomial {
    let terms = polynomial
        .terms()
        .filter(|(powers, _)| powers[index] == exponent)
        .map(|(powers, value)| {
            let mut powers = powers.to_vec();
            powers[index] = 0;
            (Monomial(powers.into_boxed_slice()), value.clone())
        })
        .collect();
    compact(Polynomial {
        variables: polynomial.variables().to_vec(),
        terms,
    })
}

pub(super) fn partial(polynomial: &Polynomial, index: usize) -> Polynomial {
    let terms = polynomial
        .terms()
        .filter(|(powers, _)| powers[index] != 0)
        .map(|(powers, value)| {
            let mut powers = powers.to_vec();
            let coefficient = value * BigRational::from_integer(powers[index].into());
            powers[index] -= 1;
            (Monomial(powers.into_boxed_slice()), coefficient)
        })
        .collect();
    compact(Polynomial {
        variables: polynomial.variables().to_vec(),
        terms,
    })
}

pub(super) fn compact(polynomial: Polynomial) -> Polynomial {
    let mut used = vec![false; polynomial.variables().len()];
    for (powers, _) in polynomial.terms() {
        for (used, exponent) in used.iter_mut().zip(powers) {
            *used |= *exponent != 0;
        }
    }
    if used.iter().all(|v| *v) {
        return polynomial;
    }
    let variables = polynomial
        .variables
        .into_iter()
        .zip(&used)
        .filter_map(|(var, &used)| used.then_some(var))
        .collect();
    let terms = polynomial
        .terms
        .into_iter()
        .map(|(Monomial(powers), coefficient)| {
            (
                Monomial(
                    powers
                        .into_iter()
                        .zip(&used)
                        .filter_map(|(power, &used)| used.then_some(power))
                        .collect(),
                ),
                coefficient,
            )
        })
        .collect();
    Polynomial { variables, terms }
}

pub(super) fn monomial(symbol: &Symbol, power: u32) -> Polynomial {
    if power == 0 {
        return Polynomial::one();
    }
    Polynomial {
        variables: vec![symbol.clone()],
        terms: [(
            Monomial([power].into()),
            BigRational::from_integer(1.into()),
        )]
        .into(),
    }
}

pub(super) fn monic(polynomial: Polynomial) -> Polynomial {
    let mut polynomial = compact(polynomial);
    if let Some(pivot) = polynomial.terms.values().next_back().cloned() {
        for value in polynomial.terms.values_mut() {
            *value /= &pivot;
        }
    }
    polynomial
}
