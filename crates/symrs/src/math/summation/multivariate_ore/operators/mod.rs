//! Sparse PBW operators, with coefficients stored on the left.

use std::cmp::Ordering;
use std::collections::{BTreeMap, HashSet, btree_map::Entry};

use crate::{Expr, Polynomial, RationalFunction, Symbol};

use super::{Budget, Error, OreAction, OreCoefficient, OreLimits, Result, coefficients};

/// Admissible orders on the operator monomials, in declared coordinate order.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum TermOrder {
    /// Give precedence to the first operator position (lexicographic order).
    Pot,
    /// Give precedence to total order, breaking ties lexicographically.
    Top,
    /// Lexicographically eliminate the listed positions, then use `Top`.
    Elimination(Vec<usize>),
}

impl TermOrder {
    fn compare(&self, a: &[u32], b: &[u32]) -> Ordering {
        if let Self::Elimination(positions) = self {
            let order = positions
                .iter()
                .map(|&i| a[i])
                .cmp(positions.iter().map(|&i| b[i]));
            if !order.is_eq() {
                return order;
            }
        }
        let lex = a.cmp(b);
        if matches!(self, Self::Pot) {
            lex
        } else {
            degree(a).cmp(&degree(b)).then(lex)
        }
    }
}

/// A function field over algebraic constants with pairwise commuting Ore generators.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct OreAlgebra {
    variables: Vec<Symbol>,
    actions: Vec<OreAction>,
    order: TermOrder,
}

impl OreAlgebra {
    pub fn new(variables: Vec<Symbol>, actions: Vec<OreAction>, order: TermOrder) -> Result<Self> {
        let declared: HashSet<_> = variables.iter().collect();
        let active: HashSet<_> = actions.iter().map(OreAction::variable).collect();
        if variables.len() != declared.len() || !active.is_subset(&declared) {
            return Err(Error::InvalidRing);
        }
        if let TermOrder::Elimination(positions) = &order
            && (positions.iter().any(|&i| i >= actions.len())
                || positions.iter().collect::<HashSet<_>>().len() != positions.len())
        {
            return Err(Error::InvalidRing);
        }
        for (i, action) in actions.iter().enumerate() {
            if let OreAction::QShift { ratio, .. } = action
                && (ratio.is_zero()
                    || coefficients::symbols(ratio)
                        .any(|s| !declared.contains(s) || active.contains(s)))
            {
                return Err(Error::InvalidRing);
            }
            for (j, other) in actions[..i].iter().enumerate() {
                if !coefficients::commute(action, other) {
                    return Err(Error::NoncommutingActions(j, i));
                }
            }
        }
        Ok(Self {
            variables,
            actions,
            order,
        })
    }

    pub fn variables(&self) -> &[Symbol] {
        &self.variables
    }

    pub fn operator_count(&self) -> usize {
        self.actions.len()
    }

    pub fn term_order(&self) -> &TermOrder {
        &self.order
    }

    pub fn generator(&self, index: usize) -> Result<OrePolynomial> {
        let mut exponent = self.zero_exponent();
        *exponent.get_mut(index).ok_or(Error::InvalidRing)? = 1;
        Ok(OrePolynomial::monomial(exponent, RationalFunction::one()))
    }

    /// Embed an exact expression, rational function or algebraic coefficient.
    pub fn scalar<C: TryInto<OreCoefficient>>(&self, coefficient: C) -> Result<OrePolynomial>
    where
        Error: From<C::Error>,
    {
        self.polynomial([(self.zero_exponent(), coefficient)])
    }

    pub fn polynomial<C: TryInto<OreCoefficient>>(
        &self,
        terms: impl IntoIterator<Item = (Vec<u32>, C)>,
    ) -> Result<OrePolynomial>
    where
        Error: From<C::Error>,
    {
        let mut result = OrePolynomial::default();
        for (exponent, coefficient) in terms {
            symrs_core::check_cancelled()?;
            let coefficient = coefficient.try_into()?;
            if exponent.len() != self.actions.len() || !self.accepts_coefficient(&coefficient) {
                return Err(Error::InvalidRing);
            }
            result.insert(exponent, coefficient)?;
        }
        Ok(result)
    }

    /// Apply an operator to a coefficient-field expression. Unlike the
    /// commutation rule, an action here returns just the derivative or shift.
    pub fn apply(
        &self,
        operator: &OrePolynomial,
        expression: &Expr,
        limits: OreLimits,
    ) -> Result<Expr> {
        self.validate(operator)?;
        let input = OreCoefficient::from_expr(expression)?;
        if !self.accepts_coefficient(&input) {
            return Err(Error::InvalidRing);
        }
        let mut budget = Budget::new(limits);
        budget.terms(operator.terms().len())?;
        let mut sum = OreCoefficient::from(RationalFunction::zero());
        for (powers, coefficient) in operator.terms() {
            budget.step()?;
            let mut value = input.clone();
            for (&power, action) in powers.iter().zip(&self.actions) {
                for _ in 0..power {
                    budget.step()?;
                    let next = action.act(&value)?;
                    if next == value {
                        break;
                    }
                    value = next;
                    if value.is_zero() {
                        break;
                    }
                }
                if value.is_zero() {
                    break;
                }
            }
            sum = sum.add(&coefficient.mul(&value)?)?;
        }
        Ok(sum.to_expr()?)
    }

    pub fn multiply(
        &self,
        left: &OrePolynomial,
        right: &OrePolynomial,
        limits: OreLimits,
    ) -> Result<OrePolynomial> {
        self.validate(left)?;
        self.validate(right)?;
        self.product(left, right, &mut Budget::new(limits))
    }

    pub fn leading_term<'a>(
        &self,
        polynomial: &'a OrePolynomial,
    ) -> Result<Option<(&'a [u32], &'a OreCoefficient)>> {
        self.validate(polynomial)?;
        Ok(self.leading(polynomial))
    }

    pub(super) fn validate(&self, polynomial: &OrePolynomial) -> Result<()> {
        if polynomial
            .terms()
            .any(|(m, c)| m.len() != self.actions.len() || !self.accepts_coefficient(c))
        {
            return Err(Error::InvalidRing);
        }
        Ok(())
    }

    pub(super) fn accepts_coefficient(&self, coefficient: &OreCoefficient) -> bool {
        coefficient.symbols().all(|s| self.variables.contains(s))
    }

    pub(super) fn split_elimination(
        &self,
        selected: &[usize],
    ) -> Result<(Vec<&Symbol>, Vec<usize>)> {
        let mut internal = Vec::new();
        for &index in selected {
            let action = self.actions.get(index).ok_or(Error::InvalidElimination)?;
            if matches!(action, OreAction::Euler(_)) || internal.contains(&action.variable()) {
                return Err(Error::InvalidElimination);
            }
            internal.push(action.variable());
        }
        if internal.is_empty() {
            return Err(Error::InvalidElimination);
        }
        let external = self
            .actions
            .iter()
            .enumerate()
            .filter_map(|(i, a)| (!internal.contains(&a.variable())).then_some(i))
            .collect();
        Ok((internal, external))
    }

    pub(super) fn action(&self, index: usize) -> &OreAction {
        &self.actions[index]
    }

    pub(super) fn delta(&self, index: usize) -> Result<OrePolynomial> {
        let op = self.generator(index)?;
        match self.actions[index] {
            OreAction::Differential(_) => Ok(op),
            OreAction::Shift(_) | OreAction::QShift { .. } => {
                op.sub(&self.scalar(RationalFunction::one())?)
            }
            OreAction::Euler(_) => Err(Error::InvalidElimination),
        }
    }

    pub(super) fn validate_telescoper(
        &self,
        operator: &OrePolynomial,
        selected: &[usize],
    ) -> Result<bool> {
        let (internal, external) = self.split_elimination(selected)?;
        self.validate(operator)?;
        Ok(!operator.is_zero()
            && operator.terms().all(|(m, c)| {
                c.symbols().all(|s| !internal.contains(&s))
                    && m.iter()
                        .enumerate()
                        .all(|(i, &d)| d == 0 || external.contains(&i))
            }))
    }

    pub(super) fn validate_denominator(&self, denominator: &Polynomial) -> Result<()> {
        if denominator.is_zero()
            || denominator
                .variables()
                .iter()
                .any(|s| !self.variables.contains(s))
        {
            return Err(Error::InvalidElimination);
        }
        Ok(())
    }

    pub(super) fn zero_exponent(&self) -> Vec<u32> {
        vec![0; self.actions.len()]
    }

    pub(super) fn leading<'a>(
        &self,
        polynomial: &'a OrePolynomial,
    ) -> Option<(&'a [u32], &'a OreCoefficient)> {
        polynomial
            .terms()
            .max_by(|(a, _), (b, _)| self.order.compare(a, b))
    }

    pub(super) fn product(
        &self,
        left: &OrePolynomial,
        right: &OrePolynomial,
        budget: &mut Budget,
    ) -> Result<OrePolynomial> {
        budget.terms(left.0.len().max(right.0.len()))?;
        let mut result = OrePolynomial::default();
        for (alpha, a) in left.terms() {
            result.merge(self.left_monomial(alpha, a, right, budget)?)?;
            budget.terms(result.0.len())?;
        }
        Ok(result)
    }

    pub(super) fn left_monomial(
        &self,
        alpha: &[u32],
        a: &OreCoefficient,
        right: &OrePolynomial,
        budget: &mut Budget,
    ) -> Result<OrePolynomial> {
        let mut result = OrePolynomial::default();
        for (beta, b) in right.terms() {
            budget.step()?;
            for (gamma, c) in self.push_coefficient(alpha, b, budget)?.0 {
                result.insert(add_exponents(&gamma, beta)?, a.mul(&c)?)?;
            }
            budget.terms(result.0.len())?;
        }
        Ok(result)
    }

    fn push_coefficient(
        &self,
        alpha: &[u32],
        b: &OreCoefficient,
        budget: &mut Budget,
    ) -> Result<OrePolynomial> {
        let mut result = OrePolynomial::monomial(self.zero_exponent(), b.clone());
        for (index, (&power, action)) in alpha.iter().zip(&self.actions).enumerate() {
            if !b.symbols().any(|s| s == action.variable())
                && result
                    .terms()
                    .all(|(_, c)| !c.symbols().any(|s| s == action.variable()))
            {
                result.0 = result
                    .0
                    .into_iter()
                    .map(|(mut exponent, c)| {
                        exponent[index] = power;
                        (exponent, c)
                    })
                    .collect();
                continue;
            }
            for _ in 0..power {
                let mut next = OrePolynomial::default();
                for (mut exponent, c) in result.0 {
                    budget.step()?;
                    let (sigma, delta) = action.commute_past(c)?;
                    next.insert(exponent.clone(), delta)?;
                    exponent[index] += 1;
                    next.insert(exponent, sigma)?;
                }
                budget.terms(next.0.len())?;
                result = next;
            }
        }
        Ok(result)
    }
}

/// A finite sum `sum c_alpha T^alpha` with unique exponent vectors.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct OrePolynomial(BTreeMap<Vec<u32>, OreCoefficient>);

impl OrePolynomial {
    pub fn is_zero(&self) -> bool {
        self.0.is_empty()
    }

    pub fn terms(&self) -> impl ExactSizeIterator<Item = (&[u32], &OreCoefficient)> {
        self.0.iter().map(|(m, c)| (m.as_slice(), c))
    }

    pub fn add(&self, other: &Self) -> Result<Self> {
        let mut result = self.clone();
        result.merge(other.clone())?;
        Ok(result)
    }

    pub fn sub(&self, other: &Self) -> Result<Self> {
        let mut result = self.clone();
        for (m, c) in other.terms() {
            result.insert(m.to_vec(), c.neg())?;
        }
        Ok(result)
    }

    pub fn scale(&self, scalar: impl Into<OreCoefficient>) -> Result<Self> {
        let scalar = scalar.into();
        if scalar.is_zero() {
            return Ok(Self::default());
        }
        Ok(Self(
            self.0
                .iter()
                .map(|(m, c)| Ok((m.clone(), scalar.mul(c)?)))
                .collect::<Result<_>>()?,
        ))
    }

    pub(super) fn monomial(exponent: Vec<u32>, coefficient: impl Into<OreCoefficient>) -> Self {
        let coefficient = coefficient.into();
        if coefficient.is_zero() {
            Self::default()
        } else {
            Self(BTreeMap::from([(exponent, coefficient)]))
        }
    }

    pub(super) fn insert(&mut self, exponent: Vec<u32>, coefficient: OreCoefficient) -> Result<()> {
        if coefficient.is_zero() {
            return Ok(());
        }
        match self.0.entry(exponent) {
            Entry::Vacant(entry) => {
                entry.insert(coefficient);
            }
            Entry::Occupied(mut entry) => {
                let sum = entry.get().add(&coefficient)?;
                if sum.is_zero() {
                    entry.remove();
                } else {
                    entry.insert(sum);
                }
            }
        }
        Ok(())
    }

    pub(super) fn remove(&mut self, exponent: &[u32]) {
        self.0.remove(exponent);
    }

    fn merge(&mut self, other: Self) -> Result<()> {
        for (m, c) in other.0 {
            self.insert(m, c)?;
        }
        Ok(())
    }
}

pub(super) fn add_exponents(a: &[u32], b: &[u32]) -> Result<Vec<u32>> {
    a.iter()
        .zip(b)
        .map(|(&x, &y)| x.checked_add(y).ok_or(Error::ExponentOverflow))
        .collect()
}

fn degree(exponents: &[u32]) -> u128 {
    exponents.iter().map(|&d| u128::from(d)).sum()
}
