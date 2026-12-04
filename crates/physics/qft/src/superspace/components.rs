//! Freely supercommuting component fields and their symmetric spacetime jets.

use std::cmp::Ordering;
use std::collections::{BTreeMap, btree_map::Entry};
use std::ops::{Add, AddAssign, Mul, Neg, Sub};
use std::sync::Arc;

use num_bigint::{BigInt, BigUint};
use num_traits::{One, Zero};

use super::spinors::LorentzIndex;
use super::{Gaussian, pow_by_squaring};

/// Statistics of a component and all of its spacetime derivatives.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub enum ComponentParity {
    Even,
    Odd,
}

/// A component generator with symmetric spacetime derivative orders.
/// A symbol is identified by its name and parity together.
#[must_use]
#[derive(Clone, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct Jet {
    name: Arc<str>,
    parity: ComponentParity,
    orders: [BigUint; 4],
}

/// A canonical ordered product of distinct jets with positive multiplicities.
/// Odd jets have multiplicity one; the empty product is the unit.
#[derive(Clone, Debug, Default, Eq, Ord, PartialEq, PartialOrd)]
pub struct ComponentMonomial(Vec<(Jet, BigUint)>);

/// Sparse, canonical component-jet superpolynomial over `Q(i)`.
#[must_use]
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct ComponentPolynomial(BTreeMap<ComponentMonomial, Gaussian>);

impl Jet {
    pub fn new(name: impl Into<Arc<str>>, parity: ComponentParity) -> Self {
        Self {
            name: name.into(),
            parity,
            orders: Default::default(),
        }
    }

    pub fn name(&self) -> &str {
        &self.name
    }

    pub const fn parity(&self) -> ComponentParity {
        self.parity
    }

    /// Derivative counts in `(time, x, y, z)` order.
    pub const fn orders(&self) -> &[BigUint; 4] {
        &self.orders
    }

    pub fn has_derivatives(&self) -> bool {
        self.orders.iter().any(|order| !order.is_zero())
    }

    pub fn derivative(&self, index: LorentzIndex) -> Self {
        let mut result = self.clone();
        result.orders[index.slot()] += 1u32;
        result
    }
}

impl ComponentMonomial {
    pub fn factors(&self) -> impl ExactSizeIterator<Item = (&Jet, &BigUint)> {
        self.0.iter().map(|(jet, multiplicity)| (jet, multiplicity))
    }

    pub fn parity(&self) -> ComponentParity {
        if self.odd_count().is_multiple_of(2) {
            ComponentParity::Even
        } else {
            ComponentParity::Odd
        }
    }
}

impl ComponentPolynomial {
    pub fn zero() -> Self {
        Self::default()
    }

    pub fn one() -> Self {
        Self::constant(Gaussian::one())
    }

    pub fn constant(value: Gaussian) -> Self {
        Self::from_term(value, ComponentMonomial::default())
    }

    pub fn jet(jet: Jet) -> Self {
        Self::from_term(Gaussian::one(), ComponentMonomial::single(jet))
    }

    pub fn from_term(coefficient: Gaussian, monomial: ComponentMonomial) -> Self {
        let mut polynomial = Self::zero();
        polynomial.accumulate(monomial, coefficient);
        polynomial
    }

    /// Nonzero terms in canonical monomial order.
    pub fn terms(&self) -> impl ExactSizeIterator<Item = (&ComponentMonomial, &Gaussian)> {
        self.0.iter()
    }

    pub fn is_zero(&self) -> bool {
        self.0.is_empty()
    }

    /// Whether every nonzero term has the given parity; zero has both parities.
    pub fn is_homogeneous(&self, parity: ComponentParity) -> bool {
        self.0.keys().all(|monomial| monomial.parity() == parity)
    }

    pub fn scale(&self, coefficient: &Gaussian) -> Self {
        if coefficient.is_zero() {
            return Self::zero();
        }
        Self(
            self.terms()
                .map(|(monomial, value)| (monomial.clone(), value.clone() * coefficient.clone()))
                .collect(),
        )
    }

    pub fn pow(&self, exponent: usize) -> Self {
        pow_by_squaring(self, exponent, Self::one(), |left, right| left * right)
    }

    /// The even total derivative `∂_μ` on the algebra of component jets.
    pub fn partial(&self, index: LorentzIndex) -> Self {
        let mut result = Self::zero();
        for (monomial, coefficient) in self.terms() {
            let mut prefix_odd = false;
            for (position, (jet, multiplicity)) in monomial.factors().enumerate() {
                let odd = jet.parity() == ComponentParity::Odd;
                let differentiated = ComponentMonomial::single(jet.derivative(index));
                let rest = monomial.remove_one(position);
                if let Some((product, negative)) = differentiated.multiply(&rest) {
                    let coefficient = multiply_by_count(coefficient, multiplicity);
                    result.accumulate(product, signed(coefficient, negative ^ (odd && prefix_odd)));
                }
                prefix_odd ^= odd;
            }
        }
        result
    }

    /// Formal partial derivative with respect to one independent jet.
    /// For an odd jet this is the left Grassmann derivative.
    pub fn jet_derivative(&self, jet: &Jet) -> Self {
        let mut result = Self::zero();
        for (monomial, coefficient) in self.terms() {
            if let Ok(position) = monomial.0.binary_search_by(|(factor, _)| factor.cmp(jet)) {
                let negative = jet.parity() == ComponentParity::Odd
                    && monomial.0[..position]
                        .iter()
                        .filter(|(factor, _)| factor.parity() == ComponentParity::Odd)
                        .count()
                        % 2
                        != 0;
                let coefficient = multiply_by_count(coefficient, &monomial.0[position].1);
                result.accumulate(monomial.remove_one(position), signed(coefficient, negative));
            }
        }
        result
    }
}

impl AddAssign<&Self> for ComponentPolynomial {
    fn add_assign(&mut self, rhs: &Self) {
        for (monomial, coefficient) in rhs.terms() {
            self.accumulate(monomial.clone(), coefficient.clone());
        }
    }
}

impl Add for &ComponentPolynomial {
    type Output = ComponentPolynomial;

    fn add(self, rhs: Self) -> Self::Output {
        let mut result = self.clone();
        result += rhs;
        result
    }
}

impl Sub for &ComponentPolynomial {
    type Output = ComponentPolynomial;

    fn sub(self, rhs: Self) -> Self::Output {
        let mut result = self.clone();
        for (monomial, coefficient) in rhs.terms() {
            result.accumulate(monomial.clone(), -coefficient.clone());
        }
        result
    }
}

impl Mul for &ComponentPolynomial {
    type Output = ComponentPolynomial;

    fn mul(self, rhs: Self) -> Self::Output {
        let mut result = ComponentPolynomial::zero();
        result.add_product(self, rhs, false, false);
        result
    }
}

impl Neg for &ComponentPolynomial {
    type Output = ComponentPolynomial;

    fn neg(self) -> Self::Output {
        self.scale(&Gaussian::from_integer(-1))
    }
}

impl ComponentPolynomial {
    pub(super) fn add_product(&mut self, lhs: &Self, rhs: &Self, negative: bool, cross_odd: bool) {
        for (left_monomial, left) in lhs.terms() {
            let sign = negative ^ (cross_odd && left_monomial.parity() == ComponentParity::Odd);
            for (right_monomial, right) in rhs.terms() {
                if let Some((monomial, swaps)) = left_monomial.multiply(right_monomial) {
                    self.accumulate(monomial, signed(left.clone() * right.clone(), sign ^ swaps));
                }
            }
        }
    }

    fn accumulate(&mut self, monomial: ComponentMonomial, value: Gaussian) {
        if value.is_zero() {
            return;
        }
        match self.0.entry(monomial) {
            Entry::Vacant(slot) => {
                slot.insert(value);
            }
            Entry::Occupied(mut slot) => {
                let sum = slot.get().clone() + value;
                if sum.is_zero() {
                    slot.remove();
                } else {
                    slot.insert(sum);
                }
            }
        }
    }
}

impl ComponentMonomial {
    fn single(jet: Jet) -> Self {
        Self(vec![(jet, BigUint::one())])
    }

    fn multiply(&self, rhs: &Self) -> Option<(Self, bool)> {
        let mut left = self.0.as_slice();
        let mut right = rhs.0.as_slice();
        let mut remaining_left_odd = self.odd_count();
        let mut negative = false;
        let mut result = Vec::with_capacity(left.len() + right.len());
        while let (Some((a, lhs_tail)), Some((b, rhs_tail))) =
            (left.split_first(), right.split_first())
        {
            match a.0.cmp(&b.0) {
                Ordering::Less => {
                    remaining_left_odd -= usize::from(a.0.parity() == ComponentParity::Odd);
                    result.push(a.clone());
                    left = lhs_tail;
                }
                Ordering::Greater => {
                    negative ^= b.0.parity() == ComponentParity::Odd
                        && !remaining_left_odd.is_multiple_of(2);
                    result.push(b.clone());
                    right = rhs_tail;
                }
                Ordering::Equal => {
                    if a.0.parity() == ComponentParity::Odd {
                        return None;
                    }
                    result.push((a.0.clone(), &a.1 + &b.1));
                    left = lhs_tail;
                    right = rhs_tail;
                }
            }
        }
        result.extend_from_slice(left);
        result.extend_from_slice(right);
        Some((Self(result), negative))
    }

    fn odd_count(&self) -> usize {
        self.factors()
            .filter(|(jet, _)| jet.parity() == ComponentParity::Odd)
            .count()
    }

    fn remove_one(&self, position: usize) -> Self {
        let mut result = self.0.clone();
        if result[position].1.is_one() {
            drop(result.remove(position));
        } else {
            result[position].1 -= 1u32;
        }
        Self(result)
    }
}

fn multiply_by_count(coefficient: &Gaussian, count: &BigUint) -> Gaussian {
    if count.is_one() {
        coefficient.clone()
    } else {
        coefficient.clone() * Gaussian::from_integer(BigInt::from(count.clone()))
    }
}

fn signed(value: Gaussian, negative: bool) -> Gaussian {
    if negative { -value } else { value }
}
