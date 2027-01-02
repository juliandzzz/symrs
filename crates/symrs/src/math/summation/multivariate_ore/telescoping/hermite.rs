//! Rational generalized Hermite reduction for the adjoint M = L* of a
//! polynomial differential operator L. No algebraic extensions at finite poles.

use super::{Budget, Error, Result, Space, integer};
use crate::{Polynomial, RationalFunction as Rat, Symbol};
use num_traits::ToPrimitive;
use std::collections::{BTreeMap, HashMap};
use symrs_algebra::{
    ParametricPolynomial as Poly,
    multivariate_factorization::{
        MultivariateFactorizationLimits, MultivariateFactorizationOutcome,
        factor_multivariate_polynomial_with_limits,
    },
    parametric::sparse::split_variable,
};

#[derive(Clone, Debug, Eq, PartialEq, Ord, PartialOrd)]
pub(super) enum Slot {
    Monomial(u32),
    // Index of the irreducible factor, pole order, numerator degree.
    Pole(usize, u32, u32),
}
pub(super) type Residue = BTreeMap<Slot, Rat>;

pub(super) struct Hermite {
    variable: Symbol,
    coefficients: Vec<Rat>,
    infinity: Indicial,
    poles: Vec<Pole>,
    exceptional: Space<Slot>,
    preimages: Vec<Rat>,
}

impl Hermite {
    pub(super) fn new(
        variable: Symbol,
        mut coefficients: Vec<Rat>,
        entries: usize,
        budget: &mut Budget,
    ) -> Result<Self> {
        // Clear L before taking its adjoint: multiplying L on the left by
        // a common denominator amounts to changing the input of M.
        let mut common = Polynomial::one();
        for c in &coefficients {
            budget.step()?;
            let ratio = Rat::new(common.clone(), c.denominator().clone())?;
            common = common.mul(ratio.denominator())?;
            budget.terms(common.term_count())?;
        }
        let common = Rat::from_polynomial(common);
        for c in &mut coefficients {
            *c = c.mul(&common)?;
        }
        let infinity = Indicial::infinity(&coefficients, &variable, budget)?;
        let mut reducer = Self {
            variable,
            coefficients,
            infinity,
            poles: Vec::new(),
            exceptional: Space::new(entries),
            preimages: Vec::new(),
        };
        reducer.exceptional_images(budget)?;
        Ok(reducer)
    }

    pub(super) fn integrate_by_parts(&self, coefficient: &Rat, lower: &Rat) -> Result<Rat> {
        Ok(lower.sub(&coefficient.partial_derivative(&self.variable)?)?)
    }

    /// If R = M(h) + r then R γ = r γ − D Q, where Q is the Lagrange
    /// concomitant of h and L. Form Q once, not at every cancelled pole.
    pub(super) fn reduce(
        &mut self,
        input: Rat,
        budget: &mut Budget,
    ) -> Result<(Residue, Vec<Rat>)> {
        let (mut row, mut h) = self.weak(input, budget)?;
        for (i, weight) in self.exceptional.project(&mut row)? {
            budget.step()?;
            h = h.add(&self.preimages[i].mul(&weight)?)?;
        }
        let mut correction = Vec::new();
        if !h.is_zero() {
            self.adjoint(&h, Some(&mut correction), budget)?;
            correction.reverse();
        }
        Ok((row, correction))
    }

    pub(super) fn value(&self, row: &Residue, budget: &mut Budget) -> Result<Rat> {
        let x = Rat::variable(self.variable.clone());
        let mut result = Rat::zero();
        for (slot, c) in row {
            budget.step()?;
            let term = match *slot {
                Slot::Monomial(m) => c.mul(&x.pow(m)?)?,
                Slot::Pole(i, s, m) => c.mul(&x.pow(m)?)?.div(&self.poles[i].factor.pow(s)?)?,
            };
            result = result.add(&term)?;
        }
        Ok(result)
    }

    fn adjoint(
        &self,
        h: &Rat,
        mut correction: Option<&mut Vec<Rat>>,
        budget: &mut Budget,
    ) -> Result<Rat> {
        let mut r = Rat::zero();
        for c in self.coefficients.iter().skip(1).rev() {
            budget.step()?;
            r = r.add(&c.mul(h)?)?;
            if let Some(q) = &mut correction {
                q.push(r.clone());
            }
            r = r.partial_derivative(&self.variable)?.neg();
        }
        Ok(r.add(&self.coefficients[0].mul(h)?)?)
    }

    fn weak(&mut self, mut input: Rat, budget: &mut Budget) -> Result<(Residue, Rat)> {
        let mut row = Residue::new();
        let mut h = Rat::zero();
        let x = Rat::variable(self.variable.clone());
        for (factor, order) in factors(input.denominator(), &self.variable, budget)? {
            let index = self.pole(factor, budget)?;
            let pole = &self.poles[index];
            let mut ceiling = order;
            while ceiling > 0 && input.denominator().variables().contains(&self.variable) {
                budget.step()?;
                // At the origin read the actual valuation: one cancellation can
                // erase a high pole without producing any intermediate orders.
                let s = if pole.factor == x {
                    split_variable::<u32>(input.denominator(), &self.variable)?
                        .pop_first()
                        .ok_or(Error::VerificationFailed)?
                        .0
                } else {
                    ceiling
                };
                if s == 0 {
                    break;
                }
                if s > ceiling {
                    return Err(Error::VerificationFailed);
                }
                ceiling = s - 1;
                let denominator = pole.factor.pow(s)?;
                let leading = pole.residue(&input.mul(&denominator)?)?;
                if leading.is_zero() {
                    continue;
                }
                let m = i64::from(s) - pole.indicial.shift;
                let pivot = pole.indicial.evaluate(i64::from(s), budget)?;
                if m > 0 && !pivot.is_zero() {
                    let inverse = pivot
                        .inverse_mod(&pole.modulus)?
                        .ok_or(Error::VerificationFailed)?;
                    let local = leading.mul(&inverse)?.div_rem(&pole.modulus)?.1;
                    let term = lift(&local)?.div(&pole.factor.pow(exponent(m)?)?)?;
                    input = input.sub(&self.adjoint(&term, None, budget)?)?;
                    h = h.add(&term)?;
                } else {
                    for (j, c) in leading.coefficients().iter().enumerate() {
                        if !c.is_zero() {
                            row.insert(Slot::Pole(index, s, exponent(j)?), c.clone());
                        }
                    }
                    input = input.sub(&lift(&leading)?.div(&denominator)?)?;
                }
                budget.terms(input.numerator().term_count())?;
            }
        }
        while !input.is_zero() {
            budget.step()?;
            let (degree, lc) = leading_term(&input, &self.variable)?;
            let m = i64::from(degree) - self.infinity.shift;
            let pivot = self
                .infinity
                .evaluate(-i64::from(degree), budget)?
                .coefficient(0);
            if m >= 0 && !pivot.is_zero() {
                let term = x.pow(exponent(m)?)?.mul(&lc.div(&pivot)?)?;
                input = input.sub(&self.adjoint(&term, None, budget)?)?;
                h = h.add(&term)?;
            } else {
                input = input.sub(&x.pow(degree)?.mul(&lc)?)?;
                row.insert(Slot::Monomial(degree), lc);
            }
            budget.terms(input.numerator().term_count())?;
        }
        Ok((row, h))
    }

    fn pole(&mut self, factor: Rat, budget: &mut Budget) -> Result<usize> {
        if let Some(i) = self.poles.iter().position(|p| p.factor == factor) {
            return Ok(i);
        }
        let modulus = Poly::from_polynomial(factor.numerator(), &self.variable)?;
        let indicial = Indicial::finite(&self.coefficients, &modulus, budget)?;
        let index = self.poles.len();
        self.poles.push(Pole {
            factor,
            modulus,
            indicial,
        });
        Ok(index)
    }

    // The weak reduction can miss images only at a singularity where
    // the predicted pole vanishes, or at an integer indicial root.
    fn exceptional_images(&mut self, budget: &mut Budget) -> Result<()> {
        let x = Rat::variable(self.variable.clone());
        let leading = self.coefficients.last().expect("nonzero cyclic relation");
        for (factor, _) in factors(leading.numerator(), &self.variable, budget)? {
            let i = self.pole(factor.clone(), budget)?;
            let indicial = &self.poles[i].indicial;
            let shift = indicial.shift;
            let orders = indicial.exceptional_orders(false, budget)?;
            let degree = self.poles[i].modulus.degree().expect("nonconstant pole");
            for m in (1..=-shift).chain(orders) {
                let denominator = factor.pow(exponent(m)?)?;
                for j in 0..degree {
                    budget.step()?;
                    self.add_image(x.pow(exponent(j)?)?.div(&denominator)?, budget)?;
                }
            }
        }
        for m in self.infinity.exceptional_orders(true, budget)? {
            self.add_image(x.pow(exponent(m)?)?, budget)?;
        }
        Ok(())
    }

    fn add_image(&mut self, h: Rat, budget: &mut Budget) -> Result<()> {
        let image = self.adjoint(&h, None, budget)?;
        let (row, removed) = self.weak(image, budget)?;
        if self.exceptional.insert(row)?.is_none() {
            self.preimages.push(h.sub(&removed)?);
        }
        Ok(())
    }
}

struct Pole {
    factor: Rat,
    modulus: Poly,
    indicial: Indicial,
}

impl Pole {
    fn residue(&self, regular: &Rat) -> Result<Poly> {
        let x = self.modulus.variable();
        if self.modulus.degree() == Some(1) {
            let root = self
                .modulus
                .coefficient(0)
                .neg()
                .div(&self.modulus.coefficient(1))?;
            let value = regular.substitute(&HashMap::from([(x.clone(), root)]))?;
            return Ok(Poly::constant(x.clone(), value));
        }
        let a = Poly::from_polynomial(regular.numerator(), x)?;
        let b = Poly::from_polynomial(regular.denominator(), x)?;
        let inverse = b
            .inverse_mod(&self.modulus)?
            .ok_or(Error::VerificationFailed)?;
        Ok(a.mul(&inverse)?.div_rem(&self.modulus)?.1)
    }
}

/// For output pole order s (negative polynomial degree at infinity), the
/// leading term of (−D)^i(p_i h) has multiplier (s−1)...(s−i).
struct Indicial {
    shift: i64,
    terms: BTreeMap<usize, Poly>,
}

impl Indicial {
    fn infinity(coefficients: &[Rat], variable: &Symbol, budget: &mut Budget) -> Result<Self> {
        let mut result = Self {
            shift: i64::MIN,
            terms: BTreeMap::new(),
        };
        for (i, c) in coefficients.iter().enumerate() {
            budget.step()?;
            if c.is_zero() {
                continue;
            }
            let (d, lc) = leading_term(c, variable)?;
            result.include(
                i,
                i64::from(d) - i64::from(exponent(i)?),
                Poly::constant(variable.clone(), lc),
            );
        }
        Ok(result)
    }

    fn finite(coefficients: &[Rat], modulus: &Poly, budget: &mut Budget) -> Result<Self> {
        let mut result = Self {
            shift: i64::MIN,
            terms: BTreeMap::new(),
        };
        let derivative = modulus.derivative()?;
        let mut power = Poly::one(modulus.variable().clone());
        for (i, c) in coefficients.iter().enumerate() {
            budget.step()?;
            if i != 0 {
                power = power.mul(&derivative)?.div_rem(modulus)?.1;
            }
            if c.is_zero() {
                continue;
            }
            let mut coefficient = Poly::from_polynomial(c.numerator(), modulus.variable())?;
            let mut shift = i64::from(exponent(i)?);
            loop {
                budget.step()?;
                let (q, r) = coefficient.div_rem(modulus)?;
                if !r.is_zero() {
                    let residue = r.mul(&power)?.div_rem(modulus)?.1;
                    result.include(i, shift, residue);
                    break;
                }
                shift -= 1;
                coefficient = q;
            }
        }
        Ok(result)
    }

    fn include(&mut self, i: usize, shift: i64, c: Poly) {
        if shift > self.shift {
            self.terms.clear();
            self.shift = shift;
        }
        if shift == self.shift {
            self.terms.insert(i, c);
        }
    }

    fn evaluate(&self, s: i64, budget: &mut Budget) -> Result<Poly> {
        let (&order, leading) = self
            .terms
            .last_key_value()
            .expect("nonzero indicial polynomial");
        let mut value = leading.clone();
        for i in (0..order).rev() {
            budget.step()?;
            value = value.scale_by(&integer(s - i64::from(exponent(i)?) - 1))?;
            if let Some(c) = self.terms.get(&i) {
                value = value.add(c)?;
            }
        }
        Ok(value)
    }

    fn exceptional_orders(&self, infinity: bool, budget: &mut Budget) -> Result<Vec<i64>> {
        let (&order, leading) = self
            .terms
            .last_key_value()
            .expect("nonzero indicial polynomial");
        if order == 0 {
            return Ok(Vec::new());
        }
        if self.terms.len() == 1 {
            // The only roots of a falling factorial are 1,...,order.
            if infinity {
                return Ok(Vec::new());
            }
            let last = i64::from(exponent(order)?) - self.shift;
            return Ok(((1 - self.shift).max(1)..=last).collect());
        }
        // A nonzero scalar coordinate contains every integer root of the
        // residue-field polynomial. Filter its candidates in the full field.
        let axis = leading.degree().expect("nonzero leading coefficient");
        let s = Rat::variable(leading.variable().clone());
        let mut projected = leading.coefficient(axis);
        for i in (0..order).rev() {
            budget.step()?;
            projected = projected.mul(&s.sub(&integer(i + 1))?)?;
            if let Some(c) = self.terms.get(&i) {
                projected = projected.add(&c.coefficient(axis))?;
            }
        }
        let mut orders = Vec::new();
        for (factor, _) in factors(projected.numerator(), leading.variable(), budget)? {
            let p = Poly::from_polynomial(factor.numerator(), leading.variable())?;
            if p.degree() != Some(1) {
                continue;
            }
            let Some(root) = p.coefficient(0).neg().div(&p.coefficient(1))?.as_rational() else {
                continue;
            };
            if !root.is_integer() {
                continue;
            }
            let e = root.to_integer();
            if (e <= 0.into()) != infinity {
                continue;
            }
            let e = e.to_i64().ok_or(Error::ExponentOverflow)?;
            let degree = if infinity {
                e.checked_neg().ok_or(Error::ExponentOverflow)?
            } else {
                e
            };
            let m = degree
                .checked_sub(self.shift)
                .ok_or(Error::ExponentOverflow)?;
            if m >= i64::from(!infinity) && self.evaluate(e, budget)?.is_zero() {
                orders.push(m);
            }
        }
        Ok(orders)
    }
}

fn leading_term(p: &Rat, x: &Symbol) -> Result<(u32, Rat)> {
    if p.denominator().variables().contains(x) {
        return Err(Error::VerificationFailed);
    }
    let (d, c) = split_variable::<u32>(p.numerator(), x)?
        .pop_last()
        .ok_or(Error::VerificationFailed)?;
    Ok((d, Rat::new(c, p.denominator().clone())?))
}

fn lift(poly: &Poly) -> Result<Rat> {
    let x = Rat::variable(poly.variable().clone());
    let mut value = Rat::zero();
    for (j, coefficient) in poly.coefficients().iter().enumerate() {
        symrs_core::check_cancelled()?;
        if !coefficient.is_zero() {
            value = value.add(&coefficient.mul(&x.pow(exponent(j)?)?)?)?;
        }
    }
    Ok(value)
}

fn exponent(n: impl TryInto<u32>) -> Result<u32> {
    n.try_into().map_err(|_| Error::ExponentOverflow)
}

fn factors(p: &Polynomial, x: &Symbol, budget: &mut Budget) -> Result<Vec<(Rat, u32)>> {
    budget.step()?;
    if !p.variables().contains(x) {
        return Ok(Vec::new());
    }
    if p.term_count() == 1 {
        let power = split_variable::<u32>(p, x)?
            .pop_last()
            .ok_or(Error::VerificationFailed)?
            .0;
        return Ok(vec![(Rat::variable(x.clone()), power)]);
    }
    let outcome = factor_multivariate_polynomial_with_limits(
        p,
        MultivariateFactorizationLimits::unbounded(),
    )?;
    let MultivariateFactorizationOutcome::Complete(result) = outcome else {
        return Err(Error::ResourceLimit("pole factorization"));
    };
    Ok(result
        .factors()
        .iter()
        .filter(|f| f.polynomial().variables().contains(x))
        .map(|f| {
            (
                Rat::from_polynomial(f.polynomial().clone()),
                f.multiplicity(),
            )
        })
        .collect())
}
