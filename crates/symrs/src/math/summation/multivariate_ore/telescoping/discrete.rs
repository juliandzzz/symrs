//! Rank-one additive shifts. A common denominator turns each external
//! translate into a polynomial shell; only residual shells enter the span.

use num_traits::{ToPrimitive, Zero};
use std::collections::BTreeMap;
use symrs_algebra::parametric::sparse::split_variable;

use super::{Budget, Error, OrePolynomial, ReductionSearch, Result, Space, Telescoper, integer};
use crate::math::summation::gosper::shift_rational_function;
use crate::{Polynomial, RationalFunction as Rat, Symbol};

impl ReductionSearch<'_> {
    /// Geometric and separable terms have a constant-size certificate. Even
    /// large external degrees need neither a polynomial search nor a matrix.
    pub(super) fn short_shift(
        &self,
        denominator: Option<&Polynomial>,
        budget: &mut Budget,
    ) -> Result<Option<Telescoper>> {
        let k = self.ideal.action(self.internal).variable();
        let ratio = self.ratio(self.internal, budget)?;
        if constant_in(&ratio, k) {
            let flux = if ratio.is_one() {
                Rat::variable(k.clone())
            } else {
                ratio.sub(&Rat::one())?.reciprocal()?
            };
            let d = denominator.map_or_else(Rat::one, |d| Rat::from_polynomial(d.clone()));
            if degree(&flux.mul(&d)?, k)? <= self.limits.numerator_degree {
                return self
                    .verified(self.scalar(Rat::one()), self.scalar(flux))
                    .map(Some);
            }
        }
        if self.limits.order == 0 {
            return Ok(None);
        }
        for &index in self.external {
            let value = self.ratio(index, budget)?;
            let mut m = self.standard[0].clone();
            m[index] = 1;
            let shift = OrePolynomial::monomial(m, Rat::one());
            if constant_in(&value, k) {
                return self
                    .verified(shift.sub(&self.scalar(value))?, OrePolynomial::default())
                    .map(Some);
            }
            // Linear and quadratic ratios (including binomial squares) often
            // leave just one constant. Two divisions then replace elimination.
            let d = match denominator {
                Some(d) => Rat::from_polynomial(d.clone()),
                None if self.limits.denominator_trials > 0 => {
                    Rat::from_polynomial(value.denominator().clone())
                }
                None => Rat::one(),
            };
            if degree(&d, k)? > 2
                || degree(&ratio, k)? > 2
                || degree(&value, k)? > 2
                || degree(&Rat::from_polynomial(ratio.denominator().clone()), k)? > 2
            {
                continue;
            }
            let target = value.mul(&d)?;
            if target.denominator().variables().contains(k) || degree(&target, k)? > 2 {
                continue;
            }
            let kernel = ShiftKernel::new(&ratio, &d, k)?;
            if let Some((weight, flux)) = kernel.first_order(target, budget)?
                && degree(&flux.mul(&d)?, k)? <= self.limits.numerator_degree
            {
                return self
                    .verified(shift.sub(&self.scalar(weight))?, self.scalar(flux))
                    .map(Some);
            }
        }
        Ok(None)
    }

    pub(super) fn discrete(&self, budget: &mut Budget) -> Result<Option<Telescoper>> {
        let k = self.ideal.action(self.internal).variable();
        let ratio = self.ratio(self.internal, budget)?;
        let mut d = Rat::one();
        let mut orbit = Vec::new();
        let mut term = self.scalar(Rat::one());
        for order in 0..=self.limits.order {
            budget.step()?;
            let current = scalar_value(&term)?;
            let missing = current.mul(&d)?;
            d = d.mul(&Rat::from_polynomial(missing.denominator().clone()))?;
            orbit.push(current);
            let kernel = ShiftKernel::new(&ratio, &d, k)?;
            if let Some((weights, flux)) =
                kernel.relation(&orbit, self.limits.matrix_entries, budget)?
            {
                let mut operator = OrePolynomial::default();
                for (j, weight) in weights {
                    let mut m = self.standard[0].clone();
                    if let Some(&index) = self.external.first() {
                        m[index] = j;
                    }
                    operator.insert(m, weight.into())?;
                }
                return self.verified(operator, self.scalar(flux)).map(Some);
            }
            let Some(&index) = self.external.first() else {
                break;
            };
            if order != self.limits.order {
                term = self.ideal.act(index, &term, budget)?;
            }
        }
        Ok(None)
    }

    fn scalar(&self, value: Rat) -> OrePolynomial {
        OrePolynomial::monomial(self.standard[0].clone(), value)
    }

    fn ratio(&self, index: usize, budget: &mut Budget) -> Result<Rat> {
        scalar_value(&self.ideal.act(index, &self.scalar(Rat::one()), budget)?)
    }
}

fn scalar_value(term: &OrePolynomial) -> Result<Rat> {
    match term.terms().next() {
        Some((_, c)) => c.as_rational_function().cloned().ok_or(Error::InvalidRing),
        None => Ok(Rat::zero()),
    }
}

fn constant_in(f: &Rat, k: &Symbol) -> bool {
    !f.numerator().variables().contains(k) && !f.denominator().variables().contains(k)
}

fn degree(f: &Rat, k: &Symbol) -> Result<u32> {
    Ok(split_variable::<u32>(f.numerator(), k)?
        .last_key_value()
        .map_or(0, |(&m, _)| m))
}

struct ShiftKernel<'a> {
    k: &'a Symbol,
    denominator: &'a Rat,
    a: Rat,
    b: Rat,
    shift: i64,
    resonance: Option<u32>,
}

impl<'a> ShiftKernel<'a> {
    // If K D/σ(D) = A/σ(B), then D Δ_K(B P/D) = A σ(P) − B P.
    fn new(ratio: &Rat, denominator: &'a Rat, k: &'a Symbol) -> Result<Self> {
        let effective =
            ratio
                .mul(denominator)?
                .div(&shift_rational_function(denominator, k, 1)?)?;
        let a = Rat::from_polynomial(effective.numerator().clone());
        let b = shift_rational_function(
            &Rat::from_polynomial(effective.denominator().clone()),
            k,
            -1,
        )?;
        let n = degree(&a, k)?.max(degree(&b, k)?);
        let difference = split_variable::<u32>(a.sub(&b)?.numerator(), k)?;
        let (shift, resonance) = if difference.contains_key(&n) {
            (i64::from(n), None)
        } else {
            let leading = split_variable::<u32>(a.numerator(), k)?
                .remove(&n)
                .ok_or(Error::VerificationFailed)?;
            let root = match n.checked_sub(1).and_then(|i| difference.get(&i)) {
                Some(c) => Rat::new(c.clone(), leading)?.neg().as_rational(),
                None => Some(num_rational::BigRational::zero()),
            };
            let resonance =
                match root.filter(|r| r.is_integer() && r >= &num_rational::BigRational::zero()) {
                    Some(r) => Some(r.to_integer().to_u32().ok_or(Error::ExponentOverflow)?),
                    None => None,
                };
            (i64::from(n) - 1, resonance)
        };
        Ok(Self {
            k,
            denominator,
            a,
            b,
            shift,
            resonance,
        })
    }

    fn first_order(&self, target: Rat, budget: &mut Budget) -> Result<Option<(Rat, Rat)>> {
        if self.shift != 1 || self.resonance.is_some() {
            return Ok(None);
        }
        let (constant, p) = self.weak(self.denominator.clone(), budget)?;
        let Some(c) = constant.get(&0) else {
            return Ok(None);
        };
        let (residual, q) = self.weak(target, budget)?;
        let weight = residual.get(&0).cloned().unwrap_or_default().div(c)?;
        let flux = self
            .b
            .mul(&q.sub(&p.mul(&weight)?)?)?
            .div(self.denominator)?;
        Ok(Some((weight, flux)))
    }

    fn relation(
        &self,
        orbit: &[Rat],
        entries: usize,
        budget: &mut Budget,
    ) -> Result<Option<(BTreeMap<u32, Rat>, Rat)>> {
        let mut span = Space::new(entries);
        let mut sources = Vec::new();
        if let Some(m) = self.resonance {
            let (power, image) = self.image(m)?;
            let (row, removed) = self.weak(image, budget)?;
            if span.insert(row)?.is_none() {
                sources.push((None, removed.sub(&power)?));
            }
        }
        for (j, value) in orbit.iter().enumerate() {
            budget.step()?;
            let index = u32::try_from(j).map_err(|_| Error::ExponentOverflow)?;
            let (row, mut primitive) = self.weak(value.mul(self.denominator)?, budget)?;
            if let Some(relation) = span.insert(row)? {
                let mut weights = BTreeMap::from([(index, Rat::one())]);
                for (i, c) in relation {
                    let (order, previous) = &sources[i];
                    if let Some(order) = order {
                        weights.insert(*order, c.neg());
                    }
                    primitive = primitive.sub(&c.mul(previous)?)?;
                }
                let flux = self.b.mul(&primitive)?.div(self.denominator)?;
                return Ok(Some((weights, flux)));
            }
            sources.push((Some(index), primitive));
        }
        Ok(None)
    }

    fn image(&self, m: u32) -> Result<(Rat, Rat)> {
        let k = Rat::variable(self.k.clone());
        let power = k.pow(m)?;
        let shifted = k.add(&integer(1))?.pow(m)?;
        let image = self.a.mul(&shifted)?.sub(&self.b.mul(&power)?)?;
        Ok((power, image))
    }

    fn weak(&self, mut input: Rat, budget: &mut Budget) -> Result<(BTreeMap<u32, Rat>, Rat)> {
        let mut primitive = Rat::zero();
        let mut row = BTreeMap::new();
        while !input.is_zero() {
            budget.step()?;
            let mut terms = split_variable::<u32>(input.numerator(), self.k)?;
            let (n, c) = terms.pop_last().ok_or(Error::VerificationFailed)?;
            let m = i64::from(n) - self.shift;
            let leading = Rat::new(c, input.denominator().clone())?;
            if m < 0 || self.resonance.is_some_and(|r| i64::from(r) == m) {
                input = input.sub(&leading.mul(&Rat::variable(self.k.clone()).pow(n)?)?)?;
                row.insert(n, leading);
                continue;
            }
            let (power, image) =
                self.image(u32::try_from(m).map_err(|_| Error::ExponentOverflow)?)?;
            let lc = split_variable::<u32>(image.numerator(), self.k)?
                .remove(&n)
                .ok_or(Error::VerificationFailed)?;
            let weight = leading.div(&Rat::new(lc, image.denominator().clone())?)?;
            input = input.sub(&image.mul(&weight)?)?;
            primitive = primitive.add(&power.mul(&weight)?)?;
            budget.terms(input.numerator().term_count())?;
        }
        Ok((row, primitive))
    }
}
