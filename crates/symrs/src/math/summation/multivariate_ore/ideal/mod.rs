//! Left division and Buchberger completion in the PBW operator basis.

use std::collections::{BTreeSet, VecDeque};

use crate::{Polynomial, RationalFunction, Symbol};

use super::{Budget, Error, OreAlgebra, OreLimits, OrePolynomial, Result};

/// `dividend = sum quotients[i] * divisors[i] + remainder`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct LeftDivision {
    quotients: Vec<OrePolynomial>,
    remainder: OrePolynomial,
}

impl LeftDivision {
    /// Left pseudo-division with unit multiplier: leading coefficients are
    /// invertible in the rational-function field.
    pub fn compute(
        algebra: &OreAlgebra,
        dividend: &OrePolynomial,
        divisors: &[OrePolynomial],
        limits: OreLimits,
    ) -> Result<Self> {
        algebra.validate(dividend)?;
        for divisor in divisors {
            algebra.validate(divisor)?;
        }
        let mut quotients = vec![OrePolynomial::default(); divisors.len()];
        let remainder = reduce(
            algebra,
            dividend.clone(),
            divisors,
            Some(&mut quotients),
            &mut Budget::new(limits),
        )?;
        Ok(Self {
            quotients,
            remainder,
        })
    }

    pub fn quotients(&self) -> &[OrePolynomial] {
        &self.quotients
    }

    pub const fn remainder(&self) -> &OrePolynomial {
        &self.remainder
    }
}

/// A completed Gröbner basis of a left ideal, tied to its algebra and order.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct LeftGroebnerBasis {
    algebra: OreAlgebra,
    basis: Vec<OrePolynomial>,
    leading: Vec<Vec<u32>>,
}

impl LeftGroebnerBasis {
    pub fn compute(
        algebra: &OreAlgebra,
        generators: &[OrePolynomial],
        limits: OreLimits,
    ) -> Result<Self> {
        let mut budget = Budget::new(limits);
        let mut basis = Vec::new();
        for generator in generators {
            algebra.validate(generator)?;
            let remainder = reduce(algebra, generator.clone(), &basis, None, &mut budget)?;
            append(algebra, &mut basis, &remainder, &budget)?;
        }
        for_each_pair(algebra, &mut basis, &mut budget)?;
        let leading = minimal_leading(algebra, &basis);
        Ok(Self {
            algebra: algebra.clone(),
            basis,
            leading,
        })
    }

    pub fn polynomials(&self) -> &[OrePolynomial] {
        &self.basis
    }

    pub fn normal_form(
        &self,
        polynomial: &OrePolynomial,
        limits: OreLimits,
    ) -> Result<OrePolynomial> {
        self.algebra.validate(polynomial)?;
        self.reduce(polynomial.clone(), &mut Budget::new(limits))
    }

    /// Dimension of the operator leading-monomial quotient after localizing
    /// coefficients (not the characteristic-variety dimension before localization).
    /// `None` denotes the zero module.
    pub fn dimension(&self, limits: OreLimits) -> Result<Option<usize>> {
        if self.is_unit() {
            return Ok(None);
        }
        let supports = self
            .leading
            .iter()
            .map(|m| support(m).collect())
            .collect::<Vec<_>>();
        let mut budget = Budget::new(limits);
        let n = self.algebra.operator_count();
        let codimension = hitting_number(&supports, n, &mut budget)?;
        Ok(Some(n - codimension))
    }

    /// Dimension over the coefficient field; `None` denotes infinite rank.
    pub fn rank(&self, limits: OreLimits) -> Result<Option<usize>> {
        Ok(self
            .standard_with_budget(&mut Budget::new(limits))?
            .map(|m| m.len()))
    }

    /// A finite standard-monomial basis; `None` denotes infinite rank.
    pub fn standard_monomials(&self, limits: OreLimits) -> Result<Option<Vec<Vec<u32>>>> {
        self.standard_with_budget(&mut Budget::new(limits))
    }

    pub(super) fn telescoping_setup<'a>(
        &'a self,
        selected: &[usize],
        denominators: impl IntoIterator<Item = &'a Polynomial>,
    ) -> Result<(usize, Vec<&'a Symbol>, Vec<usize>)> {
        for denominator in denominators {
            self.algebra.validate_denominator(denominator)?;
        }
        let (internal, external) = self.algebra.split_elimination(selected)?;
        Ok((self.algebra.operator_count(), internal, external))
    }

    pub(super) fn over_rationals(&self) -> bool {
        self.basis
            .iter()
            .all(|p| p.terms().all(|(_, c)| c.as_rational_function().is_some()))
    }

    pub(super) fn action(&self, index: usize) -> &super::OreAction {
        self.algebra.action(index)
    }

    pub(super) fn act(
        &self,
        index: usize,
        value: &OrePolynomial,
        budget: &mut Budget,
    ) -> Result<OrePolynomial> {
        let op = self.algebra.generator(index)?;
        self.reduce(self.algebra.product(&op, value, budget)?, budget)
    }

    pub(super) fn delta_normal_form(
        &self,
        i: usize,
        q: &OrePolynomial,
        budget: &mut Budget,
    ) -> Result<OrePolynomial> {
        let delta = self.algebra.delta(i)?;
        let action = self.algebra.product(&delta, q, budget)?;
        self.reduce(action, budget)
    }

    pub(super) fn verify_telescoper(
        &self,
        operator: &OrePolynomial,
        delta_parts: &[(usize, OrePolynomial)],
        limits: OreLimits,
    ) -> Result<bool> {
        let selected = delta_parts.iter().map(|(i, _)| *i).collect::<Vec<_>>();
        if !self.algebra.validate_telescoper(operator, &selected)? {
            return Ok(false);
        }
        let mut budget = Budget::new(limits);
        let mut residual = operator.clone();
        for (i, q) in delta_parts {
            self.algebra.validate(q)?;
            let delta = self.algebra.delta(*i)?;
            residual = residual.sub(&self.algebra.product(&delta, q, &mut budget)?)?;
            budget.terms(residual.terms().len())?;
        }
        Ok(self.reduce(residual, &mut budget)?.is_zero())
    }

    pub(super) fn reduce(
        &self,
        polynomial: OrePolynomial,
        budget: &mut Budget,
    ) -> Result<OrePolynomial> {
        reduce(&self.algebra, polynomial, &self.basis, None, budget)
    }

    pub(super) fn standard_with_budget(
        &self,
        budget: &mut Budget,
    ) -> Result<Option<Vec<Vec<u32>>>> {
        if self.is_unit() {
            return Ok(Some(Vec::new()));
        }
        let pure: BTreeSet<_> = self
            .leading
            .iter()
            .filter_map(|m| {
                let mut nonzero = support(m);
                let index = nonzero.next()?;
                nonzero.next().is_none().then_some(index)
            })
            .collect();
        if pure.len() != self.algebra.operator_count() {
            return Ok(None);
        }
        let zero = self.algebra.zero_exponent();
        let mut seen = BTreeSet::from([zero.clone()]);
        let mut queue = VecDeque::from([zero]);
        while let Some(exponent) = queue.pop_front() {
            budget.step()?;
            budget.terms(seen.len())?;
            for index in 0..exponent.len() {
                budget.step()?;
                let mut next = exponent.clone();
                next[index] = next[index].checked_add(1).ok_or(Error::ExponentOverflow)?;
                if !self.leading.iter().any(|m| divides(m, &next)) && seen.insert(next.clone()) {
                    budget.terms(seen.len())?;
                    queue.push_back(next);
                }
            }
        }
        Ok(Some(seen.into_iter().collect()))
    }

    fn is_unit(&self) -> bool {
        self.leading
            .first()
            .is_some_and(|m| support(m).next().is_none())
    }
}

fn for_each_pair(
    algebra: &OreAlgebra,
    basis: &mut Vec<OrePolynomial>,
    budget: &mut Budget,
) -> Result<()> {
    let mut right = 1;
    while right < basis.len() {
        for left in 0..right {
            budget.step()?;
            let pair = s_polynomial(algebra, &basis[left], &basis[right], budget)?;
            let remainder = reduce(algebra, pair, basis, None, budget)?;
            append(algebra, basis, &remainder, budget)?;
        }
        right += 1;
    }
    Ok(())
}

fn s_polynomial(
    algebra: &OreAlgebra,
    a: &OrePolynomial,
    b: &OrePolynomial,
    budget: &mut Budget,
) -> Result<OrePolynomial> {
    let (lead_a, _) = algebra.leading(a).expect("basis elements are nonzero");
    let (lead_b, _) = algebra.leading(b).expect("basis elements are nonzero");
    let lcm = lead_a
        .iter()
        .zip(lead_b)
        .map(|(&x, &y)| x.max(y))
        .collect::<Vec<_>>();
    let left = algebra.left_monomial(
        &difference(&lcm, lead_a),
        &RationalFunction::one().into(),
        a,
        budget,
    )?;
    let right = algebra.left_monomial(
        &difference(&lcm, lead_b),
        &RationalFunction::one().into(),
        b,
        budget,
    )?;
    // The generators are monic, and every sigma sends 1 to 1.
    left.sub(&right)
}

fn append(
    algebra: &OreAlgebra,
    basis: &mut Vec<OrePolynomial>,
    remainder: &OrePolynomial,
    budget: &Budget,
) -> Result<()> {
    if let Some((_, coefficient)) = algebra.leading(remainder) {
        if basis.len() == budget.limits.basis {
            return Err(Error::ResourceLimit("basis size"));
        }
        basis.push(remainder.scale(coefficient.reciprocal()?)?);
    }
    Ok(())
}

fn reduce(
    algebra: &OreAlgebra,
    mut current: OrePolynomial,
    divisors: &[OrePolynomial],
    mut quotients: Option<&mut [OrePolynomial]>,
    budget: &mut Budget,
) -> Result<OrePolynomial> {
    budget.terms(current.terms().len())?;
    for divisor in divisors {
        budget.terms(divisor.terms().len())?;
    }
    let leads = divisors
        .iter()
        .map(|d| algebra.leading(d).map(|(m, _)| m))
        .collect::<Vec<_>>();
    let mut remainder = OrePolynomial::default();
    while let Some((target, coefficient)) = algebra.leading(&current) {
        budget.step()?;
        let reducer = leads
            .iter()
            .enumerate()
            .find_map(|(i, m)| m.filter(|m| divides(m, target)).map(|m| (i, m)));
        if let Some((i, m)) = reducer {
            let diff = difference(target, m);
            let multiple = algebra.left_monomial(
                &diff,
                &RationalFunction::one().into(),
                &divisors[i],
                budget,
            )?;
            let (_, leading_coefficient) =
                algebra.leading(&multiple).expect("Ore action is injective");
            let scalar = coefficient.div(leading_coefficient)?;
            current = current.sub(&multiple.scale(&scalar)?)?;
            if let Some(q) = quotients.as_deref_mut() {
                q[i].insert(diff, scalar)?;
                budget.terms(q[i].terms().len())?;
            }
        } else {
            let target = target.to_vec();
            remainder.insert(target.clone(), coefficient.clone())?;
            current.remove(&target);
        }
        budget.terms(
            current
                .terms()
                .len()
                .saturating_add(remainder.terms().len()),
        )?;
    }
    Ok(remainder)
}

fn minimal_leading(algebra: &OreAlgebra, basis: &[OrePolynomial]) -> Vec<Vec<u32>> {
    let leads: BTreeSet<_> = basis
        .iter()
        .filter_map(|g| algebra.leading(g).map(|(m, _)| m))
        .collect();
    leads
        .iter()
        .copied()
        .filter(|a| !leads.iter().any(|&b| b != *a && divides(b, a)))
        .map(<[u32]>::to_vec)
        .collect()
}

fn hitting_number(supports: &[Vec<usize>], bound: usize, budget: &mut Budget) -> Result<usize> {
    budget.step()?;
    let Some(smallest) = supports.iter().min_by_key(|s| s.len()) else {
        return Ok(0);
    };
    let mut best = bound;
    for index in smallest {
        if best <= 1 {
            break;
        }
        let remaining = supports
            .iter()
            .filter(|s| !s.contains(index))
            .cloned()
            .collect::<Vec<_>>();
        best = best.min(1 + hitting_number(&remaining, best - 1, budget)?);
    }
    Ok(best)
}

fn support(m: &[u32]) -> impl Iterator<Item = usize> + '_ {
    m.iter()
        .enumerate()
        .filter_map(|(i, &e)| (e != 0).then_some(i))
}

fn divides(a: &[u32], b: &[u32]) -> bool {
    a.iter().zip(b).all(|(x, y)| x <= y)
}

fn difference(a: &[u32], b: &[u32]) -> Vec<u32> {
    a.iter().zip(b).map(|(x, y)| x - y).collect()
}
