//! Bounded coefficient extraction and arithmetic in the parameter ring.

use std::cmp::Ordering;

use num_rational::BigRational;
use symrs::math::real_geometry::formula::{RealFormula, RelationOp};
use symrs::{Expr, Polynomial, Symbol};

use super::{Result, VsError, VsLimits, VsResource};

pub(super) struct Work {
    pub(super) limits: VsLimits,
    remaining: usize,
}

impl Work {
    pub(super) fn new(limits: VsLimits) -> Self {
        Self {
            limits,
            remaining: limits.max_steps,
        }
    }

    pub(super) fn charge(&mut self, amount: usize) -> Result<()> {
        self.remaining = self
            .remaining
            .checked_sub(amount)
            .ok_or(VsError::ResourceLimit {
                resource: VsResource::Steps,
                limit: self.limits.max_steps as u64,
            })?;
        Ok(())
    }

    pub(super) fn visit(&mut self, depth: usize) -> Result<()> {
        bound(
            depth as u64,
            VsResource::FormulaDepth,
            self.limits.max_formula_depth as u64,
        )?;
        self.charge(1)
    }

    pub(super) fn polynomial(&mut self, value: &Polynomial) -> Result<()> {
        bound(
            value.term_count() as u64,
            VsResource::Terms,
            self.limits.max_terms as u64,
        )?;
        self.charge(polynomial_cost(value))?;
        for (_, coefficient) in value {
            self.rational(coefficient)?;
        }
        Ok(())
    }

    pub(super) fn rational(&self, value: &BigRational) -> Result<()> {
        bound(
            value.numer().bits().max(value.denom().bits()),
            VsResource::CoefficientBits,
            self.limits.max_coefficient_bits,
        )
    }

    pub(super) fn add(&mut self, lhs: &Polynomial, rhs: &Polynomial) -> Result<Polynomial> {
        self.charge(polynomial_cost(lhs).saturating_add(polynomial_cost(rhs)))?;
        let result = lhs + rhs;
        self.polynomial(&result)?;
        Ok(result)
    }

    pub(super) fn sub(&mut self, lhs: &Polynomial, rhs: &Polynomial) -> Result<Polynomial> {
        self.charge(polynomial_cost(lhs).saturating_add(polynomial_cost(rhs)))?;
        let result = lhs - rhs;
        self.polynomial(&result)?;
        Ok(result)
    }

    pub(super) fn mul(&mut self, lhs: &Polynomial, rhs: &Polynomial) -> Result<Polynomial> {
        self.charge(polynomial_cost(lhs).saturating_mul(polynomial_cost(rhs)))?;
        let result = lhs.mul(rhs)?;
        self.polynomial(&result)?;
        Ok(result)
    }

    pub(super) fn scale(&mut self, value: &Polynomial, factor: i32) -> Result<Polynomial> {
        if factor == 1 {
            self.charge(polynomial_cost(value))?;
            return Ok(value.clone());
        }
        let factor = Polynomial::from_expr(&Expr::from(factor))?;
        self.mul(value, &factor)
    }

    pub(super) fn compare(&mut self, value: &Polynomial, op: RelationOp) -> Result<RealFormula> {
        self.charge(polynomial_cost(value))?;
        if let Some(sign) = constant_sign(value) {
            return Ok(truth(op.holds(sign)));
        }
        Ok(RealFormula::atom(value.clone(), op))
    }
}

pub(super) fn degree_and_column(
    polynomial: &Polynomial,
    variable: &Symbol,
) -> (u32, Option<usize>) {
    let column = polynomial.variables().binary_search(variable).ok();
    let degree = column
        .and_then(|i| polynomial.terms().map(|(powers, _)| powers[i]).max())
        .unwrap_or(0);
    (degree, column)
}

pub(super) fn coefficients(
    polynomial: &Polynomial,
    degree: u32,
    column: Option<usize>,
    work: &mut Work,
) -> Result<Vec<Polynomial>> {
    if degree == 0 {
        work.charge(polynomial_cost(polynomial))?;
        return Ok(vec![polynomial.clone()]);
    }
    let column = column.expect("positive degree requires a variable column");
    let mut groups = vec![Vec::new(); degree as usize + 1];
    work.charge(polynomial_cost(polynomial))?;
    for (powers, value) in polynomial {
        let factors = polynomial
            .variables()
            .iter()
            .zip(powers)
            .enumerate()
            .filter(|&(index, (_, &power))| index != column && power != 0)
            .map(|(_, (symbol, &power))| {
                Expr::pow(Expr::symbol(symbol.name()), power).expect("polynomial monomial powers")
            });
        groups[powers[column] as usize].push(Expr::mul(
            std::iter::once(Expr::from_normalized_rational(value.clone())).chain(factors),
        ));
    }
    groups
        .into_iter()
        .map(|terms| {
            let result = Polynomial::from_expr(&Expr::add(terms))?;
            work.polynomial(&result)?;
            Ok(result)
        })
        .collect()
}

pub(super) fn constant_sign(polynomial: &Polynomial) -> Option<Ordering> {
    use num_traits::Signed;
    if polynomial.is_zero() {
        return Some(Ordering::Equal);
    }
    let coefficient = nonzero_constant(polynomial)?;
    Some(if coefficient.is_positive() {
        Ordering::Greater
    } else {
        Ordering::Less
    })
}

pub(super) fn constant_value(polynomial: &Polynomial) -> BigRational {
    if polynomial.is_zero() {
        return BigRational::default();
    }
    nonzero_constant(polynomial)
        .expect("witness coefficients are rational constants")
        .clone()
}

fn nonzero_constant(polynomial: &Polynomial) -> Option<&BigRational> {
    if polynomial.term_count() == 1 {
        let (powers, value) = polynomial.terms().next().expect("one term");
        return powers.iter().all(|&power| power == 0).then_some(value);
    }
    None
}

pub(super) fn truth(value: bool) -> RealFormula {
    if value {
        RealFormula::True
    } else {
        RealFormula::False
    }
}

pub(super) fn polynomial_cost(polynomial: &Polynomial) -> usize {
    (polynomial.variables().len() + 1).saturating_mul(polynomial.term_count().max(1))
}

fn bound(value: u64, resource: VsResource, limit: u64) -> Result<()> {
    if value > limit {
        return Err(VsError::ResourceLimit { resource, limit });
    }
    Ok(())
}
