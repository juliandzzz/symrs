//! Verify closed log/radical relations in the dynamic exact-number tower.

use num_rational::BigRational;
use num_traits::{One, Signed};
use symrs_algebra::{AlgebraError, AlgebraResult, TowerContext, TowerLimits};

use super::argument;
use crate::{Expr, ExprError, ExprView};

pub(super) fn reduce(sum: Expr) -> Result<Expr, ExprError> {
    let ExprView::Add(terms) = sum.view() else {
        return Ok(sum);
    };
    let mut constants = Vec::new();
    for term in terms {
        if let Some(constant) = Constant::from_term(term) {
            constants.push(constant);
        }
    }
    if constants.len() < 2 {
        return Ok(sum);
    }
    match certified_zero(constants) {
        Ok(true) => {
            let rest = terms
                .iter()
                .filter(|term| Constant::from_term(term).is_none());
            Ok(Expr::add(rest.cloned()).with_conditions(sum.domain_conditions().iter().cloned()))
        }
        Err(AlgebraError::Cancelled(reason)) => Err(ExprError::Cancelled(reason)),
        Ok(false) | Err(_) => Ok(sum),
    }
}

struct Constant<'a> {
    coefficient: Option<&'a BigRational>,
    argument: &'a BigRational,
    logarithm: bool,
}

impl<'a> Constant<'a> {
    fn from_term(term: &'a Expr) -> Option<Self> {
        let (coefficient, atom) = match term.view() {
            ExprView::Mul([q, atom]) => (Some(q.as_rational()?), atom),
            _ => (None, term),
        };
        let (arg, logarithm) = if let Some(arg) = argument(atom, "log") {
            (arg.as_rational()?, true)
        } else if let Some(arg) = argument(atom, "sqrt") {
            (arg.as_rational()?, false)
        } else if let ExprView::RationalPow { base, exponent } = atom.view()
            && exponent.numer().is_one()
            && *exponent.denom() == 2.into()
        {
            (base.as_rational()?, false)
        } else {
            return None;
        };
        arg.is_positive().then_some(Self {
            coefficient,
            argument: arg,
            logarithm,
        })
    }
}

fn certified_zero(constants: Vec<Constant<'_>>) -> AlgebraResult<bool> {
    let mut tower = TowerContext::with_limits(TowerLimits::unbounded());
    let mut sum = tower.integer(0);
    for constant in constants {
        symrs_core::check_cancelled()?;
        let argument = tower.rational(constant.argument.clone());
        let mut term = if constant.logarithm {
            tower.log(&argument)?
        } else {
            tower.sqrt(&argument)?
        };
        if let Some(coefficient) = constant.coefficient {
            term = tower.mul(&term, &tower.rational(coefficient.clone()))?;
        }
        sum = tower.add(&sum, &term)?;
    }
    Ok(tower.is_zero(&sum)?.is_true())
}
