//! Triangular rational charts of positive steady states with one conserved total.

use std::collections::{BTreeSet, HashMap, HashSet};

use num_traits::Signed;
use symrs::real_geometry::CadLimits;
use symrs::real_geometry::formula::{RealFormula, RelationOp};
use symrs::real_geometry::qe::RealDecision;
use symrs::{Polynomial, RationalFunction, Symbol};
use symrs_algebra::Monomial;
use symrs_algebra::rational_function::polynomial_gcd;
use symrs_core::check_cancelled;

use crate::{Result, exists};

use super::SteadyStateSystem;

mod block;

impl SteadyStateSystem {
    /// A chart is valid only if every eliminated equation determines its
    /// coordinate uniquely on the positive locus, including exceptional fibers.
    pub(super) fn parameterize_steady_states(&self) -> Result<Option<CurveParameterization>> {
        let mut state = Elimination {
            remaining: self.concentrations.iter().cloned().collect(),
            equations: self.odes.clone(),
            solved: Vec::new(),
        };
        state.eliminate_linear_block()?;
        while state.remaining.len() > 1 {
            check_cancelled()?;
            let Some((index, variable, value)) = state.affine_pivot()? else {
                return Ok(None);
            };
            state.equations.swap_remove(index);
            let replacement = HashMap::from([(variable.clone(), value.clone())]);
            for equation in &mut state.equations {
                if equation.variables().binary_search(&variable).is_ok() {
                    let source = RationalFunction::from_polynomial(std::mem::replace(
                        equation,
                        Polynomial::zero(),
                    ));
                    *equation = source.substitute(&replacement)?.numerator().clone();
                }
            }
            state.equations.retain(|p| !p.is_zero());
            state.remaining.remove(&variable);
            state.solved.push((variable, value));
        }
        state.finish()
    }

    pub(super) fn decide_multistationarity_on_curve(
        &self,
        curve: &CurveParameterization,
        limits: CadLimits,
    ) -> Result<RealDecision> {
        let mut total = RationalFunction::zero();
        for (symbol, coefficient) in self.laws[0].terms() {
            check_cancelled()?;
            total = total.add(
                &RationalFunction::from_rational(coefficient.clone()).mul(&curve.values[symbol])?,
            )?;
        }
        // A nonconstant linear-fractional total is injective wherever defined.
        if total.as_rational().is_none()
            && crate::linear::is_affine(total.numerator())
            && crate::linear::is_affine(total.denominator())
        {
            return Ok(RealFormula::False.decide_with_limits(limits)?);
        }
        let mut used: BTreeSet<_> = self.concentrations.iter().cloned().collect();
        let first = fresh_symbol(&mut used, "_crnt_t1");
        let second = fresh_symbol(&mut used, "_crnt_t2");
        let mut clauses = Vec::new();
        let mut seen = HashSet::new();
        let mut require = |polynomial: Polynomial, relation| {
            if seen.insert((polynomial.clone(), relation)) {
                for coordinate in [&first, &second] {
                    clauses.push(RealFormula::atom(at(&polynomial, coordinate), relation));
                }
            }
        };
        for symbol in &self.concentrations {
            check_cancelled()?;
            let value = &curve.values[symbol];
            // Positive product also enforces a nonzero denominator.
            require(value.numerator().mul(value.denominator())?, RelationOp::Gt);
        }
        for guard in &curve.guards {
            require(guard.clone(), RelationOp::Ne);
        }
        require(total.denominator().clone(), RelationOp::Ne);
        let left = at(total.numerator(), &first).mul(&at(total.denominator(), &second))?;
        let right = at(total.numerator(), &second).mul(&at(total.denominator(), &first))?;
        clauses.push(RealFormula::eq_zero(left - right));
        clauses.push(RealFormula::ne(
            RationalFunction::variable(first).numerator(),
            RationalFunction::variable(second).numerator(),
        ));
        Ok(exists(RealFormula::and_all(clauses)).decide_with_limits(limits)?)
    }
}

pub(super) struct CurveParameterization {
    values: HashMap<Symbol, RationalFunction>,
    guards: Vec<Polynomial>,
}

struct Elimination {
    remaining: BTreeSet<Symbol>,
    equations: Vec<Polynomial>,
    solved: Vec<(Symbol, RationalFunction)>,
}

impl Elimination {
    fn affine_pivot(&self) -> Result<Option<(usize, Symbol, RationalFunction)>> {
        let mut best = None;
        let mut cost = None;
        for (index, equation) in self.equations.iter().enumerate() {
            for (slot, variable) in equation.variables().iter().enumerate() {
                check_cancelled()?;
                let Some((a, b)) = affine_coefficients(equation, slot) else {
                    continue;
                };
                let score = (a.variables().len(), a.term_count(), b.term_count());
                if cost.is_some_and(|previous| previous <= score) || !regular_pivot(&a, &b)? {
                    continue;
                }
                cost = Some(score);
                best = Some((index, variable.clone(), RationalFunction::new(-b, a)?));
            }
        }
        Ok(best)
    }

    fn finish(mut self) -> Result<Option<CurveParameterization>> {
        if !self.equations.is_empty() {
            return Ok(None);
        }
        let Some(parameter) = self.remaining.pop_first() else {
            return Ok(None);
        };
        let mut values =
            HashMap::from([(parameter.clone(), RationalFunction::variable(parameter))]);
        let mut guards = Vec::new();
        // Reverse triangular substitution resolves each dependency exactly once.
        for (symbol, value) in self.solved.into_iter().rev() {
            check_cancelled()?;
            if !value.denominator().variables().is_empty() {
                // A later substitution may cancel a pole of an earlier pivot.
                let guard = RationalFunction::from_polynomial(value.denominator().clone())
                    .substitute(&values)?;
                if guard.is_zero() {
                    return Ok(None);
                }
                guards.push(guard.numerator().clone());
            }
            let resolved = value.substitute(&values)?;
            values.insert(symbol, resolved);
        }
        Ok(Some(CurveParameterization { values, guards }))
    }
}

fn affine_coefficients(equation: &Polynomial, slot: usize) -> Option<(Polynomial, Polynomial)> {
    let mut variables = equation.variables().to_vec();
    variables.remove(slot);
    let mut a = Polynomial {
        variables,
        terms: Default::default(),
    };
    let mut b = a.clone();
    for (powers, coefficient) in equation {
        let target = match powers[slot] {
            0 => &mut b,
            1 => &mut a,
            _ => return None,
        };
        let mut rest = powers.to_vec();
        rest.remove(slot);
        target
            .terms
            .insert(Monomial(rest.into_boxed_slice()), coefficient.clone());
    }
    (!a.is_zero()).then_some((a, b))
}

// For a*x+b=0 we must exclude a=b=0 on the positive orthant. Coprimality
// alone suffices only for univariate coefficients, not several variables.
fn regular_pivot(a: &Polynomial, b: &Polynomial) -> Result<bool> {
    let definite = |p: &Polynomial| {
        !p.is_zero()
            && (p.terms().all(|(_, c)| c.is_positive()) || p.terms().all(|(_, c)| c.is_negative()))
    };
    if definite(a) || definite(b) {
        return Ok(true);
    }
    Ok(a.variables().len() == 1 && polynomial_gcd(a, b)?.variables().is_empty())
}

fn at(polynomial: &Polynomial, coordinate: &Symbol) -> Polynomial {
    let mut instance = polynomial.clone();
    if let [parameter] = instance.variables.as_mut_slice() {
        *parameter = coordinate.clone();
    }
    instance
}

fn fresh_symbol(used: &mut BTreeSet<Symbol>, base: &str) -> Symbol {
    let mut name = base.to_owned();
    while !used.insert(Symbol::new(&name)) {
        name.push('_');
    }
    Symbol::new(name)
}

#[cfg(test)]
mod tests;
