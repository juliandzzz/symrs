//! Bounded exact arithmetic decisions for conjunctions of signed atoms.

use std::collections::BTreeSet;

use symrs::math::RealAlgebraic;
use symrs::math::real_geometry::formula::{PolyConstraint, RealFormula, RelationOp};
use symrs::{Polynomial, Symbol};
use symrs_algebra::ideal::ideals::PolynomialIdeal;

use crate::nlsat::{self, NlsatConflict, TheoryResult};
use crate::polynomial::constant_sign;
use crate::virtual_sub::find_univariate_witness;

use super::{SmtBackend, SmtLimits, SmtUnknown};

#[derive(Clone, Copy)]
pub(super) struct Constraint<'a> {
    index: usize,
    polynomial: &'a Polynomial,
    relation: RelationOp,
}

impl<'a> Constraint<'a> {
    pub(super) fn new(index: usize, polynomial: &'a Polynomial, relation: RelationOp) -> Self {
        Self {
            index,
            polynomial,
            relation,
        }
    }
}

pub(super) enum TheoryDecision {
    Sat(Vec<(Symbol, RealAlgebraic)>),
    Conflict(Vec<usize>, Option<NlsatConflict>),
}

pub(super) struct Theory {
    remaining: usize,
    limits: SmtLimits,
}

impl Theory {
    pub(super) fn new(limits: SmtLimits) -> Self {
        Self {
            remaining: limits.max_theory_checks,
            limits,
        }
    }

    pub(super) fn check(
        &mut self,
        literals: Vec<Constraint<'_>>,
        backend: SmtBackend,
    ) -> Result<TheoryDecision, SmtUnknown> {
        if literals.is_empty() {
            return Ok(TheoryDecision::Sat(Vec::new()));
        }
        match backend {
            SmtBackend::Cad => match self.cad_check(&literals)? {
                Some(reals) => Ok(TheoryDecision::Sat(reals)),
                None => Ok(TheoryDecision::Conflict(self.minimize(literals), None)),
            },
            SmtBackend::Nlsat => {
                self.charge()?;
                let constraints = literals
                    .iter()
                    .map(|l| PolyConstraint::new(l.polynomial.clone(), l.relation))
                    .collect();
                match nlsat::solve(constraints, self.limits.nlsat)? {
                    TheoryResult::Sat(reals) => Ok(TheoryDecision::Sat(reals)),
                    TheoryResult::Unsat(indices, explanation) => {
                        let core = indices.into_iter().map(|i| literals[i].index).collect();
                        Ok(TheoryDecision::Conflict(core, Some(explanation)))
                    }
                }
            }
        }
    }

    fn charge(&mut self) -> Result<(), SmtUnknown> {
        self.remaining = self
            .remaining
            .checked_sub(1)
            .ok_or(SmtUnknown::TheoryChecks)?;
        Ok(())
    }

    fn cad_check(
        &mut self,
        literals: &[Constraint<'_>],
    ) -> Result<Option<Vec<(Symbol, RealAlgebraic)>>, SmtUnknown> {
        if literals.is_empty() {
            return Ok(Some(Vec::new()));
        }
        self.charge()?;
        let variables: BTreeSet<_> = literals
            .iter()
            .flat_map(|l| l.polynomial.variables().iter().cloned())
            .collect();
        if let Some(limits) = self.limits.virtual_substitution
            && variables.len() == 1
            && variables.len() <= self.limits.cad.max_variables()
        {
            let variable = variables.first().expect("one theory variable");
            let constraints: Vec<_> = literals
                .iter()
                .map(|l| PolyConstraint::new(l.polynomial.clone(), l.relation))
                .collect();
            // An unsupported fragment or exhausted precheck leaves CAD in charge.
            if let Ok(witness) = find_univariate_witness(&constraints, variable, limits) {
                return Ok(witness.map(|value| vec![(variable.clone(), value)]));
            }
        }
        if self.groebner_conflict(literals, &variables) {
            return Ok(None);
        }
        let matrix = RealFormula::and_all(
            literals
                .iter()
                .map(|l| RealFormula::atom(l.polynomial.clone(), l.relation)),
        );
        let existential = variables
            .into_iter()
            .rev()
            .fold(matrix.clone(), |body, var| RealFormula::exists(var, body));
        let decision = existential.decide_with_limits(self.limits.cad)?;
        if decision.is_false() {
            return Ok(None);
        }
        let sample = decision.evidence().ok_or(SmtUnknown::InvalidWitness)?;
        if !matrix.evaluate(sample, self.limits.cad)? {
            return Err(SmtUnknown::InvalidWitness);
        }
        Ok(Some(sample.to_vec()))
    }

    fn groebner_conflict(&self, literals: &[Constraint<'_>], variables: &BTreeSet<Symbol>) -> bool {
        let equations: Vec<_> = literals
            .iter()
            .filter(|l| l.relation == RelationOp::Eq)
            .map(|l| l.polynomial.clone())
            .collect();
        if equations.is_empty() {
            return false;
        }
        // Failure of the optional algebraic precheck is not a logical result.
        let Ok(ideal) = PolynomialIdeal::new_with_limits(
            equations,
            variables.iter().cloned(),
            self.limits.ideal,
        ) else {
            return false;
        };
        ideal.is_unit_ideal()
            || literals.iter().any(|l| {
                l.relation != RelationOp::Eq
                    && ideal.normal_form(l.polynomial).is_ok_and(|remainder| {
                        constant_sign(&remainder).is_some_and(|sign| !l.relation.holds(sign))
                    })
            })
    }

    fn minimize(&mut self, mut core: Vec<Constraint<'_>>) -> Vec<usize> {
        let mut index = 0;
        while index < core.len() && self.remaining > 0 {
            let mut subset = core.clone();
            subset.remove(index);
            if matches!(self.cad_check(&subset), Ok(None)) {
                core = subset;
            } else {
                index += 1;
            }
        }
        core.into_iter().map(|l| l.index).collect()
    }
}
