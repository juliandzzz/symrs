//! Bounded disjunctive normal form for quantifier-free matrices.

use symrs_algebra::polynomial::Polynomial;

use super::AcfFormula;
use crate::{Budget, LogicError};

#[derive(Clone, Copy)]
pub(super) struct Literal<'a> {
    pub(super) polynomial: &'a Polynomial,
    pub(super) nonzero: bool,
}

pub(super) fn clauses<'a>(
    formula: &'a AcfFormula,
    negated: bool,
    budget: &mut Budget,
) -> Result<Vec<Vec<Literal<'a>>>, LogicError> {
    Ok(Dnf::convert(formula, negated, 1, budget)?.clauses)
}

struct Dnf<'a> {
    clauses: Vec<Vec<Literal<'a>>>,
    atoms: usize,
}

impl<'a> Dnf<'a> {
    fn convert(
        formula: &'a AcfFormula,
        negated: bool,
        depth: usize,
        budget: &mut Budget,
    ) -> Result<Self, LogicError> {
        use AcfFormula::*;
        budget.depth(depth)?;
        budget.tick()?;
        match formula {
            True | False => Ok(Self::truth(matches!(formula, True) != negated)),
            Eq(polynomial) | Ne(polynomial) => {
                budget.nodes(2)?;
                Ok(Self {
                    clauses: vec![vec![Literal {
                        polynomial,
                        nonzero: matches!(formula, Ne(_)) != negated,
                    }]],
                    atoms: 1,
                })
            }
            Not(body) => Self::convert(body, !negated, depth + 1, budget),
            And(children) | Or(children) => {
                let disjunction = matches!(formula, Or(_)) != negated;
                let mut result = Self::truth(!disjunction);
                for child in children {
                    if result.truth_value() == Some(disjunction) {
                        break;
                    }
                    let child = Self::convert(child, negated, depth + 1, budget)?;
                    result = result.combine(child, disjunction, budget)?;
                }
                Ok(result)
            }
            _ => unreachable!("reduced ACF formulas have no quantifiers or implication"),
        }
    }

    fn combine(
        self,
        mut right: Self,
        disjunction: bool,
        budget: &mut Budget,
    ) -> Result<Self, LogicError> {
        if let Some(value) = self.truth_value() {
            return Ok(if value == disjunction { self } else { right });
        }
        if let Some(value) = right.truth_value() {
            return Ok(if value == disjunction { right } else { self });
        }

        let left_count = self.clauses.len();
        let right_count = right.clauses.len();
        if disjunction {
            let atoms = self.atoms.saturating_add(right.atoms);
            budget.nodes(left_count.saturating_add(right_count).saturating_add(atoms))?;
            budget.charge(left_count.saturating_add(right_count))?;
            let mut clauses = self.clauses;
            clauses.append(&mut right.clauses);
            Ok(Self { clauses, atoms })
        } else {
            let count = left_count.saturating_mul(right_count);
            let atoms = self
                .atoms
                .saturating_mul(right_count)
                .saturating_add(right.atoms.saturating_mul(left_count));
            let size = count.saturating_add(atoms);
            budget.nodes(size)?;
            budget.charge(size)?;
            let mut clauses = Vec::new();
            for left in &self.clauses {
                for right in &right.clauses {
                    clauses.push(left.iter().chain(right).copied().collect());
                }
            }
            Ok(Self { clauses, atoms })
        }
    }

    fn truth(value: bool) -> Self {
        Self {
            clauses: if value { vec![Vec::new()] } else { Vec::new() },
            atoms: 0,
        }
    }

    fn truth_value(&self) -> Option<bool> {
        (self.atoms == 0).then_some(!self.clauses.is_empty())
    }
}
