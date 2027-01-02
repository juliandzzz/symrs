//! Fair bounded saturation and resolution refutation traces.
use super::{
    FolClause, FolError, FolFormula, clausal_form, inference::Inference, refutation_target,
};
use crate::LogicLimits;
use std::collections::BTreeSet;

#[derive(Clone, Copy, Debug)]
pub struct ResolutionLimits {
    max_clauses: usize,
    max_cnf_work: usize,
    max_inferences: usize,
    unification: LogicLimits,
}
impl Default for ResolutionLimits {
    fn default() -> Self {
        Self::unbounded()
    }
}

impl ResolutionLimits {
    #[must_use]
    pub const fn unbounded() -> Self {
        Self {
            max_clauses: usize::MAX,
            max_cnf_work: usize::MAX,
            max_inferences: usize::MAX,
            unification: LogicLimits::unbounded(),
        }
    }

    #[must_use]
    pub const fn with_max_clauses(mut self, max: usize) -> Self {
        self.max_clauses = max;
        self
    }
    #[must_use]
    pub const fn with_max_cnf_work(mut self, max: usize) -> Self {
        self.max_cnf_work = max;
        self
    }
    #[must_use]
    pub const fn with_max_inferences(mut self, max: usize) -> Self {
        self.max_inferences = max;
        self
    }
    #[must_use]
    pub const fn with_unification(mut self, limits: LogicLimits) -> Self {
        self.unification = limits;
        self
    }
}
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ResolutionRule {
    Input,
    Resolve(usize, usize),
    Factor(usize),
    EqualityResolution(usize),
    Paramodulate(usize, usize),
}
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ResolutionStep {
    pub rule: ResolutionRule,
    pub clause: FolClause,
}
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum ResolutionProof {
    Refuted(Vec<ResolutionStep>),
    Saturated(Vec<ResolutionStep>),
}

/// Searches for an empty clause in `premises ∧ ¬goal`; open formulas are universally closed.
/// `Saturated` is not a countermodel certificate, in particular for incomplete equality search.
pub fn prove_by_resolution(
    premises: &[FolFormula],
    goal: &FolFormula,
    limits: ResolutionLimits,
) -> Result<ResolutionProof, FolError> {
    let mut trace = Trace {
        steps: Vec::new(),
        seen: BTreeSet::new(),
        max: limits.max_clauses,
    };
    let inputs = clausal_form(&refutation_target(premises, goal), limits.max_cnf_work)?;
    if trace.extend(ResolutionRule::Input, inputs)? {
        return Ok(ResolutionProof::Refuted(trace.steps));
    }
    let mut inference = Inference::new(limits.unification, limits.max_inferences);
    let mut i = 0;
    while let Some(step) = trace.steps.get(i) {
        let current = step.clause.clone();
        if trace.extend(ResolutionRule::Factor(i), inference.factor(&current)?)?
            || trace.extend(
                ResolutionRule::EqualityResolution(i),
                inference.equality_resolution(&current)?,
            )?
        {
            return Ok(ResolutionProof::Refuted(trace.steps));
        }
        for j in 0..=i {
            let prior = &trace.steps[j].clause;
            let result = inference.resolve(&current, prior)?;
            if trace.extend(ResolutionRule::Resolve(i, j), result)? {
                return Ok(ResolutionProof::Refuted(trace.steps));
            }
            let result = inference.paramodulate(&current, &trace.steps[j].clause)?;
            if trace.extend(ResolutionRule::Paramodulate(i, j), result)? {
                return Ok(ResolutionProof::Refuted(trace.steps));
            }
            if i != j {
                let result = inference.paramodulate(&trace.steps[j].clause, &current)?;
                if trace.extend(ResolutionRule::Paramodulate(j, i), result)? {
                    return Ok(ResolutionProof::Refuted(trace.steps));
                }
            }
        }
        i += 1;
    }
    Ok(ResolutionProof::Saturated(trace.steps))
}
struct Trace {
    steps: Vec<ResolutionStep>,
    seen: BTreeSet<FolClause>,
    max: usize,
}
impl Trace {
    fn extend(&mut self, rule: ResolutionRule, clauses: Vec<FolClause>) -> Result<bool, FolError> {
        for clause in clauses {
            let clause = if rule == ResolutionRule::Input {
                clause.normalize_variables()
            } else {
                clause
            };
            if !self.seen.insert(clause.clone()) {
                continue;
            }
            if self.steps.len() == self.max {
                return Err(FolError::Limit("clauses"));
            }
            let empty = clause.is_empty();
            self.steps.push(ResolutionStep { rule, clause });
            if empty {
                return Ok(true);
            }
        }
        Ok(false)
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::fol::{FolTerm as T, resolve_clauses};
    use FolFormula as F;
    #[test]
    fn refutes_transitive_predicate_entailment_with_replayable_steps() {
        let p = |name, term| F::Pred(name, vec![term]);
        let x = T::Var("x".into());
        let a = T::constant("a");
        let implication = F::ForAll(
            "x".into(),
            Box::new(F::Implies(
                Box::new(p("p".into(), x.clone())),
                Box::new(p("q".into(), x)),
            )),
        );
        let goal = p("q".into(), a.clone());
        let ResolutionProof::Refuted(steps) =
            prove_by_resolution(&[p("p".into(), a), implication], &goal, Default::default())
                .unwrap()
        else {
            panic!("expected entailment")
        };
        for step in &steps {
            if let ResolutionRule::Resolve(a, b) = step.rule {
                assert!(
                    resolve_clauses(&steps[a].clause, &steps[b].clause, &Default::default())
                        .unwrap()
                        .contains(&step.clause)
                );
            }
        }
        assert!(steps.last().unwrap().clause.is_empty());
    }
    #[test]
    fn paramodulates_inside_function_arguments() {
        let a = T::constant("a");
        let b = T::constant("b");
        let p = |t| F::Pred("p".into(), vec![T::Func("f".into(), vec![t])]);
        let ResolutionProof::Refuted(steps) = prove_by_resolution(
            &[F::Eq(a.clone(), b.clone()), p(a)],
            &p(b),
            Default::default(),
        )
        .unwrap() else {
            panic!("expected equality entailment")
        };
        assert!(
            steps
                .iter()
                .any(|s| matches!(s.rule, ResolutionRule::Paramodulate(..)))
        );
    }
}
