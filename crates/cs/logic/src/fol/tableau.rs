//! Depth-bounded ground semantic tableaux with equality closure.
use super::{
    FolError, FolFormula as F, FolLiteral, FolTerm, HerbrandLimits, ground::GroundFacts,
    herbrand::universe, refutation_target, spend, syntax::FreshSymbols,
};
use std::collections::{BTreeSet, VecDeque};

#[derive(Clone, Copy, Debug)]
pub struct TableauLimits {
    max_term_depth: usize,
    max_terms: usize,
    max_steps: usize,
    max_branches: usize,
}
impl Default for TableauLimits {
    fn default() -> Self {
        Self {
            max_term_depth: 2,
            max_terms: 1_000,
            max_steps: 20_000,
            max_branches: 2_000,
        }
    }
}
impl TableauLimits {
    #[must_use]
    pub const fn with_max_term_depth(mut self, max: usize) -> Self {
        self.max_term_depth = max;
        self
    }
    #[must_use]
    pub const fn with_max_terms(mut self, max: usize) -> Self {
        self.max_terms = max;
        self
    }
    #[must_use]
    pub const fn with_max_steps(mut self, max: usize) -> Self {
        self.max_steps = max;
        self
    }
    #[must_use]
    pub const fn with_max_branches(mut self, max: usize) -> Self {
        self.max_branches = max;
        self
    }
}
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum TableauRule {
    Alpha,
    Beta([usize; 2]),
    Delta(FolTerm),
    Gamma(FolTerm),
    Literal(FolLiteral),
    Closed,
}
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct TableauStep {
    pub branch: usize,
    pub formula: F,
    pub rule: TableauRule,
}
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum TableauProof {
    Closed(Vec<TableauStep>),
    Open {
        branch: usize,
        steps: Vec<TableauStep>,
    },
}

/// Refutes `premises ∧ ¬goal` by closing every tableau branch.
/// An open branch at the depth bound is not a countermodel certificate.
pub fn prove_by_tableau(
    premises: &[F],
    goal: &F,
    limits: TableauLimits,
) -> Result<TableauProof, FolError> {
    if limits.max_branches == 0 {
        return Err(FolError::Limit("tableau branches"));
    }
    let mut budget = limits.max_steps;
    let formula = refutation_target(premises, goal)
        .to_nnf_bounded(&mut budget)?
        .standardize_apart();
    let mut signature = formula.signature().functions;
    let mut names = FreshSymbols::new(
        "__tableau",
        signature.iter().map(|(n, _)| n.clone()).collect(),
    );
    if !signature.iter().any(|(_, arity)| *arity == 0) {
        signature.insert((names.next(), 0));
    }
    let mut agenda = vec![Branch::new(formula, signature)];
    let mut next_branch = 1;
    let mut steps = Vec::new();
    while let Some(mut branch) = agenda.pop() {
        loop {
            if let Some(formula) = branch.pending.pop_front() {
                spend(&mut budget, 1, "tableau steps")?;
                match &formula {
                    F::And(a, b) => {
                        branch.pending.extend([*a.clone(), *b.clone()]);
                        steps.push(branch.step(formula, TableauRule::Alpha));
                    }
                    F::Or(a, b) => {
                        if limits.max_branches - next_branch < 2 {
                            return Err(FolError::Limit("tableau branches"));
                        }
                        let ids = [next_branch, next_branch + 1];
                        next_branch += 2;
                        steps.push(branch.step(formula.clone(), TableauRule::Beta(ids)));
                        let mut right = branch.clone();
                        right.id = ids[1];
                        right.pending.push_back(*b.clone());
                        branch.id = ids[0];
                        branch.pending.push_back(*a.clone());
                        agenda.extend([right, branch]);
                        break;
                    }
                    F::Exists(name, body) => {
                        let fresh = names.next();
                        let witness = FolTerm::constant(&fresh);
                        branch.signature.insert((fresh, 0));
                        branch.refresh_terms = true;
                        branch.pending.push_back(instantiate(body, name, &witness));
                        steps.push(branch.step(formula, TableauRule::Delta(witness)));
                    }
                    F::ForAll(..) => {
                        if !branch.universals.iter().any(|u| u.formula == formula) {
                            branch.universals.push_back(Universal {
                                formula,
                                used: BTreeSet::new(),
                            });
                        }
                    }
                    _ => {
                        let literal =
                            FolLiteral::from_nnf(&formula).expect("tableau formulas are in NNF");
                        let closed = branch.facts.insert_and_close(literal.clone());
                        if closed {
                            steps.push(branch.step(formula, TableauRule::Closed));
                            break;
                        }
                        steps.push(branch.step(formula, TableauRule::Literal(literal)));
                    }
                }
            } else if let Some((formula, witness)) = branch.gamma(limits)? {
                spend(&mut budget, 1, "tableau steps")?;
                steps.push(branch.step(formula, TableauRule::Gamma(witness)));
            } else {
                return Ok(TableauProof::Open {
                    branch: branch.id,
                    steps,
                });
            }
        }
    }
    Ok(TableauProof::Closed(steps))
}
#[derive(Clone)]
struct Branch {
    id: usize,
    pending: VecDeque<F>,
    facts: GroundFacts,
    universals: VecDeque<Universal>,
    signature: BTreeSet<(String, usize)>,
    terms: Vec<FolTerm>,
    refresh_terms: bool,
}
#[derive(Clone)]
struct Universal {
    formula: F,
    used: BTreeSet<FolTerm>,
}
impl Branch {
    fn new(formula: F, signature: BTreeSet<(String, usize)>) -> Self {
        Self {
            id: 0,
            pending: VecDeque::from([formula]),
            facts: Default::default(),
            universals: VecDeque::new(),
            signature,
            terms: Vec::new(),
            refresh_terms: true,
        }
    }
    fn step(&self, formula: F, rule: TableauRule) -> TableauStep {
        TableauStep {
            branch: self.id,
            formula,
            rule,
        }
    }
    fn gamma(&mut self, limits: TableauLimits) -> Result<Option<(F, FolTerm)>, FolError> {
        if self.universals.is_empty() {
            return Ok(None);
        }
        if self.refresh_terms {
            let limits = HerbrandLimits::default()
                .with_max_depth(limits.max_term_depth)
                .with_max_terms(limits.max_terms);
            let mut terms = universe(&self.signature, limits)?;
            for term in &self.terms {
                terms.remove(term);
            }
            self.terms.extend(terms);
            self.refresh_terms = false;
        }
        for _ in 0..self.universals.len() {
            let mut u = self
                .universals
                .pop_front()
                .expect("iterating existing universals");
            let term = self.terms.iter().find(|&t| !u.used.contains(t));
            if let Some(term) = term {
                let F::ForAll(name, body) = &u.formula else {
                    unreachable!("gamma formulas are universal")
                };
                self.pending.push_back(instantiate(body, name, term));
                u.used.insert(term.clone());
                let result = (u.formula.clone(), term.clone());
                self.universals.push_back(u);
                return Ok(Some(result));
            }
            self.universals.push_back(u);
        }
        Ok(None)
    }
}
fn instantiate(body: &F, name: &str, term: &FolTerm) -> F {
    body.substitute(&[(name.into(), term.clone())].into())
}
#[cfg(test)]
mod tests {
    use super::*;
    use FolTerm as T;
    #[test]
    fn gamma_depth_bounds_nested_ground_instantiation() {
        let p = |t| F::Pred("p".into(), vec![t]);
        let premises = [F::ForAll("x".into(), Box::new(p(T::Var("x".into()))))];
        let goal = p(T::Func("f".into(), vec![T::constant("c")]));
        let limits = TableauLimits::default();
        assert!(matches!(
            prove_by_tableau(&premises, &goal, limits.with_max_term_depth(0)),
            Ok(TableauProof::Open { .. })
        ));
        assert!(matches!(
            prove_by_tableau(&premises, &goal, limits.with_max_term_depth(1)),
            Ok(TableauProof::Closed(_))
        ));
    }
    #[test]
    fn branching_refutation_closes_both_sides() {
        let p = Box::new(F::Pred("p".into(), vec![]));
        let q = Box::new(F::Pred("q".into(), vec![]));
        let goal = F::Implies(Box::new(F::Or(p.clone(), q.clone())), Box::new(F::Or(q, p)));
        let TableauProof::Closed(steps) = prove_by_tableau(&[], &goal, Default::default()).unwrap()
        else {
            panic!("expected refutation")
        };
        assert_eq!(
            steps
                .iter()
                .filter(|s| s.rule == TableauRule::Closed)
                .count(),
            2
        );
    }
    #[test]
    fn delta_witness_and_equality_congruence_close_ground_branches() {
        let a = T::constant("a");
        let b = T::constant("b");
        let f = |t| T::Func("f".into(), vec![t]);
        let p = |t| F::Pred("p".into(), vec![f(t)]);
        let goal = F::Exists("x".into(), Box::new(p(T::Var("x".into()))));
        let premise = F::Exists("y".into(), Box::new(p(T::Var("y".into()))));
        let TableauProof::Closed(steps) =
            prove_by_tableau(&[premise], &goal, Default::default()).unwrap()
        else {
            panic!("expected refutation")
        };
        assert!(
            steps
                .iter()
                .any(|s| matches!(s.rule, TableauRule::Delta(_)))
        );
        assert!(matches!(
            prove_by_tableau(
                &[F::Eq(a.clone(), b.clone()), p(a)],
                &p(b),
                Default::default()
            ),
            Ok(TableauProof::Closed(_))
        ));
    }
}
