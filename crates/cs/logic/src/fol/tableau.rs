//! Depth-bounded ground semantic tableaux with equality closure.
use super::{
    FolError, FolFormula as F, FolLiteral, FolTerm, HerbrandLimits, ground::GroundFacts,
    herbrand::TermLayers, refutation_target, spend, syntax::FreshSymbols,
};
use std::collections::{BTreeMap, VecDeque};

#[derive(Clone, Copy, Debug)]
pub struct TableauLimits {
    max_term_depth: Option<usize>,
    max_terms: usize,
    max_steps: usize,
    max_branches: usize,
}
impl Default for TableauLimits {
    fn default() -> Self {
        Self::unbounded()
    }
}

impl TableauLimits {
    #[must_use]
    pub const fn unbounded() -> Self {
        Self {
            max_term_depth: None,
            max_terms: usize::MAX,
            max_steps: usize::MAX,
            max_branches: usize::MAX,
        }
    }

    /// Bounds the depth of both seed and generated instantiation terms.
    #[must_use]
    pub const fn with_max_term_depth(mut self, max: usize) -> Self {
        self.max_term_depth = Some(max);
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
    let mut budget = symrs_core::WorkGuard::with_limit(Some(limits.max_steps));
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
    let mut seeds = BTreeMap::new();
    collect_seed_terms(&formula, &mut seeds, limits.max_term_depth, &mut budget)?;
    if seeds.len() > limits.max_terms {
        return Err(FolError::Limit("Herbrand terms"));
    }
    let mut generation = HerbrandLimits::default().with_max_terms(limits.max_terms);
    if let Some(depth) = limits.max_term_depth {
        generation = generation.with_max_depth(depth);
    }
    let terms = seeds.into_iter().map(|(t, d)| (t.clone(), d)).collect();
    let layers = TermLayers::new(signature, terms, generation);
    let mut agenda = vec![Branch::new(formula, layers)];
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
                        branch.terms.add_constant(fresh);
                        branch.pending.push_back(instantiate(body, name, &witness));
                        steps.push(branch.step(formula, TableauRule::Delta(witness)));
                    }
                    F::ForAll(..) => {
                        if !branch.universals.iter().any(|u| u.formula == formula) {
                            branch.universals.push_back(Universal {
                                formula,
                                next_term: 0,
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
            } else if let Some((formula, witness)) = branch.gamma()? {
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
    terms: TermLayers,
}
#[derive(Clone)]
struct Universal {
    formula: F,
    next_term: usize,
}
impl Branch {
    fn new(formula: F, terms: TermLayers) -> Self {
        Self {
            id: 0,
            pending: VecDeque::from([formula]),
            facts: Default::default(),
            universals: VecDeque::new(),
            terms,
        }
    }
    fn step(&self, formula: F, rule: TableauRule) -> TableauStep {
        TableauStep {
            branch: self.id,
            formula,
            rule,
        }
    }
    fn gamma(&mut self) -> Result<Option<(F, FolTerm)>, FolError> {
        while !self.universals.is_empty() {
            if let Some(instance) = self.next_instance() {
                return Ok(Some(instance));
            }
            if !self.terms.advance()? {
                break;
            }
        }
        Ok(None)
    }
    fn next_instance(&mut self) -> Option<(F, FolTerm)> {
        for _ in 0..self.universals.len() {
            let mut u = self
                .universals
                .pop_front()
                .expect("iterating existing universals");
            if let Some(term) = self.terms.get(u.next_term) {
                let F::ForAll(name, body) = &u.formula else {
                    unreachable!("gamma formulas are universal")
                };
                self.pending.push_back(instantiate(body, name, term));
                u.next_term += 1;
                let result = (u.formula.clone(), term.clone());
                self.universals.push_back(u);
                return Some(result);
            }
            self.universals.push_back(u);
        }
        None
    }
}
fn collect_seed_terms<'a>(
    formula: &'a F,
    terms: &mut BTreeMap<&'a FolTerm, usize>,
    max_depth: Option<usize>,
    budget: &mut symrs_core::WorkGuard,
) -> Result<(), FolError> {
    spend(budget, 1, "tableau seed terms")?;
    match formula {
        F::Pred(_, arguments) => {
            for term in arguments {
                collect_ground_subterms(term, terms, max_depth, budget)?;
            }
        }
        F::Eq(left, right) => {
            collect_ground_subterms(left, terms, max_depth, budget)?;
            collect_ground_subterms(right, terms, max_depth, budget)?;
        }
        F::And(left, right) | F::Or(left, right) => {
            collect_seed_terms(left, terms, max_depth, budget)?;
            collect_seed_terms(right, terms, max_depth, budget)?;
        }
        F::Not(body) | F::ForAll(_, body) | F::Exists(_, body) => {
            collect_seed_terms(body, terms, max_depth, budget)?;
        }
        F::Implies(..) | F::Iff(..) => unreachable!("tableau formulas are in NNF"),
    }
    Ok(())
}

fn collect_ground_subterms<'a>(
    term: &'a FolTerm,
    terms: &mut BTreeMap<&'a FolTerm, usize>,
    max_depth: Option<usize>,
    budget: &mut symrs_core::WorkGuard,
) -> Result<Option<usize>, FolError> {
    spend(budget, 1, "tableau seed terms")?;
    let FolTerm::Func(_, arguments) = term else {
        return Ok(None);
    };
    let mut depth = Some(0usize);
    for argument in arguments {
        let child_depth = collect_ground_subterms(argument, terms, max_depth, budget)?;
        depth = depth.zip(child_depth).map(|(d, c)| d.max(c + 1));
    }
    if let Some(d) = depth
        && max_depth.is_none_or(|max| d <= max)
    {
        terms.insert(term, d);
    }
    Ok(depth)
}
fn instantiate(body: &F, name: &str, term: &FolTerm) -> F {
    body.substitute(&[(name.into(), term.clone())].into())
}
#[cfg(test)]
mod tests {
    use super::*;
    use FolTerm as T;
    fn binary_signature() -> [F; 2] {
        let x = T::Var("x".into());
        let term = T::Func("f".into(), vec![x.clone(), x]);
        [
            F::ForAll("x".into(), Box::new(F::Pred("p".into(), vec![term]))),
            F::Pred("r".into(), vec![T::constant("a"), T::constant("b")]),
        ]
    }

    #[test]
    fn shallow_closure_precedes_exponential_herbrand_layers() {
        let goal = F::Exists(
            "y".into(),
            Box::new(F::Pred("p".into(), vec![T::Var("y".into())])),
        );
        let limits = TableauLimits::default();
        for bounds in [limits, limits.with_max_terms(6)] {
            assert!(matches!(
                prove_by_tableau(&binary_signature(), &goal, bounds),
                Ok(TableauProof::Closed(_))
            ));
        }
    }

    #[test]
    fn open_branch_saturates_each_layer_and_honors_the_term_budget() {
        let goal = F::Pred("q".into(), vec![]);
        for (depth, count) in [(0, 2), (1, 6), (2, 38)] {
            let limits = TableauLimits::default().with_max_terms(count);
            let TableauProof::Open { steps, .. } = prove_by_tableau(
                &binary_signature(),
                &goal,
                limits.with_max_term_depth(depth),
            )
            .unwrap() else {
                panic!("unrelated goal should leave the branch open");
            };
            assert_eq!(
                steps
                    .iter()
                    .filter(|s| matches!(s.rule, TableauRule::Gamma(_)))
                    .count(),
                count
            );
            assert_eq!(
                prove_by_tableau(
                    &binary_signature(),
                    &goal,
                    limits.with_max_term_depth(depth + 1)
                ),
                Err(FolError::Limit("Herbrand terms"))
            );
        }
    }

    #[test]
    fn gamma_depth_bounds_generated_ground_instantiation() {
        let x = || T::Var("x".into());
        let p = |t| F::Pred("p".into(), vec![t]);
        let goal = F::Pred("q".into(), vec![]);
        let premises = [
            F::ForAll("x".into(), Box::new(p(T::Func("f".into(), vec![x()])))),
            F::ForAll(
                "x".into(),
                Box::new(F::Implies(Box::new(p(x())), Box::new(goal.clone()))),
            ),
        ];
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
    fn gamma_generates_depth_three_terms_without_ground_seeds() {
        let x = || T::Var("x".into());
        let f = |arg| T::Func("f".into(), vec![arg]);
        let p = |arg| F::Pred("p".into(), vec![arg]);
        let goal = F::Pred("q".into(), vec![]);
        let premises = [
            F::ForAll("x".into(), Box::new(p(f(f(f(x())))))),
            F::ForAll(
                "x".into(),
                Box::new(F::Implies(Box::new(p(x())), Box::new(goal.clone()))),
            ),
        ];
        let limits = TableauLimits::default();
        assert!(matches!(
            prove_by_tableau(&premises, &goal, limits.with_max_term_depth(2)),
            Ok(TableauProof::Open { .. })
        ));
        assert!(matches!(
            prove_by_tableau(&premises, &goal, limits),
            Ok(TableauProof::Closed(_))
        ));
    }
    #[test]
    fn gamma_uses_nested_input_subterms_before_generating_new_terms() {
        let a = T::constant("a");
        let x = T::Var("x".into());
        let f = |t| T::Func("f".into(), vec![t]);
        let p = |t| F::Pred("p".into(), vec![t]);
        let premises = [
            p(a.clone()),
            F::ForAll(
                "x".into(),
                Box::new(F::Implies(Box::new(p(x.clone())), Box::new(p(f(x))))),
            ),
        ];
        let goal = p(f(f(f(f(a.clone())))));
        let TableauProof::Closed(steps) =
            prove_by_tableau(&premises, &goal, TableauLimits::default()).unwrap()
        else {
            panic!("expected a closed refutation tableau");
        };
        let witness = TableauRule::Gamma(f(f(f(a))));
        assert!(steps.iter().any(|step| step.rule == witness));
        assert!(matches!(
            prove_by_tableau(
                &premises,
                &goal,
                TableauLimits::default().with_max_term_depth(2),
            ),
            Ok(TableauProof::Open { .. })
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
