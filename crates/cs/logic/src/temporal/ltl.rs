//! LTL tableau construction for generalized Büchi automata.
use super::{
    KripkeStructure, StateSet, TemporalError,
    product::{Lasso, Product},
};
use std::collections::{BTreeMap, BTreeSet};
#[derive(Clone, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub enum LtlFormula {
    Atom(String),
    Not(Box<Self>),
    And(Box<Self>, Box<Self>),
    Or(Box<Self>, Box<Self>),
    Next(Box<Self>),
    Until(Box<Self>, Box<Self>),
    Release(Box<Self>, Box<Self>),
    Eventually(Box<Self>),
    Globally(Box<Self>),
}
#[derive(Clone, Copy, Debug)]
pub struct LtlLimits {
    max_tableau_nodes: usize,
    max_automaton_states: usize,
    max_product_states: usize,
}
impl Default for LtlLimits {
    fn default() -> Self {
        Self::unbounded()
    }
}

impl LtlLimits {
    #[must_use]
    pub const fn unbounded() -> Self {
        Self {
            max_tableau_nodes: usize::MAX,
            max_automaton_states: usize::MAX,
            max_product_states: usize::MAX,
        }
    }

    #[must_use]
    pub const fn with_max_tableau_nodes(mut self, max: usize) -> Self {
        self.max_tableau_nodes = max;
        self
    }
    #[must_use]
    pub const fn with_max_automaton_states(mut self, max: usize) -> Self {
        self.max_automaton_states = max;
        self
    }
    #[must_use]
    pub const fn with_max_product_states(mut self, max: usize) -> Self {
        self.max_product_states = max;
        self
    }
}
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct BuchiAutomaton {
    initial: StateSet,
    transitions: Vec<StateSet>,
    acceptance: Vec<StateSet>,
    labels: Vec<BTreeMap<String, bool>>,
}
/// Checks that every initial path satisfies `formula`, returning `Some` only for a violating path.
pub fn check_ltl(
    model: &KripkeStructure,
    formula: &LtlFormula,
    limits: LtlLimits,
) -> Result<Option<Lasso>, TemporalError> {
    let automaton = BuchiAutomaton::from_ltl(&LtlFormula::Not(Box::new(formula.clone())), limits)?;
    automaton.accepting_path(model, limits.max_product_states)
}
impl BuchiAutomaton {
    /// Accepts exactly the infinite words satisfying `formula`.
    pub fn from_ltl(formula: &LtlFormula, limits: LtlLimits) -> Result<Self, TemporalError> {
        Builder::new(limits).build(formula)
    }
    fn accepting_path(
        &self,
        model: &KripkeStructure,
        limit: usize,
    ) -> Result<Option<Lasso>, TemporalError> {
        let compatible = |x: usize, choices: &StateSet| {
            choices
                .iter()
                .copied()
                .filter(move |&b| self.matches(b, &model.propositions[x]))
                .map(move |b| (x, b))
                .collect::<Vec<_>>()
        };
        let initial = model
            .initial_states()
            .iter()
            .flat_map(|&x| compatible(x, &self.initial));
        let expand = |(x, a): (usize, usize)| {
            model.successors[x]
                .iter()
                .flat_map(|&y| compatible(y, &self.transitions[a]))
                .collect()
        };
        Product::explore(initial, expand, limit)?.accepting_lasso(&self.acceptance)
    }
    pub fn initial_states(&self) -> &StateSet {
        &self.initial
    }
    pub fn successors(&self, state: usize) -> Option<&StateSet> {
        self.transitions.get(state)
    }
    pub fn accepting_sets(&self) -> &[StateSet] {
        &self.acceptance
    }
    pub fn matches(&self, state: usize, propositions: &BTreeSet<String>) -> bool {
        self.labels.get(state).is_some_and(|labels| {
            labels
                .iter()
                .all(|(name, sign)| propositions.contains(name) == *sign)
        })
    }
}
#[derive(Clone, Debug, Eq, Ord, PartialEq, PartialOrd)]
enum Nnf {
    Constant(bool),
    Lit(String, bool),
    And(Box<Self>, Box<Self>),
    Or(Box<Self>, Box<Self>),
    Next(Box<Self>),
    Until(Box<Self>, Box<Self>),
    Release(Box<Self>, Box<Self>),
}
impl Nnf {
    fn until_subformulas<'a>(&'a self, found: &mut BTreeSet<&'a Self>) {
        match self {
            Self::And(a, b) | Self::Or(a, b) | Self::Until(a, b) | Self::Release(a, b) => {
                if matches!(self, Self::Until(..)) {
                    found.insert(self);
                }
                a.until_subformulas(found);
                b.until_subformulas(found);
            }
            Self::Next(a) => a.until_subformulas(found),
            Self::Constant(_) | Self::Lit(..) => {}
        }
    }
}
fn nnf(formula: &LtlFormula, neg: bool) -> Nnf {
    use LtlFormula as F;
    use Nnf as N;
    let sub = |f| Box::new(nnf(f, neg));
    match formula {
        F::Atom(a) => N::Lit(a.clone(), !neg),
        F::Not(a) => nnf(a, !neg),
        F::Next(a) => N::Next(sub(a)),
        F::And(a, b) | F::Or(a, b) if matches!(formula, F::And(..)) != neg => {
            N::And(sub(a), sub(b))
        }
        F::And(a, b) | F::Or(a, b) => N::Or(sub(a), sub(b)),
        F::Until(a, b) | F::Release(a, b) if matches!(formula, F::Until(..)) != neg => {
            N::Until(sub(a), sub(b))
        }
        F::Until(a, b) | F::Release(a, b) => N::Release(sub(a), sub(b)),
        F::Eventually(a) | F::Globally(a) if matches!(formula, F::Eventually(_)) != neg => {
            N::Until(Box::new(N::Constant(true)), sub(a))
        }
        F::Eventually(a) | F::Globally(a) => N::Release(Box::new(N::Constant(false)), sub(a)),
    }
}
#[derive(Clone, Debug, Default, Eq, Ord, PartialEq, PartialOrd)]
struct Node {
    now: BTreeSet<Nnf>,
    next: BTreeSet<Nnf>,
}
struct Builder {
    indexed: BTreeMap<Node, usize>,
    nodes: Vec<Node>,
    cache: BTreeMap<BTreeSet<Nnf>, StateSet>,
    budget: symrs_core::WorkGuard,
    max_states: usize,
}
impl Builder {
    fn new(limits: LtlLimits) -> Self {
        Self {
            indexed: BTreeMap::new(),
            nodes: Vec::new(),
            cache: BTreeMap::new(),
            budget: symrs_core::WorkGuard::with_limit(Some(limits.max_tableau_nodes)),
            max_states: limits.max_automaton_states,
        }
    }
    fn build(mut self, formula: &LtlFormula) -> Result<BuchiAutomaton, TemporalError> {
        let nnf = nnf(formula, false);
        let mut until = BTreeSet::new();
        nnf.until_subformulas(&mut until);
        let initial = self.successors(BTreeSet::from([nnf.clone()]))?;
        let mut transitions = Vec::new();
        while let Some(node) = self.nodes.get(transitions.len()) {
            transitions.push(self.successors(node.next.clone())?);
        }
        let acceptance = until
            .into_iter()
            .map(|u| {
                let Nnf::Until(_, goal) = u else {
                    unreachable!("collected until subformulas")
                };
                self.nodes
                    .iter()
                    .enumerate()
                    .filter_map(|(id, node)| {
                        (!node.now.contains(u) || node.now.contains(goal)).then_some(id)
                    })
                    .collect()
            })
            .collect();
        let labels = self
            .nodes
            .into_iter()
            .map(|n| {
                n.now
                    .into_iter()
                    .filter_map(|f| match f {
                        Nnf::Lit(name, sign) => Some((name, sign)),
                        _ => None,
                    })
                    .collect()
            })
            .collect();
        Ok(BuchiAutomaton {
            initial,
            transitions,
            acceptance,
            labels,
        })
    }
    fn successors(&mut self, seed: BTreeSet<Nnf>) -> Result<StateSet, TemporalError> {
        if let Some(cached) = self.cache.get(&seed) {
            return Ok(cached.clone());
        }
        let mut agenda = vec![(Node::default(), seed.clone())];
        let mut ids = StateSet::new();
        while let Some((mut node, mut pending)) = agenda.pop() {
            self.budget.tick().map_err(|error| match error {
                symrs_core::BudgetExceeded::Cancelled(e) => e.into(),
                symrs_core::BudgetExceeded::Exhausted { .. }
                | symrs_core::BudgetExceeded::Overflow => TemporalError::TableauLimit,
            })?;
            let Some(formula) = pending.pop_first() else {
                ids.insert(self.intern(node)?);
                continue;
            };
            if !node.now.insert(formula.clone()) {
                agenda.push((node, pending));
                continue;
            }
            match formula {
                Nnf::Constant(false) => continue,
                Nnf::Lit(ref name, sign) if node.now.contains(&Nnf::Lit(name.clone(), !sign)) => {
                    continue;
                }
                Nnf::Constant(true) | Nnf::Lit(..) => {}
                Nnf::Next(a) => {
                    node.next.insert(*a);
                }
                Nnf::And(a, b) => pending.extend([*a, *b]),
                Nnf::Or(a, b) => {
                    agenda.push((node.clone(), pending.iter().cloned().chain([*a]).collect()));
                    pending.insert(*b);
                }
                Nnf::Until(ref a, ref b) => {
                    agenda.push((
                        node.clone(),
                        pending.iter().cloned().chain([*b.clone()]).collect(),
                    ));
                    pending.insert(*a.clone());
                    node.next.insert(formula);
                }
                Nnf::Release(ref a, ref b) => {
                    pending.insert(*b.clone());
                    agenda.push((
                        node.clone(),
                        pending.iter().cloned().chain([*a.clone()]).collect(),
                    ));
                    node.next.insert(formula);
                }
            }
            agenda.push((node, pending));
        }
        self.cache.insert(seed, ids.clone());
        Ok(ids)
    }
    fn intern(&mut self, node: Node) -> Result<usize, TemporalError> {
        if let Some(&known) = self.indexed.get(&node) {
            return Ok(known);
        }
        let id = self.nodes.len();
        if id == self.max_states {
            return Err(TemporalError::TableauLimit);
        }
        self.indexed.insert(node.clone(), id);
        self.nodes.push(node);
        Ok(id)
    }
}
