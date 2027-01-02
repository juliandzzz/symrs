//! Exact model checking of finite, total Kripke structures.
mod ctl;
mod ltl;
mod mu;
mod product;
pub use ctl::{CtlCounterexample, CtlFormula, CtlResult, check_ctl};
pub use ltl::{BuchiAutomaton, LtlFormula, LtlLimits, check_ltl};
pub use mu::{MuFormula, eval_mu_calculus};
pub use product::Lasso;
use std::collections::{BTreeSet, VecDeque};

pub type StateSet = BTreeSet<usize>;
#[derive(Clone, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub struct Transition {
    pub from: usize,
    pub to: usize,
    pub label: Option<String>,
}
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct KripkeStructure {
    initial: StateSet,
    propositions: Vec<BTreeSet<String>>,
    transitions: BTreeSet<Transition>,
    successors: Vec<StateSet>,
}
#[derive(Clone, Debug, Eq, PartialEq, thiserror::Error)]
pub enum TemporalError {
    #[error(transparent)]
    Cancelled(#[from] symrs_core::Cancelled),
    #[error("unknown state {0}")]
    UnknownState(usize),
    #[error("state {0} has no successor; Kripke structures must be total")]
    DeadEnd(usize),
    #[error("unbound fixpoint variable {0}")]
    UnboundVariable(String),
    #[error("negative occurrence of fixpoint variable {0}")]
    NegativeVariable(String),
    #[error("LTL tableau budget exhausted")]
    TableauLimit,
    #[error("LTL product state budget exhausted")]
    ProductLimit,
}
impl KripkeStructure {
    pub fn new(
        propositions: Vec<BTreeSet<String>>,
        initial: StateSet,
        transitions: impl IntoIterator<Item = Transition>,
    ) -> Result<Self, TemporalError> {
        let mut successors = vec![StateSet::new(); propositions.len()];
        let transitions: BTreeSet<_> = transitions.into_iter().collect();
        for state in initial
            .iter()
            .copied()
            .chain(transitions.iter().flat_map(|t| [t.from, t.to]))
        {
            if state >= propositions.len() {
                return Err(TemporalError::UnknownState(state));
            }
        }
        for t in &transitions {
            successors[t.from].insert(t.to);
        }
        if let Some(state) = successors.iter().position(StateSet::is_empty) {
            return Err(TemporalError::DeadEnd(state));
        }
        Ok(Self {
            propositions,
            initial,
            transitions,
            successors,
        })
    }
    pub fn from_edges(
        propositions: Vec<BTreeSet<String>>,
        initial: StateSet,
        edges: impl IntoIterator<Item = (usize, usize)>,
    ) -> Result<Self, TemporalError> {
        Self::new(
            propositions,
            initial,
            edges.into_iter().map(|(from, to)| Transition {
                from,
                to,
                label: None,
            }),
        )
    }
    pub fn initial_states(&self) -> &StateSet {
        &self.initial
    }
    pub fn transitions(&self) -> &BTreeSet<Transition> {
        &self.transitions
    }
    pub fn propositions(&self, state: usize) -> Option<&BTreeSet<String>> {
        self.propositions.get(state)
    }
    pub fn len(&self) -> usize {
        self.propositions.len()
    }
    pub fn is_empty(&self) -> bool {
        self.propositions.is_empty()
    }
    fn universe(&self) -> StateSet {
        (0..self.len()).collect()
    }
    fn states_with(&self, atom: &str) -> StateSet {
        self.propositions
            .iter()
            .enumerate()
            .filter_map(|(i, labels)| labels.contains(atom).then_some(i))
            .collect()
    }
    fn pre(&self, states: &StateSet, existential: bool) -> StateSet {
        self.successors
            .iter()
            .enumerate()
            .filter_map(|(i, succ)| {
                let included = if existential {
                    !succ.is_disjoint(states)
                } else {
                    succ.is_subset(states)
                };
                included.then_some(i)
            })
            .collect()
    }
}

fn fixed_point<S: Eq>(mut current: S, mut step: impl FnMut(&S) -> S) -> S {
    loop {
        let next = step(&current);
        if next == current {
            return current;
        }
        current = next;
    }
}
fn shortest_path(
    start: usize,
    count: usize,
    successors: impl Fn(usize) -> Vec<usize>,
    target: impl Fn(usize) -> bool,
) -> Option<Vec<usize>> {
    let mut previous = vec![None; count];
    previous[start] = Some(start);
    let mut queue = VecDeque::from([start]);
    while let Some(node) = queue.pop_front() {
        if target(node) {
            let mut path = vec![node];
            while *path.last().expect("path is nonempty") != start {
                path.push(
                    previous[*path.last().expect("path is nonempty")]
                        .expect("visited node has a predecessor"),
                );
            }
            path.reverse();
            return Some(path);
        }
        for next in successors(node) {
            if previous[next].is_none() {
                previous[next] = Some(node);
                queue.push_back(next);
            }
        }
    }
    None
}
#[cfg(test)]
fn fork_model() -> KripkeStructure {
    KripkeStructure::from_edges(
        vec![
            BTreeSet::new(),
            BTreeSet::from(["p".into()]),
            BTreeSet::new(),
        ],
        StateSet::from([0]),
        [(0, 1), (0, 2), (1, 1), (2, 2)],
    )
    .unwrap()
}
