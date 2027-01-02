//! Deterministic and nondeterministic pushdown automata.
use super::{CfgError, ContextFreeGrammar, Symbol};
use std::collections::{BTreeMap, BTreeSet, VecDeque};

#[derive(Clone, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub struct PdaTransition {
    pub from: usize,
    pub to: usize,
    pub input: Option<String>,
    pub pop: Symbol,
    /// Replacement with the new top of stack first.
    pub push: Vec<Symbol>,
}
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PdaAcceptance {
    FinalState,
    EmptyStack,
    FinalAndEmpty,
}
#[derive(Clone, Copy, Debug)]
pub struct PdaLimits {
    max_stack_depth: usize,
    max_configurations: usize,
}
impl Default for PdaLimits {
    fn default() -> Self {
        Self::unbounded()
    }
}

impl PdaLimits {
    #[must_use]
    pub const fn unbounded() -> Self {
        Self {
            max_stack_depth: usize::MAX,
            max_configurations: usize::MAX,
        }
    }

    #[must_use]
    pub const fn with_max_stack_depth(mut self, max: usize) -> Self {
        self.max_stack_depth = max;
        self
    }
    #[must_use]
    pub const fn with_max_configurations(mut self, max: usize) -> Self {
        self.max_configurations = max;
        self
    }
}
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PushdownAutomaton {
    initial_state: usize,
    initial_stack: Vec<Symbol>,
    finals: BTreeSet<usize>,
    transitions: BTreeMap<(usize, Symbol), BTreeSet<PdaTransition>>,
    acceptance: PdaAcceptance,
}
impl PushdownAutomaton {
    /// `initial_stack` is ordered with the top first.
    pub fn new(
        state_count: usize,
        initial_state: usize,
        mut initial_stack: Vec<Symbol>,
        finals: BTreeSet<usize>,
        transitions: impl IntoIterator<Item = PdaTransition>,
        acceptance: PdaAcceptance,
    ) -> Result<Self, CfgError> {
        let check = |x| {
            if x < state_count {
                Ok(())
            } else {
                Err(CfgError::InvalidState(x))
            }
        };
        check(initial_state)?;
        for &state in &finals {
            check(state)?;
        }
        let mut table = BTreeMap::new();
        for transition in transitions {
            check(transition.from)?;
            check(transition.to)?;
            table
                .entry((transition.from, transition.pop.clone()))
                .or_insert_with(BTreeSet::new)
                .insert(transition);
        }
        initial_stack.reverse();
        Ok(Self {
            initial_state,
            initial_stack,
            finals,
            transitions: table,
            acceptance,
        })
    }
    pub fn from_cfg(grammar: &ContextFreeGrammar) -> Self {
        let mut transitions = Vec::new();
        let mut terminals = BTreeSet::new();
        for (lhs, rhs) in grammar.productions() {
            terminals.extend(rhs.iter().filter_map(|s| match s {
                Symbol::Terminal(t) => Some(t.clone()),
                _ => None,
            }));
            transitions.push(PdaTransition {
                from: 0,
                to: 0,
                input: None,
                pop: Symbol::NonTerminal(lhs.into()),
                push: rhs.to_vec(),
            });
        }
        transitions.extend(terminals.into_iter().map(|t| PdaTransition {
            from: 0,
            to: 0,
            input: Some(t.clone()),
            pop: Symbol::Terminal(t),
            push: vec![],
        }));
        Self::new(
            1,
            0,
            vec![Symbol::NonTerminal(grammar.start().into())],
            BTreeSet::new(),
            transitions,
            PdaAcceptance::EmptyStack,
        )
        .expect("one-state grammar machine")
    }
    /// Converts the PDA to an equivalent CFG. The budget counts candidate productions
    /// before deduplication; state sequences can grow exponentially with push width.
    pub fn to_cfg(&self, max_productions: usize) -> Result<ContextFreeGrammar, CfgError> {
        let mut transitions: Vec<_> = self.transitions.values().flatten().cloned().collect();
        let stack_alphabet: BTreeSet<_> = self
            .initial_stack
            .iter()
            .cloned()
            .chain(
                transitions
                    .iter()
                    .flat_map(|t| std::iter::once(t.pop.clone()).chain(t.push.iter().cloned())),
            )
            .collect();
        let mut states: BTreeSet<_> = self
            .finals
            .iter()
            .copied()
            .chain([self.initial_state])
            .chain(transitions.iter().flat_map(|t| [t.from, t.to]))
            .collect();
        let mut ends = self.finals.clone();
        match self.acceptance {
            PdaAcceptance::EmptyStack => ends = states.clone(),
            PdaAcceptance::FinalAndEmpty => {}
            PdaAcceptance::FinalState => {
                let drain = (0..=states.len())
                    .find(|id| !states.contains(id))
                    .expect("there is a fresh state");
                states.insert(drain);
                ends.insert(drain);
                for &from in &ends {
                    for pop in &stack_alphabet {
                        transitions.push(PdaTransition {
                            from,
                            to: drain,
                            input: None,
                            pop: pop.clone(),
                            push: vec![],
                        });
                    }
                }
            }
        }
        let context = Conversion {
            states: states.into_iter().collect(),
            symbol_ids: stack_alphabet
                .into_iter()
                .enumerate()
                .map(|(i, s)| (s, i))
                .collect(),
        };
        let initial_stack: Vec<_> = self.initial_stack.iter().rev().collect();
        context.to_cfg(
            self.initial_state,
            &initial_stack,
            &ends,
            &transitions,
            max_productions,
        )
    }

    pub fn is_deterministic(&self) -> bool {
        self.transitions.values().all(|rules| {
            let mut found = BTreeSet::new();
            rules.iter().all(|r| {
                r.input
                    .as_ref()
                    .map_or(rules.len() == 1, |token| found.insert(token))
            })
        })
    }
    pub fn accepts(&self, tokens: &[impl AsRef<str>], limits: PdaLimits) -> Result<bool, CfgError> {
        let initial = (self.initial_state, 0, self.initial_stack.clone());
        if limits.max_configurations == 0 || initial.2.len() > limits.max_stack_depth {
            return Err(CfgError::PdaLimit);
        }
        let mut queue = VecDeque::from([initial.clone()]);
        let mut explored = BTreeSet::from([initial]);
        let mut truncated = false;
        while let Some((state, index, stack)) = queue.pop_front() {
            symrs_core::check_cancelled()?;
            if index == tokens.len() && self.accepting(state, stack.is_empty()) {
                return Ok(true);
            }
            let Some(top) = stack.last() else {
                continue;
            };
            let Some(rules) = self.transitions.get(&(state, top.clone())) else {
                continue;
            };
            for rule in rules {
                if rule
                    .input
                    .as_ref()
                    .is_some_and(|t| tokens.get(index).is_none_or(|x| x.as_ref() != t))
                {
                    continue;
                }
                let stack_after_pop = &stack[..stack.len() - 1];
                if stack_after_pop.len() + rule.push.len() > limits.max_stack_depth {
                    truncated = true;
                    continue;
                }
                let next = (
                    rule.to,
                    index + usize::from(rule.input.is_some()),
                    stack_after_pop
                        .iter()
                        .cloned()
                        .chain(rule.push.iter().rev().cloned())
                        .collect(),
                );
                if !explored.contains(&next) {
                    if explored.len() == limits.max_configurations {
                        truncated = true;
                        continue;
                    }
                    explored.insert(next.clone());
                    queue.push_back(next);
                }
            }
        }
        if truncated {
            Err(CfgError::PdaLimit)
        } else {
            Ok(false)
        }
    }
    fn accepting(&self, state: usize, empty: bool) -> bool {
        match self.acceptance {
            PdaAcceptance::FinalState => self.finals.contains(&state),
            PdaAcceptance::EmptyStack => empty,
            PdaAcceptance::FinalAndEmpty => empty && self.finals.contains(&state),
        }
    }
}
/// The nonterminal `(p, A, q)` derives exactly the words that pop `A` moving from `p` to `q`.
struct Conversion {
    states: Vec<usize>,
    symbol_ids: BTreeMap<Symbol, usize>,
}
impl Conversion {
    fn to_cfg(
        &self,
        initial: usize,
        stack: &[&Symbol],
        ends: &BTreeSet<usize>,
        transitions: &[PdaTransition],
        max_productions: usize,
    ) -> Result<ContextFreeGrammar, CfgError> {
        let mut budget = symrs_core::WorkGuard::with_limit(Some(max_productions));
        let mut productions = Vec::new();
        const START: &str = "pda_start";
        self.stack_paths(initial, stack, &mut budget, |end, body| {
            if ends.contains(&end) {
                productions.push((START.into(), body));
            }
        })?;
        for t in transitions {
            let stack: Vec<_> = t.push.iter().collect();
            self.stack_paths(t.to, &stack, &mut budget, |end, body| {
                let input = t.input.iter().cloned().map(Symbol::Terminal);
                productions.push((self.name(t.from, &t.pop, end), input.chain(body).collect()));
            })?;
        }
        Ok(ContextFreeGrammar::new(START, productions).eliminate_useless())
    }
    fn stack_paths(
        &self,
        from: usize,
        stack: &[&Symbol],
        budget: &mut symrs_core::WorkGuard,
        mut emit: impl FnMut(usize, Vec<Symbol>),
    ) -> Result<(), CfgError> {
        let mut tuple = vec![0; stack.len()];
        loop {
            budget.tick().map_err(|error| match error {
                symrs_core::BudgetExceeded::Cancelled(e) => e.into(),
                symrs_core::BudgetExceeded::Exhausted { .. }
                | symrs_core::BudgetExceeded::Overflow => CfgError::PdaConversionLimit,
            })?;
            let mut end = from;
            let body = stack
                .iter()
                .zip(&tuple)
                .map(|(symbol, &i)| {
                    let next = self.states[i];
                    let name = self.name(end, symbol, next);
                    end = next;
                    Symbol::NonTerminal(name)
                })
                .collect();
            emit(end, body);
            let Some(i) = tuple.iter().rposition(|&i| i + 1 < self.states.len()) else {
                return Ok(());
            };
            tuple[i] += 1;
            tuple[i + 1..].fill(0);
        }
    }
    fn name(&self, from: usize, symbol: &Symbol, to: usize) -> String {
        format!("pda_{from}_{}_{to}", self.symbol_ids[symbol])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn deterministic_machine_matches_a_n_b_n() {
        let z = Symbol::NonTerminal("Z".into());
        let a = Symbol::NonTerminal("A".into());
        let rule = |from, to, input: &str, pop: &Symbol, push| PdaTransition {
            from,
            to,
            input: Some(input.into()),
            pop: pop.clone(),
            push,
        };
        let machine = PushdownAutomaton::new(
            2,
            0,
            vec![z.clone()],
            BTreeSet::from([1]),
            [
                rule(0, 0, "a", &z, vec![a.clone(), z.clone()]),
                rule(0, 0, "a", &a, vec![a.clone(), a.clone()]),
                rule(0, 1, "b", &a, vec![]),
                rule(1, 1, "b", &a, vec![]),
                rule(1, 1, "$", &z, vec![]),
            ],
            PdaAcceptance::FinalAndEmpty,
        )
        .unwrap();
        assert!(machine.is_deterministic());
        assert_eq!(
            machine.accepts(&["a", "a", "b", "b", "$"], Default::default()),
            Ok(true)
        );
        assert_eq!(
            machine.accepts(&["a", "a", "b", "$"], Default::default()),
            Ok(false)
        );
        assert_eq!(
            machine.accepts(
                &["a", "a", "b", "b", "$"],
                PdaLimits::default().with_max_stack_depth(2)
            ),
            Err(CfgError::PdaLimit)
        );
    }
    #[test]
    fn grammar_conversion_uses_nondeterminism_and_epsilon() {
        let g = ContextFreeGrammar::new(
            "S",
            [
                ("S".into(), vec![]),
                (
                    "S".into(),
                    vec![
                        Symbol::Terminal("x".into()),
                        Symbol::NonTerminal("S".into()),
                    ],
                ),
            ],
        );
        let machine = PushdownAutomaton::from_cfg(&g);
        let empty: [&str; 0] = [];
        assert!(!machine.is_deterministic());
        assert_eq!(machine.accepts(&empty, Default::default()), Ok(true));
        assert_eq!(machine.accepts(&["x", "x"], Default::default()), Ok(true));
        assert_eq!(machine.accepts(&["x", "y"], Default::default()), Ok(false));
    }
    #[test]
    fn reverse_conversion_respects_final_state_acceptance_with_residual_stack() {
        let z = Symbol::NonTerminal("Z".into());
        let machine = PushdownAutomaton::new(
            2,
            0,
            vec![z.clone()],
            [1].into(),
            [PdaTransition {
                from: 0,
                to: 1,
                input: Some("x".into()),
                pop: z.clone(),
                push: vec![z],
            }],
            PdaAcceptance::FinalState,
        )
        .unwrap();
        let grammar = machine.to_cfg(100).unwrap();
        assert!(grammar.cyk_accepts(&["x"]));
        assert!(!grammar.cyk_accepts(&["x", "x"]));
        assert_eq!(machine.to_cfg(1), Err(CfgError::PdaConversionLimit));
    }
}
