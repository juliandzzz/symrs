//! Discrimination tree for matching and unification over ranked terms.

use std::collections::{BTreeMap, BTreeSet};

use super::{Rule, Term};
use crate::{Budget, Result};

#[derive(Default)]
pub(super) struct Index {
    nodes: Vec<Node>,
}

#[derive(Default)]
struct Node {
    symbols: BTreeMap<String, (usize, usize)>,
    wildcard: Option<usize>,
    // A query variable in unification consumes exactly one *indexed*
    // subtree, whatever its depth. Jump directly to its continuations.
    exits: BTreeSet<usize>,
    rules: Vec<usize>,
}

#[derive(Clone, Copy)]
pub(super) enum Query {
    Match,
    Unify,
}

impl Index {
    pub(super) fn build(rules: &[Rule], budget: &mut Budget) -> Result<Self> {
        let mut index = Self::default();
        for (number, rule) in rules.iter().enumerate() {
            index.insert(number, rule.lhs(), budget)?;
        }
        Ok(index)
    }

    pub(super) fn insert(&mut self, number: usize, lhs: &Term, budget: &mut Budget) -> Result<()> {
        if self.nodes.is_empty() {
            self.nodes.push(Node::default());
        }
        let end = self.add(0, lhs, budget)?;
        self.nodes[end].rules.push(number);
        Ok(())
    }

    pub(super) fn candidates(
        &self,
        term: &Term,
        query: Query,
        budget: &mut Budget,
    ) -> Result<Vec<usize>> {
        let mut states = Vec::new();
        if !self.nodes.is_empty() {
            self.follow(0, term, query, &mut states, budget)?;
        }
        let mut hits = Vec::new();
        for state in states {
            let rules = &self.nodes[state].rules;
            budget.charge(rules.len())?;
            hits.extend_from_slice(rules);
        }
        // Exact and wildcard paths can interleave in original rule order.
        hits.sort_unstable();
        Ok(hits)
    }

    fn add(&mut self, from: usize, term: &Term, budget: &mut Budget) -> Result<usize> {
        budget.tick()?;
        let edge = match term {
            Term::Var(_) => self.nodes[from].wildcard,
            Term::App(name, args) => {
                budget.charge(name.len())?;
                self.nodes[from].symbols.get(name).map(|&(arity, to)| {
                    debug_assert_eq!(args.len(), arity);
                    to
                })
            }
        };
        let mut end = if let Some(existing) = edge {
            existing
        } else {
            let to = self.nodes.len();
            budget.nodes(to)?;
            self.nodes.push(Node::default());
            match term {
                Term::Var(_) => self.nodes[from].wildcard = Some(to),
                Term::App(name, args) => {
                    self.nodes[from]
                        .symbols
                        .insert(name.clone(), (args.len(), to));
                }
            }
            to
        };
        if let Term::App(_, args) = term {
            for arg in args {
                end = self.add(end, arg, budget)?;
            }
        }
        self.nodes[from].exits.insert(end);
        Ok(end)
    }

    fn follow(
        &self,
        from: usize,
        term: &Term,
        query: Query,
        states: &mut Vec<usize>,
        budget: &mut Budget,
    ) -> Result<()> {
        budget.tick()?;
        let node = &self.nodes[from];
        if matches!((term, query), (Term::Var(_), Query::Unify)) {
            budget.charge(node.exits.len())?;
            states.extend(&node.exits);
            return Ok(());
        }
        states.extend(node.wildcard);
        let Term::App(name, args) = term else {
            return Ok(());
        };
        budget.charge(name.len())?;
        let Some(&(arity, next)) = node.symbols.get(name) else {
            return Ok(());
        };
        if arity != args.len() {
            return Ok(());
        }
        // The tail is a frontier of trie states after each argument; recursion
        // follows term depth, not the length of the flattened pattern.
        let start = states.len();
        states.push(next);
        for arg in args {
            let end = states.len();
            for slot in start..end {
                self.follow(states[slot], arg, query, states, budget)?;
            }
            states.drain(start..end);
            if states.len() == start {
                break;
            }
        }
        Ok(())
    }
}
