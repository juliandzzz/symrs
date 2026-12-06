//! Deterministic automata and breadth-first search of their derivative product.

use std::collections::{HashMap, HashSet, hash_map::Entry};

use crate::{Budget, LogicError, LogicLimits};

use super::engine::{Engine, Id};

/// A reachable derivative DFA (not necessarily minimal).
#[derive(Clone, Debug)]
pub struct Dfa {
    alphabet: Alphabet,
    states: Vec<State>,
}

impl Dfa {
    /// Number of reachable states.
    pub fn state_count(&self) -> usize {
        self.states.len()
    }

    /// State from which to begin reading a word.
    pub fn start_state(&self) -> usize {
        0
    }

    /// Representatives of the transition columns, in ascending `char` order.
    /// A restricted DFA lists every allowed character; a full DFA may combine
    /// unmentioned characters into one column.
    pub fn alphabet_representatives(&self) -> &[char] {
        &self.alphabet.symbols
    }

    /// If present, the representative of the class containing all characters
    /// that are not listed individually. Every unlisted character uses this
    /// column. Restricted DFAs never have this class.
    pub fn other_char_representative(&self) -> Option<char> {
        self.alphabet
            .other
            .map(|column| self.alphabet.symbols[column])
    }

    /// Returns whether `state` accepts, or `None` for an invalid state index.
    pub fn is_accepting(&self, state: usize) -> Option<bool> {
        Some(self.states.get(state)?.accepting)
    }

    /// Follows the transition on `ch`, or returns `None` for an invalid state
    /// index or for a character outside a restricted DFA's alphabet.
    pub fn transition(&self, state: usize, ch: char) -> Option<usize> {
        let row = self.states.get(state)?;
        let column = self.alphabet.column(ch)?;
        Some(row.transitions[column])
    }

    /// Tests whole-word acceptance. A character outside a restricted DFA's
    /// alphabet rejects the word.
    pub fn is_match(&self, word: &str, limits: &LogicLimits) -> Result<bool, LogicError> {
        let mut budget = Budget::new(limits);
        let cost = self.alphabet.symbols.len().max(1).ilog2() as usize + 1;
        let mut state = self.start_state();
        for ch in word.chars() {
            budget.charge(cost)?;
            let Some(next) = self.transition(state, ch) else {
                return Ok(false);
            };
            state = next;
        }
        Ok(self.states[state].accepting)
    }
}

pub(super) fn build(
    mut engine: Engine,
    start: Id,
    alphabet: Option<&[char]>,
    budget: &mut Budget,
) -> Result<Dfa, LogicError> {
    let alphabet = Alphabet::new(alphabet, &engine, budget)?;
    let mut ids = vec![start];
    let mut indices = HashMap::from([(start, 0)]);
    let mut states = Vec::new();
    while let Some(&state) = ids.get(states.len()) {
        budget.tick()?;
        let width = alphabet.symbols.len();
        budget.nodes((states.len() + 1).saturating_mul(width))?;
        budget.charge(width)?;
        let mut transitions = Vec::with_capacity(width);
        for &ch in &alphabet.symbols {
            let target = engine.derive(state, ch, budget)?;
            let index = match indices.entry(target) {
                Entry::Occupied(entry) => *entry.get(),
                Entry::Vacant(entry) => {
                    let index = ids.len();
                    budget.nodes(index + 1)?;
                    ids.push(target);
                    *entry.insert(index)
                }
            };
            transitions.push(index);
        }
        states.push(State {
            accepting: engine.nullable(state),
            transitions,
        });
    }
    Ok(Dfa { alphabet, states })
}

pub(super) fn counterexample(
    mut engine: Engine,
    start: (Id, Id),
    alphabet: Option<&[char]>,
    budget: &mut Budget,
) -> Result<Option<String>, LogicError> {
    if engine.nullable(start.0) != engine.nullable(start.1) {
        return Ok(Some(String::new()));
    }
    if start.0 == start.1 {
        return Ok(None);
    }
    let alphabet = Alphabet::new(alphabet, &engine, budget)?;
    let mut pairs = vec![Pair {
        ids: start,
        parent: None,
    }];
    let mut visited = HashSet::from([start]);
    let mut cursor = 0;
    while let Some(&Pair {
        ids: (left, right), ..
    }) = pairs.get(cursor)
    {
        budget.tick()?;
        for &ch in &alphabet.symbols {
            let target = (
                engine.derive(left, ch, budget)?,
                engine.derive(right, ch, budget)?,
            );
            if target.0 == target.1 || visited.contains(&target) {
                continue;
            }
            let index = pairs.len();
            budget.nodes(index + 1)?;
            pairs.push(Pair {
                ids: target,
                parent: Some((cursor, ch)),
            });
            if engine.nullable(target.0) != engine.nullable(target.1) {
                return Ok(Some(witness(&pairs, index, budget)?));
            }
            visited.insert(target);
        }
        cursor += 1;
    }
    Ok(None)
}

#[derive(Clone, Debug)]
struct Alphabet {
    symbols: Vec<char>,
    other: Option<usize>,
}

#[derive(Clone, Debug)]
struct State {
    accepting: bool,
    transitions: Vec<usize>,
}

struct Pair {
    ids: (Id, Id),
    parent: Option<(usize, char)>,
}

impl Alphabet {
    fn new(
        restriction: Option<&[char]>,
        engine: &Engine,
        budget: &mut Budget,
    ) -> Result<Self, LogicError> {
        let mut symbols = match restriction {
            Some(alphabet) => {
                budget.nodes(alphabet.len())?;
                budget.charge(alphabet.len())?;
                alphabet.to_vec()
            }
            None => engine.literal_symbols(budget)?,
        };
        let len = symbols.len();
        budget.charge(len.saturating_mul(len.max(1).ilog2() as usize + 1))?;
        symbols.sort_unstable();
        symbols.dedup();
        let mut alphabet = Self {
            symbols,
            other: None,
        };
        if restriction.is_none() {
            alphabet.add_other(budget)?;
        }
        Ok(alphabet)
    }

    fn add_other(&mut self, budget: &mut Budget) -> Result<(), LogicError> {
        // Only equality with a literal can distinguish input characters, and
        // derivatives never introduce new literals. Use the least omitted
        // character to preserve lexicographic witness order.
        let mut scalars = '\0'..=char::MAX;
        for (column, &literal) in self.symbols.iter().enumerate() {
            budget.tick()?;
            let candidate = scalars
                .next()
                .expect("at least one scalar per distinct literal");
            if candidate != literal {
                return self.insert_other(column, candidate, budget);
            }
        }
        if let Some(candidate) = scalars.next() {
            self.insert_other(self.symbols.len(), candidate, budget)?;
        }
        Ok(())
    }

    fn insert_other(
        &mut self,
        column: usize,
        ch: char,
        budget: &mut Budget,
    ) -> Result<(), LogicError> {
        budget.nodes(self.symbols.len() + 1)?;
        budget.charge(self.symbols.len() - column + 1)?;
        self.symbols.insert(column, ch);
        self.other = Some(column);
        Ok(())
    }

    fn column(&self, ch: char) -> Option<usize> {
        self.symbols.binary_search(&ch).ok().or(self.other)
    }
}

fn witness(pairs: &[Pair], mut id: usize, budget: &mut Budget) -> Result<String, LogicError> {
    let mut reverse = Vec::new();
    while let Some((parent, ch)) = pairs[id].parent {
        budget.tick()?;
        reverse.push(ch);
        id = parent;
    }
    budget.charge(reverse.len())?;
    Ok(reverse.into_iter().rev().collect())
}
