//! Propositional countermodels from locally consistent truth types.
//!
//! In intuitionistic mode every successor preserves the true subformulas of
//! its parent. A false implication, negation, or equivalence has a local
//! witness or demands a strict extension of the truth type. This lets each
//! demanding formula be witnessed in a separate subtree without weakening
//! the obligations of earlier worlds.

use std::collections::{BTreeMap, BTreeSet};

use super::{KripkeModel, ModalFormula, Sequent, SequentLogic};
use crate::{Budget, LogicError};

pub(super) fn construct(
    sequent: &Sequent,
    logic: SequentLogic,
    budget: &mut Budget,
) -> Result<Option<KripkeModel>, LogicError> {
    let mut index = FormulaIndex::default();
    let mut signs = Vec::new();
    for (sign, side) in [(true, &sequent.antecedent), (false, &sequent.succedent)] {
        for formula in side {
            signs.push((index.insert(formula, budget)?, sign));
        }
    }
    let mut required = vec![None; index.nodes.len()];
    for (id, sign) in signs {
        if required[id] == Some(!sign) {
            return Ok(None);
        }
        required[id] = Some(sign);
    }

    let mut search = Search {
        nodes: &index.nodes,
        intuitionistic: logic == SequentLogic::Intuitionistic,
        worlds: Vec::new(),
    };
    if !search.world(&required, None, 1, budget)? {
        return Ok(None);
    }
    Ok(Some(search.into_model(budget)?))
}

#[derive(Clone, Copy, Eq, Ord, PartialEq, PartialOrd)]
enum Node<'a> {
    Atom(&'a str),
    Bottom,
    Top,
    Not(usize),
    And(usize, usize),
    Or(usize, usize),
    Imp(usize, usize),
    Iff(usize, usize),
}

#[derive(Default)]
struct FormulaIndex<'a> {
    by_node: BTreeMap<Node<'a>, usize>,
    nodes: Vec<Node<'a>>,
}

impl<'a> FormulaIndex<'a> {
    fn insert(
        &mut self,
        formula: &'a ModalFormula,
        budget: &mut Budget,
    ) -> Result<usize, LogicError> {
        use ModalFormula as F;
        budget.tick()?;
        let node = match formula {
            F::Atom(name) => {
                budget.charge(name.len())?;
                Node::Atom(name)
            }
            F::Bot => Node::Bottom,
            F::Top => Node::Top,
            F::Not(a) => Node::Not(self.insert(a, budget)?),
            F::And(a, b) => Node::And(self.insert(a, budget)?, self.insert(b, budget)?),
            F::Or(a, b) => Node::Or(self.insert(a, budget)?, self.insert(b, budget)?),
            F::Imp(a, b) => Node::Imp(self.insert(a, budget)?, self.insert(b, budget)?),
            F::Iff(a, b) => Node::Iff(self.insert(a, budget)?, self.insert(b, budget)?),
            F::Box(_) | F::Diamond(_) => unreachable!("propositional input has been validated"),
        };
        if let Some(&id) = self.by_node.get(&node) {
            return Ok(id);
        }
        let id = self.nodes.len();
        budget.nodes(id + 1)?;
        self.nodes.push(node);
        self.by_node.insert(node, id);
        Ok(id)
    }
}

struct World {
    parent: Option<usize>,
    atoms: BTreeSet<String>,
}

struct Search<'a> {
    nodes: &'a [Node<'a>],
    intuitionistic: bool,
    worlds: Vec<World>,
}

impl Search<'_> {
    fn world(
        &mut self,
        required: &[Option<bool>],
        parent: Option<usize>,
        depth: usize,
        budget: &mut Budget,
    ) -> Result<bool, LogicError> {
        budget.depth(depth)?;
        budget.charge(required.len())?;
        let mut assignments = Assignments::new(required);
        let index = self.worlds.len();
        while let Some(truth) = assignments.next(self.nodes, self.intuitionistic, budget)? {
            budget.nodes(index + 1)?;
            let atoms = self.atoms(truth, budget)?;
            self.worlds.push(World { parent, atoms });
            if !self.intuitionistic || self.witnesses(truth, index, depth, budget)? {
                return Ok(true);
            }
            self.worlds.truncate(index);
        }
        Ok(false)
    }

    fn witnesses(
        &mut self,
        truth: &[bool],
        parent: usize,
        depth: usize,
        budget: &mut Budget,
    ) -> Result<bool, LogicError> {
        for (id, &node) in self.nodes.iter().enumerate() {
            budget.tick()?;
            if truth[id] {
                continue;
            }
            let found = match node {
                Node::Not(a) if !truth[a] => {
                    self.successor(truth, a, None, parent, depth, budget)?
                }
                Node::Imp(a, b) if !truth[a] => {
                    self.successor(truth, a, Some(b), parent, depth, budget)?
                }
                Node::Iff(a, b) if truth[a] == truth[b] => {
                    self.successor(truth, a, Some(b), parent, depth, budget)?
                        || self.successor(truth, b, Some(a), parent, depth, budget)?
                }
                _ => true,
            };
            if !found {
                return Ok(false);
            }
        }
        Ok(true)
    }

    /// Retaining every true subformula gives persistence. A missing witness
    /// always forces a new true subformula, so recursion cannot revisit a type.
    fn successor(
        &mut self,
        truth: &[bool],
        force: usize,
        refute: Option<usize>,
        parent: usize,
        depth: usize,
        budget: &mut Budget,
    ) -> Result<bool, LogicError> {
        if refute.is_some_and(|id| truth[id] || id == force) {
            return Ok(false);
        }
        debug_assert!(!truth[force]);
        budget.charge(truth.len())?;
        let mut required: Vec<_> = truth.iter().map(|&bit| bit.then_some(true)).collect();
        required[force] = Some(true);
        if let Some(id) = refute {
            required[id] = Some(false);
        }
        self.world(&required, Some(parent), depth + 1, budget)
    }

    fn atoms(&self, truth: &[bool], budget: &mut Budget) -> Result<BTreeSet<String>, LogicError> {
        budget.charge(truth.len())?;
        let mut atoms = BTreeSet::new();
        for (&node, &holds) in self.nodes.iter().zip(truth) {
            if let (Node::Atom(name), true) = (node, holds) {
                budget.charge(name.len())?;
                atoms.insert(name.to_owned());
            }
        }
        Ok(atoms)
    }

    fn into_model(self, budget: &mut Budget) -> Result<KripkeModel, LogicError> {
        let count = self.worlds.len();
        const SIZE_ERROR: LogicError = LogicError::LimitExceeded("Kripke model size");
        let cells = count.checked_mul(count).ok_or(SIZE_ERROR)?;
        let nodes = self.worlds.iter().try_fold(cells, |size, world| {
            size.checked_add(world.atoms.len()).ok_or(SIZE_ERROR)
        })?;
        budget.nodes(nodes)?;
        budget.charge(cells)?;

        // The DFS stores each subtree contiguously, so descendants form an interval.
        let mut subtree_end: Vec<_> = (1..=count).collect();
        for (index, world) in self.worlds.iter().enumerate().rev() {
            if let Some(parent) = world.parent {
                subtree_end[parent] = subtree_end[parent].max(subtree_end[index]);
            }
        }
        let mut accessibility = Vec::with_capacity(count);
        for (index, end) in subtree_end.into_iter().enumerate() {
            budget.charge(end - index)?;
            let mut row = vec![false; count];
            row[index..end].fill(true);
            accessibility.push(row);
        }
        let valuations = self.worlds.into_iter().map(|world| world.atoms).collect();
        Ok(KripkeModel {
            accessibility,
            valuations,
            root: 0,
        })
    }
}

/// Enumerates local choices in subformula order without using the call stack
/// for independent assignment choices. Only Kripke successors add depth.
struct Assignments<'a> {
    required: &'a [Option<bool>],
    truth: Vec<bool>,
    next_choice: Vec<u8>,
    position: Option<usize>,
}

impl<'a> Assignments<'a> {
    fn new(required: &'a [Option<bool>]) -> Self {
        Self {
            required,
            truth: vec![false; required.len()],
            next_choice: vec![0; required.len()],
            position: Some(0),
        }
    }

    fn next(
        &mut self,
        nodes: &[Node<'_>],
        intuitionistic: bool,
        budget: &mut Budget,
    ) -> Result<Option<&[bool]>, LogicError> {
        while let Some(i) = self.position {
            budget.tick()?;
            if i == nodes.len() {
                self.position = i.checked_sub(1);
                return Ok(Some(&self.truth));
            }
            let node = nodes[i];
            let allowed = local_values(node, &self.truth, intuitionistic);
            // Prefer truth for intuitionistic connectives: falsity can demand a successor.
            let preferred = intuitionistic && !matches!(node, Node::Atom(_));
            let value = |choice| preferred ^ (choice == 1);
            if let Some(choice) = (self.next_choice[i]..2).find(|&choice| {
                allowed[usize::from(value(choice))]
                    && self.required[i].is_none_or(|bit| bit == value(choice))
            }) {
                self.truth[i] = value(choice);
                self.next_choice[i] = choice + 1;
                self.position = Some(i + 1);
            } else {
                self.next_choice[i] = 0;
                self.position = i.checked_sub(1);
            }
        }
        Ok(None)
    }
}

fn local_values(node: Node<'_>, truth: &[bool], intuitionistic: bool) -> [bool; 2] {
    let exact = |value: bool| [!value, value];
    match node {
        Node::Atom(_) => [true, true],
        Node::Bottom => exact(false),
        Node::Top => exact(true),
        Node::And(a, b) => exact(truth[a] && truth[b]),
        Node::Or(a, b) => exact(truth[a] || truth[b]),
        Node::Not(a) if intuitionistic => [true, !truth[a]],
        Node::Imp(a, b) if intuitionistic => [!truth[b], !truth[a] || truth[b]],
        Node::Iff(a, b) if intuitionistic => [!truth[a] || !truth[b], truth[a] == truth[b]],
        Node::Not(a) => exact(!truth[a]),
        Node::Imp(a, b) => exact(!truth[a] || truth[b]),
        Node::Iff(a, b) => exact(truth[a] == truth[b]),
    }
}
