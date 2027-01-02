//! Analytic signed tableaux for K, T, S4 and S5. Each branch assumes the left
//! formulas true and the right formulas false at world 0. Propositional
//! steps preserve satisfiability in at least one child; witness steps name
//! an accessible world. Every leaf in a proof must contain a contradiction.
//!
//! K and T pass only strict subformulas across witness edges (T also uses
//! self-edges). S4 instead inherits universal modal facts across witness
//! edges, then uses reflexivity to enforce their operands. Before creating
//! witnesses, search saturates every existing world propositionally and under
//! propagation. In S4 it reuses a world on the current ancestry, including
//! itself, if that world already has the desired operand and all universal
//! modal facts that a fresh witness would inherit. Every such back edge
//! preserves the universals along paths in the reflexive-transitive closure.
//! In S5 the generated cluster is a clique, so one witness per existential
//! signed formula suffices and universal operands are enforced at all worlds.
//! The resulting world labels satisfy their signed facts by induction.
//!
//! K/T witness paths strictly decrease modal nesting. An S4 path cannot
//! repeat a saturated label: the older label would have met the younger
//! world's witness and inheritance requirements before it was created.
//! Only finitely many signed subformula sets can occur; and for any finite
//! collection of worlds, only finitely many saturating moves are possible.
//! Witness reuse is used to build models, never to close proofs.

use std::collections::{BTreeSet, HashMap, HashSet};

use super::{InferenceRule, KripkeModel, ModalFormula, ProofTree, Sequent, SequentLogic};
use crate::{Budget, LogicError};

/// A refutation of the conclusion's signed root assumptions.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum ModalRule {
    /// A preorder traversal: unary steps continue in place, split steps
    /// contain the left branch before the right, and closure ends a branch.
    Tableau { steps: Vec<ModalStep> },
}

/// One labelled tableau inference. World and fact indices are zero-based
/// and local to the branch; new worlds and distinct signed facts are numbered
/// in insertion order. The initial facts are the antecedent in order, then
/// the succedent in order, with opposite signs.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ModalStep {
    /// Close on a falsified constant or complementary facts at one world.
    Close { world: usize, fact: usize },
    /// Expand the indicated propositional fact into one or two branches.
    Propositional { world: usize, fact: usize },
    /// Apply a universal modal fact at the target, subject to the frame rule.
    Propagate {
        source: usize,
        target: usize,
        fact: usize,
    },
    /// Introduce a fresh witness for a true diamond or a false box.
    Witness { world: usize, fact: usize },
}

pub(super) fn prove(
    sequent: &Sequent,
    logic: SequentLogic,
    budget: &mut Budget,
    depth: usize,
) -> Result<Result<ProofTree, KripkeModel>, LogicError> {
    let frame = Frame::for_logic(logic)
        .ok_or_else(|| LogicError::InvalidInput("expected a modal sequent logic".into()))?;
    let (formulas, branch) = initialize(sequent, budget)?;
    let mut steps = Vec::new();
    if let Some(open) = search(branch, &formulas, frame, &mut steps, budget, depth)? {
        return Ok(Err(open.countermodel(&formulas, frame, budget)?));
    }
    Ok(Ok(ProofTree {
        conclusion: sequent.clone(),
        rule: InferenceRule::Modal(ModalRule::Tableau { steps }),
        premises: Vec::new(),
    }))
}

pub(super) fn verify_step(
    proof: &ProofTree,
    logic: SequentLogic,
    budget: &mut Budget,
) -> Result<bool, LogicError> {
    let (Some(frame), InferenceRule::Modal(ModalRule::Tableau { steps })) =
        (Frame::for_logic(logic), &proof.rule)
    else {
        return Ok(false);
    };
    if !proof.premises.is_empty() || steps.is_empty() {
        return Ok(false);
    }
    budget.nodes(steps.len())?;
    let (formulas, branch) = initialize(&proof.conclusion, budget)?;
    let mut remaining = steps.iter();
    Ok(replay(branch, &formulas, frame, &mut remaining, budget, 1)?
        && remaining.as_slice().is_empty())
}

fn search(
    mut branch: Branch,
    formulas: &[Formula<'_>],
    frame: Frame,
    steps: &mut Vec<ModalStep>,
    budget: &mut Budget,
    depth: usize,
) -> Result<Option<Branch>, LogicError> {
    budget.depth(depth)?;
    loop {
        let Some((step, action)) = branch.next_action(formulas, frame, budget)? else {
            return Ok(Some(branch));
        };
        budget.nodes(steps.len() + 1)?;
        budget.tick()?;
        steps.push(step);
        match branch.apply(action, frame, budget)? {
            Applied::Closed => return Ok(None),
            Applied::Continue => {}
            Applied::Split(right) => {
                if let Some(open) = search(branch, formulas, frame, steps, budget, depth + 1)? {
                    return Ok(Some(open));
                }
                return search(right, formulas, frame, steps, budget, depth + 1);
            }
        }
    }
}

fn replay(
    mut branch: Branch,
    formulas: &[Formula<'_>],
    frame: Frame,
    steps: &mut std::slice::Iter<'_, ModalStep>,
    budget: &mut Budget,
    depth: usize,
) -> Result<bool, LogicError> {
    budget.depth(depth)?;
    for step in steps.by_ref() {
        budget.tick()?;
        let Some(action) = branch.action(*step, formulas, frame) else {
            return Ok(false);
        };
        match branch.apply(action, frame, budget)? {
            Applied::Closed => return Ok(true),
            Applied::Continue => {}
            Applied::Split(right) => {
                return Ok(replay(branch, formulas, frame, steps, budget, depth + 1)?
                    && replay(right, formulas, frame, steps, budget, depth + 1)?);
            }
        }
    }
    Ok(false)
}

#[derive(Clone, Copy, Eq, PartialEq)]
enum Frame {
    K,
    T,
    S4,
    S5,
}

impl Frame {
    fn for_logic(logic: SequentLogic) -> Option<Self> {
        match logic {
            SequentLogic::K => Some(Self::K),
            SequentLogic::T => Some(Self::T),
            SequentLogic::S4 => Some(Self::S4),
            SequentLogic::S5 => Some(Self::S5),
            SequentLogic::Classical | SequentLogic::Intuitionistic => None,
        }
    }
}

#[derive(Clone, Default)]
struct Branch {
    worlds: Vec<World>,
    size: usize,
    cluster_witnesses: HashSet<Fact>,
}

#[derive(Clone, Default)]
struct World {
    parent: Option<usize>,
    entries: Vec<Entry>,
    facts: HashSet<Fact>,
}

#[derive(Clone, Copy)]
struct Entry {
    fact: Fact,
    expanded: bool,
}

enum Action {
    Close,
    Propositional {
        world: usize,
        fact: usize,
        left: Add,
        right: Option<Add>,
    },
    Propagate {
        target: usize,
        addition: Fact,
    },
    Witness {
        world: usize,
        fact: usize,
        operand: Fact,
    },
}

enum Applied {
    Closed,
    Continue,
    Split(Branch),
}

impl Branch {
    fn next_action(
        &self,
        formulas: &[Formula<'_>],
        frame: Frame,
        budget: &mut Budget,
    ) -> Result<Option<(ModalStep, Action)>, LogicError> {
        let mut unary = None;
        let mut split = None;
        for (world, label) in self.worlds.iter().enumerate() {
            for fact in 0..label.entries.len() {
                budget.tick()?;
                let close = ModalStep::Close { world, fact };
                if let Some(action) = self.action(close, formulas, frame) {
                    return Ok(Some((close, action)));
                }
                if unary.is_none() {
                    let step = ModalStep::Propositional { world, fact };
                    match self.action(step, formulas, frame) {
                        Some(action @ Action::Propositional { right: None, .. }) => {
                            unary = Some((step, action))
                        }
                        Some(action) if split.is_none() => split = Some((step, action)),
                        _ => {}
                    }
                }
            }
        }
        if unary.is_some() {
            return Ok(unary);
        }

        let cluster = if frame == Frame::S5 {
            self.worlds.len()
        } else {
            0
        };
        for (target, label) in self.worlds.iter().enumerate() {
            let local = matches!(frame, Frame::T | Frame::S4).then_some(target);
            let parent = label.parent.filter(|_| frame != Frame::S5);
            for source in (0..cluster).chain(local).chain(parent) {
                for fact in 0..self.worlds[source].entries.len() {
                    budget.tick()?;
                    let step = ModalStep::Propagate {
                        source,
                        target,
                        fact,
                    };
                    if let Some(action) = self.action(step, formulas, frame) {
                        return Ok(Some((step, action)));
                    }
                }
            }
        }
        if split.is_some() {
            return Ok(split);
        }

        for (world, label) in self.worlds.iter().enumerate() {
            for fact in 0..label.entries.len() {
                budget.tick()?;
                let step = ModalStep::Witness { world, fact };
                if let Some(action @ Action::Witness { operand, .. }) =
                    self.action(step, formulas, frame)
                    && (frame != Frame::S4
                        || self.s4_witness(world, operand, formulas, budget)?.is_none())
                {
                    return Ok(Some((step, action)));
                }
            }
        }
        Ok(None)
    }

    fn action(&self, step: ModalStep, formulas: &[Formula<'_>], frame: Frame) -> Option<Action> {
        let (world, fact) = match step {
            ModalStep::Close { world, fact }
            | ModalStep::Propositional { world, fact }
            | ModalStep::Witness { world, fact } => (world, fact),
            ModalStep::Propagate { source, fact, .. } => (source, fact),
        };
        let label = self.worlds.get(world)?;
        let entry = label.entries.get(fact)?;
        let signed = entry.fact;
        let formula = formulas[signed.id];
        match step {
            ModalStep::Close { .. } => (matches!(
                (formula, signed.truth),
                (Formula::Bottom, true) | (Formula::Top, false)
            ) || label.facts.contains(&signed.negated()))
            .then_some(Action::Close),
            ModalStep::Propositional { .. } if !entry.expanded => {
                let (left, right) = formula.propositional(signed.truth)?;
                Some(Action::Propositional {
                    world,
                    fact,
                    left,
                    right,
                })
            }
            ModalStep::Propagate { target, .. } => {
                let dest = self.worlds.get(target)?;
                let (ModalQuantifier::Universal, operand) = formula.modal(signed.truth)? else {
                    return None;
                };
                let addition = if frame == Frame::S5 || (frame != Frame::K && world == target) {
                    operand
                } else if dest.parent == Some(world) {
                    if frame == Frame::S4 { signed } else { operand }
                } else {
                    return None;
                };
                (!dest.facts.contains(&addition)).then_some(Action::Propagate { target, addition })
            }
            ModalStep::Witness { .. } if !entry.expanded => {
                let (ModalQuantifier::Existential, operand) = formula.modal(signed.truth)? else {
                    return None;
                };
                (!self.cluster_witnesses.contains(&signed)).then_some(Action::Witness {
                    world,
                    fact,
                    operand,
                })
            }
            _ => None,
        }
    }

    fn apply(
        &mut self,
        action: Action,
        frame: Frame,
        budget: &mut Budget,
    ) -> Result<Applied, LogicError> {
        match action {
            Action::Close => return Ok(Applied::Closed),
            Action::Propositional {
                world,
                fact,
                left,
                right,
            } => {
                self.worlds[world].entries[fact].expanded = true;
                if let Some(right) = right {
                    budget.charge(self.size)?;
                    let mut other = self.clone();
                    other.add_all(world, right, budget)?;
                    self.add_all(world, left, budget)?;
                    return Ok(Applied::Split(other));
                }
                self.add_all(world, left, budget)?;
            }
            Action::Propagate { target, addition } => self.add(target, addition, budget)?,
            Action::Witness {
                world,
                fact,
                operand,
            } => {
                let entry = &mut self.worlds[world].entries[fact];
                entry.expanded = true;
                if frame == Frame::S5 {
                    self.cluster_witnesses.insert(entry.fact);
                }
                let child = self.push_world(Some(world), budget)?;
                self.add(child, operand, budget)?;
            }
        }
        Ok(Applied::Continue)
    }

    fn push_world(&mut self, parent: Option<usize>, budget: &Budget) -> Result<usize, LogicError> {
        budget.nodes(self.size + 1)?;
        let index = self.worlds.len();
        self.worlds.push(World {
            parent,
            ..World::default()
        });
        self.size += 1;
        Ok(index)
    }

    fn add_all(
        &mut self,
        world: usize,
        additions: Add,
        budget: &mut Budget,
    ) -> Result<(), LogicError> {
        match additions {
            Add::One(first) => self.add(world, first, budget),
            Add::Two(first, second) => {
                self.add(world, first, budget)?;
                self.add(world, second, budget)
            }
        }
    }

    fn add(&mut self, world: usize, fact: Fact, budget: &mut Budget) -> Result<(), LogicError> {
        budget.tick()?;
        let label = &mut self.worlds[world];
        if !label.facts.contains(&fact) {
            budget.nodes(self.size + 1)?;
            label.facts.insert(fact);
            label.entries.push(Entry {
                fact,
                expanded: false,
            });
            self.size += 1;
        }
        Ok(())
    }

    fn s4_witness(
        &self,
        world: usize,
        operand: Fact,
        formulas: &[Formula<'_>],
        budget: &mut Budget,
    ) -> Result<Option<usize>, LogicError> {
        let label = &self.worlds[world];
        if label.facts.contains(&operand) {
            return Ok(Some(world));
        }
        let mut ancestor = label.parent;
        while let Some(index) = ancestor {
            budget.tick()?;
            let upper = &self.worlds[index];
            if upper.facts.contains(&operand) {
                budget.charge(label.entries.len())?;
                if label.entries.iter().all(|entry| {
                    let fact = entry.fact;
                    !matches!(
                        formulas[fact.id].modal(fact.truth),
                        Some((ModalQuantifier::Universal, _))
                    ) || upper.facts.contains(&fact)
                }) {
                    return Ok(Some(index));
                }
            }
            ancestor = upper.parent;
        }
        Ok(None)
    }

    fn countermodel(
        self,
        formulas: &[Formula<'_>],
        frame: Frame,
        budget: &mut Budget,
    ) -> Result<KripkeModel, LogicError> {
        let n = self.worlds.len();
        let cells = n
            .checked_mul(n)
            .ok_or(LogicError::LimitExceeded("structure size"))?;
        budget.nodes(cells)?;
        budget.charge(cells)?;
        let mut accessibility = vec![vec![frame == Frame::S5; n]; n];
        match frame {
            Frame::K | Frame::T => {
                for (target, world) in self.worlds.iter().enumerate() {
                    if frame == Frame::T {
                        accessibility[target][target] = true;
                    }
                    if let Some(source) = world.parent {
                        accessibility[source][target] = true;
                    }
                }
            }
            Frame::S4 => {
                let mut edges = vec![Vec::new(); n];
                for (world, label) in self.worlds.iter().enumerate() {
                    if let Some(parent) = label.parent {
                        edges[parent].push(world);
                    }
                    for entry in &label.entries {
                        budget.tick()?;
                        let fact = entry.fact;
                        if !entry.expanded
                            && let Some((ModalQuantifier::Existential, operand)) =
                                formulas[fact.id].modal(fact.truth)
                        {
                            let witness = self
                                .s4_witness(world, operand, formulas, budget)?
                                .ok_or(LogicError::CertificateFailure(
                                    "unwitnessed existential on an open S4 branch",
                                ))?;
                            edges[world].push(witness);
                        }
                    }
                }
                reflexive_transitive_closure(&mut accessibility, &edges, budget)?;
            }
            Frame::S5 => {}
        }
        let mut valuations = Vec::with_capacity(n);
        for label in &self.worlds {
            let mut valuation = BTreeSet::new();
            for entry in &label.entries {
                budget.tick()?;
                if entry.fact.truth
                    && let Formula::Atom(name) = formulas[entry.fact.id]
                {
                    budget.charge(name.len())?;
                    valuation.insert(name.to_owned());
                }
            }
            valuations.push(valuation);
        }
        Ok(KripkeModel {
            accessibility,
            valuations,
            root: 0,
        })
    }
}

fn reflexive_transitive_closure(
    accessibility: &mut [Vec<bool>],
    edges: &[Vec<usize>],
    budget: &mut Budget,
) -> Result<(), LogicError> {
    let mut stack = Vec::with_capacity(edges.len());
    for (world, row) in accessibility.iter_mut().enumerate() {
        row[world] = true;
        stack.push(world);
        while let Some(source) = stack.pop() {
            budget.charge(edges[source].len() + 1)?;
            for &target in &edges[source] {
                if !row[target] {
                    row[target] = true;
                    stack.push(target);
                }
            }
        }
    }
    Ok(())
}

#[derive(Clone, Copy, Eq, Hash, PartialEq)]
struct Fact {
    id: usize,
    truth: bool,
}

impl Fact {
    fn negated(self) -> Self {
        Self {
            truth: !self.truth,
            ..self
        }
    }
}

#[derive(Clone, Copy)]
enum Add {
    One(Fact),
    Two(Fact, Fact),
}

enum ModalQuantifier {
    Universal,
    Existential,
}

#[derive(Clone, Copy, Eq, Hash, PartialEq)]
enum Formula<'a> {
    Atom(&'a str),
    Bottom,
    Top,
    Not(usize),
    And(usize, usize),
    Or(usize, usize),
    Imp(usize, usize),
    Iff(usize, usize),
    Box(usize),
    Diamond(usize),
}

impl Formula<'_> {
    fn propositional(self, truth: bool) -> Option<(Add, Option<Add>)> {
        let same = |id| Fact { id, truth };
        let opposite = |id| Fact { id, truth: !truth };
        Some(match (self, truth) {
            (Self::Not(a), _) => (Add::One(opposite(a)), None),
            (Self::And(a, b), true) | (Self::Or(a, b), false) => (Add::Two(same(a), same(b)), None),
            (Self::And(a, b), false) | (Self::Or(a, b), true) => {
                (Add::One(same(a)), Some(Add::One(same(b))))
            }
            (Self::Imp(a, b), false) => (Add::Two(opposite(a), same(b)), None),
            (Self::Imp(a, b), true) => (Add::One(opposite(a)), Some(Add::One(same(b)))),
            (Self::Iff(a, b), _) => (
                Add::Two(Fact { id: a, truth: true }, same(b)),
                Some(Add::Two(
                    Fact {
                        id: a,
                        truth: false,
                    },
                    opposite(b),
                )),
            ),
            _ => return None,
        })
    }

    fn modal(self, truth: bool) -> Option<(ModalQuantifier, Fact)> {
        match (self, truth) {
            (Self::Box(id), true) | (Self::Diamond(id), false) => {
                Some((ModalQuantifier::Universal, Fact { id, truth }))
            }
            (Self::Box(id), false) | (Self::Diamond(id), true) => {
                Some((ModalQuantifier::Existential, Fact { id, truth }))
            }
            _ => None,
        }
    }
}

fn initialize<'a>(
    sequent: &'a Sequent,
    budget: &mut Budget,
) -> Result<(Vec<Formula<'a>>, Branch), LogicError> {
    let mut interner = Interner::default();
    let mut branch = Branch::default();
    let root = branch.push_world(None, budget)?;
    for (truth, formulas) in [(true, &sequent.antecedent), (false, &sequent.succedent)] {
        for formula in formulas {
            let id = interner.insert(formula, budget, 1)?;
            branch.add(root, Fact { id, truth }, budget)?;
        }
    }
    Ok((interner.formulas, branch))
}

#[derive(Default)]
struct Interner<'a> {
    formulas: Vec<Formula<'a>>,
    ids: HashMap<Formula<'a>, usize>,
}

impl<'a> Interner<'a> {
    fn insert(
        &mut self,
        formula: &'a ModalFormula,
        budget: &mut Budget,
        depth: usize,
    ) -> Result<usize, LogicError> {
        budget.depth(depth)?;
        budget.tick()?;
        let mut child = |sub| self.insert(sub, budget, depth + 1);
        let formula = match formula {
            ModalFormula::Atom(name) => {
                budget.charge(name.len())?;
                Formula::Atom(name)
            }
            ModalFormula::Bot => Formula::Bottom,
            ModalFormula::Top => Formula::Top,
            ModalFormula::Not(a) => Formula::Not(child(a)?),
            ModalFormula::And(a, b) => Formula::And(child(a)?, child(b)?),
            ModalFormula::Or(a, b) => Formula::Or(child(a)?, child(b)?),
            ModalFormula::Imp(a, b) => Formula::Imp(child(a)?, child(b)?),
            ModalFormula::Iff(a, b) => Formula::Iff(child(a)?, child(b)?),
            ModalFormula::Box(a) => Formula::Box(child(a)?),
            ModalFormula::Diamond(a) => Formula::Diamond(child(a)?),
        };
        if let Some(&id) = self.ids.get(&formula) {
            return Ok(id);
        }
        let id = self.formulas.len();
        budget.nodes(id + 1)?;
        self.formulas.push(formula);
        self.ids.insert(formula, id);
        Ok(id)
    }
}
