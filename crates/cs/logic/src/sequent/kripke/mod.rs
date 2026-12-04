//! Independent verification of finite Kripke models.

use std::collections::BTreeSet;

use super::{ModalFormula, Sequent, SequentLogic, validate_formula, validate_sequent};
use crate::{Budget, LogicError, LogicLimits};

/// A nonempty finite Kripke model with worlds numbered from zero.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct KripkeModel {
    /// Square relation matrix: `accessibility[w][v]` means `w` accesses `v`.
    pub accessibility: Vec<Vec<bool>>,
    /// At each world, the set of atoms true there. Other atoms are false.
    pub valuations: Vec<BTreeSet<String>>,
    /// The world at which to check a countermodel; it need not reach all worlds.
    pub root: usize,
}

/// Evaluate a formula at `world` in a valid model of `logic`.
///
/// Malformed inputs, including violations of the frame or valuation conditions,
/// return [`LogicError::InvalidInput`].
pub fn evaluate_kripke(
    formula: &ModalFormula,
    model: &KripkeModel,
    world: usize,
    logic: SequentLogic,
    limits: &LogicLimits,
) -> Result<bool, LogicError> {
    if world >= model.accessibility.len() {
        return Err(LogicError::InvalidInput(
            "world index is out of range".into(),
        ));
    }
    let mut budget = Budget::new(limits);
    check_shape(model, &mut budget)?;
    validate_formula(formula, logic, &mut budget)?;
    if !frame_satisfies(model, logic, &mut budget)? {
        return Err(LogicError::InvalidInput(
            "Kripke model violates the frame or valuation conditions".into(),
        ));
    }
    Evaluator {
        model,
        logic,
        budget: &mut budget,
    }
    .holds(formula, world, 1)
}

/// Check the model conditions for `logic`. Classical and K impose no relation
/// constraint; T requires reflexivity, S4 a preorder, S5 an equivalence relation,
/// and intuitionistic logic a preorder with hereditary valuations.
///
/// Malformed dimensions and root indices are errors. Violated frame or
/// valuation conditions return `Ok(false)`.
pub fn verify_frame(
    model: &KripkeModel,
    logic: SequentLogic,
    limits: &LogicLimits,
) -> Result<bool, LogicError> {
    let mut budget = Budget::new(limits);
    check_shape(model, &mut budget)?;
    frame_satisfies(model, logic, &mut budget)
}

/// Check that the model is valid for `logic` and that at its root every
/// antecedent is true and every succedent is false.
///
/// A well-shaped model that violates frame or valuation conditions is not a
/// countermodel. Malformed inputs and exhausted budgets are errors.
pub fn verify_countermodel(
    sequent: &Sequent,
    model: &KripkeModel,
    logic: SequentLogic,
    limits: &LogicLimits,
) -> Result<bool, LogicError> {
    let mut budget = Budget::new(limits);
    validate_sequent(sequent, logic, &mut budget)?;
    checks_countermodel(sequent, model, logic, &mut budget)
}

pub(super) fn checks_countermodel(
    sequent: &Sequent,
    model: &KripkeModel,
    logic: SequentLogic,
    budget: &mut Budget,
) -> Result<bool, LogicError> {
    check_shape(model, budget)?;
    if !frame_satisfies(model, logic, budget)? {
        return Ok(false);
    }
    refutes(sequent, model, logic, budget)
}

fn refutes(
    sequent: &Sequent,
    model: &KripkeModel,
    logic: SequentLogic,
    budget: &mut Budget,
) -> Result<bool, LogicError> {
    let mut evaluator = Evaluator {
        model,
        logic,
        budget,
    };
    for formula in &sequent.antecedent {
        if !evaluator.holds(formula, model.root, 1)? {
            return Ok(false);
        }
    }
    for formula in &sequent.succedent {
        if evaluator.holds(formula, model.root, 1)? {
            return Ok(false);
        }
    }
    Ok(true)
}

fn check_shape(model: &KripkeModel, budget: &mut Budget) -> Result<(), LogicError> {
    let worlds = model.accessibility.len();
    if worlds == 0 || model.valuations.len() != worlds || model.root >= worlds {
        return Err(LogicError::InvalidInput(
            "Kripke model requires a nonempty frame, one valuation per world, and a valid root"
                .into(),
        ));
    }
    budget.charge(worlds)?;
    const SIZE_ERROR: LogicError = LogicError::LimitExceeded("Kripke model size");
    let mut size = worlds.checked_mul(worlds).ok_or(SIZE_ERROR)?;
    for (row, valuation) in model.accessibility.iter().zip(&model.valuations) {
        if row.len() != worlds {
            return Err(LogicError::InvalidInput(
                "Kripke accessibility matrix must be square".into(),
            ));
        }
        size = size.checked_add(valuation.len()).ok_or(SIZE_ERROR)?;
    }
    budget.nodes(size)
}

fn frame_satisfies(
    model: &KripkeModel,
    logic: SequentLogic,
    budget: &mut Budget,
) -> Result<bool, LogicError> {
    if matches!(logic, SequentLogic::Classical | SequentLogic::K) {
        return Ok(true);
    }
    for (world, row) in model.accessibility.iter().enumerate() {
        budget.tick()?;
        if !row[world] {
            return Ok(false);
        }
    }
    if matches!(logic, SequentLogic::T) {
        return Ok(true);
    }

    let symmetric = matches!(logic, SequentLogic::S5);
    let hereditary = matches!(logic, SequentLogic::Intuitionistic);
    for (world, row) in model.accessibility.iter().enumerate() {
        for (next, &accessible) in row.iter().enumerate() {
            budget.tick()?;
            if !accessible || world == next {
                continue;
            }
            let next_row = &model.accessibility[next];
            if symmetric && !next_row[world] {
                return Ok(false);
            }
            for (&from_next, &from_world) in next_row.iter().zip(row) {
                budget.tick()?;
                if from_next && !from_world {
                    return Ok(false);
                }
            }
            if hereditary
                && !valuation_persists(&model.valuations[world], &model.valuations[next], budget)?
            {
                return Ok(false);
            }
        }
    }
    Ok(true)
}

fn valuation_persists(
    earlier: &BTreeSet<String>,
    later: &BTreeSet<String>,
    budget: &mut Budget,
) -> Result<bool, LogicError> {
    if earlier.len() > later.len() {
        return Ok(false);
    }
    for atom in earlier {
        if !atom_holds(later, atom, budget)? {
            return Ok(false);
        }
    }
    Ok(true)
}

fn atom_holds(
    valuation: &BTreeSet<String>,
    atom: &str,
    budget: &mut Budget,
) -> Result<bool, LogicError> {
    budget.charge(atom.len().max(1))?;
    Ok(valuation.contains(atom))
}

struct Evaluator<'a> {
    model: &'a KripkeModel,
    logic: SequentLogic,
    budget: &'a mut Budget,
}

impl Evaluator<'_> {
    fn holds(
        &mut self,
        formula: &ModalFormula,
        world: usize,
        depth: usize,
    ) -> Result<bool, LogicError> {
        self.budget.depth(depth)?;
        self.budget.tick()?;
        let child = depth + 1;
        let intuitionistic = matches!(self.logic, SequentLogic::Intuitionistic);
        Ok(match formula {
            ModalFormula::Atom(atom) => {
                atom_holds(&self.model.valuations[world], atom, self.budget)?
            }
            ModalFormula::Bot => false,
            ModalFormula::Top => true,
            ModalFormula::Not(a) if intuitionistic => {
                !self.some_accessible(world, |this, next| this.holds(a, next, child))?
            }
            ModalFormula::Imp(a, b) if intuitionistic => !self
                .some_accessible(world, |this, next| {
                    Ok(this.holds(a, next, child)? && !this.holds(b, next, child)?)
                })?,
            ModalFormula::Iff(a, b) if intuitionistic => !self
                .some_accessible(world, |this, next| {
                    Ok(this.holds(a, next, child)? != this.holds(b, next, child)?)
                })?,
            ModalFormula::Not(a) => !self.holds(a, world, child)?,
            ModalFormula::And(a, b) => {
                self.holds(a, world, child)? && self.holds(b, world, child)?
            }
            ModalFormula::Or(a, b) => {
                self.holds(a, world, child)? || self.holds(b, world, child)?
            }
            ModalFormula::Imp(a, b) => {
                !self.holds(a, world, child)? || self.holds(b, world, child)?
            }
            ModalFormula::Iff(a, b) => {
                self.holds(a, world, child)? == self.holds(b, world, child)?
            }
            ModalFormula::Box(a) => {
                !self.some_accessible(world, |this, next| Ok(!this.holds(a, next, child)?))?
            }
            ModalFormula::Diamond(a) => {
                self.some_accessible(world, |this, next| this.holds(a, next, child))?
            }
        })
    }

    fn some_accessible(
        &mut self,
        world: usize,
        mut predicate: impl FnMut(&mut Self, usize) -> Result<bool, LogicError>,
    ) -> Result<bool, LogicError> {
        for (next, &accessible) in self.model.accessibility[world].iter().enumerate() {
            self.budget.tick()?;
            if accessible && predicate(self, next)? {
                return Ok(true);
            }
        }
        Ok(false)
    }
}

#[cfg(test)]
mod tests;
