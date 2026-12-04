//! Propositional and normal modal sequents with replayable proof and model certificates.

mod countermodel;
mod kripke;
mod modal;
mod propositional;

use crate::{Budget, LogicError, LogicLimits};

pub use kripke::{KripkeModel, evaluate_kripke, verify_countermodel, verify_frame};
pub use modal::{ModalRule, ModalStep};
pub use propositional::PropositionalRule;

/// Classical and intuitionistic connectives, with the two normal modalities.
#[derive(Clone, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub enum ModalFormula {
    Atom(String),
    Bot,
    Top,
    Not(Box<Self>),
    And(Box<Self>, Box<Self>),
    Or(Box<Self>, Box<Self>),
    Imp(Box<Self>, Box<Self>),
    Iff(Box<Self>, Box<Self>),
    Box(Box<Self>),
    Diamond(Box<Self>),
}

impl ModalFormula {
    pub fn atom(name: impl Into<String>) -> Self {
        Self::Atom(name.into())
    }
}

/// In classical and modal sequents the right-hand side is disjunctive.
/// In intuitionistic sequents it is empty (falsity) or a single formula.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Sequent {
    pub antecedent: Vec<ModalFormula>,
    pub succedent: Vec<ModalFormula>,
}

impl Sequent {
    /// Asks whether a formula is a theorem, with no undischarged assumptions.
    pub fn goal(formula: ModalFormula) -> Self {
        Self {
            antecedent: Vec::new(),
            succedent: vec![formula],
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SequentLogic {
    Classical,
    Intuitionistic,
    K,
    T,
    S4,
    S5,
}

impl SequentLogic {
    fn is_propositional(self) -> bool {
        matches!(self, Self::Classical | Self::Intuitionistic)
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum InferenceRule {
    Propositional(PropositionalRule),
    Modal(ModalRule),
}

/// The conclusion and declared inference at a proof node. A modal tableau
/// inference carries its compact labelled-sequent derivation in the rule.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ProofTree {
    pub conclusion: Sequent,
    pub rule: InferenceRule,
    pub premises: Vec<Self>,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum SequentResult {
    Proof(ProofTree),
    Countermodel(KripkeModel),
}

/// Searches for a proof. `Ok(None)` means the sequent is invalid, not that a
/// depth, size, or work budget was exhausted.
pub fn prove(
    sequent: &Sequent,
    logic: SequentLogic,
    limits: &LogicLimits,
) -> Result<Option<ProofTree>, LogicError> {
    let mut budget = Budget::new(limits);
    validate_sequent(sequent, logic, &mut budget)?;
    if logic.is_propositional() {
        propositional::prove(sequent, logic, &mut budget, 1)
    } else {
        Ok(modal::prove(sequent, logic, &mut budget, 1)?.ok())
    }
}

/// Returns a proof of validity or a finite Kripke model refuting the sequent.
pub fn decide(
    sequent: &Sequent,
    logic: SequentLogic,
    limits: &LogicLimits,
) -> Result<SequentResult, LogicError> {
    let mut budget = Budget::new(limits);
    validate_sequent(sequent, logic, &mut budget)?;
    let model = if logic.is_propositional() {
        if let Some(proof) = propositional::prove(sequent, logic, &mut budget, 1)? {
            return Ok(SequentResult::Proof(proof));
        }
        countermodel::construct(sequent, logic, &mut budget)?.ok_or(
            LogicError::CertificateFailure("no model for an underivable sequent"),
        )?
    } else {
        match modal::prove(sequent, logic, &mut budget, 1)? {
            Ok(proof) => return Ok(SequentResult::Proof(proof)),
            Err(model) => model,
        }
    };
    if !kripke::checks_countermodel(sequent, &model, logic, &mut budget)? {
        return Err(LogicError::CertificateFailure(
            "generated model does not refute the sequent",
        ));
    }
    Ok(SequentResult::Countermodel(model))
}

/// Checks the declared inference at every node without running proof search.
pub fn verify_proof(
    sequent: &Sequent,
    proof: &ProofTree,
    logic: SequentLogic,
    limits: &LogicLimits,
) -> Result<bool, LogicError> {
    let mut budget = Budget::new(limits);
    validate_sequent(sequent, logic, &mut budget)?;
    let mut nodes = 0;
    Ok(verify_node(proof, logic, &mut budget, &mut nodes, 1)? && proof.conclusion == *sequent)
}

fn verify_node(
    proof: &ProofTree,
    logic: SequentLogic,
    budget: &mut Budget,
    nodes: &mut usize,
    depth: usize,
) -> Result<bool, LogicError> {
    budget.depth(depth)?;
    *nodes += 1;
    budget.nodes(*nodes)?;
    budget.tick()?;
    validate_sequent(&proof.conclusion, logic, budget)?;
    match (&proof.rule, logic) {
        (
            InferenceRule::Propositional(_),
            SequentLogic::Classical | SequentLogic::Intuitionistic,
        ) => {
            if proof.premises.len() > 2 {
                return Ok(false);
            }
            for premise in &proof.premises {
                if !verify_node(premise, logic, budget, nodes, depth + 1)? {
                    return Ok(false);
                }
            }
            propositional::verify_step(proof, logic, budget)
        }
        (
            InferenceRule::Modal(_),
            SequentLogic::K | SequentLogic::T | SequentLogic::S4 | SequentLogic::S5,
        ) => modal::verify_step(proof, logic, budget),
        _ => Ok(false),
    }
}

fn validate_sequent(
    sequent: &Sequent,
    logic: SequentLogic,
    budget: &mut Budget,
) -> Result<(), LogicError> {
    if logic == SequentLogic::Intuitionistic && sequent.succedent.len() > 1 {
        return Err(LogicError::InvalidInput(
            "intuitionistic sequents have at most one succedent formula".into(),
        ));
    }
    let mut nodes = 0;
    for formula in sequent.antecedent.iter().chain(&sequent.succedent) {
        validate_syntax(formula, logic, budget, &mut nodes, 1)?;
    }
    Ok(())
}

fn validate_formula(
    formula: &ModalFormula,
    logic: SequentLogic,
    budget: &mut Budget,
) -> Result<(), LogicError> {
    validate_syntax(formula, logic, budget, &mut 0, 1)
}

fn validate_syntax(
    formula: &ModalFormula,
    logic: SequentLogic,
    budget: &mut Budget,
    nodes: &mut usize,
    depth: usize,
) -> Result<(), LogicError> {
    budget.depth(depth)?;
    *nodes += 1;
    budget.nodes(*nodes)?;
    budget.tick()?;
    use ModalFormula as F;
    match formula {
        F::Atom(name) => budget.charge(name.len()),
        F::Bot | F::Top => Ok(()),
        F::Not(a) => validate_syntax(a, logic, budget, nodes, depth + 1),
        F::Box(a) | F::Diamond(a) => {
            if logic.is_propositional() {
                return Err(LogicError::InvalidInput(
                    "modal formula in propositional logic".into(),
                ));
            }
            validate_syntax(a, logic, budget, nodes, depth + 1)
        }
        F::And(a, b) | F::Or(a, b) | F::Imp(a, b) | F::Iff(a, b) => {
            validate_syntax(a, logic, budget, nodes, depth + 1)?;
            validate_syntax(b, logic, budget, nodes, depth + 1)
        }
    }
}

#[cfg(test)]
mod tests;
