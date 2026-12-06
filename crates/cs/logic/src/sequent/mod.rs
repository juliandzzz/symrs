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
mod tests {
    use std::collections::BTreeSet;

    use super::{
        InferenceRule, KripkeModel, ModalFormula as F, ModalRule, ModalStep, ProofTree, Sequent,
        SequentLogic as L, SequentResult, decide, evaluate_kripke, prove, verify_countermodel,
        verify_frame, verify_proof,
    };
    use crate::{LogicError, LogicLimits};

    #[test]
    fn classical_and_intuitionistic_proof_search_differ() {
        let (p, q, _) = atoms();
        let excluded_middle = Sequent::goal(binary(F::Or, p.clone(), neg(p.clone())));
        assert_proof(&excluded_middle, L::Classical);
        let model = assert_countermodel(&excluded_middle, L::Intuitionistic);
        assert!(model.valuations.len() >= 2);

        let peirce = Sequent::goal(imp(imp(imp(p.clone(), q), p.clone()), p));
        assert_proof(&peirce, L::Classical);
        assert_countermodel(&peirce, L::Intuitionistic);
    }

    #[test]
    fn intuitionistic_countermodel_avoids_unneeded_witnesses() {
        let p = F::atom("p");
        let goal = (0..6).fold(binary(F::Or, p.clone(), neg(p)), |goal, i| {
            let q = F::atom(format!("q{i}"));
            binary(F::Or, goal, binary(F::And, q.clone(), neg(q)))
        });
        let model = assert_countermodel(&Sequent::goal(goal), L::Intuitionistic);
        assert_eq!(model.valuations.len(), 2);
    }

    #[test]
    fn terminating_intuitionistic_implication_rules_cover_all_principal_shapes() {
        let (p, q, r) = atoms();
        let sequents = [
            from([p.clone(), imp(p.clone(), q.clone())], q.clone()),
            from(
                [imp(binary(F::And, p.clone(), q.clone()), r.clone())],
                imp(p.clone(), imp(q.clone(), r.clone())),
            ),
            from(
                [imp(binary(F::Or, p.clone(), q.clone()), r.clone())],
                binary(F::And, imp(p.clone(), r.clone()), imp(q.clone(), r.clone())),
            ),
            from([imp(imp(p.clone(), q.clone()), r.clone()), q], r),
            from([imp(F::Top, p.clone())], p.clone()),
            from([neg(F::Bot)], F::Top),
            from([binary(F::Iff, p.clone(), F::Top)], p.clone()),
            from([imp(neg(p.clone()), F::Bot)], neg(neg(p))),
        ];
        for sequent in sequents {
            assert_proof(&sequent, L::Intuitionistic);
        }
        let contradiction = Sequent {
            antecedent: vec![F::Bot],
            succedent: vec![],
        };
        assert_proof(&contradiction, L::Classical);
        assert_proof(&contradiction, L::Intuitionistic);
    }

    #[test]
    fn intuitionistic_models_branch_for_independent_future_witnesses() {
        let (p, _, _) = atoms();
        let weak_excluded_middle = Sequent::goal(binary(F::Or, neg(p.clone()), neg(neg(p))));
        let model = assert_countermodel(&weak_excluded_middle, L::Intuitionistic);
        let cone: Vec<_> = (0..model.valuations.len())
            .filter(|&w| model.accessibility[model.root][w])
            .collect();
        assert!(cone.iter().any(|&u| {
            cone.iter()
                .any(|&v| !model.accessibility[u][v] && !model.accessibility[v][u])
        }));
    }

    #[test]
    fn propositional_proof_replay_rejects_missing_premises_and_changed_conclusion() {
        let (p, q, _) = atoms();
        let theorem = Sequent::goal(imp(p.clone(), p));
        let mut proof = assert_proof(&theorem, L::Intuitionistic);
        let limits = LogicLimits::default();
        assert!(!verify_proof(&Sequent::goal(q), &proof, L::Intuitionistic, &limits).unwrap());
        assert!(!proof.premises.is_empty());
        proof.premises.clear();
        assert!(!verify_proof(&theorem, &proof, L::Intuitionistic, &limits).unwrap());
    }

    #[test]
    fn modal_axioms_separate_the_supported_frame_classes() {
        let (p, q, _) = atoms();
        let k = Sequent::goal(imp(
            boxed(imp(p.clone(), q.clone())),
            imp(boxed(p.clone()), boxed(q)),
        ));
        let duality = Sequent::goal(binary(
            F::Iff,
            diamond(p.clone()),
            neg(boxed(neg(p.clone()))),
        ));
        let t = Sequent::goal(imp(boxed(p.clone()), p.clone()));
        let four = Sequent::goal(imp(boxed(p.clone()), boxed(boxed(p.clone()))));
        let five = Sequent::goal(imp(diamond(p.clone()), boxed(diamond(p.clone()))));
        let b = Sequent::goal(imp(p.clone(), boxed(diamond(p.clone()))));
        let not_necessary = from([p.clone()], boxed(p));
        for logic in [L::K, L::T, L::S4, L::S5] {
            assert_proof(&k, logic);
            assert_proof(&duality, logic);
            assert_countermodel(&not_necessary, logic);
        }
        assert_countermodel(&t, L::K);
        for logic in [L::T, L::S4, L::S5] {
            assert_proof(&t, logic);
        }
        let model = assert_countermodel(&four, L::T);
        assert!(model.valuations.len() >= 3);
        assert_proof(&four, L::S4);
        assert_proof(&four, L::S5);
        assert_countermodel(&five, L::S4);
        assert_countermodel(&b, L::S4);
        assert_proof(&five, L::S5);
        assert_proof(&b, L::S5);
    }

    #[test]
    fn s4_countermodel_can_redirect_blocked_witnesses_into_a_cycle() {
        let (p, _, _) = atoms();
        let forever_both = boxed(binary(F::And, diamond(p.clone()), diamond(neg(p.clone()))));
        let sequent = from([forever_both], p);
        let model = assert_countermodel(&sequent, L::S4);
        assert!(model.accessibility.iter().enumerate().any(|(u, row)| {
            row.iter()
                .enumerate()
                .any(|(v, &connected)| u != v && connected && model.accessibility[v][u])
        }));
    }

    #[test]
    fn modal_proof_replay_rejects_truncation_and_invalid_indices() {
        let (p, _, _) = atoms();
        let theorem = Sequent::goal(imp(boxed(p.clone()), p));
        let mut proof = assert_proof(&theorem, L::T);
        let limits = LogicLimits::default();
        assert!(!verify_proof(&theorem, &proof, L::K, &limits).unwrap());
        let InferenceRule::Modal(ModalRule::Tableau { steps }) = &mut proof.rule else {
            panic!("expected a labelled modal tableau");
        };
        let original = steps[0];
        steps[0] = ModalStep::Close {
            world: usize::MAX,
            fact: usize::MAX,
        };
        assert!(!verify_proof(&theorem, &proof, L::T, &limits).unwrap());
        let InferenceRule::Modal(ModalRule::Tableau { steps }) = &mut proof.rule else {
            unreachable!();
        };
        steps[0] = original;
        steps.pop().expect("nontrivial proof has steps");
        assert!(!verify_proof(&theorem, &proof, L::T, &limits).unwrap());
    }

    #[test]
    fn proofs_and_models_obey_syntax_and_budget_boundaries() {
        let (p, q, _) = atoms();
        let theorem = Sequent::goal(imp(p.clone(), p.clone()));
        for limits in [
            LogicLimits {
                max_steps: 1,
                ..LogicLimits::default()
            },
            LogicLimits {
                max_nodes: 1,
                ..LogicLimits::default()
            },
            LogicLimits {
                max_depth: 1,
                ..LogicLimits::default()
            },
        ] {
            for logic in [L::Classical, L::Intuitionistic, L::K, L::T, L::S4, L::S5] {
                assert!(matches!(
                    prove(&theorem, logic, &limits),
                    Err(LogicError::LimitExceeded(_))
                ));
                assert!(matches!(
                    decide(&theorem, logic, &limits),
                    Err(LogicError::LimitExceeded(_))
                ));
            }
        }
        let limits = LogicLimits::default();
        let modal = Sequent::goal(boxed(p.clone()));
        assert!(matches!(
            prove(&modal, L::Intuitionistic, &limits),
            Err(LogicError::InvalidInput(_))
        ));
        let multi = Sequent {
            antecedent: vec![],
            succedent: vec![p.clone(), q],
        };
        assert!(matches!(
            prove(&multi, L::Intuitionistic, &limits),
            Err(LogicError::InvalidInput(_))
        ));

        let empty = Sequent {
            antecedent: vec![],
            succedent: vec![],
        };
        for logic in [L::Classical, L::Intuitionistic, L::K, L::T, L::S4, L::S5] {
            assert_countermodel(&empty, logic);
            assert_countermodel(&Sequent::goal(p.clone()), logic);
        }
    }

    #[test]
    fn small_propositional_suite_matches_boolean_truth_tables() {
        let (p, q, _) = atoms();
        let leaves = [p, q, F::Top, F::Bot];
        let mut formulas = leaves.to_vec();
        for a in &leaves {
            formulas.push(neg(a.clone()));
            for b in &leaves {
                for connective in [F::And, F::Or, F::Imp, F::Iff] {
                    formulas.push(binary(connective, a.clone(), b.clone()));
                }
            }
        }
        let models: Vec<_> = [vec![], vec!["p"], vec!["q"], vec!["p", "q"]]
            .into_iter()
            .map(|atoms| KripkeModel {
                accessibility: vec![vec![true]],
                valuations: vec![
                    atoms
                        .into_iter()
                        .map(str::to_owned)
                        .collect::<BTreeSet<_>>(),
                ],
                root: 0,
            })
            .collect();
        let limits = LogicLimits::default();
        for formula in &formulas {
            let valid = models
                .iter()
                .all(|model| evaluate_kripke(formula, model, 0, L::Classical, &limits).unwrap());
            let sequent = Sequent::goal(formula.clone());
            if valid {
                assert_proof(&sequent, L::Classical);
            } else {
                assert_countermodel(&sequent, L::Classical);
                assert_countermodel(&sequent, L::Intuitionistic);
            }
        }
    }

    fn assert_proof(sequent: &Sequent, logic: L) -> ProofTree {
        let limits = LogicLimits::default();
        let proof = prove(sequent, logic, &limits)
            .unwrap()
            .unwrap_or_else(|| panic!("missing {logic:?} proof for {sequent:?}"));
        assert!(verify_proof(sequent, &proof, logic, &limits).unwrap());
        proof
    }

    fn assert_countermodel(sequent: &Sequent, logic: L) -> KripkeModel {
        let limits = LogicLimits::default();
        let result = decide(sequent, logic, &limits)
            .unwrap_or_else(|err| panic!("{logic:?} decision failed for {sequent:?}: {err}"));
        let SequentResult::Countermodel(model) = result else {
            panic!("expected {logic:?} countermodel for {sequent:?}");
        };
        assert!(verify_frame(&model, logic, &limits).unwrap());
        assert!(verify_countermodel(sequent, &model, logic, &limits).unwrap());
        assert!(prove(sequent, logic, &limits).unwrap().is_none());
        model
    }

    fn atoms() -> (F, F, F) {
        (F::atom("p"), F::atom("q"), F::atom("r"))
    }

    fn from<const N: usize>(antecedent: [F; N], conclusion: F) -> Sequent {
        Sequent {
            antecedent: Vec::from(antecedent),
            succedent: vec![conclusion],
        }
    }

    fn binary(operator: impl FnOnce(Box<F>, Box<F>) -> F, a: F, b: F) -> F {
        operator(Box::new(a), Box::new(b))
    }

    fn imp(a: F, b: F) -> F {
        binary(F::Imp, a, b)
    }

    fn neg(a: F) -> F {
        F::Not(Box::new(a))
    }

    fn boxed(a: F) -> F {
        F::Box(Box::new(a))
    }

    fn diamond(a: F) -> F {
        F::Diamond(Box::new(a))
    }
}
