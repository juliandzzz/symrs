//! Propositional and normal-modal sequents with replayable proofs and finite Kripke models.

use pyo3::prelude::*;
use pyo3::types::PyModule;
use symrs_logic::LogicLimits;
use symrs_logic::sequent as native;
use symrs_logic::sequent::{
    InferenceRule, KripkeModel, ModalFormula, ModalRule, ModalStep, ProofTree, PropositionalRule,
    Sequent, SequentLogic, SequentResult,
};

use super::PyLogicLimits;
use crate::core::latex::{inline_math, symbol_latex};
use crate::display::html::{details, gentzen_tree, table};
use crate::display::svg::{Arrow, directed_graph_svg};
use crate::support::symrs_error;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyFormula>()?;
    module.add_class::<PySequent>()?;
    module.add_class::<PySequentLogic>()?;
    module.add_class::<PyPropositionalRule>()?;
    module.add_class::<PyModalStep>()?;
    module.add_class::<PyInferenceRule>()?;
    module.add_class::<PyProofTree>()?;
    module.add_class::<PyKripkeModel>()?;
    module.add_class::<PySequentResult>()?;
    module.add_function(wrap_pyfunction!(prove, module)?)?;
    module.add_function(wrap_pyfunction!(decide, module)?)?;
    module.add_function(wrap_pyfunction!(verify_proof, module)?)?;
    module.add_function(wrap_pyfunction!(evaluate_kripke, module)?)?;
    module.add_function(wrap_pyfunction!(verify_frame, module)?)?;
    module.add_function(wrap_pyfunction!(verify_countermodel, module)?)?;
    Ok(())
}

/// An immutable propositional or modal formula.
///
/// Equality is structural, and hashing is consistent with equality.
#[pyclass(frozen, eq, hash, name = "Formula", module = "symrs.logic.sequent")]
#[derive(Clone, PartialEq, Eq, Hash)]
struct PyFormula(ModalFormula);

#[pymethods]
impl PyFormula {
    /// Constructs an atomic proposition from its name.
    #[staticmethod]
    fn atom(name: String) -> Self {
        Self(ModalFormula::atom(name))
    }

    /// Constructs falsity, the empty disjunction.
    #[staticmethod]
    fn bot() -> Self {
        Self(ModalFormula::Bot)
    }

    /// Constructs truth, the empty conjunction.
    #[staticmethod]
    fn top() -> Self {
        Self(ModalFormula::Top)
    }

    /// Constructs negation.
    #[staticmethod]
    fn not_(operand: &Self) -> Self {
        Self(ModalFormula::Not(Box::new(operand.0.clone())))
    }

    /// Constructs conjunction.
    #[staticmethod]
    fn and_(left: &Self, right: &Self) -> Self {
        Self(ModalFormula::And(
            Box::new(left.0.clone()),
            Box::new(right.0.clone()),
        ))
    }

    /// Constructs disjunction.
    #[staticmethod]
    fn or_(left: &Self, right: &Self) -> Self {
        Self(ModalFormula::Or(
            Box::new(left.0.clone()),
            Box::new(right.0.clone()),
        ))
    }

    /// Constructs material implication.
    #[staticmethod]
    fn imp(antecedent: &Self, consequent: &Self) -> Self {
        Self(ModalFormula::Imp(
            Box::new(antecedent.0.clone()),
            Box::new(consequent.0.clone()),
        ))
    }

    /// Constructs material equivalence.
    #[staticmethod]
    fn iff(left: &Self, right: &Self) -> Self {
        Self(ModalFormula::Iff(
            Box::new(left.0.clone()),
            Box::new(right.0.clone()),
        ))
    }

    /// Constructs the universal modality.
    #[staticmethod]
    #[pyo3(name = "box")]
    fn box_(operand: &Self) -> Self {
        Self(ModalFormula::Box(Box::new(operand.0.clone())))
    }

    /// Constructs the existential modality.
    #[staticmethod]
    fn diamond(operand: &Self) -> Self {
        Self(ModalFormula::Diamond(Box::new(operand.0.clone())))
    }

    /// Returns "atom", "bot", "top", "not", "and", "or", "imp", "iff", "box", or "diamond".
    #[getter]
    fn kind(&self) -> &'static str {
        match &self.0 {
            ModalFormula::Atom(_) => "atom",
            ModalFormula::Bot => "bot",
            ModalFormula::Top => "top",
            ModalFormula::Not(_) => "not",
            ModalFormula::And(_, _) => "and",
            ModalFormula::Or(_, _) => "or",
            ModalFormula::Imp(_, _) => "imp",
            ModalFormula::Iff(_, _) => "iff",
            ModalFormula::Box(_) => "box",
            ModalFormula::Diamond(_) => "diamond",
        }
    }

    /// Returns the atom name, or None for a compound formula.
    #[getter]
    fn name(&self) -> Option<String> {
        match &self.0 {
            ModalFormula::Atom(name) => Some(name.clone()),
            _ => None,
        }
    }

    /// Returns the immediately enclosed subformulas in left-to-right order.
    #[getter]
    fn children(&self) -> Vec<Self> {
        match &self.0 {
            ModalFormula::Atom(_) | ModalFormula::Bot | ModalFormula::Top => Vec::new(),
            ModalFormula::Not(operand)
            | ModalFormula::Box(operand)
            | ModalFormula::Diamond(operand) => vec![Self(operand.as_ref().clone())],
            ModalFormula::And(left, right)
            | ModalFormula::Or(left, right)
            | ModalFormula::Imp(left, right)
            | ModalFormula::Iff(left, right) => {
                vec![Self(left.as_ref().clone()), Self(right.as_ref().clone())]
            }
        }
    }

    fn __invert__(&self) -> Self {
        Self(ModalFormula::Not(Box::new(self.0.clone())))
    }

    fn __and__(&self, other: &Self) -> Self {
        Self(ModalFormula::And(
            Box::new(self.0.clone()),
            Box::new(other.0.clone()),
        ))
    }

    fn __or__(&self, other: &Self) -> Self {
        Self(ModalFormula::Or(
            Box::new(self.0.clone()),
            Box::new(other.0.clone()),
        ))
    }

    fn __repr__(&self) -> String {
        format!("Formula({:?})", self.0)
    }
}

/// A two-sided sequent.
///
/// The succedent is disjunctive in classical and modal logics; intuitionistic
/// sequents restrict it to zero or one formula.
#[pyclass(frozen, eq, name = "Sequent", module = "symrs.logic.sequent")]
#[derive(Clone, PartialEq, Eq)]
struct PySequent(Sequent);

#[pymethods]
impl PySequent {
    /// Builds a sequent from explicit antecedent and succedent formulas.
    #[new]
    fn new(antecedent: Vec<PyRef<'_, PyFormula>>, succedent: Vec<PyRef<'_, PyFormula>>) -> Self {
        Self(Sequent {
            antecedent: antecedent.iter().map(|formula| formula.0.clone()).collect(),
            succedent: succedent.iter().map(|formula| formula.0.clone()).collect(),
        })
    }

    /// Builds the theorem goal with no assumptions and one succedent formula.
    #[staticmethod]
    fn goal(formula: &PyFormula) -> Self {
        Self(Sequent::goal(formula.0.clone()))
    }

    #[getter]
    fn antecedent(&self) -> Vec<PyFormula> {
        self.0.antecedent.iter().cloned().map(PyFormula).collect()
    }

    #[getter]
    fn succedent(&self) -> Vec<PyFormula> {
        self.0.succedent.iter().cloned().map(PyFormula).collect()
    }

    fn __repr__(&self) -> String {
        format!(
            "Sequent(antecedent={:?}, succedent={:?})",
            self.0.antecedent, self.0.succedent
        )
    }

    fn _repr_latex_(&self) -> String {
        inline_math(&sequent_text(&self.0, Notation::Latex))
    }
}

/// The six sequent calculi supported by the decision procedures.
#[pyclass(
    eq,
    eq_int,
    from_py_object,
    frozen,
    name = "SequentLogic",
    module = "symrs.logic.sequent"
)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PySequentLogic {
    Classical,
    Intuitionistic,
    K,
    T,
    S4,
    S5,
}

impl From<PySequentLogic> for SequentLogic {
    fn from(logic: PySequentLogic) -> Self {
        match logic {
            PySequentLogic::Classical => Self::Classical,
            PySequentLogic::Intuitionistic => Self::Intuitionistic,
            PySequentLogic::K => Self::K,
            PySequentLogic::T => Self::T,
            PySequentLogic::S4 => Self::S4,
            PySequentLogic::S5 => Self::S5,
        }
    }
}

/// The indexed inference declared at a cut-free G3c or G4ip proof node.
///
/// Every index is zero-based in the conclusion sequent. `principal` is the
/// formula occurrence the rule decomposes or closes on; `antecedent` and
/// `succedent` locate the two matching atoms of `Identity`; `atom` locates the
/// antecedent atom that `ImpLeftAtom` discharges.
#[pyclass(
    eq,
    from_py_object,
    name = "PropositionalRule",
    module = "symrs.logic.sequent"
)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PyPropositionalRule {
    Identity { antecedent: usize, succedent: usize },
    BottomLeft { principal: usize },
    TopRight { principal: usize },
    TopLeft { principal: usize },
    BottomRight { principal: usize },
    NotLeft { principal: usize },
    NotRight { principal: usize },
    IffLeft { principal: usize },
    IffRight { principal: usize },
    AndLeft { principal: usize },
    AndRight { principal: usize },
    OrLeft { principal: usize },
    OrRight { principal: usize },
    OrRightFirst { principal: usize },
    OrRightSecond { principal: usize },
    ImpLeft { principal: usize },
    ImpRight { principal: usize },
    ImpLeftAtom { principal: usize, atom: usize },
    ImpLeftBottom { principal: usize },
    ImpLeftTop { principal: usize },
    ImpLeftAnd { principal: usize },
    ImpLeftOr { principal: usize },
    ImpLeftImp { principal: usize },
    ImpLeftNot { principal: usize },
    ImpLeftIff { principal: usize },
}

#[pymethods]
impl PyPropositionalRule {
    fn __repr__(&self) -> String {
        format!("PropositionalRule.{self:?}")
    }
}

impl From<PropositionalRule> for PyPropositionalRule {
    fn from(rule: PropositionalRule) -> Self {
        use PropositionalRule as R;
        match rule {
            R::Identity {
                antecedent,
                succedent,
            } => Self::Identity {
                antecedent,
                succedent,
            },
            R::BottomLeft(principal) => Self::BottomLeft { principal },
            R::TopRight(principal) => Self::TopRight { principal },
            R::TopLeft(principal) => Self::TopLeft { principal },
            R::BottomRight(principal) => Self::BottomRight { principal },
            R::NotLeft(principal) => Self::NotLeft { principal },
            R::NotRight(principal) => Self::NotRight { principal },
            R::IffLeft(principal) => Self::IffLeft { principal },
            R::IffRight(principal) => Self::IffRight { principal },
            R::AndLeft(principal) => Self::AndLeft { principal },
            R::AndRight(principal) => Self::AndRight { principal },
            R::OrLeft(principal) => Self::OrLeft { principal },
            R::OrRight(principal) => Self::OrRight { principal },
            R::OrRightFirst(principal) => Self::OrRightFirst { principal },
            R::OrRightSecond(principal) => Self::OrRightSecond { principal },
            R::ImpLeft(principal) => Self::ImpLeft { principal },
            R::ImpRight(principal) => Self::ImpRight { principal },
            R::ImpLeftAtom { principal, atom } => Self::ImpLeftAtom { principal, atom },
            R::ImpLeftBottom(principal) => Self::ImpLeftBottom { principal },
            R::ImpLeftTop(principal) => Self::ImpLeftTop { principal },
            R::ImpLeftAnd(principal) => Self::ImpLeftAnd { principal },
            R::ImpLeftOr(principal) => Self::ImpLeftOr { principal },
            R::ImpLeftImp(principal) => Self::ImpLeftImp { principal },
            R::ImpLeftNot(principal) => Self::ImpLeftNot { principal },
            R::ImpLeftIff(principal) => Self::ImpLeftIff { principal },
        }
    }
}

/// One labelled inference in a replayed modal tableau.
///
/// World and fact indices are zero-based and local to the branch. Facts are
/// numbered in insertion order, starting with the antecedent and then the
/// negated succedent formulas of the conclusion.
#[pyclass(eq, from_py_object, name = "ModalStep", module = "symrs.logic.sequent")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PyModalStep {
    Close {
        world: usize,
        fact: usize,
    },
    Propositional {
        world: usize,
        fact: usize,
    },
    Propagate {
        source: usize,
        target: usize,
        fact: usize,
    },
    Witness {
        world: usize,
        fact: usize,
    },
}

#[pymethods]
impl PyModalStep {
    fn __repr__(&self) -> String {
        format!("ModalStep.{self:?}")
    }
}

impl From<ModalStep> for PyModalStep {
    fn from(step: ModalStep) -> Self {
        use ModalStep as S;
        match step {
            S::Close { world, fact } => Self::Close { world, fact },
            S::Propositional { world, fact } => Self::Propositional { world, fact },
            S::Propagate {
                source,
                target,
                fact,
            } => Self::Propagate {
                source,
                target,
                fact,
            },
            S::Witness { world, fact } => Self::Witness { world, fact },
        }
    }
}

/// The rule declared at a proof node.
///
/// A propositional node carries one indexed G3c or G4ip rule. A modal node
/// carries the steps of the compact labelled tableau derivation stored in
/// `ModalRule::Tableau`.
#[pyclass(eq, name = "InferenceRule", module = "symrs.logic.sequent")]
#[derive(Clone, Debug, PartialEq, Eq)]
enum PyInferenceRule {
    Propositional { rule: PyPropositionalRule },
    Modal { steps: Vec<PyModalStep> },
}

#[pymethods]
impl PyInferenceRule {
    fn __repr__(&self) -> String {
        match self {
            Self::Propositional { rule } => format!("InferenceRule.Propositional(rule={rule:?})"),
            Self::Modal { steps } => format!("InferenceRule.Modal(steps={})", steps.len()),
        }
    }
}

impl From<&InferenceRule> for PyInferenceRule {
    fn from(rule: &InferenceRule) -> Self {
        match rule {
            InferenceRule::Propositional(rule) => Self::Propositional {
                rule: PyPropositionalRule::from(*rule),
            },
            InferenceRule::Modal(ModalRule::Tableau { steps }) => Self::Modal {
                steps: steps.iter().copied().map(PyModalStep::from).collect(),
            },
        }
    }
}

/// A proof node: its conclusion, declared inference, and premises in rule order.
#[pyclass(frozen, eq, name = "ProofTree", module = "symrs.logic.sequent")]
#[derive(Clone, PartialEq, Eq)]
struct PyProofTree(ProofTree);

#[pymethods]
impl PyProofTree {
    #[getter]
    fn conclusion(&self) -> PySequent {
        PySequent(self.0.conclusion.clone())
    }

    #[getter]
    fn rule(&self) -> PyInferenceRule {
        PyInferenceRule::from(&self.0.rule)
    }

    #[getter]
    fn premises(&self) -> Vec<Self> {
        self.0.premises.iter().cloned().map(Self).collect()
    }

    fn _repr_html_(&self) -> String {
        proof_html(&self.0)
    }
}

/// A finite Kripke model with worlds numbered from zero.
///
/// Construction does not validate the model; the verification functions
/// report malformed shapes as errors and frame violations as False.
#[pyclass(frozen, eq, name = "KripkeModel", module = "symrs.logic.sequent")]
#[derive(Clone, PartialEq, Eq)]
struct PyKripkeModel(KripkeModel);

#[pymethods]
impl PyKripkeModel {
    /// Builds a model from a square accessibility matrix and one atom set per world.
    #[new]
    #[pyo3(signature = (accessibility, valuations, root=0))]
    fn new(accessibility: Vec<Vec<bool>>, valuations: Vec<Vec<String>>, root: usize) -> Self {
        Self(KripkeModel {
            accessibility,
            valuations: valuations
                .into_iter()
                .map(|atoms| atoms.into_iter().collect())
                .collect(),
            root,
        })
    }

    /// `accessibility[world][successor]` records each directed edge.
    #[getter]
    fn accessibility(&self) -> Vec<Vec<bool>> {
        self.0.accessibility.clone()
    }

    /// The true atoms at each world, in lexicographic order.
    #[getter]
    fn valuations(&self) -> Vec<Vec<String>> {
        self.0
            .valuations
            .iter()
            .map(|atoms| atoms.iter().cloned().collect())
            .collect()
    }

    /// The world at which a countermodel is checked.
    #[getter]
    fn root(&self) -> usize {
        self.0.root
    }

    #[getter]
    fn worlds(&self) -> usize {
        self.0.accessibility.len()
    }

    fn __repr__(&self) -> String {
        format!(
            "KripkeModel(worlds={}, root={})",
            self.worlds(),
            self.0.root
        )
    }

    fn _repr_svg_(&self) -> PyResult<String> {
        kripke_svg(&self.0)
    }
}

/// The result of a decision: either a proof or a refuting Kripke model.
#[pyclass(frozen, eq, name = "SequentResult", module = "symrs.logic.sequent")]
#[derive(Clone, PartialEq, Eq)]
struct PySequentResult(SequentResult);

#[pymethods]
impl PySequentResult {
    /// "proof" or "countermodel".
    #[getter]
    fn kind(&self) -> &'static str {
        match &self.0 {
            SequentResult::Proof(_) => "proof",
            SequentResult::Countermodel(_) => "countermodel",
        }
    }

    #[getter]
    fn is_proof(&self) -> bool {
        matches!(&self.0, SequentResult::Proof(_))
    }

    #[getter]
    fn proof(&self) -> Option<PyProofTree> {
        match &self.0 {
            SequentResult::Proof(proof) => Some(PyProofTree(proof.clone())),
            SequentResult::Countermodel(_) => None,
        }
    }

    #[getter]
    fn countermodel(&self) -> Option<PyKripkeModel> {
        match &self.0 {
            SequentResult::Proof(_) => None,
            SequentResult::Countermodel(model) => Some(PyKripkeModel(model.clone())),
        }
    }
}

/// Searches for a proof, returning None when the sequent is invalid.
///
/// An exhausted limit raises instead of returning None.
#[pyfunction]
#[pyo3(signature = (sequent, logic, limits=None))]
fn prove(
    py: Python<'_>,
    sequent: &PySequent,
    logic: PySequentLogic,
    limits: Option<&PyLogicLimits>,
) -> PyResult<Option<PyProofTree>> {
    let sequent = sequent.0.clone();
    let logic = SequentLogic::from(logic);
    let limits = PyLogicLimits::native(limits);
    py.detach(move || native::prove(&sequent, logic, &limits))
        .map(|proof| proof.map(PyProofTree))
        .map_err(symrs_error)
}

/// Decides validity, returning a proof or a verified countermodel.
#[pyfunction]
#[pyo3(signature = (sequent, logic, limits=None))]
fn decide(
    py: Python<'_>,
    sequent: &PySequent,
    logic: PySequentLogic,
    limits: Option<&PyLogicLimits>,
) -> PyResult<PySequentResult> {
    let sequent = sequent.0.clone();
    let logic = SequentLogic::from(logic);
    let limits = PyLogicLimits::native(limits);
    py.detach(move || native::decide(&sequent, logic, &limits))
        .map(PySequentResult)
        .map_err(symrs_error)
}

/// Checks the declared inference at every proof node without searching.
#[pyfunction]
#[pyo3(signature = (sequent, proof, logic, limits=None))]
fn verify_proof(
    py: Python<'_>,
    sequent: &PySequent,
    proof: &PyProofTree,
    logic: PySequentLogic,
    limits: Option<&PyLogicLimits>,
) -> PyResult<bool> {
    let sequent = sequent.0.clone();
    let proof = proof.0.clone();
    let logic = SequentLogic::from(logic);
    let limits = PyLogicLimits::native(limits);
    py.detach(move || native::verify_proof(&sequent, &proof, logic, &limits))
        .map_err(symrs_error)
}

/// Evaluates a formula at one world of a model valid for the given logic.
#[pyfunction]
#[pyo3(signature = (formula, model, world, logic, limits=None))]
fn evaluate_kripke(
    py: Python<'_>,
    formula: &PyFormula,
    model: &PyKripkeModel,
    world: usize,
    logic: PySequentLogic,
    limits: Option<&PyLogicLimits>,
) -> PyResult<bool> {
    let formula = formula.0.clone();
    let model = model.0.clone();
    let logic = SequentLogic::from(logic);
    let limits = PyLogicLimits::native(limits);
    py.detach(move || native::evaluate_kripke(&formula, &model, world, logic, &limits))
        .map_err(symrs_error)
}

/// Checks the frame and valuation conditions of a model for the given logic.
#[pyfunction]
#[pyo3(signature = (model, logic, limits=None))]
fn verify_frame(
    py: Python<'_>,
    model: &PyKripkeModel,
    logic: PySequentLogic,
    limits: Option<&PyLogicLimits>,
) -> PyResult<bool> {
    let model = model.0.clone();
    let logic = SequentLogic::from(logic);
    let limits = PyLogicLimits::native(limits);
    py.detach(move || native::verify_frame(&model, logic, &limits))
        .map_err(symrs_error)
}

/// Checks that a model is valid for the logic and refutes the sequent at its root.
#[pyfunction]
#[pyo3(signature = (sequent, model, logic, limits=None))]
fn verify_countermodel(
    py: Python<'_>,
    sequent: &PySequent,
    model: &PyKripkeModel,
    logic: PySequentLogic,
    limits: Option<&PyLogicLimits>,
) -> PyResult<bool> {
    let sequent = sequent.0.clone();
    let model = model.0.clone();
    let logic = SequentLogic::from(logic);
    let limits = PyLogicLimits::native(limits);
    py.detach(move || native::verify_countermodel(&sequent, &model, logic, &limits))
        .map_err(symrs_error)
}

fn sequent_text(sequent: &Sequent, notation: Notation) -> String {
    let context = |formulas: &[ModalFormula]| {
        formulas
            .iter()
            .map(|formula| formula_text(formula, notation))
            .collect::<Vec<_>>()
            .join(", ")
    };
    format!(
        "{} {} {}",
        context(&sequent.antecedent),
        notation.select(r"\vdash", "⊢"),
        context(&sequent.succedent),
    )
}

fn formula_text(formula: &ModalFormula, notation: Notation) -> String {
    use ModalFormula::*;

    let prefix = |op: &str, body: &ModalFormula| format!("{op} {}", formula_text(body, notation));
    let infix = |left: &ModalFormula, op: &str, right: &ModalFormula| {
        let open = notation.select(r"\left(", "(");
        let close = notation.select(r"\right)", ")");
        format!(
            "{open}{} {op} {}{close}",
            formula_text(left, notation),
            formula_text(right, notation)
        )
    };
    match formula {
        Atom(name) => match notation {
            Notation::Latex => symbol_latex(name),
            Notation::Unicode => name.clone(),
        },
        Bot => notation.select(r"\bot", "⊥").into(),
        Top => notation.select(r"\top", "⊤").into(),
        Not(body) => prefix(notation.select(r"\neg", "¬"), body),
        And(left, right) => infix(left, notation.select(r"\land", "∧"), right),
        Or(left, right) => infix(left, notation.select(r"\lor", "∨"), right),
        Imp(left, right) => infix(left, notation.select(r"\to", "→"), right),
        Iff(left, right) => infix(left, notation.select(r"\leftrightarrow", "↔"), right),
        Box(body) => prefix(notation.select(r"\Box", "□"), body),
        Diamond(body) => prefix(notation.select(r"\Diamond", "◇"), body),
    }
}

#[derive(Clone, Copy)]
enum Notation {
    Latex,
    Unicode,
}

impl Notation {
    fn select(self, latex: &'static str, unicode: &'static str) -> &'static str {
        match self {
            Self::Latex => latex,
            Self::Unicode => unicode,
        }
    }
}

fn proof_html(proof: &ProofTree) -> String {
    let conclusion = sequent_text(&proof.conclusion, Notation::Unicode);
    let premises = proof.premises.iter().map(proof_html).collect::<Vec<_>>();
    match &proof.rule {
        InferenceRule::Propositional(rule) => {
            gentzen_tree(&conclusion, propositional_rule_label(*rule), &premises)
        }
        InferenceRule::Modal(ModalRule::Tableau { steps }) => {
            let inference = gentzen_tree(&conclusion, "Tableau", &premises);
            let steps = modal_steps_html(steps);
            format!("{inference}{steps}")
        }
    }
}

fn propositional_rule_label(rule: PropositionalRule) -> &'static str {
    use PropositionalRule::*;

    match rule {
        Identity { .. } => "Id",
        BottomLeft(_) => "⊥L",
        TopRight(_) => "⊤R",
        TopLeft(_) => "⊤L",
        BottomRight(_) => "⊥R",
        NotLeft(_) => "¬L",
        NotRight(_) => "¬R",
        IffLeft(_) => "↔L",
        IffRight(_) => "↔R",
        AndLeft(_) => "∧L",
        AndRight(_) => "∧R",
        OrLeft(_) => "∨L",
        OrRight(_) => "∨R",
        OrRightFirst(_) => "∨R₁",
        OrRightSecond(_) => "∨R₂",
        ImpLeft(_) => "→L",
        ImpRight(_) => "→R",
        ImpLeftAtom { .. } => "→L (atom)",
        ImpLeftBottom(_) => "→L (⊥)",
        ImpLeftTop(_) => "→L (⊤)",
        ImpLeftAnd(_) => "→L (∧)",
        ImpLeftOr(_) => "→L (∨)",
        ImpLeftImp(_) => "→L (→)",
        ImpLeftNot(_) => "→L (¬)",
        ImpLeftIff(_) => "→L (↔)",
    }
}

fn modal_steps_html(steps: &[ModalStep]) -> String {
    let rows = steps
        .iter()
        .map(|step| {
            let (rule, world, target, fact) = match *step {
                ModalStep::Close { world, fact } => ("Close", world, None, fact),
                ModalStep::Propositional { world, fact } => ("Propositional", world, None, fact),
                ModalStep::Propagate {
                    source,
                    target,
                    fact,
                } => ("Propagate", source, Some(target), fact),
                ModalStep::Witness { world, fact } => ("Witness", world, None, fact),
            };
            vec![
                rule.into(),
                world.to_string(),
                target.map_or_else(String::new, |w| w.to_string()),
                fact.to_string(),
            ]
        })
        .collect::<Vec<_>>();
    details(
        "Modal tableau steps (preorder)",
        &table(&["Rule", "World", "Target", "Fact"], &rows),
    )
}

fn kripke_svg(model: &KripkeModel) -> PyResult<String> {
    // A Python-constructed model may not have a square frame; classical frames have no further conditions.
    native::verify_frame(model, SequentLogic::Classical, &LogicLimits::default())
        .map_err(symrs_error)?;
    let nodes = model
        .valuations
        .iter()
        .enumerate()
        .map(|(world, atoms)| {
            let root = if world == model.root { " (root)" } else { "" };
            let valuation = if atoms.is_empty() {
                "∅".into()
            } else {
                atoms
                    .iter()
                    .map(String::as_str)
                    .collect::<Vec<_>>()
                    .join(", ")
            };
            format!("w{world}{root}: {valuation}")
        })
        .collect::<Vec<_>>();
    let edges = model
        .accessibility
        .iter()
        .enumerate()
        .flat_map(|(from, row)| {
            row.iter()
                .enumerate()
                .filter(|&(_, &accessible)| accessible)
                .map(move |(to, _)| (from, to, String::new(), Arrow::Directed))
        })
        .collect::<Vec<_>>();
    Ok(directed_graph_svg("Kripke model", &nodes, &edges, &[]))
}
