//! Lazy CDCL(T) over exact rational polynomials, with CAD or NLSAT theory search.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::ops::{BitAnd, BitOr, Not};

use symrs::math::RealAlgebraic;
use symrs::math::logic::{BoolExpr, satisfiable};
use symrs::math::real_geometry::formula::{PolyConstraint, RealFormula};
use symrs::math::real_geometry::{CadLimits, GeometryError, GeometryResource};
use symrs::{Expr, Polynomial, Symbol};
use symrs_algebra::ideal::ideals::{ModuleIdealLimits, PolynomialIdeal};
use thiserror::Error;

pub use symrs::math::real_geometry::formula::RelationOp;

use crate::nlsat::{self, NlsatConflict, NlsatLimits, TheoryResult};
use crate::polynomial::constant_sign;

const MAX_FORMULA_DEPTH: usize = 128;

/// Quantifier-free first-order formulas with independent propositional variables.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum Formula {
    True,
    False,
    Prop(String),
    Atom(Polynomial, RelationOp),
    And(Vec<Self>),
    Or(Vec<Self>),
    Not(Box<Self>),
    Implies(Box<Self>, Box<Self>),
    Iff(Box<Self>, Box<Self>),
}

/// Quantifier-free SMT formula over the reals and independent propositions.
pub use Formula as SmtFormula;

impl Formula {
    /// Constructs a comparison with zero, folding constants.
    pub fn atom(polynomial: Polynomial, relation: RelationOp) -> Self {
        match constant_sign(&polynomial) {
            Some(sign) if relation.holds(sign) => Self::True,
            Some(_) => Self::False,
            None => Self::Atom(polynomial, relation),
        }
    }

    /// Constructs the polynomial comparison `lhs == rhs`.
    pub fn eq(lhs: &Polynomial, rhs: &Polynomial) -> Self {
        Self::from_constraint(PolyConstraint::between(lhs, rhs, RelationOp::Eq))
    }

    /// Constructs the polynomial comparison `lhs != rhs`.
    pub fn ne(lhs: &Polynomial, rhs: &Polynomial) -> Self {
        Self::from_constraint(PolyConstraint::between(lhs, rhs, RelationOp::Ne))
    }

    /// Constructs the polynomial comparison `lhs < rhs`.
    pub fn lt(lhs: &Polynomial, rhs: &Polynomial) -> Self {
        Self::from_constraint(PolyConstraint::between(lhs, rhs, RelationOp::Lt))
    }

    /// Constructs the polynomial comparison `lhs <= rhs`.
    pub fn le(lhs: &Polynomial, rhs: &Polynomial) -> Self {
        Self::from_constraint(PolyConstraint::between(lhs, rhs, RelationOp::Le))
    }

    /// Constructs the polynomial comparison `lhs > rhs`.
    pub fn gt(lhs: &Polynomial, rhs: &Polynomial) -> Self {
        Self::from_constraint(PolyConstraint::between(lhs, rhs, RelationOp::Gt))
    }

    /// Constructs the polynomial comparison `lhs >= rhs`.
    pub fn ge(lhs: &Polynomial, rhs: &Polynomial) -> Self {
        Self::from_constraint(PolyConstraint::between(lhs, rhs, RelationOp::Ge))
    }

    /// Constructs `lhs == rhs` from exact polynomial expressions.
    ///
    /// # Errors
    ///
    /// Returns an error if either operand is not a total rational polynomial.
    pub fn expr_eq(lhs: &Expr, rhs: &Expr) -> Result<Self, GeometryError> {
        PolyConstraint::between_expr(lhs, rhs, RelationOp::Eq).map(Self::from_constraint)
    }

    /// Constructs `lhs != rhs` from exact polynomial expressions.
    ///
    /// # Errors
    ///
    /// Returns an error if either operand is not a total rational polynomial.
    pub fn expr_ne(lhs: &Expr, rhs: &Expr) -> Result<Self, GeometryError> {
        PolyConstraint::between_expr(lhs, rhs, RelationOp::Ne).map(Self::from_constraint)
    }

    /// Constructs `lhs < rhs` from exact polynomial expressions.
    ///
    /// # Errors
    ///
    /// Returns an error if either operand is not a total rational polynomial.
    pub fn expr_lt(lhs: &Expr, rhs: &Expr) -> Result<Self, GeometryError> {
        PolyConstraint::between_expr(lhs, rhs, RelationOp::Lt).map(Self::from_constraint)
    }

    /// Constructs `lhs <= rhs` from exact polynomial expressions.
    ///
    /// # Errors
    ///
    /// Returns an error if either operand is not a total rational polynomial.
    pub fn expr_le(lhs: &Expr, rhs: &Expr) -> Result<Self, GeometryError> {
        PolyConstraint::between_expr(lhs, rhs, RelationOp::Le).map(Self::from_constraint)
    }

    /// Constructs `lhs > rhs` from exact polynomial expressions.
    ///
    /// # Errors
    ///
    /// Returns an error if either operand is not a total rational polynomial.
    pub fn expr_gt(lhs: &Expr, rhs: &Expr) -> Result<Self, GeometryError> {
        PolyConstraint::between_expr(lhs, rhs, RelationOp::Gt).map(Self::from_constraint)
    }

    /// Constructs `lhs >= rhs` from exact polynomial expressions.
    ///
    /// # Errors
    ///
    /// Returns an error if either operand is not a total rational polynomial.
    pub fn expr_ge(lhs: &Expr, rhs: &Expr) -> Result<Self, GeometryError> {
        PolyConstraint::between_expr(lhs, rhs, RelationOp::Ge).map(Self::from_constraint)
    }

    /// Conjoins the formulas, flattening conjunctions and using `True` when empty.
    pub fn and_all(children: impl IntoIterator<Item = Self>) -> Self {
        junction(children, false)
    }

    /// Disjoins the formulas, flattening disjunctions and using `False` when empty.
    pub fn or_all(children: impl IntoIterator<Item = Self>) -> Self {
        junction(children, true)
    }

    /// Constructs the implication `self => other`.
    pub fn implies(self, other: Self) -> Self {
        Self::Implies(Box::new(self), Box::new(other))
    }

    /// Converts a quantifier-free real formula without eliminating quantifiers.
    ///
    /// # Errors
    ///
    /// Returns an error if the formula contains a quantifier or exceeds the SMT nesting limit.
    pub fn from_real_formula(formula: &RealFormula) -> Result<Self, GeometryError> {
        formula.try_into()
    }

    /// Searches for an exact model using the default SMT limits.
    ///
    /// # Errors
    ///
    /// Returns an error if the solver cannot certify satisfiability or unsatisfiability.
    pub fn solve(&self) -> Result<SmtResult, SmtUnknown> {
        self.solve_with_limits(SmtLimits::default())
    }

    /// Searches for an exact model within the specified limits.
    ///
    /// # Errors
    ///
    /// Returns an error when the limits are exhausted or exact theory search fails.
    pub fn solve_with_limits(&self, limits: SmtLimits) -> Result<SmtResult, SmtUnknown> {
        search([self], limits, SmtBackend::Cad, |_| {}).map(SmtResult::from_model)
    }

    fn from_constraint(constraint: PolyConstraint) -> Self {
        let (polynomial, relation) = constraint.into_parts();
        Self::atom(polynomial, relation)
    }
}

impl TryFrom<&RealFormula> for Formula {
    type Error = GeometryError;

    fn try_from(formula: &RealFormula) -> Result<Self, Self::Error> {
        convert_real(formula, 0)
    }
}

impl BitAnd for Formula {
    type Output = Self;

    fn bitand(self, rhs: Self) -> Self {
        Self::and_all([self, rhs])
    }
}

impl BitOr for Formula {
    type Output = Self;

    fn bitor(self, rhs: Self) -> Self {
        Self::or_all([self, rhs])
    }
}

impl Not for Formula {
    type Output = Self;

    fn not(self) -> Self {
        match self {
            Self::True => Self::False,
            Self::False => Self::True,
            Self::Not(child) => *child,
            child => Self::Not(Box::new(child)),
        }
    }
}

/// The skeleton size and total number of theory queries are capped separately.
/// The CAD and optional Gröbner precheck have independent per-query budgets.
#[derive(Clone, Copy, Debug)]
pub struct SmtLimits {
    max_formula_nodes: usize,
    max_theory_checks: usize,
    cad: CadLimits,
    nlsat: NlsatLimits,
    ideal: ModuleIdealLimits,
}

impl SmtLimits {
    pub fn new(max_formula_nodes: usize, max_theory_checks: usize, cad: CadLimits) -> Self {
        Self {
            max_formula_nodes,
            max_theory_checks,
            cad,
            nlsat: NlsatLimits::default(),
            ideal: ModuleIdealLimits::default(),
        }
    }

    #[must_use]
    pub const fn with_max_formula_nodes(mut self, value: usize) -> Self {
        self.max_formula_nodes = value;
        self
    }

    #[must_use]
    pub const fn with_max_theory_checks(mut self, value: usize) -> Self {
        self.max_theory_checks = value;
        self
    }

    #[must_use]
    pub const fn with_cad_limits(mut self, value: CadLimits) -> Self {
        self.cad = value;
        self
    }

    #[must_use]
    pub const fn with_nlsat_limits(mut self, value: NlsatLimits) -> Self {
        self.nlsat = value;
        self
    }

    #[must_use]
    pub const fn with_ideal_limits(mut self, value: ModuleIdealLimits) -> Self {
        self.ideal = value;
        self
    }
}

impl Default for SmtLimits {
    fn default() -> Self {
        Self::new(2048, 256, CadLimits::default())
    }
}

/// Selects the exact real-arithmetic theory backend; CAD remains the default.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SmtBackend {
    #[default]
    Cad,
    Nlsat,
}

/// Configurable SMT solver. Existing formula and free-function entrypoints
/// retain their CAD behavior.
#[derive(Clone, Copy, Debug, Default)]
pub struct SmtSolver {
    limits: SmtLimits,
    backend: SmtBackend,
}

impl SmtSolver {
    pub fn new(limits: SmtLimits) -> Self {
        Self {
            limits,
            ..Self::default()
        }
    }

    pub fn with_backend(mut self, backend: SmtBackend) -> Self {
        self.backend = backend;
        self
    }

    pub fn solve(&self, formula: &SmtFormula) -> Result<SmtResult, SmtUnknown> {
        self.solve_iter([formula])
    }

    pub fn solve_all(&self, formulas: &[SmtFormula]) -> Result<SmtResult, SmtUnknown> {
        self.solve_iter(formulas)
    }

    fn solve_iter<'a>(
        &self,
        formulas: impl IntoIterator<Item = &'a SmtFormula>,
    ) -> Result<SmtResult, SmtUnknown> {
        search(formulas, self.limits, self.backend, |_| {}).map(SmtResult::from_model)
    }
}

/// Exact nonlinear SMT using conflict-driven real-algebraic search.
#[derive(Clone, Copy, Debug, Default)]
pub struct NlsatSolver {
    limits: SmtLimits,
}

impl NlsatSolver {
    pub fn new(limits: SmtLimits) -> Self {
        Self { limits }
    }

    pub fn solve(&self, formula: &SmtFormula) -> Result<NlsatResult, SmtUnknown> {
        self.solve_iter([formula])
    }

    pub fn solve_all(&self, formulas: &[SmtFormula]) -> Result<NlsatResult, SmtUnknown> {
        self.solve_iter(formulas)
    }

    fn solve_iter<'a>(
        &self,
        formulas: impl IntoIterator<Item = &'a SmtFormula>,
    ) -> Result<NlsatResult, SmtUnknown> {
        let mut conflicts = Vec::new();
        let model = search(formulas, self.limits, SmtBackend::Nlsat, |conflict| {
            conflicts.push(conflict)
        })?;
        Ok(match model {
            Some(model) => NlsatResult::Sat(model),
            None => NlsatResult::Unsat(conflicts),
        })
    }
}

/// An exact model, or the real-theory clauses that made the Boolean
/// skeleton unsatisfiable. A purely Boolean contradiction needs no clauses.
#[derive(Debug)]
pub enum NlsatResult {
    Sat(Model),
    Unsat(Vec<NlsatConflict>),
}

#[derive(Debug)]
pub enum SmtResult {
    Sat(Model),
    Unsat,
    Unknown(SmtUnknown),
}

impl SmtResult {
    fn from_model(model: Option<Model>) -> Self {
        match model {
            Some(model) => Self::Sat(model),
            None => Self::Unsat,
        }
    }

    /// Whether satisfiability was proved and an exact model is available.
    pub fn is_sat(&self) -> bool {
        matches!(self, Self::Sat(_))
    }

    /// Whether unsatisfiability was proved.
    pub fn is_unsat(&self) -> bool {
        matches!(self, Self::Unsat)
    }

    /// Whether the solver could not certify an outcome.
    pub fn is_unknown(&self) -> bool {
        matches!(self, Self::Unknown(_))
    }

    /// Returns the exact model if the formula is satisfiable.
    pub fn model(&self) -> Option<&Model> {
        match self {
            Self::Sat(model) => Some(model),
            Self::Unsat | Self::Unknown(_) => None,
        }
    }
}

/// A resource limit or inability to certify the outcome, never an UNSAT proof.
#[derive(Debug, Error)]
pub enum SmtUnknown {
    #[error("SMT formula exceeds its node or nesting limit")]
    FormulaSize,
    #[error("SMT theory-check budget exhausted")]
    TheoryChecks,
    #[error("exact real theory decision failed: {0}")]
    Theory(#[from] GeometryError),
    #[error("the real theory did not return a satisfying exact sample")]
    InvalidWitness,
}

/// Exact real coordinates and the independent propositional assignments.
#[derive(Clone, Debug)]
pub struct Model {
    reals: Vec<(Symbol, RealAlgebraic)>,
    props: BTreeMap<String, bool>,
}

#[derive(Debug, Error)]
pub enum ModelError {
    #[error("no value for proposition {0}")]
    MissingProposition(String),
    #[error("model check exceeds its formula size or nesting limit")]
    FormulaSize,
    #[error(transparent)]
    Geometry(#[from] GeometryError),
}

impl Model {
    pub fn real(&self, variable: &Symbol) -> Option<&RealAlgebraic> {
        self.reals
            .iter()
            .find(|(name, _)| name == variable)
            .map(|(_, value)| value)
    }

    pub fn proposition(&self, name: &str) -> Option<bool> {
        self.props.get(name).copied()
    }

    /// Iterates over the exact real assignments in the model.
    pub fn real_assignments(&self) -> impl ExactSizeIterator<Item = (&Symbol, &RealAlgebraic)> {
        self.reals.iter().map(|(symbol, value)| (symbol, value))
    }

    /// Iterates over the independent propositional assignments in name order.
    pub fn proposition_assignments(&self) -> impl ExactSizeIterator<Item = (&str, bool)> {
        self.props
            .iter()
            .map(|(name, value)| (name.as_str(), *value))
    }

    pub(crate) fn complete_constants<'a>(
        &mut self,
        reals: impl Iterator<Item = &'a str>,
        propositions: impl Iterator<Item = &'a str>,
    ) -> Result<(), GeometryError> {
        let assigned: BTreeSet<_> = self.reals.iter().map(|(name, _)| name.name()).collect();
        let missing: Vec<_> = reals
            .filter(|name| !assigned.contains(name))
            .map(Symbol::new)
            .collect();
        if !missing.is_empty() {
            let zero = RealAlgebraic::from_rational(Default::default())?;
            self.reals
                .extend(missing.into_iter().map(|name| (name, zero.clone())));
        }
        for name in propositions {
            self.props.entry(name.to_owned()).or_insert(false);
        }
        Ok(())
    }

    /// Checks the formula against the exact sample without re-running SMT search.
    pub fn satisfies(&self, formula: &Formula, limits: SmtLimits) -> Result<bool, ModelError> {
        Encoding::new(limits.max_formula_nodes)
            .encode(formula, 0)
            .map_err(|_| ModelError::FormulaSize)?;
        self.check(formula, limits.cad)
    }

    fn check(&self, formula: &Formula, limits: CadLimits) -> Result<bool, ModelError> {
        Ok(match formula {
            Formula::True => true,
            Formula::False => false,
            Formula::Prop(name) => self
                .proposition(name)
                .ok_or_else(|| ModelError::MissingProposition(name.clone()))?,
            Formula::Atom(p, relation) => {
                RealFormula::atom(p.clone(), *relation).evaluate(&self.reals, limits)?
            }
            Formula::And(children) | Formula::Or(children) => {
                let disjunction = matches!(formula, Formula::Or(_));
                for child in children {
                    if self.check(child, limits)? == disjunction {
                        return Ok(disjunction);
                    }
                }
                !disjunction
            }
            Formula::Not(child) => !self.check(child, limits)?,
            Formula::Implies(a, b) => !self.check(a, limits)? || self.check(b, limits)?,
            Formula::Iff(a, b) => self.check(a, limits)? == self.check(b, limits)?,
        })
    }
}

/// Searches the Boolean skeleton with CDCL, learning only conflicts proved in
/// the real theory. A returned model satisfies every theory literal selected
/// by the Boolean model, including the complements of false atoms.
pub fn solve(formula: &Formula, limits: SmtLimits) -> SmtResult {
    formula
        .solve_with_limits(limits)
        .unwrap_or_else(SmtResult::Unknown)
}

/// Solves a conjunction with the default SMT limits, returning one shared model.
/// An empty slice represents the true formula.
///
/// # Errors
///
/// Returns an error if the solver cannot certify an outcome.
pub fn smt_solve_all(formulas: &[SmtFormula]) -> Result<SmtResult, SmtUnknown> {
    smt_solve_all_with_limits(formulas, SmtLimits::default())
}

/// Solves a conjunction within one shared set of SMT limits.
///
/// # Errors
///
/// Returns an error when the limits are exhausted or exact theory search fails.
pub fn smt_solve_all_with_limits(
    formulas: &[SmtFormula],
    limits: SmtLimits,
) -> Result<SmtResult, SmtUnknown> {
    search(formulas, limits, SmtBackend::Cad, |_| {}).map(SmtResult::from_model)
}

pub(crate) fn solve_under(context: &Formula, violation: &Formula, limits: SmtLimits) -> SmtResult {
    search([context, violation], limits, SmtBackend::Cad, |_| {})
        .map_or_else(SmtResult::Unknown, SmtResult::from_model)
}

fn search<'a>(
    formulas: impl IntoIterator<Item = &'a Formula>,
    limits: SmtLimits,
    backend: SmtBackend,
    mut record_conflict: impl FnMut(NlsatConflict),
) -> Result<Option<Model>, SmtUnknown> {
    let mut encoding = Encoding::new(limits.max_formula_nodes);
    let mut clauses = formulas
        .into_iter()
        .map(|formula| encoding.encode(formula, 0))
        .collect::<Result<Vec<_>, _>>()?;
    let mut theory = Theory {
        remaining: limits.max_theory_checks,
        limits,
    };
    loop {
        let skeleton = BoolExpr::And(clauses);
        let Some(assignment) = satisfiable(&skeleton) else {
            return Ok(None);
        };
        let BoolExpr::And(existing) = skeleton else {
            unreachable!()
        };
        clauses = existing;
        let literals = encoding.literals(&assignment);
        match theory.check(literals, backend)? {
            TheoryDecision::Sat(reals) => {
                return Ok(Some(Model {
                    reals,
                    props: encoding.props(&assignment),
                }));
            }
            TheoryDecision::Conflict(core, explanation) => {
                explanation.into_iter().for_each(&mut record_conflict);
                clauses.push(BoolExpr::or(core.iter().map(Literal::blocking_term)));
            }
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct Atom<'a>(&'a Polynomial, RelationOp);

#[derive(Clone, Copy)]
struct Literal<'a> {
    atom: Atom<'a>,
    index: usize,
    positive: bool,
}

impl Literal<'_> {
    fn relation(self) -> RelationOp {
        if self.positive {
            self.atom.1
        } else {
            complement(self.atom.1)
        }
    }

    fn blocking_term(&self) -> BoolExpr {
        boolean_literal(self.index, !self.positive)
    }
}

struct Encoding<'a> {
    atoms: Vec<Atom<'a>>,
    indices: HashMap<Atom<'a>, usize>,
    propositions: BTreeMap<String, String>,
    remaining: usize,
}

impl<'a> Encoding<'a> {
    fn new(remaining: usize) -> Self {
        Self {
            atoms: Vec::new(),
            indices: HashMap::new(),
            propositions: BTreeMap::new(),
            remaining,
        }
    }

    fn encode(&mut self, formula: &'a Formula, depth: usize) -> Result<BoolExpr, SmtUnknown> {
        if depth > MAX_FORMULA_DEPTH {
            return Err(SmtUnknown::FormulaSize);
        }
        self.remaining = self
            .remaining
            .checked_sub(1)
            .ok_or(SmtUnknown::FormulaSize)?;
        Ok(match formula {
            Formula::True => BoolExpr::True,
            Formula::False => BoolExpr::False,
            Formula::Prop(name) => {
                let next = self.propositions.len();
                BoolExpr::var(
                    self.propositions
                        .entry(name.clone())
                        .or_insert_with(|| format!("p{next}"))
                        .clone(),
                )
            }
            Formula::Atom(polynomial, relation) => self.encode_atom(polynomial, *relation),
            Formula::And(children) | Formula::Or(children) => {
                let encoded = children
                    .iter()
                    .map(|child| self.encode(child, depth + 1))
                    .collect::<Result<Vec<_>, _>>()?;
                if matches!(formula, Formula::And(_)) {
                    BoolExpr::And(encoded)
                } else {
                    BoolExpr::Or(encoded)
                }
            }
            Formula::Not(child) => self.encode(child, depth + 1)?.negated(),
            Formula::Implies(a, b) => self
                .encode(a, depth + 1)?
                .implies(self.encode(b, depth + 1)?),
            Formula::Iff(a, b) => self
                .encode(a, depth + 1)?
                .equivalent(self.encode(b, depth + 1)?),
        })
    }

    fn encode_atom(&mut self, polynomial: &'a Polynomial, relation: RelationOp) -> BoolExpr {
        if let Some(sign) = constant_sign(polynomial) {
            return if relation.holds(sign) {
                BoolExpr::True
            } else {
                BoolExpr::False
            };
        }
        let positive = matches!(relation, RelationOp::Eq | RelationOp::Lt | RelationOp::Le);
        let atom = Atom(
            polynomial,
            if positive {
                relation
            } else {
                complement(relation)
            },
        );
        let index = *self.indices.entry(atom).or_insert_with(|| {
            let next = self.atoms.len();
            self.atoms.push(atom);
            next
        });
        boolean_literal(index, positive)
    }

    fn literals(&self, assignment: &BTreeMap<String, bool>) -> Vec<Literal<'a>> {
        self.atoms
            .iter()
            .enumerate()
            .map(|(index, atom)| Literal {
                atom: *atom,
                index,
                positive: assignment[&atom_name(index)],
            })
            .collect()
    }

    fn props(&self, assignment: &BTreeMap<String, bool>) -> BTreeMap<String, bool> {
        self.propositions
            .iter()
            .map(|(name, key)| (name.clone(), assignment[key]))
            .collect()
    }
}

enum TheoryDecision<'a> {
    Sat(Vec<(Symbol, RealAlgebraic)>),
    Conflict(Vec<Literal<'a>>, Option<NlsatConflict>),
}

struct Theory {
    remaining: usize,
    limits: SmtLimits,
}

impl Theory {
    fn check<'a>(
        &mut self,
        literals: Vec<Literal<'a>>,
        backend: SmtBackend,
    ) -> Result<TheoryDecision<'a>, SmtUnknown> {
        if literals.is_empty() {
            return Ok(TheoryDecision::Sat(Vec::new()));
        }
        match backend {
            SmtBackend::Cad => match self.cad_check(&literals)? {
                Some(reals) => Ok(TheoryDecision::Sat(reals)),
                None => Ok(TheoryDecision::Conflict(self.minimize(literals), None)),
            },
            SmtBackend::Nlsat => {
                self.charge()?;
                let constraints = literals
                    .iter()
                    .map(|l| PolyConstraint::new(l.atom.0.clone(), l.relation()))
                    .collect();
                match nlsat::solve(constraints, self.limits.nlsat)? {
                    TheoryResult::Sat(reals) => Ok(TheoryDecision::Sat(reals)),
                    TheoryResult::Unsat(indices, explanation) => {
                        let core = indices.into_iter().map(|i| literals[i]).collect();
                        Ok(TheoryDecision::Conflict(core, Some(explanation)))
                    }
                }
            }
        }
    }

    fn charge(&mut self) -> Result<(), SmtUnknown> {
        self.remaining = self
            .remaining
            .checked_sub(1)
            .ok_or(SmtUnknown::TheoryChecks)?;
        Ok(())
    }

    fn cad_check(
        &mut self,
        literals: &[Literal<'_>],
    ) -> Result<Option<Vec<(Symbol, RealAlgebraic)>>, SmtUnknown> {
        if literals.is_empty() {
            return Ok(Some(Vec::new()));
        }
        self.charge()?;
        let variables: BTreeSet<_> = literals
            .iter()
            .flat_map(|l| l.atom.0.variables().iter().cloned())
            .collect();
        if self.groebner_conflict(literals, &variables) {
            return Ok(None);
        }
        let matrix = RealFormula::and_all(
            literals
                .iter()
                .map(|l| RealFormula::atom(l.atom.0.clone(), l.relation())),
        );
        let existential = variables
            .into_iter()
            .rev()
            .fold(matrix.clone(), |body, var| RealFormula::exists(var, body));
        let decision = existential.decide_with_limits(self.limits.cad)?;
        if decision.is_false() {
            return Ok(None);
        }
        let sample = decision.evidence().ok_or(SmtUnknown::InvalidWitness)?;
        if !matrix.evaluate(sample, self.limits.cad)? {
            return Err(SmtUnknown::InvalidWitness);
        }
        Ok(Some(sample.to_vec()))
    }

    fn groebner_conflict(&self, literals: &[Literal<'_>], variables: &BTreeSet<Symbol>) -> bool {
        let equations: Vec<_> = literals
            .iter()
            .filter(|l| l.relation() == RelationOp::Eq)
            .map(|l| l.atom.0.clone())
            .collect();
        if equations.is_empty() {
            return false;
        }
        // Failure of the optional algebraic precheck is not a logical result.
        let Ok(ideal) = PolynomialIdeal::new_with_limits(
            equations,
            variables.iter().cloned(),
            self.limits.ideal,
        ) else {
            return false;
        };
        ideal.is_unit_ideal()
            || literals.iter().any(|l| {
                l.relation() != RelationOp::Eq
                    && ideal.normal_form(l.atom.0).is_ok_and(|remainder| {
                        constant_sign(&remainder).is_some_and(|sign| !l.relation().holds(sign))
                    })
            })
    }

    fn minimize<'a>(&mut self, mut core: Vec<Literal<'a>>) -> Vec<Literal<'a>> {
        let mut index = 0;
        while index < core.len() && self.remaining > 0 {
            let mut subset = core.clone();
            subset.remove(index);
            if matches!(self.cad_check(&subset), Ok(None)) {
                core = subset;
            } else {
                index += 1;
            }
        }
        core
    }
}

fn convert_real(formula: &RealFormula, depth: usize) -> Result<Formula, GeometryError> {
    if depth > MAX_FORMULA_DEPTH {
        return Err(GeometryError::ResourceLimit {
            resource: GeometryResource::FormulaDepth,
            limit: MAX_FORMULA_DEPTH as u64,
        });
    }
    let convert_child = |child: &RealFormula| convert_real(child, depth + 1);
    Ok(match formula {
        RealFormula::True => Formula::True,
        RealFormula::False => Formula::False,
        RealFormula::Atom(atom) => Formula::from_constraint(atom.clone()),
        RealFormula::Not(child) => !convert_child(child)?,
        RealFormula::And(children) | RealFormula::Or(children) => {
            let converted = children
                .iter()
                .map(convert_child)
                .collect::<Result<Vec<_>, _>>()?;
            if matches!(formula, RealFormula::And(_)) {
                Formula::And(converted)
            } else {
                Formula::Or(converted)
            }
        }
        RealFormula::Implies(lhs, rhs) => convert_child(lhs)?.implies(convert_child(rhs)?),
        RealFormula::Exists(..) | RealFormula::ForAll(..) => {
            return Err(GeometryError::QuantifiedFormula);
        }
    })
}

fn junction(children: impl IntoIterator<Item = Formula>, disjunction: bool) -> Formula {
    use Formula::{And, False, Or, True};

    let mut result = Vec::new();
    for child in children {
        match (disjunction, child) {
            (true, True) => return True,
            (false, False) => return False,
            (_, True | False) => {}
            (true, Or(nested)) | (false, And(nested)) => {
                if result.is_empty() {
                    result = nested;
                } else {
                    result.extend(nested);
                }
            }
            (_, child) => result.push(child),
        }
    }
    match result.len() {
        0 if disjunction => False,
        0 => True,
        1 => result.pop().expect("one formula"),
        _ if disjunction => Or(result),
        _ => And(result),
    }
}

fn boolean_literal(index: usize, positive: bool) -> BoolExpr {
    let atom = BoolExpr::var(atom_name(index));
    if positive { atom } else { atom.negated() }
}

fn atom_name(index: usize) -> String {
    format!("a{index}")
}

fn complement(relation: RelationOp) -> RelationOp {
    match relation {
        RelationOp::Eq => RelationOp::Ne,
        RelationOp::Ne => RelationOp::Eq,
        RelationOp::Lt => RelationOp::Ge,
        RelationOp::Ge => RelationOp::Lt,
        RelationOp::Le => RelationOp::Gt,
        RelationOp::Gt => RelationOp::Le,
    }
}

#[cfg(test)]
mod tests {
    use num_rational::BigRational;
    use symrs::Expr;

    use super::*;
    use crate::test_support::{n, names, p, pow, sub, v};

    #[test]
    fn formula_dsl_flattens_chains_and_returns_an_exact_model() {
        let x = p(v("x"));
        let zero = Polynomial::zero();
        let one = Polynomial::one();
        let eq = SmtFormula::eq(&x, &one);
        let le = SmtFormula::le(&zero, &x);
        let gt = SmtFormula::gt(&x, &zero);
        let conjunction = eq.clone() & le.clone() & gt.clone();
        assert_eq!(
            conjunction,
            Formula::And(vec![eq.clone(), le.clone(), gt.clone()])
        );
        assert_eq!(
            eq.clone() | le | !gt.clone(),
            Formula::Or(vec![
                eq.clone(),
                SmtFormula::le(&zero, &x),
                Formula::Not(Box::new(gt))
            ])
        );
        assert_eq!(!(!eq.clone()), eq);
        assert_eq!(SmtFormula::and_all([]), SmtFormula::True);
        assert_eq!(SmtFormula::or_all([]), SmtFormula::False);

        let result = conjunction.solve().unwrap();
        assert!(result.is_sat());
        let model = result.model().unwrap();
        assert!(model.satisfies(&conjunction, SmtLimits::default()).unwrap());
        let value = model.real(&Symbol::new("x")).unwrap();
        let exact_one = RealAlgebraic::from_rational(BigRational::from_integer(1.into())).unwrap();
        assert!(value.equals(&exact_one).unwrap());
    }

    #[test]
    fn solving_all_requires_a_shared_model_and_preserves_inconclusive_results() {
        let x = v("x");
        let positive = crate::SmtFormula::expr_gt(&x, &n(0)).unwrap();
        let nonpositive = crate::SmtFormula::expr_le(&x, &n(0)).unwrap();
        assert!(positive.solve().unwrap().is_sat());
        assert!(nonpositive.solve().unwrap().is_sat());
        let shared = crate::smt_solve_all(&[positive.clone(), nonpositive]).unwrap();
        assert!(shared.is_unsat());
        assert!(shared.model().is_none());
        assert!(crate::smt_solve_all(&[]).unwrap().is_sat());

        let zero_budget = SmtLimits::new(0, 0, CadLimits::default());
        assert!(matches!(
            positive.solve_with_limits(zero_budget),
            Err(SmtUnknown::FormulaSize)
        ));
        assert!(matches!(
            smt_solve_all_with_limits(std::slice::from_ref(&positive), zero_budget),
            Err(SmtUnknown::FormulaSize)
        ));
        let unknown = solve(&positive, zero_budget);
        assert!(unknown.is_unknown());
        assert!(unknown.model().is_none());
    }

    #[test]
    fn converting_a_real_formula_preserves_relations_and_rejects_quantifiers() {
        let x = v("x");
        let eq = RealFormula::expr_eq(&x, &n(0)).unwrap();
        let gt = RealFormula::expr_gt(&x, &n(0)).unwrap();
        let source = RealFormula::Implies(Box::new(eq | gt.clone()), Box::new(!gt));
        let eq = SmtFormula::expr_eq(&x, &n(0)).unwrap();
        let gt = SmtFormula::expr_gt(&x, &n(0)).unwrap();
        let expected = SmtFormula::implies(eq | gt.clone(), !gt);
        assert_eq!(SmtFormula::try_from(&source).unwrap(), expected);
        assert_eq!(SmtFormula::from_real_formula(&source).unwrap(), expected);

        let quantified = RealFormula::exists(Symbol::new("x"), source);
        let raw = RealFormula::Or(vec![RealFormula::True, quantified]);
        assert_eq!(
            SmtFormula::from_real_formula(&raw),
            Err(GeometryError::QuantifiedFormula)
        );
    }

    #[test]
    fn smt_expression_relations_reject_domain_restrictions() {
        let x = v("x");
        let guarded = Expr::pow(x, 0).unwrap();
        assert!(matches!(
            SmtFormula::expr_eq(&guarded, &n(1)),
            Err(GeometryError::Polynomial(
                symrs::PolynomialError::DomainRestricted
            ))
        ));
    }

    #[test]
    fn circle_and_hyperbola_have_an_exact_irrational_witness() {
        let x = v("x");
        let y = v("y");
        let squared_norm = Expr::add([pow(x.clone(), 2), pow(y.clone(), 2)]);
        let product = Expr::mul([n(2), x.clone(), y]);
        let formula = Formula::And(vec![
            Formula::atom(p(sub(squared_norm, n(1))), RelationOp::Eq),
            Formula::atom(p(sub(product, n(1))), RelationOp::Eq),
            Formula::atom(p(x), RelationOp::Gt),
        ]);
        let limits = SmtLimits::default();
        let result = solve(&formula, limits);
        let SmtResult::Sat(model) = result else {
            panic!("expected SAT: {result:?}");
        };
        assert!(model.satisfies(&formula, limits).unwrap());
        for coordinate in names(["x", "y"]) {
            model
                .real(&coordinate)
                .unwrap()
                .verify_certificate()
                .unwrap();
        }
        let [x, _] = names(["x", "y"]);
        let half = RealAlgebraic::from_rational(BigRational::new(1.into(), 2.into())).unwrap();
        let root = model.real(&x).unwrap();
        assert!(root.multiply(root).unwrap().equals(&half).unwrap());
    }

    #[test]
    fn nonlinear_conflict_is_learned_without_discarding_other_branches() {
        let squares = p(Expr::add([pow(v("x"), 2), pow(v("y"), 2)]));
        let impossible = Formula::atom(squares, RelationOp::Lt);
        let q = Formula::Prop("a0".into());
        let viable = Formula::atom(p(sub(v("y"), n(2))), RelationOp::Gt);
        let limits = SmtLimits::default();
        assert!(matches!(solve(&impossible, limits), SmtResult::Unsat));
        let formula = Formula::And(vec![
            Formula::Or(vec![impossible.clone(), viable]),
            Formula::Iff(Box::new(q.clone()), Box::new(!impossible)),
            q.clone().implies(Formula::True),
        ]);
        let result = solve(&formula, limits);
        let SmtResult::Sat(model) = result else {
            panic!("{result:?}");
        };
        assert_eq!(model.proposition("a0"), Some(true));
        assert!(model.satisfies(&formula, limits).unwrap());
    }

    #[test]
    fn negated_strict_atom_accepts_the_exact_boundary() {
        let x = p(v("x"));
        let zero = Formula::atom(x.clone(), RelationOp::Eq);
        let nonpositive = !Formula::atom(x.clone(), RelationOp::Gt);
        let formula = Formula::And(vec![zero, nonpositive]);
        let result = solve(&formula, SmtLimits::default());
        let SmtResult::Sat(model) = result else {
            panic!("{result:?}");
        };
        assert!(model.satisfies(&formula, SmtLimits::default()).unwrap());
        assert!(matches!(
            solve(
                &Formula::atom(x, RelationOp::Ge),
                SmtLimits::default().with_max_theory_checks(0)
            ),
            SmtResult::Unknown(SmtUnknown::TheoryChecks)
        ));
        assert!(matches!(
            solve(
                &Formula::False,
                SmtLimits::default().with_max_formula_nodes(0)
            ),
            SmtResult::Unknown(SmtUnknown::FormulaSize)
        ));
        assert!(matches!(
            solve(
                &Formula::True,
                SmtLimits::default().with_max_theory_checks(0)
            ),
            SmtResult::Sat(_)
        ));
    }

    #[test]
    fn strict_vs_nonstrict_nonlinear_boundaries_and_motzkin_unsat() {
        let disk = p(Expr::add([pow(v("x"), 2), pow(v("y"), 2), n(-1)]));
        let x_minus_1 = p(Expr::add([v("x"), n(-1)]));
        let strict_outside = Formula::And(vec![
            Formula::atom(disk.clone(), RelationOp::Le),
            Formula::atom(x_minus_1.clone(), RelationOp::Gt),
        ]);
        assert!(matches!(
            solve(&strict_outside, SmtLimits::default()),
            SmtResult::Unsat
        ));
        let tangent_touch = Formula::And(vec![
            Formula::atom(disk, RelationOp::Le),
            Formula::atom(x_minus_1, RelationOp::Ge),
        ]);
        let SmtResult::Sat(model) = solve(&tangent_touch, SmtLimits::default()) else {
            panic!("expected tangent point (1, 0)");
        };
        assert!(
            model
                .satisfies(&tangent_touch, SmtLimits::default())
                .unwrap()
        );

        // Nonlinear quartic sum of squares is globally nonnegative and touches 0 at (1, 1).
        let quartic = p(Expr::add([
            pow(sub(pow(v("x"), 2), v("y")), 2),
            pow(sub(v("x"), n(1)), 2),
        ]));
        assert!(matches!(
            solve(
                &Formula::atom(quartic.clone(), RelationOp::Lt),
                SmtLimits::default()
            ),
            SmtResult::Unsat
        ));
        let SmtResult::Sat(touch) = solve(
            &Formula::atom(quartic.clone(), RelationOp::Le),
            SmtLimits::default(),
        ) else {
            panic!("expected touch at (1, 1)");
        };
        assert!(
            touch
                .satisfies(
                    &Formula::atom(quartic, RelationOp::Eq),
                    SmtLimits::default()
                )
                .unwrap()
        );
    }

    #[test]
    fn existential_search_uses_brown_order_under_a_cell_budget() {
        let polynomial = p(Expr::add([v("x"), pow(v("y"), 4), pow(v("y"), 2)]));
        let formula = Formula::atom(polynomial, RelationOp::Eq);
        // Eliminating x gives three y-cells, each with a three-cell x-stack.
        let limits = SmtLimits::new(32, 8, CadLimits::default().with_max_cells(12));
        let SmtResult::Sat(model) = solve(&formula, limits) else {
            panic!("expected a witness within the Brown order cell budget");
        };
        assert!(model.satisfies(&formula, limits).unwrap());
    }
}
