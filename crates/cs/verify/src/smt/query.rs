//! SMT formulas, exact models, and their CDCL decision loop.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::ops::{BitAnd, BitOr, Not};

use symrs::math::RealAlgebraic;
use symrs::math::logic::{BoolExpr, satisfiable};
use symrs::math::real_geometry::formula::{PolyConstraint, RealFormula, RelationOp};
use symrs::math::real_geometry::{CadLimits, GeometryError, GeometryResource};
use symrs::{Expr, Polynomial, Symbol};
use thiserror::Error;

use crate::nlsat::NlsatConflict;
use crate::polynomial::constant_sign;

use super::theory::{Constraint, Theory, TheoryDecision};
use super::{SmtBackend, SmtLimits, SmtUnknown};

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
    fn from_constraint(constraint: PolyConstraint) -> Self {
        let (polynomial, relation) = constraint.into_parts();
        Self::atom(polynomial, relation)
    }
}

impl Formula {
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

#[derive(Debug)]
pub enum SmtResult {
    Sat(Model),
    Unsat,
    Unknown(SmtUnknown),
}

impl SmtResult {
    pub(super) fn from_model(model: Option<Model>) -> Self {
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

pub(super) fn search<'a>(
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
    let mut theory = Theory::new(limits);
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
        let constraints = literals
            .iter()
            .enumerate()
            .map(|(index, l)| Constraint::new(index, l.atom.0, l.relation()))
            .collect();
        match theory.check(constraints, backend)? {
            TheoryDecision::Sat(reals) => {
                return Ok(Some(Model {
                    reals,
                    props: encoding.props(&assignment),
                }));
            }
            TheoryDecision::Conflict(core, explanation) => {
                explanation.into_iter().for_each(&mut record_conflict);
                clauses.push(BoolExpr::or(
                    core.into_iter().map(|i| literals[i].blocking_term()),
                ));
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
