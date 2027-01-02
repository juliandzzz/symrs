//! SMT formulas, exact models, and their CDCL decision loop.

use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::ops::{BitAnd, BitOr, Not};

use num_traits::{One, Signed};
use symrs::math::RealAlgebraic;
use symrs::math::logic::{BoolExpr, IncrementalSat};
use symrs::math::real_geometry::GeometryError;
use symrs::math::real_geometry::affine::is_affine;
use symrs::math::real_geometry::formula::{PolyConstraint, RealFormula, RelationOp};
use symrs::{Expr, Polynomial, Symbol};
use symrs_algebra::polynomial::canonical_support;
use thiserror::Error;

use crate::nlsat::NlsatConflict;
use crate::polynomial::constant_sign;
use crate::virtual_sub::formula_walk::{Tree, Visit, Walk};

use super::theory::{Constraint, Theory, TheoryDecision};
use super::{SmtBackend, SmtLimits, SmtUnknown};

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

impl Tree for Formula {
    fn child(&self, index: usize) -> Option<&Self> {
        match self {
            Self::And(children) | Self::Or(children) => children.get(index),
            Self::Not(child) if index == 0 => Some(child),
            Self::Implies(a, b) | Self::Iff(a, b) => [a.as_ref(), b.as_ref()].get(index).copied(),
            _ => None,
        }
    }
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
    /// Returns an error if the formula contains a quantifier or the operation is cancelled.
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
        convert_real(formula)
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
    #[error(transparent)]
    Cancelled(#[from] symrs_core::Cancelled),
    #[error("no value for proposition {0}")]
    MissingProposition(String),
    #[error("model check exceeds its formula size limit")]
    FormulaSize,
    #[error(transparent)]
    Geometry(#[from] GeometryError),
}

impl Model {
    pub(crate) fn from_assignments(
        reals: Vec<(Symbol, RealAlgebraic)>,
        props: BTreeMap<String, bool>,
    ) -> Self {
        Self { reals, props }
    }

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
        self.evaluate(formula, limits, true)
    }

    /// External witnesses must account for atoms even in dead Boolean branches.
    pub(crate) fn replay_all(
        &self,
        formula: &Formula,
        limits: SmtLimits,
    ) -> Result<bool, ModelError> {
        self.evaluate(formula, limits, false)
    }

    fn evaluate(
        &self,
        formula: &Formula,
        limits: SmtLimits,
        short_circuit: bool,
    ) -> Result<bool, ModelError> {
        let mut remaining = limits.max_formula_nodes;
        for event in Walk::new(formula) {
            if let Visit::Enter(..) = event {
                symrs_core::check_cancelled()?;
                remaining = remaining.checked_sub(1).ok_or(ModelError::FormulaSize)?;
            }
        }
        // Exact geometry validates the supplied sample on each call. Project onto
        // the atom support so a sparse query never scans the full model per atom.
        let index: HashMap<_, _> = self
            .reals
            .iter()
            .map(|(name, value)| (name, value))
            .collect();
        let mut walk = Walk::new(formula);
        let mut values = Vec::<bool>::new();
        while let Some(event) = walk.next() {
            symrs_core::check_cancelled()?;
            let Visit::Leave(formula, count) = event else {
                continue;
            };
            let value = match formula {
                Formula::True => true,
                Formula::False => false,
                Formula::Prop(name) => self
                    .proposition(name)
                    .ok_or_else(|| ModelError::MissingProposition(name.clone()))?,
                Formula::Atom(p, relation) => {
                    let point: Vec<_> = p
                        .variables()
                        .iter()
                        .filter_map(|name| {
                            index.get(name).map(|&value| (name.clone(), value.clone()))
                        })
                        .collect();
                    RealFormula::atom(p.clone(), *relation).evaluate(&point, limits.cad)?
                }
                Formula::And(_) | Formula::Or(_) => {
                    let disjunction = matches!(formula, Formula::Or(_));
                    let start = values.len() - count;
                    let children = &values[start..];
                    let result = if disjunction {
                        children.contains(&true)
                    } else {
                        !children.contains(&false)
                    };
                    values.truncate(start);
                    result
                }
                Formula::Not(_) => !values.pop().expect("negation operand"),
                Formula::Implies(..) if count == 1 => {
                    values.pop();
                    true
                }
                Formula::Implies(..) | Formula::Iff(..) => {
                    let rhs = values.pop().expect("right operand");
                    let lhs = values.pop().expect("left operand");
                    if matches!(formula, Formula::Iff(..)) {
                        lhs == rhs
                    } else {
                        !lhs || rhs
                    }
                }
            };
            if short_circuit {
                walk.skip_siblings_if(|parent| {
                    matches!(
                        (parent, value),
                        (Formula::And(_) | Formula::Implies(..), false) | (Formula::Or(_), true)
                    )
                });
            }
            values.push(value);
        }
        Ok(values.pop().expect("root formula"))
    }
}

pub(super) fn search<'a>(
    formulas: impl IntoIterator<Item = &'a Formula>,
    limits: SmtLimits,
    backend: SmtBackend,
    mut record_conflict: impl FnMut(NlsatConflict),
) -> Result<Option<Model>, SmtUnknown> {
    symrs_core::check_cancelled()?;
    let mut encoding = Encoding::new(limits.max_formula_nodes);
    let terms = formulas
        .into_iter()
        .map(|formula| encoding.encode(formula))
        .collect::<Result<Vec<_>, _>>()?;
    let mut clauses = vec![encoding.lower(Term::junction(terms, false)?)];
    clauses.append(&mut encoding.definitions);
    let single_cube = clauses.iter().all(is_cube);
    let mut sat = IncrementalSat::new(&BoolExpr::And(clauses));
    let mut theory = Theory::new(limits);
    loop {
        symrs_core::check_cancelled()?;
        let assignment = sat.solve();
        symrs_core::check_cancelled()?;
        let Some(assignment) = assignment else {
            return Ok(None);
        };
        match theory.check(encoding.constraints(&assignment), backend, single_cube)? {
            TheoryDecision::Sat(reals) => {
                let mut model = Model {
                    reals,
                    props: encoding.props(&assignment),
                };
                // Tautologies can remove every occurrence of a real coordinate.
                model.complete_constants(
                    encoding.variables.into_iter().map(Symbol::name),
                    std::iter::empty(),
                )?;
                return Ok(Some(model));
            }
            TheoryDecision::Conflict(core, explanation) => {
                explanation.into_iter().for_each(&mut record_conflict);
                if single_cube {
                    return Ok(None);
                }
                sat.block(core.into_iter().map(|i| &encoding.atoms[i].0));
            }
        }
    }
}

fn is_cube(expression: &BoolExpr) -> bool {
    match expression {
        BoolExpr::True | BoolExpr::False | BoolExpr::Var(_) => true,
        BoolExpr::Not(child) => matches!(**child, BoolExpr::Var(_)),
        BoolExpr::And(children) => children.iter().all(is_cube),
        _ => false,
    }
}

// Delay assigning Boolean variables until proportional affine tests have
// been intersected or united. Bits correspond to negative, zero, positive.
enum Term<'a> {
    Sign(&'a Polynomial, u8),
    Boolean(BoolExpr),
    Junction(bool, Vec<Self>),
    Equivalent(Box<(Self, Self)>),
}

impl<'a> Term<'a> {
    fn constant(value: bool) -> Self {
        Self::Boolean(if value {
            BoolExpr::True
        } else {
            BoolExpr::False
        })
    }

    fn negated(self) -> Self {
        match self {
            Self::Sign(plane, mask) => Self::Sign(plane, mask ^ 0b111),
            Self::Boolean(BoolExpr::True) => Self::constant(false),
            Self::Boolean(BoolExpr::False) => Self::constant(true),
            Self::Boolean(expression) => Self::Boolean(expression.negated()),
            Self::Junction(op, children) => {
                Self::Junction(!op, children.into_iter().map(Self::negated).collect())
            }
            Self::Equivalent(pair) => {
                let (left, right) = *pair;
                Self::Equivalent(Box::new((left.negated(), right)))
            }
        }
    }

    fn equivalent(self, other: Self) -> Self {
        match (self, other) {
            (Self::Sign(a, left), Self::Sign(b, right)) if a == b => match left ^ right {
                0 => Self::constant(true),
                0b111 => Self::constant(false),
                different => Self::Sign(a, different ^ 0b111),
            },
            (Self::Boolean(BoolExpr::True), term) | (term, Self::Boolean(BoolExpr::True)) => term,
            (Self::Boolean(BoolExpr::False), term) | (term, Self::Boolean(BoolExpr::False)) => {
                term.negated()
            }
            pair => Self::Equivalent(Box::new(pair)),
        }
    }

    fn junction(mut pending: Vec<Self>, disjunction: bool) -> Result<Self, SmtUnknown> {
        let mut positions = HashMap::new();
        let absorbing_mask = if disjunction { 0b111 } else { 0 };
        let mut terms = Vec::new();
        pending.reverse();
        while let Some(term) = pending.pop() {
            symrs_core::check_cancelled()?;
            match term {
                Self::Boolean(value @ (BoolExpr::True | BoolExpr::False)) => {
                    if matches!(value, BoolExpr::True) == disjunction {
                        return Ok(Self::constant(disjunction));
                    }
                }
                Self::Junction(op, nested) if op == disjunction => {
                    pending.extend(nested.into_iter().rev());
                }
                Self::Sign(plane, mask) => {
                    let index = *positions.entry(plane).or_insert_with(|| {
                        terms.push(Self::Sign(plane, mask));
                        terms.len() - 1
                    });
                    let Self::Sign(_, allowed) = &mut terms[index] else {
                        unreachable!()
                    };
                    if disjunction {
                        *allowed |= mask;
                    } else {
                        *allowed &= mask;
                    }
                    if *allowed == absorbing_mask {
                        return Ok(Self::constant(disjunction));
                    }
                }
                other => terms.push(other),
            }
        }
        Ok(if terms.is_empty() {
            Self::constant(!disjunction)
        } else if terms.len() == 1 {
            terms.pop().expect("one term")
        } else {
            Self::Junction(disjunction, terms)
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct Atom<'a>(&'a Polynomial, RelationOp);

struct Encoding<'a> {
    variables: BTreeSet<&'a Symbol>,
    planes: HashMap<Polynomial, (&'a Polynomial, bool)>,
    atoms: Vec<(String, Atom<'a>)>,
    indices: HashMap<Atom<'a>, usize>,
    propositions: BTreeMap<String, String>,
    definitions: Vec<BoolExpr>,
    remaining: usize,
}

impl<'a> Encoding<'a> {
    fn new(remaining: usize) -> Self {
        Self {
            variables: BTreeSet::new(),
            planes: HashMap::new(),
            atoms: Vec::new(),
            indices: HashMap::new(),
            propositions: BTreeMap::new(),
            definitions: Vec::new(),
            remaining,
        }
    }

    fn encode(&mut self, root: &'a Formula) -> Result<Term<'a>, SmtUnknown> {
        let mut values = Vec::<Term<'a>>::new();
        let mut depth = 0usize;
        for event in Walk::new(root) {
            symrs_core::check_cancelled()?;
            let (formula, count) = match event {
                Visit::Enter(_, _) => {
                    self.remaining = self
                        .remaining
                        .checked_sub(1)
                        .ok_or(SmtUnknown::FormulaSize)?;
                    depth += 1;
                    continue;
                }
                Visit::Leave(node, count) => (node, count),
            };
            depth -= 1;
            let mut value = match formula {
                Formula::True => Term::Boolean(BoolExpr::True),
                Formula::False => Term::Boolean(BoolExpr::False),
                Formula::Prop(name) => {
                    let next = self.propositions.len();
                    Term::Boolean(BoolExpr::var(
                        self.propositions
                            .entry(name.clone())
                            .or_insert_with(|| format!("p{next}"))
                            .clone(),
                    ))
                }
                Formula::Atom(polynomial, relation) => self.test(polynomial, *relation),
                Formula::And(_) | Formula::Or(_) => {
                    let children = values.split_off(values.len() - count);
                    Term::junction(children, matches!(formula, Formula::Or(_)))?
                }
                Formula::Not(_) => values.pop().expect("negation operand").negated(),
                Formula::Implies(..) | Formula::Iff(..) => {
                    let rhs = values.pop().expect("right operand");
                    let lhs = values.pop().expect("left operand");
                    if matches!(formula, Formula::Iff(..)) {
                        lhs.equivalent(rhs)
                    } else {
                        Term::junction(vec![lhs.negated(), rhs], true)?
                    }
                }
            };
            // The downstream Tseitin encoder is recursive. Name deep subtrees
            // without exposing the auxiliary variables in the user model.
            if depth != 0
                && depth.is_multiple_of(64)
                && matches!(
                    value,
                    Term::Junction(..) | Term::Equivalent(..) | Term::Boolean(BoolExpr::Not(_))
                )
            {
                let auxiliary = BoolExpr::var(format!("t{}", self.definitions.len()));
                let definition = auxiliary.clone().equivalent(self.lower(value));
                self.definitions.push(definition);
                value = Term::Boolean(auxiliary);
            }
            values.push(value);
        }
        Ok(values.pop().expect("root formula"))
    }

    fn test(&mut self, polynomial: &'a Polynomial, relation: RelationOp) -> Term<'a> {
        self.variables.extend(polynomial.variables());
        if let Some(sign) = constant_sign(polynomial) {
            return Term::constant(relation.holds(sign));
        }
        let (plane, flipped) = if is_affine(polynomial) {
            let (_, leading) = polynomial
                .terms()
                .next_back()
                .expect("nonconstant polynomial");
            let mut key = canonical_support(polynomial.clone());
            if !leading.is_one() {
                for coefficient in key.terms.values_mut() {
                    *coefficient /= leading;
                }
            }
            let negative = leading.numer().is_negative() != leading.denom().is_negative();
            let (plane, reversed) = *self.planes.entry(key).or_insert((polynomial, negative));
            (plane, reversed != negative)
        } else {
            (polynomial, false)
        };
        let positive = if flipped {
            Ordering::Less
        } else {
            Ordering::Greater
        };
        let mask = u8::from(relation.holds(positive.reverse()))
            | (u8::from(relation.holds(Ordering::Equal)) << 1)
            | (u8::from(relation.holds(positive)) << 2);
        Term::Sign(plane, mask)
    }

    fn lower(&mut self, term: Term<'a>) -> BoolExpr {
        match term {
            Term::Boolean(value) => value,
            Term::Equivalent(pair) => {
                let (left, right) = *pair;
                self.lower(left).equivalent(self.lower(right))
            }
            Term::Junction(disjunction, children) => {
                let values = children
                    .into_iter()
                    .map(|child| self.lower(child))
                    .collect();
                if disjunction {
                    BoolExpr::Or(values)
                } else {
                    BoolExpr::And(values)
                }
            }
            Term::Sign(plane, mask) => {
                let relation = match mask {
                    0b001 => RelationOp::Lt,
                    0b010 => RelationOp::Eq,
                    0b011 => RelationOp::Le,
                    0b100 => RelationOp::Gt,
                    0b101 => RelationOp::Ne,
                    0b110 => RelationOp::Ge,
                    _ => unreachable!("constant masks are folded before lowering"),
                };
                self.encode_atom(plane, relation)
            }
        }
    }

    fn encode_atom(&mut self, polynomial: &'a Polynomial, relation: RelationOp) -> BoolExpr {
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
            self.atoms.push((format!("a{next}"), atom));
            next
        });
        let variable = BoolExpr::var(self.atoms[index].0.clone());
        if positive {
            variable
        } else {
            variable.negated()
        }
    }

    fn constraints(&self, assignment: &BTreeMap<String, bool>) -> Vec<Constraint<'a>> {
        self.atoms
            .iter()
            .enumerate()
            .map(|(index, (name, atom))| {
                let Atom(polynomial, relation) = *atom;
                let relation = if assignment[name] {
                    relation
                } else {
                    complement(relation)
                };
                Constraint::new(index, polynomial, relation)
            })
            .collect()
    }

    fn props(&self, assignment: &BTreeMap<String, bool>) -> BTreeMap<String, bool> {
        self.propositions
            .iter()
            .map(|(name, key)| (name.clone(), assignment.get(key).copied().unwrap_or(false)))
            .collect()
    }
}

pub(super) fn has_quantifiers(
    root: &RealFormula,
    mut remaining: usize,
) -> Result<bool, SmtUnknown> {
    let mut quantified = false;
    let mut pending = vec![root];
    while let Some(tree) = pending.pop() {
        for event in Walk::new(tree) {
            let Visit::Enter(node, _) = event else {
                continue;
            };
            symrs_core::check_cancelled()?;
            remaining = remaining.checked_sub(1).ok_or(SmtUnknown::FormulaSize)?;
            // The Boolean walker treats each quantifier as a leaf.
            if let RealFormula::Exists(_, body) | RealFormula::ForAll(_, body) = node {
                quantified = true;
                pending.push(body);
            }
        }
    }
    Ok(quantified)
}

fn convert_real(root: &RealFormula) -> Result<Formula, GeometryError> {
    let mut values = Vec::<Formula>::new();
    for event in Walk::new(root) {
        symrs_core::check_cancelled()?;
        let Visit::Leave(formula, count) = event else {
            continue;
        };
        let value = match formula {
            RealFormula::True => Formula::True,
            RealFormula::False => Formula::False,
            RealFormula::Atom(atom) => Formula::from_constraint(atom.clone()),
            RealFormula::Not(_) => !values.pop().expect("negation operand"),
            RealFormula::And(_) | RealFormula::Or(_) => {
                let converted = values.split_off(values.len() - count);
                if matches!(formula, RealFormula::And(_)) {
                    Formula::And(converted)
                } else {
                    Formula::Or(converted)
                }
            }
            RealFormula::Implies(..) => {
                let rhs = values.pop().expect("consequent");
                values.pop().expect("antecedent").implies(rhs)
            }
            RealFormula::Exists(..) | RealFormula::ForAll(..) => {
                return Err(GeometryError::QuantifiedFormula);
            }
        };
        values.push(value);
    }
    Ok(values.pop().expect("root formula"))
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
