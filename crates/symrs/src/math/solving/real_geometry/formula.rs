//! First-order formulas over ordered real fields, with exact sample evaluation.

use std::{
    cmp::Ordering,
    collections::{BTreeMap, BTreeSet, HashMap},
    fmt,
    ops::{BitAnd, BitOr, Not},
};

use num_rational::BigRational;
use num_traits::{One, Zero};

use crate::math::solving::real_algebraic::RealAlgebraic;
use crate::{Expr, ExprView, Polynomial, Symbol, substitute};

use super::algebraic::{distinct_variables, sign_at};
use super::limits::{CadLimits, GeometryError, GeometryResource, Work, check};
use super::polynomials::{add, coefficients, constant_value, degree, rename, scale, support};
use super::sos::is_nonnegative_quadratic;

/// Comparison of a polynomial with zero.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum RelationOp {
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
}

impl RelationOp {
    /// Tests this relation given the exact sign of the polynomial.
    pub fn holds(self, sign: Ordering) -> bool {
        match self {
            Self::Eq => sign.is_eq(),
            Self::Ne => !sign.is_eq(),
            Self::Lt => sign.is_lt(),
            Self::Le => !sign.is_gt(),
            Self::Gt => sign.is_gt(),
            Self::Ge => !sign.is_lt(),
        }
    }

    // Low to high bits encode less, equal and greater, respectively.
    pub(super) fn sign_mask(self, negative: bool) -> u8 {
        let positive = if negative {
            Ordering::Less
        } else {
            Ordering::Greater
        };
        u8::from(self.holds(positive.reverse()))
            | (u8::from(self.holds(Ordering::Equal)) << 1)
            | (u8::from(self.holds(positive)) << 2)
    }

    pub(super) fn from_sign_mask(mask: u8) -> Option<Self> {
        match mask {
            0b001 => Some(Self::Lt),
            0b010 => Some(Self::Eq),
            0b100 => Some(Self::Gt),
            0b011 => Some(Self::Le),
            0b110 => Some(Self::Ge),
            0b101 => Some(Self::Ne),
            0b111 => None,
            _ => unreachable!("at least one sign must remain allowed"),
        }
    }

    pub(super) fn complement(self) -> Self {
        match self {
            Self::Eq => Self::Ne,
            Self::Ne => Self::Eq,
            Self::Lt => Self::Ge,
            Self::Le => Self::Gt,
            Self::Gt => Self::Le,
            Self::Ge => Self::Lt,
        }
    }
}

/// An atomic comparison between a rational polynomial and zero.
#[derive(Clone, Debug, Eq, Hash, PartialEq)]
pub struct PolyConstraint {
    poly: Polynomial,
    op: RelationOp,
}

impl PolyConstraint {
    /// Constructs a polynomial comparison with zero, dropping unused ring tags.
    pub fn new(poly: Polynomial, op: RelationOp) -> Self {
        Self {
            poly: scale(&poly, &BigRational::one()),
            op,
        }
    }

    /// Compares the exact difference `lhs - rhs` with zero.
    pub fn between(lhs: &Polynomial, rhs: &Polynomial, op: RelationOp) -> Self {
        Self::new(lhs - rhs, op)
    }

    /// Compares the difference between two total rational polynomial expressions.
    ///
    /// # Errors
    ///
    /// Returns an error if either operand cannot be converted to a polynomial
    /// without discarding domain conditions or unsupported operations.
    pub fn between_expr(lhs: &Expr, rhs: &Expr, op: RelationOp) -> Result<Self, GeometryError> {
        let lhs = super::polynomials::real_polynomial(lhs)?;
        let rhs = super::polynomials::real_polynomial(rhs)?;
        Ok(Self::between(&lhs, &rhs, op))
    }

    /// Polynomial whose sign determines the comparison.
    pub fn polynomial(&self) -> &Polynomial {
        &self.poly
    }

    /// Returns the polynomial and its relation to zero.
    pub fn into_parts(self) -> (Polynomial, RelationOp) {
        (self.poly, self.op)
    }

    /// Tests this constraint given the exact sign of its polynomial.
    pub fn holds(&self, sign: Ordering) -> bool {
        self.op.holds(sign)
    }

    pub(super) fn relation(&self) -> RelationOp {
        self.op
    }

    fn constant_truth(&self) -> Option<bool> {
        constant_value(self.polynomial()).map(|value| self.holds(value.cmp(&BigRational::zero())))
    }
}

/// A first-order formula in the language of ordered real fields.
#[derive(Clone, Debug, Eq, Hash, PartialEq)]
pub enum RealFormula {
    True,
    False,
    Atom(PolyConstraint),
    Not(Box<Self>),
    And(Vec<Self>),
    Or(Vec<Self>),
    Implies(Box<Self>, Box<Self>),
    Exists(Symbol, Box<Self>),
    ForAll(Symbol, Box<Self>),
}

/// A quantifier in a capture-free prenex prefix.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum Quantifier {
    Exists(Symbol),
    ForAll(Symbol),
}

impl Quantifier {
    /// The variable bound by this quantifier.
    pub fn variable(&self) -> &Symbol {
        match self {
            Self::Exists(variable) | Self::ForAll(variable) => variable,
        }
    }
}

impl RealFormula {
    /// Constructs an atomic comparison, simplifying constant truth values.
    pub fn atom(polynomial: Polynomial, relation: RelationOp) -> Self {
        Self::from_constraint(PolyConstraint::new(polynomial, relation))
    }

    /// Proves a global non-strict comparison affine in one real sine or cosine.
    /// After lifting the term into its independent range `[-1, 1]`, the
    /// comparison must hold at both endpoints as an exact quadratic inequality.
    /// `false` means this proof rule did not certify the comparison.
    pub fn proves_bounded_comparison(
        lhs: &Expr,
        rhs: &Expr,
        relation: RelationOp,
        limits: CadLimits,
    ) -> Result<bool, GeometryError> {
        crate::check_cancelled()?;
        let (lhs, rhs) = match relation {
            RelationOp::Ge => (lhs, rhs),
            RelationOp::Le => (rhs, lhs),
            _ => return Ok(false),
        };
        if !lhs.domain_conditions().is_empty() || !rhs.domain_conditions().is_empty() {
            return Ok(false);
        }
        let mut bounded = None;
        for node in lhs.subexprs().chain(rhs.subexprs()) {
            crate::check_cancelled()?;
            if let ExprView::Function { function, args } = node.view() {
                if !matches!(function.name(), "sin" | "cos")
                    || !matches!(args, [arg] if Polynomial::from_expr(arg).is_ok())
                    || bounded.is_some_and(|prior| prior != node)
                {
                    return Ok(false);
                }
                bounded = Some(node);
            }
        }
        let Some(bounded) = bounded else {
            return Ok(false);
        };
        let symbol = (0..)
            .map(|index| Symbol::new(format!("$geometry_range_{index}")))
            .find(|fresh| !lhs.contains_symbol(fresh) && !rhs.contains_symbol(fresh))
            .expect("finite symbol inventory");
        let replacements = HashMap::from([(bounded.clone(), Expr::symbol(symbol.name()))]);
        let lift = |expr| {
            let lifted = substitute(expr, &replacements)
                .expect("fresh substitution preserves valid expressions");
            Polynomial::from_expr(&lifted).ok()
        };
        let (Some(lhs), Some(rhs)) = (lift(lhs), lift(rhs)) else {
            return Ok(false);
        };
        let mut work = Work::new(limits);
        let difference = add(&lhs, &scale(&rhs, &-BigRational::one()), &mut work)?;
        if degree(&difference, &symbol) > 1 {
            return Ok(false);
        }
        let mut coeffs = coefficients(&difference, &symbol);
        let base = coeffs.remove(&0).unwrap_or_else(Polynomial::zero);
        let factor = coeffs.remove(&1).unwrap_or_else(Polynomial::zero);
        let lower = add(&base, &scale(&factor, &-BigRational::one()), &mut work)?;
        let upper = add(&base, &factor, &mut work)?;
        Ok(is_nonnegative_quadratic(&lower, &mut work)?
            && is_nonnegative_quadratic(&upper, &mut work)?)
    }

    /// Constructs the polynomial comparison `lhs == rhs`.
    pub fn eq(lhs: &Polynomial, rhs: &Polynomial) -> Self {
        Self::from_constraint(PolyConstraint::between(lhs, rhs, RelationOp::Eq))
    }

    /// Constructs the comparison `polynomial == 0`.
    pub fn eq_zero(polynomial: Polynomial) -> Self {
        Self::atom(polynomial, RelationOp::Eq)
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

    /// Binds `variable` existentially in `body`.
    pub fn exists(variable: impl Into<Symbol>, body: Self) -> Self {
        Self::Exists(variable.into(), Box::new(body))
    }

    /// Binds `variable` universally in `body`.
    pub fn forall(variable: impl Into<Symbol>, body: Self) -> Self {
        Self::ForAll(variable.into(), Box::new(body))
    }

    /// Returns exactly the variables occurring outside a binding scope.
    pub fn free_variables(&self) -> BTreeSet<Symbol> {
        let mut free = BTreeSet::new();
        self.names(&mut free, &mut BTreeSet::new());
        free
    }

    /// Moves all quantifiers to the front, standardizes bound names apart,
    /// and places the matrix in negation normal form.
    pub fn prenex_normal_form(
        &self,
        limits: CadLimits,
    ) -> Result<(Vec<Quantifier>, Self), GeometryError> {
        self.validate(&mut Work::new(limits), 0)?;
        let (prefix, matrix) = self.prenex()?;
        Ok((prefix, Self::from_matrix(matrix)))
    }

    /// Evaluates a quantifier-free formula at a complete exact sample point.
    pub fn evaluate(
        &self,
        sample: &[(Symbol, RealAlgebraic)],
        limits: CadLimits,
    ) -> Result<bool, GeometryError> {
        self.evaluate_with_work(sample, &mut Work::new(limits))
    }

    pub(super) fn evaluate_with_work(
        &self,
        sample: &[(Symbol, RealAlgebraic)],
        work: &mut Work,
    ) -> Result<bool, GeometryError> {
        self.validate(work, 0)?;
        let (prefix, matrix) = self.prenex()?;
        if !prefix.is_empty() {
            return Err(GeometryError::QuantifiedFormula);
        }
        let variables = distinct_variables(sample.iter().map(|(variable, _)| variable.clone()))?;
        if let Some(variable) = matrix.free_variables().difference(&variables).next() {
            return Err(GeometryError::MissingVariable(variable.clone()));
        }
        matrix.evaluate_atoms(&mut |polynomial| sign_at(polynomial, sample, work))
    }

    pub(super) fn validate(&self, work: &mut Work, depth: usize) -> Result<(), GeometryError> {
        let mut pending = vec![(self, depth)];
        while let Some((formula, depth)) = pending.pop() {
            charge_formula_node(work, depth)?;
            match formula {
                Self::Atom(atom) => work.validate_polynomial(atom.polynomial())?,
                Self::Not(child) | Self::ForAll(_, child) | Self::Exists(_, child) => {
                    pending.push((child, depth))
                }
                Self::Implies(left, right) => {
                    pending.push((right, depth + 1));
                    pending.push((left, depth + 1));
                }
                Self::And(children) | Self::Or(children) => {
                    pending.extend(children.iter().rev().map(|child| (child, depth + 1)))
                }
                Self::True | Self::False => {}
            }
        }
        Ok(())
    }

    pub(super) fn prenex(&self) -> Result<(Vec<Quantifier>, Matrix), GeometryError> {
        let mut free = BTreeSet::new();
        let mut occupied = BTreeSet::new();
        self.names(&mut free, &mut occupied);
        let mut state = Prenex {
            prefix: Vec::new(),
            occupied,
            claimed: free,
            next_id: 0,
            scope: BTreeMap::new(),
        };
        let matrix = state.strip(self)?;
        Ok((state.prefix, matrix))
    }

    pub(super) fn from_matrix(matrix: Matrix) -> Self {
        match matrix {
            Matrix::Constant(value) => truth(value),
            Matrix::Atom(atom) => Self::Atom(atom),
            Matrix::And(children) => {
                Self::And(children.into_iter().map(Self::from_matrix).collect())
            }
            Matrix::Or(children) => Self::Or(children.into_iter().map(Self::from_matrix).collect()),
        }
    }

    fn from_constraint(atom: PolyConstraint) -> Self {
        match atom.constant_truth() {
            Some(value) => truth(value),
            None => Self::Atom(atom),
        }
    }

    fn names(&self, free: &mut BTreeSet<Symbol>, occupied: &mut BTreeSet<Symbol>) {
        let mut bound = Vec::new();
        let mut pending = vec![(self, 0usize)];
        while let Some((formula, depth)) = pending.pop() {
            bound.truncate(depth);
            match formula {
                Self::Atom(atom) => {
                    for name in support(atom.polynomial()) {
                        if !bound.contains(&name) {
                            free.insert(name.clone());
                        }
                        occupied.insert(name);
                    }
                }
                Self::ForAll(name, child) | Self::Exists(name, child) => {
                    occupied.insert(name.clone());
                    bound.push(name.clone());
                    pending.push((child, depth + 1));
                }
                Self::Implies(left, right) => {
                    pending.push((right, depth));
                    pending.push((left, depth));
                }
                Self::And(children) | Self::Or(children) => {
                    pending.extend(children.iter().rev().map(|child| (child, depth)));
                }
                Self::Not(child) => pending.push((child, depth)),
                Self::True | Self::False => {}
            }
        }
    }
}

impl BitAnd for RealFormula {
    type Output = Self;

    fn bitand(self, rhs: Self) -> Self {
        Self::and_all([self, rhs])
    }
}

impl BitOr for RealFormula {
    type Output = Self;

    fn bitor(self, rhs: Self) -> Self {
        Self::or_all([self, rhs])
    }
}

impl Not for RealFormula {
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

impl fmt::Display for RelationOp {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Eq => "==",
            Self::Ne => "!=",
            Self::Lt => "<",
            Self::Le => "<=",
            Self::Gt => ">",
            Self::Ge => ">=",
        })
    }
}

impl fmt::Display for PolyConstraint {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} {} 0", self.poly.to_expr(), self.op)
    }
}

impl fmt::Display for RealFormula {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::True => f.write_str("True"),
            Self::False => f.write_str("False"),
            Self::Atom(constraint) => write!(f, "{constraint}"),
            Self::Not(inner) => write!(f, "~({inner})"),
            Self::And(parts) => format_junction(parts, " & ", "True", f),
            Self::Or(parts) => format_junction(parts, " | ", "False", f),
            Self::Implies(left, right) => write!(f, "({left}) -> ({right})"),
            Self::Exists(symbol, body) => write!(f, "exists {}. ({body})", symbol.name()),
            Self::ForAll(symbol, body) => write!(f, "forall {}. ({body})", symbol.name()),
        }
    }
}

fn format_junction(
    parts: &[RealFormula],
    operator: &str,
    empty: &str,
    f: &mut fmt::Formatter<'_>,
) -> fmt::Result {
    if parts.is_empty() {
        return f.write_str(empty);
    }
    for (index, part) in parts.iter().enumerate() {
        if index > 0 {
            f.write_str(operator)?;
        }
        match part {
            RealFormula::True | RealFormula::False => write!(f, "{part}")?,
            _ => write!(f, "({part})")?,
        }
    }
    Ok(())
}

fn truth(value: bool) -> RealFormula {
    if value {
        RealFormula::True
    } else {
        RealFormula::False
    }
}

fn junction(children: impl IntoIterator<Item = RealFormula>, disjunction: bool) -> RealFormula {
    use RealFormula::{And, False, Or, True};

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

/// Quantifier-free matrix in negation normal form; every atom is a total polynomial.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(super) enum Matrix {
    Constant(bool),
    Atom(PolyConstraint),
    And(Vec<Self>),
    Or(Vec<Self>),
}

impl Matrix {
    pub(super) fn atom(polynomial: Polynomial, relation: RelationOp) -> Self {
        let atom = PolyConstraint::new(polynomial, relation);
        match atom.constant_truth() {
            Some(value) => Self::Constant(value),
            None => Self::Atom(atom),
        }
    }

    pub(super) fn and_all(terms: impl IntoIterator<Item = Self>) -> Self {
        Self::junction(terms, false)
    }

    pub(super) fn or_all(terms: impl IntoIterator<Item = Self>) -> Self {
        Self::junction(terms, true)
    }

    pub(super) fn negated(self) -> Self {
        match self {
            Self::Constant(value) => Self::Constant(!value),
            Self::Atom(mut atom) => {
                atom.op = atom.op.complement();
                Self::Atom(atom)
            }
            Self::And(children) => Self::or_all(children.into_iter().map(Self::negated)),
            Self::Or(children) => Self::and_all(children.into_iter().map(Self::negated)),
        }
    }

    pub(super) fn free_variables(&self) -> BTreeSet<Symbol> {
        let mut variables = BTreeSet::new();
        self.atomic_polynomials(&mut |polynomial| variables.extend(support(polynomial)));
        variables
    }

    pub(super) fn atomic_polynomials(&self, visit: &mut impl FnMut(&Polynomial)) {
        match self {
            Self::Constant(_) => {}
            Self::Atom(atom) => visit(atom.polynomial()),
            Self::And(children) | Self::Or(children) => {
                for child in children {
                    child.atomic_polynomials(visit);
                }
            }
        }
    }

    pub(super) fn evaluate_atoms(
        &self,
        sign: &mut impl FnMut(&Polynomial) -> Result<Ordering, GeometryError>,
    ) -> Result<bool, GeometryError> {
        match self {
            Self::Constant(value) => Ok(*value),
            Self::Atom(atom) => Ok(atom.holds(sign(atom.polynomial())?)),
            Self::And(children) | Self::Or(children) => {
                let want = matches!(self, Self::Or(_));
                for child in children {
                    if child.evaluate_atoms(sign)? == want {
                        return Ok(want);
                    }
                }
                Ok(!want)
            }
        }
    }

    pub(super) fn validate(&self, work: &mut Work, depth: usize) -> Result<(), GeometryError> {
        charge_formula_node(work, depth)?;
        match self {
            Self::Constant(_) => {}
            Self::Atom(atom) => work.validate_polynomial(atom.polynomial())?,
            Self::And(children) | Self::Or(children) => {
                for child in children {
                    child.validate(work, depth + 1)?;
                }
            }
        }
        Ok(())
    }

    pub(super) fn junction(children: impl IntoIterator<Item = Self>, disjunction: bool) -> Self {
        let mut result = Vec::new();
        for child in children {
            match (disjunction, child) {
                (_, Self::Constant(value)) if value == disjunction => return Self::Constant(value),
                (_, Self::Constant(_)) => {}
                (true, Self::Or(nested)) | (false, Self::And(nested)) => {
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
            0 => Self::Constant(!disjunction),
            1 => result.pop().expect("one formula"),
            _ if disjunction => Self::Or(result),
            _ => Self::And(result),
        }
    }
}

/// Encode a truth-labelled stack, relaxing signs only if no competing
/// description becomes indistinguishable. Used by both CAD and local covers.
pub(super) fn describe_stack(
    signatures: &[Vec<(&Polynomial, Ordering)>],
    descriptions: &[Matrix],
    work: &mut Work,
) -> Result<Matrix, GeometryError> {
    let mut accepted = Vec::new();
    for (index, description) in descriptions.iter().enumerate() {
        if *description == Matrix::Constant(false) {
            continue;
        }
        let atoms = minimal_sign_conditions(signatures, descriptions, index, work)?;
        let branch = Matrix::and_all(atoms.into_iter().chain([description.clone()]));
        if !accepted.contains(&branch) {
            accepted.push(branch);
        }
    }
    Ok(Matrix::or_all(accepted))
}

fn minimal_sign_conditions(
    signatures: &[Vec<(&Polynomial, Ordering)>],
    descriptions: &[Matrix],
    index: usize,
    work: &mut Work,
) -> Result<Vec<Matrix>, GeometryError> {
    let signature = &signatures[index];
    let mut competing = Vec::new();
    for (other, outcome) in signatures.iter().zip(descriptions) {
        if outcome != &descriptions[index] {
            work.step(signature.len().max(1))?;
            if signature
                .iter()
                .map(|(_, sign)| sign)
                .eq(other.iter().map(|(_, sign)| sign))
            {
                return Err(GeometryError::Invariant(
                    "different QE descriptions share a full CAD sign signature",
                ));
            }
            competing.push(other);
        }
    }
    let mut allowed: Vec<_> = signature.iter().map(|(_, sign)| sign_bit(*sign)).collect();
    for column in (0..signature.len()).rev() {
        for bit in [0b001, 0b010, 0b100] {
            if allowed[column] & bit != 0 {
                continue;
            }
            allowed[column] |= bit;
            for other in &competing {
                work.step(signature.len().max(1))?;
                if allowed
                    .iter()
                    .zip(other.iter())
                    .all(|(mask, (_, actual))| mask & sign_bit(*actual) != 0)
                {
                    allowed[column] &= !bit;
                    break;
                }
            }
        }
    }
    Ok(signature
        .iter()
        .zip(allowed)
        .filter_map(|(&(polynomial, _), signs)| {
            RelationOp::from_sign_mask(signs).map(|op| Matrix::atom(polynomial.clone(), op))
        })
        .collect())
}

fn sign_bit(sign: Ordering) -> u8 {
    match sign {
        Ordering::Less => 0b001,
        Ordering::Equal => 0b010,
        Ordering::Greater => 0b100,
    }
}

fn charge_formula_node(work: &mut Work, depth: usize) -> Result<(), GeometryError> {
    // Alternating Boolean junctions survive normalization and still require recursive
    // Matrix clone, negation and substitution. Unary binders and negations do not.
    check(depth, 256, GeometryResource::FormulaDepth)?;
    work.step(1)
}

struct Prenex {
    prefix: Vec<Quantifier>,
    occupied: BTreeSet<Symbol>,
    claimed: BTreeSet<Symbol>,
    next_id: usize,
    scope: BTreeMap<Symbol, Symbol>,
}

impl Prenex {
    fn strip(&mut self, root: &RealFormula) -> Result<Matrix, GeometryError> {
        enum Step<'a> {
            Visit(&'a RealFormula, bool),
            Junction(usize, bool),
            Restore(&'a Symbol, Option<Symbol>),
        }
        let mut pending = vec![Step::Visit(root, false)];
        let mut matrices = Vec::new();
        while let Some(step) = pending.pop() {
            crate::check_cancelled()?;
            match step {
                Step::Visit(formula, negate) => match formula {
                    RealFormula::True => matrices.push(Matrix::Constant(!negate)),
                    RealFormula::False => matrices.push(Matrix::Constant(negate)),
                    RealFormula::Atom(atom) => {
                        let polynomial = rename(atom.polynomial(), |name| {
                            self.scope.get(name).unwrap_or(name).clone()
                        });
                        let relation = if negate {
                            atom.relation().complement()
                        } else {
                            atom.relation()
                        };
                        matrices.push(Matrix::atom(polynomial, relation));
                    }
                    RealFormula::Not(child) => pending.push(Step::Visit(child, !negate)),
                    RealFormula::Implies(left, right) => {
                        pending.push(Step::Junction(matrices.len(), !negate));
                        pending.push(Step::Visit(right, negate));
                        pending.push(Step::Visit(left, !negate));
                    }
                    RealFormula::And(children) | RealFormula::Or(children) => {
                        let disjunction = matches!(formula, RealFormula::Or(_)) ^ negate;
                        // Visit even simplified-away branches to standardize all binders.
                        pending.push(Step::Junction(matrices.len(), disjunction));
                        pending.extend(
                            children
                                .iter()
                                .rev()
                                .map(|child| Step::Visit(child, negate)),
                        );
                    }
                    RealFormula::Exists(name, child) | RealFormula::ForAll(name, child) => {
                        let new = self.fresh(name);
                        let exists = matches!(formula, RealFormula::Exists(..)) ^ negate;
                        self.prefix.push(if exists {
                            Quantifier::Exists(new.clone())
                        } else {
                            Quantifier::ForAll(new.clone())
                        });
                        let outer = self.scope.insert(name.clone(), new);
                        pending.push(Step::Restore(name, outer));
                        pending.push(Step::Visit(child, negate));
                    }
                },
                Step::Junction(start, disjunction) => {
                    let children = matrices.split_off(start);
                    matrices.push(Matrix::junction(children, disjunction));
                }
                Step::Restore(name, outer) => {
                    if let Some(outer) = outer {
                        self.scope.insert(name.clone(), outer);
                    } else {
                        self.scope.remove(name);
                    }
                }
            }
        }
        Ok(matrices.pop().expect("root has a matrix"))
    }

    fn fresh(&mut self, name: &Symbol) -> Symbol {
        if self.claimed.insert(name.clone()) {
            return name.clone();
        }
        loop {
            let candidate = Symbol::new(format!("$geometry_bound_{}", self.next_id));
            self.next_id += 1;
            if self.occupied.insert(candidate.clone()) {
                self.claimed.insert(candidate.clone());
                return candidate;
            }
        }
    }
}
