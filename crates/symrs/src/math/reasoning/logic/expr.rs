//! Propositional expressions, equivalent normal forms, and equisatisfiable encoding.

use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::ops::Not;

/// A finite propositional formula over named Boolean variables.
///
/// Variable names are arbitrary strings and are compared for exact equality.
/// An empty conjunction is true; empty disjunction and parity are false.
/// A one-member conjunction, disjunction, or parity equals its member.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum BoolExpr {
    /// The Boolean constant true.
    True,
    /// The Boolean constant false.
    False,
    /// A named variable.
    Var(String),
    /// Logical negation.
    Not(Box<BoolExpr>),
    /// Conjunction: all members are true.
    And(Vec<BoolExpr>),
    /// Disjunction: at least one member is true.
    Or(Vec<BoolExpr>),
    /// Parity: an odd number of members are true.
    Xor(Vec<BoolExpr>),
    /// Material implication, with antecedent first.
    Implies(Box<BoolExpr>, Box<BoolExpr>),
    /// Biconditional: the two operands have equal truth values.
    Equivalent(Box<BoolExpr>, Box<BoolExpr>),
}

/// CNF produced by Tseitin encoding, including a unit clause asserting the root.
///
/// Every satisfying assignment of the expression extends to a satisfying
/// assignment of the encoding, and every satisfying assignment of the encoding
/// restricts to a satisfying assignment of the expression.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TseitinCnf {
    original: BTreeMap<String, usize>,
    variable_count: usize,
    clauses: Vec<Vec<isize>>,
}

impl BoolExpr {
    /// Constructs a named variable.
    pub fn var(name: impl Into<String>) -> Self {
        Self::Var(name.into())
    }

    /// Constructs a conjunction in iterator order, without simplification.
    pub fn and(members: impl IntoIterator<Item = Self>) -> Self {
        Self::And(members.into_iter().collect())
    }

    /// Constructs a disjunction in iterator order, without simplification.
    pub fn or(members: impl IntoIterator<Item = Self>) -> Self {
        Self::Or(members.into_iter().collect())
    }

    /// Constructs a parity expression in iterator order, without simplification.
    pub fn xor(members: impl IntoIterator<Item = Self>) -> Self {
        Self::Xor(members.into_iter().collect())
    }

    /// Constructs the negation of this expression.
    pub fn negated(self) -> Self {
        Self::Not(Box::new(self))
    }

    /// Constructs `self → consequent`.
    pub fn implies(self, consequent: Self) -> Self {
        Self::Implies(Box::new(self), Box::new(consequent))
    }

    /// Constructs `self ↔ other`.
    pub fn equivalent(self, other: Self) -> Self {
        Self::Equivalent(Box::new(self), Box::new(other))
    }

    /// Evaluates under a possibly partial assignment; extra entries are ignored.
    ///
    /// A missing variable is unknown. A false conjunct determines a conjunction,
    /// and a true disjunct determines a disjunction, even with other unknown
    /// operands. Implication follows the same rule for `¬antecedent ∨ consequent`.
    /// Otherwise, an unknown operand propagates as `None`. Evaluation does not
    /// test satisfiability to discover identities such as `p ∨ ¬p`.
    pub fn eval(&self, assignment: &BTreeMap<String, bool>) -> Option<bool> {
        match self {
            Self::True => Some(true),
            Self::False => Some(false),
            Self::Var(name) => assignment.get(name).copied(),
            Self::Not(expr) => expr.eval(assignment).map(Not::not),
            Self::And(members) => {
                evaluate_junction(members.iter().map(|m| m.eval(assignment)), false)
            }
            Self::Or(members) => {
                evaluate_junction(members.iter().map(|m| m.eval(assignment)), true)
            }
            Self::Xor(members) => members
                .iter()
                .try_fold(false, |parity, expr| Some(parity ^ expr.eval(assignment)?)),
            Self::Implies(a, b) => match a.eval(assignment) {
                Some(false) => Some(true),
                Some(true) => b.eval(assignment),
                None => b.eval(assignment).filter(|&value| value),
            },
            Self::Equivalent(a, b) => Some(a.eval(assignment)? == b.eval(assignment)?),
        }
    }

    /// Returns every variable name that occurs syntactically, in sorted order.
    pub fn free_vars(&self) -> BTreeSet<String> {
        let mut names = BTreeSet::new();
        self.collect_vars(&mut names);
        names.into_iter().map(str::to_owned).collect()
    }

    /// Converts to an equivalent expression using only constants, literals,
    /// conjunction, and disjunction. Negation occurs only on variables.
    pub fn to_nnf(&self) -> Self {
        self.nnf(false)
    }

    /// Converts to equivalent conjunctive normal form: a conjunction of
    /// disjunctions of literals, possibly eliding singleton gates and constants.
    /// Distribution can take exponential space.
    pub fn to_cnf(&self) -> Self {
        self.distributed(false)
    }

    /// Converts to equivalent disjunctive normal form: a disjunction of
    /// conjunctions of literals, possibly eliding singleton gates and constants.
    /// Distribution can take exponential space.
    pub fn to_dnf(&self) -> Self {
        self.distributed(true)
    }

    /// Encodes the formula with a linear number of variables and literal
    /// occurrences in the size of the input tree, without distributing gates.
    pub fn to_tseitin_cnf(&self) -> TseitinCnf {
        let original: BTreeMap<_, _> = self.free_vars().into_iter().zip(1..).collect();
        let mut encoder = TseitinEncoder {
            variable_count: original.len(),
            original: &original,
            clauses: Vec::new(),
            truth: None,
        };
        let root = encoder.encode(self);
        encoder.clauses.push(vec![root]);
        let TseitinEncoder {
            variable_count,
            clauses,
            ..
        } = encoder;
        TseitinCnf {
            original,
            variable_count,
            clauses,
        }
    }

    fn collect_vars<'a>(&'a self, names: &mut BTreeSet<&'a str>) {
        match self {
            Self::Var(name) => {
                names.insert(name);
            }
            Self::Not(expr) => expr.collect_vars(names),
            Self::And(members) | Self::Or(members) | Self::Xor(members) => {
                for expr in members {
                    expr.collect_vars(names);
                }
            }
            Self::Implies(a, b) | Self::Equivalent(a, b) => {
                a.collect_vars(names);
                b.collect_vars(names);
            }
            Self::True | Self::False => {}
        }
    }

    fn nnf(&self, negated: bool) -> Self {
        match self {
            Self::True => Self::constant(!negated),
            Self::False => Self::constant(negated),
            Self::Var(_) if negated => self.clone().negated(),
            Self::Var(_) => self.clone(),
            Self::Not(expr) => expr.nnf(!negated),
            Self::And(members) | Self::Or(members) => {
                let disjunction = matches!(self, Self::Or(_)) ^ negated;
                Self::junction(members.iter().map(|m| m.nnf(negated)), disjunction)
            }
            Self::Implies(a, b) => Self::junction([a.nnf(!negated), b.nnf(negated)], !negated),
            Self::Equivalent(a, b) => Self::parity_nnf(|n| a.nnf(n), |n| b.nnf(n), !negated),
            Self::Xor(members) => Self::xor_nnf(members, negated),
        }
    }

    fn xor_nnf(members: &[Self], negated: bool) -> Self {
        match members {
            [] => Self::constant(negated),
            [expr] => expr.nnf(negated),
            _ => {
                // Balancing avoids duplicating the entire parity prefix at each step.
                let (left, right) = members.split_at(members.len() / 2);
                Self::parity_nnf(
                    |n| Self::xor_nnf(left, n),
                    |n| Self::xor_nnf(right, n),
                    negated,
                )
            }
        }
    }

    fn parity_nnf(
        left: impl Fn(bool) -> Self,
        right: impl Fn(bool) -> Self,
        negated: bool,
    ) -> Self {
        Self::junction(
            [
                Self::junction([left(false), right(!negated)], false),
                Self::junction([left(true), right(negated)], false),
            ],
            true,
        )
    }

    fn distributed(&self, dnf: bool) -> Self {
        let rows = normal_rows(self.to_nnf(), dnf);
        Self::junction(
            rows.into_iter()
                .map(|literals| Self::junction(literals, !dnf)),
            dnf,
        )
    }

    pub(super) fn junction(members: impl IntoIterator<Item = Self>, disjunction: bool) -> Self {
        let mut flat = Vec::new();
        for expr in members {
            match expr {
                Self::True if disjunction => return Self::True,
                Self::False if !disjunction => return Self::False,
                Self::True | Self::False => {}
                Self::And(children) if !disjunction => flat.extend(children),
                Self::Or(children) if disjunction => flat.extend(children),
                _ => flat.push(expr),
            }
        }
        match flat.len() {
            0 => Self::constant(!disjunction),
            1 => flat.pop().expect("singleton junction"),
            _ if disjunction => Self::Or(flat),
            _ => Self::And(flat),
        }
    }

    const fn constant(value: bool) -> Self {
        if value { Self::True } else { Self::False }
    }
}

impl Not for BoolExpr {
    type Output = Self;

    fn not(self) -> Self {
        self.negated()
    }
}

impl TseitinCnf {
    /// Returns the ordered CNF clauses as signed nonzero DIMACS literals.
    /// A negative literal negates the variable named by its absolute ID.
    pub fn clauses(&self) -> &[Vec<isize>] {
        &self.clauses
    }

    /// Returns the total number of variables, including auxiliaries.
    /// IDs form the contiguous range `1..=variable_count()`.
    pub const fn variable_count(&self) -> usize {
        self.variable_count
    }

    /// Iterates over original variables and their 1-based IDs in name order.
    /// Original IDs precede every auxiliary ID, even for redundant variables.
    pub fn original_variables(&self) -> impl ExactSizeIterator<Item = (&str, usize)> + '_ {
        self.original.iter().map(|(name, &id)| (name.as_str(), id))
    }

    /// Looks up the ID of an original variable by its name.
    pub fn variable_id(&self, name: &str) -> Option<usize> {
        self.original.get(name).copied()
    }
}

fn evaluate_junction(
    values: impl IntoIterator<Item = Option<bool>>,
    decisive: bool,
) -> Option<bool> {
    let mut result = Some(!decisive);
    for value in values {
        match value {
            Some(value) if value == decisive => return Some(decisive),
            None => result = None,
            Some(_) => {}
        }
    }
    result
}

fn normal_rows(expr: BoolExpr, dnf: bool) -> Vec<Vec<BoolExpr>> {
    match expr {
        BoolExpr::True | BoolExpr::False => {
            if matches!(expr, BoolExpr::True) == dnf {
                vec![Vec::new()]
            } else {
                Vec::new()
            }
        }
        BoolExpr::And(members) if !dnf => members
            .into_iter()
            .flat_map(|m| normal_rows(m, dnf))
            .collect(),
        BoolExpr::Or(members) if dnf => members
            .into_iter()
            .flat_map(|m| normal_rows(m, dnf))
            .collect(),
        BoolExpr::And(members) | BoolExpr::Or(members) => {
            let mut members = members.into_iter();
            let first = members.next().expect("nonempty NNF junction");
            let mut rows = normal_rows(first, dnf);
            for member in members {
                rows = distribute(rows, normal_rows(member, dnf));
                if rows.is_empty() {
                    break;
                }
            }
            rows
        }
        BoolExpr::Var(_) | BoolExpr::Not(_) => vec![vec![expr]],
        BoolExpr::Xor(_) | BoolExpr::Implies(..) | BoolExpr::Equivalent(..) => {
            unreachable!("distribution requires negation normal form")
        }
    }
}

fn distribute(mut left: Vec<Vec<BoolExpr>>, right: Vec<Vec<BoolExpr>>) -> Vec<Vec<BoolExpr>> {
    if let [suffix] = right.as_slice() {
        for row in &mut left {
            row.extend(suffix.iter().cloned());
        }
        return left;
    }
    left.iter()
        .flat_map(|prefix| {
            right
                .iter()
                .map(move |suffix| prefix.iter().chain(suffix).cloned().collect())
        })
        .collect()
}

struct TseitinEncoder<'a> {
    original: &'a BTreeMap<String, usize>,
    variable_count: usize,
    clauses: Vec<Vec<isize>>,
    truth: Option<isize>,
}

impl TseitinEncoder<'_> {
    fn encode(&mut self, expr: &BoolExpr) -> isize {
        match expr {
            BoolExpr::True => self.truth(),
            BoolExpr::False => -self.truth(),
            BoolExpr::Var(name) => signed_id(self.original[name]),
            BoolExpr::Not(member) => -self.encode(member),
            BoolExpr::And(members) => {
                let inputs = members.iter().map(|m| self.encode(m)).collect();
                self.conjunction(inputs)
            }
            BoolExpr::Or(members) => {
                let inputs = members.iter().map(|m| -self.encode(m)).collect();
                -self.conjunction(inputs)
            }
            BoolExpr::Xor(members) => {
                let Some((first, rest)) = members.split_first() else {
                    return -self.truth();
                };
                let mut parity = self.encode(first);
                for expr in rest {
                    let next = self.encode(expr);
                    parity = self.xor(parity, next);
                }
                parity
            }
            BoolExpr::Implies(a, b) => {
                let (antecedent, consequent) = (self.encode(a), self.encode(b));
                -self.conjunction(vec![antecedent, -consequent])
            }
            BoolExpr::Equivalent(a, b) => {
                let (a, b) = (self.encode(a), self.encode(b));
                -self.xor(a, b)
            }
        }
    }

    fn conjunction(&mut self, mut inputs: Vec<isize>) -> isize {
        let mut seen = HashSet::with_capacity(inputs.len());
        inputs.retain(|&input| seen.insert(input));
        if inputs.iter().any(|&input| seen.contains(&-input)) {
            return -self.truth();
        }
        match inputs.as_slice() {
            [] => self.truth(),
            [input] => *input,
            _ => {
                let output = self.fresh();
                self.clauses
                    .extend(inputs.iter().map(|&input| vec![-output, input]));
                self.clauses.push(
                    std::iter::once(output)
                        .chain(inputs.into_iter().map(|input| -input))
                        .collect(),
                );
                output
            }
        }
    }

    fn xor(&mut self, a: isize, b: isize) -> isize {
        if a == b {
            return -self.truth();
        }
        if a == -b {
            return self.truth();
        }
        let output = self.fresh();
        self.clauses.extend([
            vec![-output, a, b],
            vec![-output, -a, -b],
            vec![output, -a, b],
            vec![output, a, -b],
        ]);
        output
    }

    fn truth(&mut self) -> isize {
        if let Some(truth) = self.truth {
            return truth;
        }
        let truth = self.fresh();
        self.clauses.push(vec![truth]);
        self.truth = Some(truth);
        truth
    }

    fn fresh(&mut self) -> isize {
        self.variable_count += 1;
        signed_id(self.variable_count)
    }
}

fn signed_id(id: usize) -> isize {
    isize::try_from(id).expect("an allocated Tseitin variable ID fits in isize")
}
