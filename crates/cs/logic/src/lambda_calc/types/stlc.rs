//! Structural checking of natural-deduction proof terms.

use std::collections::BTreeMap;

use crate::{Budget, LogicError, LogicLimits};

/// Propositions for the simply typed calculus: atoms, implication,
/// conjunction and disjunction. Atoms are rigid, not inference variables.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum StlcType {
    Atom(String),
    Arrow(Box<Self>, Box<Self>),
    Product(Box<Self>, Box<Self>),
    Sum(Box<Self>, Box<Self>),
}

/// An explicitly typed proof term. Lambda binders carry the premise type;
/// injections carry the type of the other summand. Case binder types are
/// determined by the scrutinee and scoped to their respective branches.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum StlcTerm {
    Var(String),
    Lambda {
        parameter: String,
        parameter_type: StlcType,
        body: Box<Self>,
    },
    Apply(Box<Self>, Box<Self>),
    Pair(Box<Self>, Box<Self>),
    First(Box<Self>),
    Second(Box<Self>),
    InLeft {
        value: Box<Self>,
        right_type: StlcType,
    },
    InRight {
        left_type: StlcType,
        value: Box<Self>,
    },
    Case {
        scrutinee: Box<Self>,
        left_name: String,
        left_branch: Box<Self>,
        right_name: String,
        right_branch: Box<Self>,
    },
}

/// Named open assumptions. An empty map checks closed proofs.
pub type StlcContext = BTreeMap<String, StlcType>;

/// Synthesizes the type of an explicitly typed term by checking each rule.
pub fn stlc_type(
    term: &StlcTerm,
    context: &StlcContext,
    limits: &LogicLimits,
) -> Result<StlcType, LogicError> {
    Checker::new(context, limits)?.synth(term, &Scope::Root(context), 1)
}

/// Checks that a term proves exactly `goal` under the supplied assumptions.
/// This checker does not use or trust Hindley–Milner inference.
pub fn check_stlc(
    term: &StlcTerm,
    context: &StlcContext,
    goal: &StlcType,
    limits: &LogicLimits,
) -> Result<(), LogicError> {
    let mut checker = Checker::new(context, limits)?;
    checker.measure(goal, &mut 0, 1)?;
    let inferred = checker.synth(term, &Scope::Root(context), 1)?;
    checker.expect_type(goal, &inferred, "proof does not have the requested type")
}

enum Scope<'a> {
    Root(&'a StlcContext),
    Binding {
        name: &'a str,
        ty: &'a StlcType,
        rest: &'a Self,
    },
}

struct Checker {
    budget: Budget,
    term_nodes: usize,
}

impl Checker {
    fn new(context: &StlcContext, limits: &LogicLimits) -> Result<Self, LogicError> {
        let budget = Budget::new(limits);
        budget.nodes(context.len())?;
        Ok(Self {
            budget,
            term_nodes: 0,
        })
    }

    fn synth(
        &mut self,
        term: &StlcTerm,
        scope: &Scope<'_>,
        depth: usize,
    ) -> Result<StlcType, LogicError> {
        self.budget.depth(depth)?;
        self.budget.tick()?;
        self.term_nodes += 1;
        self.budget.nodes(self.term_nodes)?;
        let child = depth + 1;
        match term {
            StlcTerm::Var(name) => {
                let ty = self.lookup(name, scope)?;
                self.copy_type(ty)
            }
            StlcTerm::Lambda {
                parameter,
                parameter_type,
                body,
            } => {
                let domain = self.copy_type(parameter_type)?;
                let local = Scope::Binding {
                    name: parameter,
                    ty: parameter_type,
                    rest: scope,
                };
                let range = self.synth(body, &local, child)?;
                self.binary(StlcType::Arrow, domain, range)
            }
            StlcTerm::Apply(function, argument) => {
                let StlcType::Arrow(domain, range) = self.synth(function, scope, child)? else {
                    return Err(invalid("application requires an implication"));
                };
                let argument = self.synth(argument, scope, child)?;
                self.expect_type(
                    &domain,
                    &argument,
                    "application argument does not match the domain",
                )?;
                Ok(*range)
            }
            StlcTerm::Pair(first, second) => {
                let first = self.synth(first, scope, child)?;
                let second = self.synth(second, scope, child)?;
                self.binary(StlcType::Product, first, second)
            }
            StlcTerm::First(pair) | StlcTerm::Second(pair) => {
                let StlcType::Product(first, second) = self.synth(pair, scope, child)? else {
                    return Err(invalid("projection requires a product"));
                };
                Ok(if matches!(term, StlcTerm::First(_)) {
                    *first
                } else {
                    *second
                })
            }
            StlcTerm::InLeft { value, right_type } => {
                let left = self.synth(value, scope, child)?;
                let right = self.copy_type(right_type)?;
                self.binary(StlcType::Sum, left, right)
            }
            StlcTerm::InRight { left_type, value } => {
                let left = self.copy_type(left_type)?;
                let right = self.synth(value, scope, child)?;
                self.binary(StlcType::Sum, left, right)
            }
            StlcTerm::Case {
                scrutinee,
                left_name,
                left_branch,
                right_name,
                right_branch,
            } => {
                let StlcType::Sum(left, right) = self.synth(scrutinee, scope, child)? else {
                    return Err(invalid("case analysis requires a sum"));
                };
                let left_scope = Scope::Binding {
                    name: left_name,
                    ty: &left,
                    rest: scope,
                };
                let right_scope = Scope::Binding {
                    name: right_name,
                    ty: &right,
                    rest: scope,
                };
                let left_result = self.synth(left_branch, &left_scope, child)?;
                let right_result = self.synth(right_branch, &right_scope, child)?;
                self.expect_type(
                    &left_result,
                    &right_result,
                    "case branches have different types",
                )?;
                Ok(left_result)
            }
        }
    }

    fn lookup<'a>(
        &mut self,
        name: &str,
        mut scope: &Scope<'a>,
    ) -> Result<&'a StlcType, LogicError> {
        loop {
            self.budget.tick()?;
            self.budget.charge(name.len())?;
            match scope {
                Scope::Root(context) => {
                    return context.get(name).ok_or_else(|| {
                        LogicError::InvalidInput(format!("unbound proof variable: {name}"))
                    });
                }
                Scope::Binding {
                    name: bound,
                    ty,
                    rest,
                } => {
                    if name == *bound {
                        return Ok(ty);
                    }
                    scope = rest;
                }
            }
        }
    }

    fn copy_type(&mut self, ty: &StlcType) -> Result<StlcType, LogicError> {
        self.measure(ty, &mut 0, 1)?;
        Ok(ty.clone())
    }

    fn binary(
        &mut self,
        constructor: fn(Box<StlcType>, Box<StlcType>) -> StlcType,
        left: StlcType,
        right: StlcType,
    ) -> Result<StlcType, LogicError> {
        let mut nodes = 1;
        self.measure(&left, &mut nodes, 2)?;
        self.measure(&right, &mut nodes, 2)?;
        Ok(constructor(Box::new(left), Box::new(right)))
    }

    fn measure(
        &mut self,
        ty: &StlcType,
        nodes: &mut usize,
        depth: usize,
    ) -> Result<(), LogicError> {
        self.budget.depth(depth)?;
        self.budget.tick()?;
        *nodes += 1;
        self.budget.nodes(*nodes)?;
        match ty {
            StlcType::Atom(name) => self.budget.charge(name.len()),
            StlcType::Arrow(first, second)
            | StlcType::Product(first, second)
            | StlcType::Sum(first, second) => {
                self.measure(first, nodes, depth + 1)?;
                self.measure(second, nodes, depth + 1)
            }
        }
    }

    fn expect_type(
        &mut self,
        expected: &StlcType,
        actual: &StlcType,
        message: &str,
    ) -> Result<(), LogicError> {
        if self.equal_types(expected, actual)? {
            Ok(())
        } else {
            Err(invalid(message))
        }
    }

    fn equal_types(&mut self, a: &StlcType, b: &StlcType) -> Result<bool, LogicError> {
        self.budget.tick()?;
        match (a, b) {
            (StlcType::Atom(a), StlcType::Atom(b)) => {
                self.budget.charge(a.len().min(b.len()))?;
                Ok(a == b)
            }
            (StlcType::Arrow(a, b), StlcType::Arrow(c, d))
            | (StlcType::Product(a, b), StlcType::Product(c, d))
            | (StlcType::Sum(a, b), StlcType::Sum(c, d)) => {
                Ok(self.equal_types(a, c)? && self.equal_types(b, d)?)
            }
            _ => Ok(false),
        }
    }
}

fn invalid(message: &str) -> LogicError {
    LogicError::InvalidInput(message.into())
}
