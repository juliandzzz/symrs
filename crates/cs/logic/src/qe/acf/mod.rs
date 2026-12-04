//! Exact quantifier elimination over algebraically closed fields of characteristic zero.

use std::collections::BTreeSet;

use num_integer::Integer;
use num_traits::{One, Signed, Zero};
use symrs_algebra::polynomial::Polynomial;
use symrs_core::Symbol;

use crate::{Budget, LogicError, LogicLimits};

mod dnf;
mod fiber;
mod univariate;

/// A first-order formula over a field containing the rational coefficients.
/// An atomic polynomial denotes equality or inequality with zero.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum AcfFormula {
    True,
    False,
    Eq(Polynomial),
    Ne(Polynomial),
    Not(Box<Self>),
    And(Vec<Self>),
    Or(Vec<Self>),
    Implies(Box<Self>, Box<Self>),
    Exists(Symbol, Box<Self>),
    ForAll(Symbol, Box<Self>),
}

impl AcfFormula {
    pub fn exists(variable: impl Into<Symbol>, body: Self) -> Self {
        Self::Exists(variable.into(), Box::new(body))
    }

    pub fn forall(variable: impl Into<Symbol>, body: Self) -> Self {
        Self::ForAll(variable.into(), Box::new(body))
    }

    /// Returns an equivalent quantifier-free formula in ACF₀.
    pub fn eliminate_quantifiers(&self, limits: &LogicLimits) -> Result<Self, LogicError> {
        eliminate_quantifiers(self, limits)
    }

    /// Decides a closed sentence in ACF₀; free variables are rejected.
    pub fn decide(&self, limits: &LogicLimits) -> Result<bool, LogicError> {
        decide(self, limits)
    }
}

/// Eliminates quantifiers without taking the Zariski closure of the projected sets.
/// Returns an error if the input is malformed or the computation exceeds its limits.
pub fn eliminate_quantifiers(
    formula: &AcfFormula,
    limits: &LogicLimits,
) -> Result<AcfFormula, LogicError> {
    let mut budget = Budget::new(limits);
    validate_input(formula, false, &mut budget)?;
    Ok(reduce(formula, &mut budget)?.formula)
}

/// Decides a closed ACF₀ sentence exactly, or reports invalid input or exhaustion.
pub fn decide(formula: &AcfFormula, limits: &LogicLimits) -> Result<bool, LogicError> {
    let mut budget = Budget::new(limits);
    validate_input(formula, true, &mut budget)?;
    match reduce(formula, &mut budget)?.formula {
        AcfFormula::True => Ok(true),
        AcfFormula::False => Ok(false),
        _ => unreachable!("eliminating a closed ACF sentence yields a Boolean constant"),
    }
}

fn validate_input(
    formula: &AcfFormula,
    closed: bool,
    budget: &mut Budget,
) -> Result<(), LogicError> {
    Validation {
        closed,
        bound: BTreeSet::new(),
        nodes: 0,
        budget,
    }
    .visit(formula, 1)
}

struct Validation<'a, 'b> {
    closed: bool,
    bound: BTreeSet<&'a Symbol>,
    nodes: usize,
    budget: &'b mut Budget,
}

impl<'a> Validation<'a, '_> {
    fn visit(&mut self, formula: &'a AcfFormula, depth: usize) -> Result<(), LogicError> {
        use AcfFormula::*;
        self.budget.depth(depth)?;
        self.budget.tick()?;
        self.nodes = self.nodes.saturating_add(1);
        self.budget.nodes(self.nodes)?;
        match formula {
            True | False => {}
            Eq(polynomial) | Ne(polynomial) => self.polynomial(polynomial)?,
            Not(body) => self.visit(body, depth + 1)?,
            And(children) | Or(children) => {
                for child in children {
                    self.visit(child, depth + 1)?;
                }
            }
            Implies(left, right) => {
                self.visit(left, depth + 1)?;
                self.visit(right, depth + 1)?;
            }
            Exists(variable, body) | ForAll(variable, body) => {
                let inserted = self.bound.insert(variable);
                self.visit(body, depth + 1)?;
                if inserted {
                    self.bound.remove(variable);
                }
            }
        }
        Ok(())
    }

    fn polynomial(&mut self, polynomial: &Polynomial) -> Result<(), LogicError> {
        univariate::charge_polynomial(polynomial, self.budget)?;
        let variables = polynomial.variables();
        if !variables.is_sorted() || variables.windows(2).any(|pair| pair[0] == pair[1]) {
            return Err(LogicError::InvalidInput(
                "ACF polynomial variables must be sorted and distinct".into(),
            ));
        }
        for (exponents, coefficient) in polynomial {
            if exponents.len() != variables.len()
                || coefficient.is_zero()
                || !coefficient.denom().is_positive()
                || !coefficient.numer().gcd(coefficient.denom()).is_one()
            {
                return Err(LogicError::InvalidInput(
                    "invalid monomial or rational coefficient in ACF polynomial".into(),
                ));
            }
            if self.closed
                && let Some((variable, _)) = variables
                    .iter()
                    .zip(exponents)
                    .find(|(variable, power)| **power != 0 && !self.bound.contains(variable))
            {
                return Err(LogicError::InvalidInput(format!(
                    "free variable {} in ACF sentence",
                    variable.name()
                )));
            }
        }
        Ok(())
    }
}

fn reduce(formula: &AcfFormula, budget: &mut Budget) -> Result<Reduced, LogicError> {
    use AcfFormula::*;
    budget.tick()?;
    Ok(match formula {
        True | False => Reduced::truth(matches!(formula, True)),
        Eq(polynomial) | Ne(polynomial) => {
            univariate::charge_polynomial(polynomial, budget)?;
            Reduced::atom(polynomial.clone(), matches!(formula, Ne(_)))
        }
        Not(body) => reduce(body, budget)?.negate(budget)?,
        And(children) | Or(children) => group(
            children.iter().map(|child| (child, false)),
            matches!(formula, Or(_)),
            budget,
        )?,
        Implies(left, right) => group(
            [(left.as_ref(), true), (right.as_ref(), false)],
            true,
            budget,
        )?,
        Exists(variable, body) | ForAll(variable, body) => {
            let body = reduce(body, budget)?;
            let universal = matches!(formula, ForAll(..));
            if !body.mentions(variable, budget)? {
                body
            } else {
                let projected = fiber::project(variable, &body.formula, universal, budget)?;
                if universal {
                    projected.negate(budget)?
                } else {
                    projected
                }
            }
        }
    })
}

fn group<'a>(
    children: impl IntoIterator<Item = (&'a AcfFormula, bool)>,
    disjunction: bool,
    budget: &mut Budget,
) -> Result<Reduced, LogicError> {
    let mut group = Junction::new(disjunction);
    for (child, negate) in children {
        let child = reduce(child, budget)?;
        group.push(if negate { child.negate(budget)? } else { child }, budget)?;
        if group.absorbed {
            break;
        }
    }
    Ok(group.finish())
}

struct Reduced {
    formula: AcfFormula,
    nodes: usize,
    depth: usize,
}

impl Reduced {
    fn truth(value: bool) -> Self {
        Self::leaf(if value {
            AcfFormula::True
        } else {
            AcfFormula::False
        })
    }

    fn atom(polynomial: Polynomial, nonzero: bool) -> Self {
        if let Some(is_zero) = constant_zero(&polynomial) {
            Self::truth(is_zero != nonzero)
        } else {
            Self::leaf(if nonzero {
                AcfFormula::Ne(polynomial)
            } else {
                AcfFormula::Eq(polynomial)
            })
        }
    }

    fn leaf(formula: AcfFormula) -> Self {
        Self {
            formula,
            nodes: 1,
            depth: 1,
        }
    }

    fn negate(self, budget: &mut Budget) -> Result<Self, LogicError> {
        use AcfFormula::*;
        let Self {
            formula,
            nodes,
            depth,
        } = self;
        Ok(match formula {
            True => Self::truth(false),
            False => Self::truth(true),
            Eq(polynomial) => Self::leaf(Ne(polynomial)),
            Ne(polynomial) => Self::leaf(Eq(polynomial)),
            Not(formula) => Self {
                formula: *formula,
                nodes: nodes - 1,
                depth: depth - 1,
            },
            formula => {
                budget.depth(depth + 1)?;
                budget.nodes(nodes.saturating_add(1))?;
                budget.tick()?;
                Self {
                    formula: Not(Box::new(formula)),
                    nodes: nodes + 1,
                    depth: depth + 1,
                }
            }
        })
    }

    fn mentions(&self, variable: &Symbol, budget: &mut Budget) -> Result<bool, LogicError> {
        fn visit(
            formula: &AcfFormula,
            variable: &Symbol,
            budget: &mut Budget,
        ) -> Result<bool, LogicError> {
            use AcfFormula::*;
            budget.tick()?;
            match formula {
                True | False => Ok(false),
                Eq(polynomial) | Ne(polynomial) => {
                    let Ok(index) = polynomial.variables().binary_search(variable) else {
                        return Ok(false);
                    };
                    budget.charge(polynomial.term_count())?;
                    Ok(polynomial
                        .terms()
                        .any(|(exponents, _)| exponents[index] != 0))
                }
                Not(body) => visit(body, variable, budget),
                And(children) | Or(children) => {
                    for child in children {
                        if visit(child, variable, budget)? {
                            return Ok(true);
                        }
                    }
                    Ok(false)
                }
                _ => unreachable!("reduced ACF formulas have no quantifiers or implication"),
            }
        }
        visit(&self.formula, variable, budget)
    }
}

struct Junction {
    disjunction: bool,
    absorbed: bool,
    children: Vec<Reduced>,
    nodes: usize,
    depth: usize,
}

impl Junction {
    fn new(disjunction: bool) -> Self {
        Self {
            disjunction,
            absorbed: false,
            children: Vec::new(),
            nodes: 0,
            depth: 0,
        }
    }

    fn push(&mut self, child: Reduced, budget: &mut Budget) -> Result<(), LogicError> {
        if self.absorbed {
            return Ok(());
        }
        let value = match child.formula {
            AcfFormula::True => true,
            AcfFormula::False => false,
            _ => {
                let nodes = self.nodes.saturating_add(child.nodes);
                let depth = self.depth.max(child.depth);
                let junction = usize::from(!self.children.is_empty());
                budget.depth(depth + junction)?;
                budget.nodes(nodes.saturating_add(junction))?;
                budget.tick()?;
                self.nodes = nodes;
                self.depth = depth;
                self.children.push(child);
                return Ok(());
            }
        };
        if value == self.disjunction {
            self.absorbed = true;
            self.children.clear();
        }
        Ok(())
    }

    fn finish(mut self) -> Reduced {
        if self.absorbed {
            return Reduced::truth(self.disjunction);
        }
        match self.children.as_mut_slice() {
            [] => Reduced::truth(!self.disjunction),
            [_] => self.children.pop().expect("one child"),
            _ => {
                let children = self
                    .children
                    .into_iter()
                    .map(|child| child.formula)
                    .collect();
                Reduced {
                    formula: if self.disjunction {
                        AcfFormula::Or(children)
                    } else {
                        AcfFormula::And(children)
                    },
                    nodes: self.nodes + 1,
                    depth: self.depth + 1,
                }
            }
        }
    }
}

fn constant_zero(polynomial: &Polynomial) -> Option<bool> {
    match polynomial.terms().len() {
        0 => Some(true),
        1 if polynomial
            .terms()
            .all(|(powers, _)| powers.iter().all(|&power| power == 0)) =>
        {
            Some(false)
        }
        _ => None,
    }
}

#[cfg(test)]
mod tests;
