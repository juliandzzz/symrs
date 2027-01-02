//! Simplified quantifier-free matrices in integer negation normal form.

use std::collections::BTreeSet;

use num_bigint::BigInt;
use num_integer::Integer;
use num_traits::{One, Signed, Zero};
use symrs_core::Symbol;

use crate::{Budget, LogicError};

use super::syntax::{LinearTerm, PresburgerAtom, PresburgerFormula, words};

#[derive(Debug, Eq, Ord, PartialEq, PartialOrd)]
pub(super) enum Matrix {
    Truth(bool),
    Literal(Literal),
    Connective {
        any: bool,
        children: BTreeSet<Self>,
        size: usize,
        depth: usize,
    },
}

impl Matrix {
    pub(super) fn into_formula(self) -> PresburgerFormula {
        use PresburgerFormula::*;
        match self {
            Self::Truth(true) => True,
            Self::Truth(false) => False,
            Self::Literal(literal) => literal.into_formula(),
            Self::Connective { any, children, .. } => {
                let members = children.into_iter().map(Self::into_formula).collect();
                if any { Or(members) } else { And(members) }
            }
        }
    }

    pub(super) fn closed_truth(&self) -> bool {
        let Self::Truth(truth) = self else {
            unreachable!("a projected closed formula contains no variables");
        };
        *truth
    }

    pub(super) fn conjunctive_literals(&self) -> impl Iterator<Item = &Literal> {
        let (single, junction) = match self {
            Self::Literal(literal) => (Some(literal), None),
            Self::Connective {
                any: false,
                children,
                ..
            } => (None, Some(children)),
            _ => (None, None),
        };
        single
            .into_iter()
            .chain(junction.into_iter().flatten().filter_map(|child| {
                if let Self::Literal(literal) = child {
                    Some(literal)
                } else {
                    None
                }
            }))
    }

    fn shape(&self) -> (usize, usize) {
        match self {
            Self::Truth(_) => (1, 1),
            Self::Literal(literal) => {
                let depth = 1 + usize::from(matches!(
                    literal.predicate,
                    Predicate::Ne
                        | Predicate::Divides {
                            positive: false,
                            ..
                        }
                ));
                (literal.term.coefficients.len().saturating_add(depth), depth)
            }
            Self::Connective { size, depth, .. } => (*size, *depth),
        }
    }

    pub(super) fn scale_for(
        &self,
        variable: &Symbol,
        budget: &mut Budget,
    ) -> Result<Option<BigInt>, LogicError> {
        let mut scale: Option<BigInt> = None;
        self.visit_literals(budget, &mut |literal, budget| {
            if let Some(value) = literal.term.coefficients.get(variable) {
                scale = Some(match &scale {
                    Some(previous) => {
                        budget.charge(words(previous).saturating_add(words(value)))?;
                        previous.lcm(value)
                    }
                    None => value.abs(),
                });
            }
            Ok(())
        })?;
        Ok(scale)
    }

    pub(super) fn visit_literals(
        &self,
        budget: &mut Budget,
        visit: &mut impl FnMut(&Literal, &mut Budget) -> Result<(), LogicError>,
    ) -> Result<(), LogicError> {
        budget.tick()?;
        match self {
            Self::Truth(_) => Ok(()),
            Self::Literal(literal) => visit(literal, budget),
            Self::Connective { children, .. } => {
                for child in children {
                    child.visit_literals(budget, visit)?;
                }
                Ok(())
            }
        }
    }

    pub(super) fn map_literals(
        &self,
        negate_connectives: bool,
        budget: &mut Budget,
        map: &mut impl FnMut(&Literal, &mut Budget) -> Result<Self, LogicError>,
    ) -> Result<Self, LogicError> {
        budget.tick()?;
        match self {
            Self::Truth(truth) => Ok(Self::Truth(truth ^ negate_connectives)),
            Self::Literal(literal) => {
                literal.charge(budget)?;
                map(literal, budget)
            }
            Self::Connective { any, children, .. } => {
                let mut junction = Junction::new(any ^ negate_connectives);
                for child in children {
                    let member = child.map_literals(negate_connectives, budget, map)?;
                    if junction.push(member, budget)? {
                        break;
                    }
                }
                Ok(junction.finish())
            }
        }
    }
}

#[derive(Clone, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub(super) struct Literal {
    pub(super) predicate: Predicate,
    pub(super) term: LinearTerm,
}

#[derive(Clone, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub(super) enum Predicate {
    Le,
    Eq,
    Ne,
    Divides { modulus: BigInt, positive: bool },
}

impl Literal {
    pub(super) fn from_atom(atom: &PresburgerAtom, negated: bool) -> Self {
        let literal = match atom {
            PresburgerAtom::Le(term) => Self {
                predicate: Predicate::Le,
                term: term.clone(),
            },
            PresburgerAtom::Eq(term) => Self {
                predicate: Predicate::Eq,
                term: term.clone(),
            },
            PresburgerAtom::Lt(term) => {
                let mut term = term.clone();
                term.constant += 1;
                Self {
                    predicate: Predicate::Le,
                    term,
                }
            }
            PresburgerAtom::Divides(divisor, term) if divisor.is_zero() => Self {
                predicate: Predicate::Eq,
                term: term.clone(),
            },
            PresburgerAtom::Divides(divisor, term) => Self::divides(divisor.abs(), term.clone()),
        };
        if negated {
            literal.complemented()
        } else {
            literal
        }
    }

    pub(super) fn divides(modulus: BigInt, term: LinearTerm) -> Self {
        Self {
            predicate: Predicate::Divides {
                modulus,
                positive: true,
            },
            term,
        }
    }

    pub(super) fn complemented(mut self) -> Self {
        match &mut self.predicate {
            Predicate::Le => {
                self.term = self.term.negated();
                self.term.constant += 1;
            }
            Predicate::Eq => self.predicate = Predicate::Ne,
            Predicate::Ne => self.predicate = Predicate::Eq,
            Predicate::Divides { positive, .. } => *positive = !*positive,
        }
        self
    }

    pub(super) fn into_formula(self) -> PresburgerFormula {
        use PresburgerAtom::{Divides, Eq, Le};
        let (atom, negated) = match self.predicate {
            Predicate::Le => (Le(self.term), false),
            Predicate::Eq => (Eq(self.term), false),
            Predicate::Ne => (Eq(self.term), true),
            Predicate::Divides { modulus, positive } => (Divides(modulus, self.term), !positive),
        };
        let formula = PresburgerFormula::Atom(atom);
        if negated {
            PresburgerFormula::Not(Box::new(formula))
        } else {
            formula
        }
    }

    pub(super) fn simplified(mut self, budget: &mut Budget) -> Result<Matrix, LogicError> {
        self.charge(budget)?;
        let term = &mut self.term;
        if !term.coefficients.is_empty() {
            let mut gcd = match &self.predicate {
                Predicate::Divides { modulus, .. } => modulus.clone(),
                _ => BigInt::zero(),
            };
            for value in term.coefficients.values() {
                gcd = gcd.gcd(value);
                if gcd.is_one() {
                    break;
                }
            }
            if gcd > BigInt::one() {
                if let Predicate::Le = self.predicate {
                    term.constant = term.constant.div_ceil(&gcd);
                } else {
                    let (constant, remainder) = term.constant.div_rem(&gcd);
                    if !remainder.is_zero() {
                        return Ok(Matrix::Truth(matches!(
                            self.predicate,
                            Predicate::Ne
                                | Predicate::Divides {
                                    positive: false,
                                    ..
                                }
                        )));
                    }
                    term.constant = constant;
                }
                for value in term.coefficients.values_mut() {
                    *value /= &gcd;
                }
                if let Predicate::Divides { modulus, .. } = &mut self.predicate {
                    *modulus /= gcd;
                }
            }
        }
        if let Predicate::Divides { modulus, .. } = &self.predicate {
            term.constant %= modulus;
            term.coefficients.retain(|_, coefficient| {
                *coefficient %= modulus;
                !coefficient.is_zero()
            });
        }
        if term.coefficients.is_empty() {
            return Ok(Matrix::Truth(match self.predicate {
                Predicate::Le => !term.constant.is_positive(),
                Predicate::Eq => term.constant.is_zero(),
                Predicate::Ne => !term.constant.is_zero(),
                Predicate::Divides { positive, .. } => term.constant.is_zero() == positive,
            }));
        }
        let matrix = Matrix::Literal(self);
        let (nodes, depth) = matrix.shape();
        budget.nodes(nodes)?;
        budget.depth(depth)?;
        Ok(matrix)
    }

    pub(super) fn charge(&self, budget: &mut Budget) -> Result<(), LogicError> {
        if let Predicate::Divides { modulus, .. } = &self.predicate {
            budget.charge(words(modulus))?;
        }
        self.term.charge(budget)
    }
}

pub(super) struct Junction {
    any: bool,
    determined: bool,
    children: BTreeSet<Matrix>,
    size: usize,
    depth: usize,
}

impl Junction {
    pub(super) fn new(any: bool) -> Self {
        Self {
            any,
            determined: false,
            children: BTreeSet::new(),
            size: 0,
            depth: 0,
        }
    }

    pub(super) fn push(&mut self, member: Matrix, budget: &mut Budget) -> Result<bool, LogicError> {
        budget.tick()?;
        match member {
            Matrix::Truth(truth) => self.determined = truth == self.any,
            Matrix::Connective { any, children, .. } if any == self.any => {
                for child in children {
                    self.insert(child, budget)?;
                }
            }
            other => self.insert(other, budget)?,
        }
        Ok(self.determined)
    }

    fn insert(&mut self, member: Matrix, budget: &mut Budget) -> Result<(), LogicError> {
        let (size, depth) = member.shape();
        budget.charge(size)?;
        if !self.children.contains(&member) {
            self.size = self.size.saturating_add(size);
            self.depth = self.depth.max(depth);
            let connective = usize::from(!self.children.is_empty());
            budget.nodes(self.size.saturating_add(connective))?;
            budget.depth(self.depth + connective)?;
            self.children.insert(member);
        }
        Ok(())
    }

    pub(super) fn finish(mut self) -> Matrix {
        if self.determined {
            return Matrix::Truth(self.any);
        }
        match self.children.len() {
            0 => Matrix::Truth(!self.any),
            1 => self.children.pop_first().expect("one child"),
            _ => Matrix::Connective {
                any: self.any,
                children: self.children,
                size: self.size.saturating_add(1),
                depth: self.depth + 1,
            },
        }
    }
}
