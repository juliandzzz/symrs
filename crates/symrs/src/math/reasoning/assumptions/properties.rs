//! Local scalar and operator closure. Unknown properties are not negative facts.

use std::collections::{HashMap, HashSet};

use num_integer::Integer as _;
use num_traits::Signed;

use super::{LocalFacts, Predicate};
use crate::math::PredicateDecision;
use crate::{Expr, ExprView};

const REAL: u16 = 1;
const INTEGER: u16 = 1 << 1;
const EVEN: u16 = 1 << 2;
const ODD: u16 = 1 << 3;
const FINITE: u16 = 1 << 4;
const HERMITIAN: u16 = 1 << 5;
const UNITARY: u16 = 1 << 6;

#[derive(Clone, Copy, Default)]
struct Properties {
    yes: u16,
    no: u16,
}

impl LocalFacts {
    pub(super) fn property(&self, predicate: &Predicate) -> PredicateDecision {
        let Some((value, kind)) = property_kind(predicate) else {
            return PredicateDecision::Unknown;
        };
        let properties = self.properties(value);
        if properties.no & kind != 0 {
            PredicateDecision::False
        } else if properties.has(kind) {
            PredicateDecision::True
        } else {
            PredicateDecision::Unknown
        }
    }

    pub(super) fn incompatible_properties(&self, left: &Expr, right: &Expr) -> bool {
        let a = self.properties(left);
        let b = self.properties(right);
        (a.yes & b.no) | (a.no & b.yes) != 0
    }

    fn properties(&self, value: &Expr) -> Properties {
        self.infer(value, &mut Inference::default())
    }
}

fn property_kind(predicate: &Predicate) -> Option<(&Expr, u16)> {
    Some(match predicate {
        Predicate::Real(x) => (x, REAL),
        Predicate::Integer(x) => (x, INTEGER),
        Predicate::Even(x) => (x, EVEN),
        Predicate::Odd(x) => (x, ODD),
        Predicate::Finite(x) => (x, FINITE),
        Predicate::Hermitian(x) => (x, HERMITIAN),
        Predicate::Unitary(x) => (x, UNITARY),
        _ => return None,
    })
}

impl Properties {
    fn has(self, bits: u16) -> bool {
        self.yes & bits == bits
    }

    fn close(mut self) -> Self {
        if self.yes & (EVEN | ODD) != 0 {
            self.yes |= INTEGER;
        }
        if self.has(INTEGER) {
            self.yes |= REAL;
        }
        if self.has(REAL) {
            self.yes |= FINITE;
        }
        if self.no & FINITE != 0 {
            self.no |= REAL;
        }
        if self.no & REAL != 0 {
            self.no |= INTEGER;
        }
        if self.no & INTEGER != 0 {
            self.no |= EVEN | ODD;
        }
        if self.has(INTEGER) {
            if self.no & ODD != 0 {
                self.yes |= EVEN;
            }
            if self.no & EVEN != 0 {
                self.yes |= ODD;
            }
        }
        if self.has(EVEN) {
            self.no |= ODD;
        }
        if self.has(ODD) {
            self.no |= EVEN;
        }
        self
    }
}

#[derive(Default)]
struct Inference {
    visiting: HashSet<Expr>,
    memo: HashMap<Expr, Properties>,
}

impl LocalFacts {
    fn infer(&self, value: &Expr, cache: &mut Inference) -> Properties {
        if let Some(result) = cache.memo.get(value) {
            return *result;
        }
        if cache.visiting.contains(value) || symrs_core::check_cancelled().is_err() {
            return Properties::default();
        }
        let class = self.equality_class(value);
        cache.visiting.extend(class.iter().cloned());
        let mut result = Properties::default();
        for member in &class {
            for (p, truth) in self.incident(member) {
                if let Some((_, kind)) = property_kind(p) {
                    if truth {
                        result.yes |= kind;
                    } else {
                        result.no |= kind;
                    }
                }
                match p {
                    Predicate::PositiveInteger(_) if truth => result.yes |= INTEGER,
                    Predicate::Positive(_)
                    | Predicate::NonNegative(_)
                    | Predicate::Negative(_)
                    | Predicate::NonPositive(_)
                    | Predicate::Less(..)
                    | Predicate::LessOrEqual(..)
                    | Predicate::Greater(..)
                    | Predicate::GreaterOrEqual(..) => result.yes |= REAL,
                    _ => {}
                }
            }
            result.yes |= self.structural(member, &mut result.no, cache);
        }
        let result = result.close();
        for member in class {
            cache.visiting.remove(&member);
            cache.memo.insert(member, result);
        }
        result
    }

    fn structural(&self, expr: &Expr, no: &mut u16, cache: &mut Inference) -> u16 {
        match expr.view() {
            ExprView::Rational(r) => {
                if !r.is_integer() {
                    *no |= INTEGER;
                    return REAL;
                }
                if r.numer().is_even() { EVEN } else { ODD }
            }
            ExprView::Add(terms) => self.combine(terms, false, cache),
            ExprView::Mul(factors) => self.combine(factors, true, cache),
            ExprView::Pow { base, exponent } => {
                let properties = self.infer(base, cache);
                let mut keep = REAL | HERMITIAN | UNITARY;
                if exponent.is_positive() {
                    keep |= INTEGER | EVEN | ODD | FINITE;
                }
                properties.yes & keep
            }
            ExprView::Function { function, args } => match (function.name(), args) {
                ("Pi" | "E", []) => {
                    *no |= INTEGER;
                    REAL
                }
                ("I", []) => {
                    *no |= REAL;
                    FINITE
                }
                ("Re" | "Im" | "re" | "im" | "abs" | "Abs", [_]) => REAL,
                ("sin" | "Sin" | "cos" | "Cos" | "exp" | "Exp" | "sinh" | "cosh" | "tanh", [x]) => {
                    self.infer(x, cache).yes & (REAL | FINITE)
                }
                ("adjoint" | "Adjoint" | "Dagger" | "ConjugateTranspose", [x]) => {
                    self.infer(x, cache).yes & (HERMITIAN | UNITARY)
                }
                ("MatMul" | "matmul" | "NonCommutativeMultiply", factors)
                    if !factors.is_empty() =>
                {
                    self.combine(factors, true, cache) & UNITARY
                }
                ("IdentityMatrix", [_]) => HERMITIAN | UNITARY,
                _ => 0,
            },
            _ => 0,
        }
    }

    fn combine(&self, terms: &[Expr], product: bool, cache: &mut Inference) -> u16 {
        let mut common = REAL | INTEGER | FINITE | HERMITIAN | UNITARY;
        let mut odd = 0;
        let mut even = 0;
        let mut real = 0;
        let mut hermitian = 0;
        for term in terms {
            let p = self.infer(term, cache);
            common &= p.yes;
            odd += usize::from(p.has(ODD));
            even += usize::from(p.has(EVEN));
            real += usize::from(p.has(REAL));
            hermitian += usize::from(p.has(HERMITIAN) && !p.has(REAL));
        }
        if product {
            // Products of Hermitian operators need not be Hermitian.
            common &= !HERMITIAN;
            if hermitian == 1 && real + 1 == terms.len() {
                common |= HERMITIAN;
            }
            if even > 0 && common & INTEGER != 0 {
                common |= EVEN;
            }
            if odd == terms.len() {
                common |= ODD;
            }
        } else {
            common &= !UNITARY;
            if even + odd == terms.len() {
                common |= if odd.is_even() { EVEN } else { ODD };
            }
        }
        common
    }
}
