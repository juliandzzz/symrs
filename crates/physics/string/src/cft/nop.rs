//! Quasi-associativity expands composites; negative-mode commutators order PBW words.

use std::cmp::Ordering;
use std::collections::BTreeMap;

use num_bigint::BigInt;
use num_rational::BigRational;
use symrs_core::{Expr, int};

use super::field::{Field, Jet, Parity};

/// PBW straightening depends only on the singular-products oracle.
pub(super) struct NormalOrdering<F>(pub(super) F);

impl<F: Fn(&Field, &Field) -> BTreeMap<usize, Field>> NormalOrdering<F> {
    /// Straighten right-nested words into generator/derivative order,
    /// eliminating repeated odd jets with their self-contractions.
    pub fn canonical(&self, field: &Field) -> Field {
        let mut result = Field::zero();
        for (word, scalar) in field.terms() {
            if ordered(word) {
                result.accumulate(word.to_vec(), scalar.clone());
            } else {
                result = result.plus(&self.straighten(word).scale(scalar.clone()));
            }
        }
        result
    }

    /// The (-1)-product, linear in each argument. This is generally neither
    /// graded commutative nor associative.
    pub fn normal(&self, left: &Field, right: &Field) -> Field {
        let right = self.canonical(right);
        let mut result = Field::zero();
        for (word, scalar) in left.terms() {
            result = result.plus(&self.normal_word(word, &right).scale(scalar.clone()));
        }
        result
    }

    /// Translation acts by Leibniz on a word before PBW straightening.
    pub fn derivative(&self, field: &Field, order: usize) -> Field {
        let mut result = self.canonical(field);
        for _ in 0..order {
            let mut next = Field::zero();
            for (word, scalar) in result.terms() {
                for i in 0..word.len() {
                    let mut term = word.to_vec();
                    term[i].order += 1;
                    next.accumulate(term, scalar.clone());
                }
            }
            result = self.canonical(&next);
            if result.is_zero() {
                break;
            }
        }
        result
    }

    /// Quasi-associativity correction `:(:ab:)c: - :a(:bc:):`,
    /// computed from the singular OPEs, not by subtracting the two products.
    pub fn associator(&self, a: &Field, b: &Field, c: &Field) -> Field {
        let mut result = Field::zero();
        for (x, alpha) in a.terms() {
            for (y, beta) in b.terms() {
                let value = self.word_associator(x, y, c);
                result = result.plus(&value.scale(alpha * beta));
            }
        }
        result
    }

    fn normal_word(&self, left: &[Jet], right: &Field) -> Field {
        if right.is_zero() {
            return Field::zero();
        }
        let Some((head, tail)) = left.split_first() else {
            return right.clone();
        };
        if tail.is_empty() {
            return self.prepend(head, right);
        }
        let nested = self.prepend(head, &self.normal_word(tail, right));
        nested.plus(&self.word_associator(std::slice::from_ref(head), tail, right))
    }

    fn word_associator(&self, x: &[Jet], y: &[Jet], c: &Field) -> Field {
        let a = Field::word(x.to_vec());
        let b = Field::word(y.to_vec());
        let sign = int(interchange(odd(x), odd(y)));
        let defect = |left: &Field, contracted: &Field| {
            let mut sum = Field::zero();
            for (q, pole) in (self.0)(contracted, c) {
                let term = self.normal(&self.derivative(left, q), &pole);
                sum = sum.plus(&term.scale(divided(q)));
            }
            sum
        };
        defect(&a, &b).plus(&defect(&b, &a).scale(sign))
    }

    fn straighten(&self, word: &[Jet]) -> Field {
        word.iter()
            .rev()
            .fold(Field::one(), |tail, j| self.prepend(j, &tail))
    }

    fn prepend(&self, a: &Jet, right: &Field) -> Field {
        let mut result = Field::zero();
        for (word, scalar) in right.terms() {
            let term = self.insert_jet(a, word);
            result = result.plus(&term.scale(scalar.clone()));
        }
        result
    }

    fn insert_jet(&self, a: &Jet, word: &[Jet]) -> Field {
        let Some((b, tail)) = word.split_first() else {
            return Field::word(vec![a.clone()]);
        };
        let order = a.cmp(b);
        if order == Ordering::Less
            || (order == Ordering::Equal && a.generator.parity() == Parity::Bosonic)
        {
            return Field::word(std::iter::once(a).chain(word).cloned().collect());
        }
        // [a_(-1), b_(-1)] acting on the *tail*, not merely multiplying
        // a binary commutator by it: the -1 product is nonassociative.
        let tail = Field::word(tail.to_vec());
        let mut correction = Field::zero();
        for (q, pole) in (self.0)(&Field::word(vec![a.clone()]), &Field::word(vec![b.clone()])) {
            let phase = if q % 2 == 1 { 1 } else { -1 };
            let translated = self.derivative(&pole, q);
            let term = self.normal(&translated, &tail).scale(phase * divided(q));
            correction = correction.plus(&term);
        }
        if order == Ordering::Equal {
            return correction.scale(divided(2));
        }
        let sign = int(interchange(
            a.generator.parity() == Parity::Fermionic,
            b.generator.parity() == Parity::Fermionic,
        ));
        correction.plus(&self.prepend(b, &self.prepend(a, &tail)).scale(sign))
    }
}

pub(super) fn odd(word: &[Jet]) -> bool {
    word.iter().fold(false, |s, j| {
        s ^ (j.generator.parity() == Parity::Fermionic)
    })
}

pub(super) fn interchange(left_odd: bool, right_odd: bool) -> i64 {
    if left_odd && right_odd { -1 } else { 1 }
}

pub(super) fn divided(n: usize) -> Expr {
    let factorial = (2..=n).fold(BigInt::from(1u8), |p, i| p * i);
    Expr::from_normalized_rational(BigRational::new(1.into(), factorial))
}

fn ordered(word: &[Jet]) -> bool {
    word.windows(2)
        .all(|p| p[0] < p[1] || (p[0] == p[1] && p[0].generator.parity() == Parity::Bosonic))
}
