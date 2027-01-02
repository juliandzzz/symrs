use std::collections::BTreeMap;

use num_rational::BigRational;
use num_traits::{Signed, Zero};
use symrs::Expr;

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
enum Term {
    Constant,
    Value(usize),
    Gram(usize, usize),
}

/// An affine scalar expression in normalized function values and inner products.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct PepForm(BTreeMap<Term, BigRational>);

impl PepForm {
    /// Uses `pep_f_i` for value `i` and `pep_g_i_j` (`i <= j`) for Gram entries.
    pub fn expression(&self) -> Expr {
        Expr::add(self.0.iter().map(|(term, coefficient)| {
            let scalar = Expr::from_normalized_rational(coefficient.clone());
            match *term {
                Term::Constant => scalar,
                Term::Value(i) => Expr::mul([scalar, Expr::symbol(format!("pep_f_{i}"))]),
                Term::Gram(i, j) => Expr::mul([scalar, gram_entry(i, j)]),
            }
        }))
    }

    pub(super) fn add_constant(&mut self, value: BigRational) {
        self.add(Term::Constant, value);
    }

    pub(super) fn add_value(&mut self, i: usize, coefficient: BigRational) {
        self.add(Term::Value(i), coefficient);
    }

    pub(super) fn add_inner_product(
        &mut self,
        left: &[BigRational],
        right: &[BigRational],
        factor: &BigRational,
    ) {
        if factor.is_zero() {
            return;
        }
        for (i, left) in left.iter().enumerate().filter(|(_, c)| !c.is_zero()) {
            let scaled = factor * left;
            for (j, right) in right.iter().enumerate().filter(|(_, c)| !c.is_zero()) {
                self.add(Term::Gram(i.min(j), i.max(j)), &scaled * right);
            }
        }
    }

    pub(super) fn add_scaled(&mut self, other: &Self, factor: &BigRational) {
        if !factor.is_zero() {
            for (&term, coefficient) in &other.0 {
                self.add(term, factor * coefficient);
            }
        }
    }

    pub(super) fn evaluate(
        &self,
        gram: &[Vec<BigRational>],
        values: &[BigRational],
    ) -> BigRational {
        self.0
            .iter()
            .map(|(term, coefficient)| match *term {
                Term::Constant => coefficient.clone(),
                Term::Value(i) => coefficient * &values[i],
                Term::Gram(i, j) => coefficient * &gram[i][j],
            })
            .sum()
    }

    pub(super) fn nonnegative_slack(&self, dimension: usize) -> Option<Vec<Vec<BigRational>>> {
        let mut matrix = vec![vec![BigRational::zero(); dimension]; dimension];
        for (&term, coefficient) in &self.0 {
            match term {
                Term::Constant if !coefficient.is_negative() => {}
                Term::Gram(i, j) if i == j => matrix[i][j] = coefficient.clone(),
                Term::Gram(i, j) => {
                    let half = coefficient / num_bigint::BigInt::from(2);
                    matrix[i][j] = half.clone();
                    matrix[j][i] = half;
                }
                Term::Constant | Term::Value(_) => return None,
            }
        }
        Some(matrix)
    }

    fn add(&mut self, term: Term, coefficient: BigRational) {
        if coefficient.is_zero() {
            return;
        }
        let total = self.0.entry(term).or_default();
        *total += coefficient;
        if total.is_zero() {
            self.0.remove(&term);
        }
    }
}

pub(super) fn gram_entry(i: usize, j: usize) -> Expr {
    Expr::symbol(format!("pep_g_{}_{}", i.min(j), i.max(j)))
}
