//! Sparse rational polynomials indexed by the witness variable table.

use std::collections::BTreeMap;

use num_rational::BigRational;
use num_traits::Zero;
use symrs::io::json::{Json, JsonCodec, JsonError};
use symrs::{Polynomial, Symbol};
use symrs_algebra::Monomial;

use super::{CertificateError, Result, validate_polynomial, validate_rational};
use crate::polynomial::{PolynomialLimits, Work};

/// An exact reduced coefficient, encoded as `[numerator, denominator]`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Rational(pub BigRational);

/// A nonzero coefficient and strictly increasing (variable slot, positive power) pairs.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SparseTerm {
    pub c: Rational,
    pub e: Vec<(usize, u32)>,
}

/// Terms in strictly ascending lexicographic order of their sparse exponent lists.
/// This serialization order is independent of the order used to test a Gröbner basis.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct SparsePolynomial(pub Vec<SparseTerm>);

impl SparsePolynomial {
    /// Projects onto the given variable table. Unused ring coordinates are omitted.
    pub fn from_polynomial(p: &Polynomial, variables: &[Symbol]) -> Result<Self> {
        validate_polynomial(p, &mut Work::new(PolynomialLimits::unbounded()))?;
        let slots = variable_slots(variables)?;
        let indices: Vec<_> = p
            .variables()
            .iter()
            .map(|symbol| slots.get(symbol).copied())
            .collect();
        let mut terms = Vec::with_capacity(p.term_count());
        for (powers, coefficient) in p.terms() {
            symrs_core::check_cancelled()?;
            let mut e = Vec::new();
            for (&power, &slot) in powers.iter().zip(&indices) {
                if power != 0 {
                    e.push((slot.ok_or(CertificateError::InvalidPolynomial)?, power));
                }
            }
            e.sort_unstable();
            terms.push(SparseTerm {
                c: Rational(coefficient.clone()),
                e,
            });
        }
        terms.sort_unstable_by(|a, b| a.e.cmp(&b.e));
        Ok(Self(terms))
    }

    /// Validates sparse indices and restores the kernel’s canonical symbol order.
    pub fn to_polynomial(&self, variables: &[Symbol]) -> Result<Polynomial> {
        self.validate(variables.len())?;
        let slots = variable_slots(variables)?;
        let mut used = vec![false; variables.len()];
        for term in &self.0 {
            for &(i, _) in &term.e {
                used[i] = true;
            }
        }
        let mut indices = vec![0; variables.len()];
        let mut symbols = Vec::new();
        for (symbol, i) in slots {
            if used[i] {
                indices[i] = symbols.len();
                symbols.push(symbol.clone());
            }
        }
        let mut terms = BTreeMap::new();
        for term in &self.0 {
            symrs_core::check_cancelled()?;
            let mut powers = vec![0; symbols.len()];
            for &(i, power) in &term.e {
                powers[indices[i]] = power;
            }
            terms.insert(Monomial(powers.into_boxed_slice()), term.c.0.clone());
        }
        Ok(Polynomial {
            variables: symbols,
            terms,
        })
    }

    pub(super) fn validate(&self, width: usize) -> Result<()> {
        let mut previous = None;
        for term in &self.0 {
            symrs_core::check_cancelled()?;
            validate_rational(&term.c.0)?;
            if term.c.0.is_zero()
                || previous.is_some_and(|e| e >= &term.e)
                || term.e.iter().any(|&(i, d)| i >= width || d == 0)
                || term.e.windows(2).any(|p| p[0].0 >= p[1].0)
            {
                return Err(CertificateError::InvalidPolynomial);
            }
            previous = Some(&term.e);
        }
        Ok(())
    }
}

pub(super) fn variable_slots(variables: &[Symbol]) -> Result<BTreeMap<&Symbol, usize>> {
    let slots: BTreeMap<_, _> = variables.iter().enumerate().map(|(i, x)| (x, i)).collect();
    if slots.len() != variables.len() {
        return Err(CertificateError::InvalidWitness("duplicate variable name"));
    }
    Ok(slots)
}

impl JsonCodec for Rational {
    fn to_json_value(&self) -> Json {
        self.0.to_json_value()
    }
    fn from_json_value(value: &Json) -> std::result::Result<Self, JsonError> {
        BigRational::from_json_value(value).map(Self)
    }
}

impl JsonCodec for SparseTerm {
    fn to_json_value(&self) -> Json {
        Json::object([("c", self.c.to_json_value()), ("e", self.e.to_json_value())])
    }
    fn from_json_value(value: &Json) -> std::result::Result<Self, JsonError> {
        let [c, e] = value.fields(["c", "e"])?;
        Ok(Self {
            c: Rational::from_json_value(c)?,
            e: Vec::from_json_value(e)?,
        })
    }
}

impl JsonCodec for SparsePolynomial {
    fn to_json_value(&self) -> Json {
        self.0.to_json_value()
    }
    fn from_json_value(value: &Json) -> std::result::Result<Self, JsonError> {
        Vec::from_json_value(value).map(Self)
    }
}
