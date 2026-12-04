//! Algebraic normal forms and bounded Gröbner bases over finite prime fields.

use std::collections::{BTreeSet, VecDeque};

use thiserror::Error;

mod fq;
pub use fq::{FqGroebnerBasis, FqPolynomial};

const MAX_VARIABLES: usize = u64::BITS as usize;

/// Deterministic work budget for a Gröbner computation, including reductions.
/// It counts algebraic work units, not elapsed time or bytes.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct GroebnerLimits {
    max_work: usize,
}

impl GroebnerLimits {
    /// Caps the operation at `max_work` work units. Zero permits no charged work.
    pub const fn new(max_work: usize) -> Self {
        Self { max_work }
    }
}

/// Invalid ring input or a bound reached before completion.
#[derive(Clone, Debug, Eq, Error, PartialEq)]
#[non_exhaustive]
pub enum GroebnerError {
    #[error("{actual} variables exceed the supported maximum {max}")]
    VariableLimit { actual: usize, max: usize },
    #[error("expected {expected} variables, got {actual}")]
    VariableCount { expected: usize, actual: usize },
    #[error("polynomials belong to different prime fields")]
    FieldMismatch,
    #[error("mask {mask:#x} uses a variable outside the {variables}-variable ring")]
    MaskOutOfRange { mask: u64, variables: usize },
    #[error("a truth table for {variables} variables needs 2^{variables} entries, got {actual}")]
    TruthTableSize { variables: usize, actual: usize },
    #[error("a Gröbner monomial exponent does not fit in u64")]
    ExponentOverflow,
    #[error("a Gröbner sugar degree does not fit in u128")]
    SugarOverflow,
    #[error("Gröbner computation exhausted its work budget of {max_work}")]
    WorkLimit { max_work: usize },
}

/// A squarefree algebraic normal form in F₂[x]/(xᵢ² − xᵢ).
/// Bit i of a term mask denotes xᵢ; mask zero denotes one.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct BooleanPoly {
    variables: usize,
    terms: BTreeSet<BooleanMonomial>,
}

impl BooleanPoly {
    /// Constructs a normal form, canceling repeated masks in characteristic two.
    pub fn from_monomials(variables: usize, masks: &[u64]) -> Result<Self, GroebnerError> {
        validate_variable_count(variables)?;
        let mut polynomial = Self::zero(variables);
        for &mask in masks {
            validate_mask(variables, mask)?;
            polynomial.toggle(BooleanMonomial(mask));
        }
        Ok(polynomial)
    }

    /// Converts a binary truth table indexed by assignment masks via the subset Möbius transform.
    pub fn from_truth_table(variables: usize, values: &[bool]) -> Result<Self, GroebnerError> {
        validate_variable_count(variables)?;
        let variables_shift = u32::try_from(variables).expect("bounded variable count");
        if 1_usize.checked_shl(variables_shift) != Some(values.len()) {
            return Err(GroebnerError::TruthTableSize {
                variables,
                actual: values.len(),
            });
        }
        let mut coefficients = values.to_vec();
        for bit in 0..variables {
            let half = 1 << bit;
            for block in coefficients.chunks_exact_mut(half * 2) {
                let (without_bit, with_bit) = block.split_at_mut(half);
                for (target, &source) in with_bit.iter_mut().zip(without_bit.iter()) {
                    *target ^= source;
                }
            }
        }
        Ok(Self {
            variables,
            terms: coefficients
                .into_iter()
                .enumerate()
                .filter(|&(_, coefficient)| coefficient)
                .map(|(mask, _)| BooleanMonomial(mask as u64))
                .collect(),
        })
    }

    /// Returns the masks of nonzero terms, greatest first in graded reverse lexicographic order.
    pub fn monomials(&self) -> impl ExactSizeIterator<Item = u64> + '_ {
        self.terms.iter().rev().map(|monomial| monomial.0)
    }

    /// Returns the largest term degree, or `None` for the zero polynomial.
    #[must_use]
    pub fn algebraic_degree(&self) -> Option<u32> {
        self.leading().map(|term| term.0.count_ones())
    }

    /// Evaluates at the Boolean assignment encoded by `mask`.
    pub fn evaluate(&self, mask: u64) -> Result<bool, GroebnerError> {
        validate_mask(self.variables, mask)?;
        Ok(self
            .monomials()
            .fold(false, |value, term| value ^ (term & mask == term)))
    }

    fn zero(variables: usize) -> Self {
        Self {
            variables,
            terms: BTreeSet::new(),
        }
    }

    fn toggle(&mut self, monomial: BooleanMonomial) {
        if !self.terms.remove(&monomial) {
            self.terms.insert(monomial);
        }
    }

    fn leading(&self) -> Option<BooleanMonomial> {
        self.terms.last().copied()
    }

    fn add_multiple(
        &mut self,
        polynomial: &Self,
        multiplier: u64,
        work: &mut WorkBudget,
    ) -> Result<(), GroebnerError> {
        work.charge(polynomial.terms.len())?;
        for term in polynomial.monomials() {
            self.toggle(BooleanMonomial(term | multiplier));
        }
        Ok(())
    }
}

/// A Gröbner basis for the squarefree quotient, in graded reverse lexicographic order.
/// Boolean field equations are implicit; the exposed rows need not be interreduced.
#[derive(Clone, Debug)]
pub struct BooleanGroebnerBasis {
    variables: usize,
    rows: Vec<BooleanPoly>,
}

impl BooleanGroebnerBasis {
    /// Computes a complete quotient basis or returns a typed error without a partial result.
    pub fn compute(
        variables: usize,
        generators: &[BooleanPoly],
        limits: GroebnerLimits,
    ) -> Result<Self, GroebnerError> {
        validate_variable_count(variables)?;
        let mut work = WorkBudget::new(limits);
        work.charge(generators.len())?;
        for generator in generators {
            validate_arity(variables, generator.variables)?;
        }
        let mut basis = Self {
            variables,
            rows: Vec::new(),
        };
        let mut pairs = VecDeque::new();
        for generator in generators {
            work.charge(generator.terms.len())?;
            basis.insert(generator.clone(), &mut pairs, &mut work)?;
            if basis.is_unit() {
                return Ok(basis);
            }
        }
        while let Some(pair) = pairs.pop_front() {
            work.charge(1)?;
            let polynomial = basis.critical_polynomial(pair, &mut work)?;
            basis.insert(polynomial, &mut pairs, &mut work)?;
            if basis.is_unit() {
                break;
            }
        }
        Ok(basis)
    }

    /// Returns the nonzero basis rows, excluding the implicit Boolean field equations.
    pub fn polynomials(&self) -> &[BooleanPoly] {
        &self.rows
    }

    /// Whether the ideal contains one, in which case there are no Boolean solutions.
    pub fn is_unit(&self) -> bool {
        self.rows.last().and_then(BooleanPoly::leading) == Some(BooleanMonomial(0))
    }

    /// Returns the normal form in the squarefree quotient.
    pub fn reduce(
        &self,
        polynomial: &BooleanPoly,
        limits: GroebnerLimits,
    ) -> Result<BooleanPoly, GroebnerError> {
        validate_arity(self.variables, polynomial.variables)?;
        let mut work = WorkBudget::new(limits);
        work.charge(polynomial.terms.len())?;
        self.normal_form(polynomial.clone(), &mut work)
    }

    fn insert(
        &mut self,
        polynomial: BooleanPoly,
        pairs: &mut VecDeque<BooleanPair>,
        work: &mut WorkBudget,
    ) -> Result<(), GroebnerError> {
        let row = self.normal_form(polynomial, work)?;
        let Some(BooleanMonomial(leading)) = row.leading() else {
            return Ok(());
        };
        if leading == 0 {
            self.rows = vec![row];
            return Ok(());
        }
        let new = self.rows.len();
        work.charge(new)?;
        pairs.extend((0..new).map(|other| BooleanPair::Rows(other, new)));
        // These are the non-coprime critical pairs with xᵢ² − xᵢ in the lifted ring.
        work.charge(leading.count_ones() as usize)?;
        let mut bits = leading;
        while bits != 0 {
            let bit = 1 << bits.trailing_zeros();
            bits ^= bit;
            pairs.push_back(BooleanPair::FieldEquation { row: new, bit });
        }
        self.rows.push(row);
        Ok(())
    }

    fn critical_polynomial(
        &self,
        pair: BooleanPair,
        work: &mut WorkBudget,
    ) -> Result<BooleanPoly, GroebnerError> {
        let mut polynomial = BooleanPoly::zero(self.variables);
        match pair {
            BooleanPair::Rows(left, right) => {
                let left = &self.rows[left];
                let right = &self.rows[right];
                let left_lm = left.leading().expect("nonzero basis row").0;
                let right_lm = right.leading().expect("nonzero basis row").0;
                polynomial.add_multiple(left, right_lm & !left_lm, work)?;
                polynomial.add_multiple(right, left_lm & !right_lm, work)?;
            }
            BooleanPair::FieldEquation { row, bit } => {
                polynomial.add_multiple(&self.rows[row], bit, work)?;
            }
        }
        Ok(polynomial)
    }

    fn normal_form(
        &self,
        mut polynomial: BooleanPoly,
        work: &mut WorkBudget,
    ) -> Result<BooleanPoly, GroebnerError> {
        let mut remainder = BooleanPoly::zero(self.variables);
        while let Some(leading) = polynomial.leading() {
            work.charge(1)?;
            let mut reduced = false;
            for row in &self.rows {
                work.charge(1)?;
                let divisor = row.leading().expect("nonzero basis row").0;
                if leading.0 & divisor == divisor {
                    polynomial.add_multiple(row, leading.0 & !divisor, work)?;
                    assert!(
                        polynomial.leading() < Some(leading),
                        "non-decreasing Boolean reduction"
                    );
                    reduced = true;
                    break;
                }
            }
            if !reduced {
                polynomial.terms.pop_last();
                remainder.terms.insert(leading);
            }
        }
        Ok(remainder)
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct BooleanMonomial(u64);

impl Ord for BooleanMonomial {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.0
            .count_ones()
            .cmp(&other.0.count_ones())
            .then_with(|| other.0.cmp(&self.0))
    }
}

impl PartialOrd for BooleanMonomial {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

enum BooleanPair {
    Rows(usize, usize),
    FieldEquation { row: usize, bit: u64 },
}

pub(super) struct WorkBudget {
    limits: GroebnerLimits,
    remaining: usize,
}

impl WorkBudget {
    pub(super) const fn new(limits: GroebnerLimits) -> Self {
        Self {
            limits,
            remaining: limits.max_work,
        }
    }

    pub(super) fn charge(&mut self, count: usize) -> Result<(), GroebnerError> {
        self.remaining = self
            .remaining
            .checked_sub(count)
            .ok_or(GroebnerError::WorkLimit {
                max_work: self.limits.max_work,
            })?;
        Ok(())
    }
}

fn validate_mask(variables: usize, mask: u64) -> Result<(), GroebnerError> {
    if variables < MAX_VARIABLES && mask >> variables != 0 {
        return Err(GroebnerError::MaskOutOfRange { mask, variables });
    }
    Ok(())
}

pub(super) fn validate_variable_count(actual: usize) -> Result<(), GroebnerError> {
    if actual > MAX_VARIABLES {
        return Err(GroebnerError::VariableLimit {
            actual,
            max: MAX_VARIABLES,
        });
    }
    Ok(())
}

fn validate_arity(expected: usize, actual: usize) -> Result<(), GroebnerError> {
    if expected != actual {
        return Err(GroebnerError::VariableCount { expected, actual });
    }
    Ok(())
}

#[cfg(test)]
mod tests;
