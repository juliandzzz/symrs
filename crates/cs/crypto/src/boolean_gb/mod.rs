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
mod tests {
    use symrs_algebra::modular::finite_field::PrimeField;

    use super::*;

    const LIMITS: GroebnerLimits = GroebnerLimits::new(100_000);

    #[test]
    fn mobius_transform_roundtrips_a_three_bit_sbox_and_solves_its_mq_fiber() {
        let sbox = [0, 1, 3, 6, 7, 4, 5, 2];
        let output = 5;
        let fiber: Vec<_> = (0..3)
            .map(|bit| {
                let values = sbox.map(|value| (value ^ output) & (1 << bit) != 0);
                let coordinate = BooleanPoly::from_truth_table(3, &values).unwrap();
                assert!(
                    coordinate
                        .algebraic_degree()
                        .is_some_and(|degree| degree <= 2)
                );
                for (point, value) in values.into_iter().enumerate() {
                    assert_eq!(coordinate.evaluate(point as u64).unwrap(), value);
                }
                coordinate
            })
            .collect();
        let basis = BooleanGroebnerBasis::compute(3, &fiber, LIMITS).unwrap();
        assert!(!basis.is_unit());
        for bit in 0..3 {
            let variable = BooleanPoly::from_monomials(3, &[1 << bit]).unwrap();
            let normal = basis.reduce(&variable, LIMITS).unwrap();
            let expected = if 6 & (1 << bit) != 0 { vec![0] } else { vec![] };
            assert_eq!(normal.monomials().collect::<Vec<_>>(), expected);
        }
    }

    #[test]
    fn implicit_field_pairs_find_consequences_of_a_single_squarefree_generator() {
        let row = BooleanPoly::from_monomials(2, &[3, 0]).unwrap();
        let basis = BooleanGroebnerBasis::compute(2, &[row], LIMITS).unwrap();
        for bit in [1, 2] {
            let difference = BooleanPoly::from_monomials(2, &[bit, 0]).unwrap();
            assert_eq!(
                basis.reduce(&difference, LIMITS).unwrap().monomials().len(),
                0
            );
        }
    }

    #[test]
    fn quotient_normal_forms_agree_with_explicit_field_equations_for_all_two_bit_pairs() {
        let field = PrimeField::new(2).unwrap();
        let polynomials: Vec<_> = (0_u64..16)
            .map(|support| {
                let masks: Vec<_> = (0..4).filter(|mask| support & (1 << mask) != 0).collect();
                BooleanPoly::from_monomials(2, &masks).unwrap()
            })
            .collect();
        let lift = |polynomial: &BooleanPoly| {
            FqPolynomial::new(
                field,
                2,
                polynomial
                    .monomials()
                    .map(|mask| (vec![mask & 1, mask >> 1], 1)),
            )
            .unwrap()
        };
        let x_field = FqPolynomial::new(field, 2, [(vec![2, 0], 1), (vec![1, 0], 1)]).unwrap();
        let y_field = FqPolynomial::new(field, 2, [(vec![0, 2], 1), (vec![0, 1], 1)]).unwrap();
        let monomials: Vec<_> = (0..4)
            .map(|mask| BooleanPoly::from_monomials(2, &[mask]).unwrap())
            .collect();
        for a in &polynomials {
            for b in &polynomials {
                let quotient =
                    BooleanGroebnerBasis::compute(2, &[a.clone(), b.clone()], LIMITS).unwrap();
                let lifted = FqGroebnerBasis::compute(
                    field,
                    2,
                    &[lift(a), lift(b), x_field.clone(), y_field.clone()],
                    LIMITS,
                )
                .unwrap();
                for term in &monomials {
                    let actual = quotient.reduce(term, LIMITS).unwrap();
                    assert_eq!(lift(&actual), lifted.reduce(&lift(term), LIMITS).unwrap());
                }
            }
        }
    }

    #[test]
    fn exact_five_element_field_basis_uses_grevlex_and_cancels_nonmonic_rows() {
        let field = PrimeField::new(5).unwrap();
        let polynomial = |terms| FqPolynomial::new(field, 2, terms).unwrap();
        let left = polynomial([(vec![2, 0], 2), (vec![0, 1], 7)]);
        let right = polynomial([(vec![1, 1], 1), (vec![0, 0], 1)]);
        let implied = polynomial([(vec![0, 2], 1), (vec![1, 0], 4)]);
        let basis = FqGroebnerBasis::compute(field, 2, &[left, right], LIMITS).unwrap();
        assert_eq!(basis.polynomials().len(), 3);
        assert!(
            basis
                .polynomials()
                .all(|row| row.terms().next().unwrap().1 == 1)
        );
        assert_eq!(basis.reduce(&implied, LIMITS).unwrap().terms().len(), 0);
        let grevlex =
            FqPolynomial::new(field, 3, [(vec![1, 0, 1], 1), (vec![0, 2, 0], 1)]).unwrap();
        assert_eq!(grevlex.terms().next(), Some((&[0, 2, 0][..], 1)));
    }

    #[test]
    fn ring_boundaries_and_budget_exhaustion_are_not_silent() {
        assert!(matches!(
            BooleanPoly::from_truth_table(2, &[false; 3]),
            Err(GroebnerError::TruthTableSize { .. })
        ));
        assert!(matches!(
            BooleanPoly::from_monomials(2, &[4]),
            Err(GroebnerError::MaskOutOfRange { .. })
        ));
        let bit63 = BooleanPoly::from_monomials(64, &[1 << 63]).unwrap();
        assert!(bit63.evaluate(1 << 63).unwrap());
        assert!(matches!(
            BooleanGroebnerBasis::compute(64, &[bit63], GroebnerLimits::new(1)),
            Err(GroebnerError::WorkLimit { max_work: 1 })
        ));
        let f3 = PrimeField::new(3).unwrap();
        let f5 = PrimeField::new(5).unwrap();
        let x = FqPolynomial::new(f3, 1, [(vec![1], 1)]).unwrap();
        assert!(matches!(
            FqGroebnerBasis::compute(f5, 1, std::slice::from_ref(&x), LIMITS),
            Err(GroebnerError::FieldMismatch)
        ));
        assert!(matches!(
            FqGroebnerBasis::compute(f3, 1, &[x], GroebnerLimits::new(1)),
            Err(GroebnerError::WorkLimit { max_work: 1 })
        ));
        assert!(matches!(
            FqPolynomial::new(f3, 2, [(vec![1], 1)]),
            Err(GroebnerError::VariableCount {
                expected: 2,
                actual: 1
            })
        ));
    }
}
