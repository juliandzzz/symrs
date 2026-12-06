//! A bounded exact kernel for the first Weyl algebra over the rationals.
//!
//! Operators are stored in the normal form sum c[i, j] x^i D^j, with exact
//! rational coefficients and the commutation rule D x = x D + 1. The
//! representation is sparse and canonical; see
//! docs/domains/solvers_holonomic.md for the supported domain and limits.

use std::collections::BTreeMap;

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Zero};
use thiserror::Error;

/// Maximum total degree i + j in an operator monomial x^i D^j.
pub const MAX_ORE_TOTAL_DEGREE: usize = 64;
/// Maximum number of nonzero terms in one canonical operator.
pub const MAX_ORE_TERMS: usize = 512;
/// Maximum input terms accepted by the canonical constructor.
pub const MAX_ORE_INPUT_TERMS: usize = 4_096;
/// Maximum numerator or denominator bit length for rational coefficients.
pub const MAX_ORE_COEFFICIENT_BITS: u64 = 4_096;
/// Maximum exact contributions accumulated by one multiplication or action.
pub const MAX_ORE_WORK_STEPS: usize = 20_000;
/// Maximum degree of an input polynomial used by operator action.
pub const MAX_ORE_ACTION_INPUT_DEGREE: usize = 1_024;

/// A resource bound or invalidly large input in the exact Ore kernel.
#[derive(Clone, Debug, Error, Eq, PartialEq)]
#[non_exhaustive]
pub enum OreError {
    /// The constructor received too many input terms.
    #[error("operator input has {terms} terms, exceeding the limit {maximum}")]
    TooManyInputTerms { terms: usize, maximum: usize },
    /// A canonical operator monomial exceeded the total-degree bound.
    #[error("operator monomial degree {degree} exceeds the limit {maximum}")]
    DegreeExceeded { degree: usize, maximum: usize },
    /// A canonical operator exceeded the sparse term-count bound.
    #[error("operator has {terms} nonzero terms, exceeding the limit {maximum}")]
    TooManyTerms { terms: usize, maximum: usize },
    /// An exact rational exceeded the coefficient bit-length bound.
    #[error("rational coefficient needs {bits} bits, exceeding the limit {maximum}")]
    CoefficientTooLarge { bits: u64, maximum: u64 },
    /// A multiplication or action exceeded its contribution-work bound.
    #[error("exact Ore operation needs {steps} work steps, exceeding the limit {maximum}")]
    WorkLimitExceeded { steps: usize, maximum: usize },
    /// An input polynomial exceeded the operator-action degree bound.
    #[error("polynomial degree {degree} exceeds the action limit {maximum}")]
    PolynomialDegreeExceeded { degree: usize, maximum: usize },
}

/// A sparse differential operator in the first Weyl algebra A1(Q).
///
/// The private map is the unique normal form sum c[i, j] x^i D^j; map keys
/// are iterated in ascending (x_degree, derivative_order) order. Composition
/// is noncommutative and satisfies D*x = x*D + 1. Coefficients are exact
/// BigRational values, so this is the algebra of polynomial-coefficient
/// differential operators over Q, not a general symbolic-coefficient Ore
/// algebra.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct DifferentialOreOperator {
    terms: BTreeMap<(usize, usize), BigRational>,
}

impl DifferentialOreOperator {
    /// Constructs and combines terms (x_degree, derivative_order, coefficient).
    ///
    /// Duplicate monomials are added and zero coefficients are removed. Terms
    /// arrive in any order, but the resulting operator always has the same
    /// canonical sparse representation. Fixed resource limits are exposed as
    /// module constants.
    ///
    /// # Errors
    /// Returns OreError if the input count, monomial degree, term count, or
    /// coefficient size exceeds its documented bound.
    pub fn from_terms(
        terms: impl IntoIterator<Item = (usize, usize, BigRational)>,
    ) -> Result<Self, OreError> {
        let mut canonical = BTreeMap::new();
        for (index, (x_degree, derivative_order, coefficient)) in terms.into_iter().enumerate() {
            if index >= MAX_ORE_INPUT_TERMS {
                return Err(OreError::TooManyInputTerms {
                    terms: index + 1,
                    maximum: MAX_ORE_INPUT_TERMS,
                });
            }
            if coefficient.is_zero() {
                continue;
            }
            check_degree(x_degree, derivative_order)?;
            add_coefficient(&mut canonical, (x_degree, derivative_order), coefficient)?;
        }
        Ok(Self { terms: canonical })
    }

    /// Constructs a rational scalar operator.
    ///
    /// # Errors
    /// Returns OreError::CoefficientTooLarge when the scalar exceeds the
    /// coefficient bit-length bound.
    pub fn constant(value: BigRational) -> Result<Self, OreError> {
        Self::from_terms([(0, 0, value)])
    }

    /// Returns the zero operator.
    pub fn zero() -> Self {
        Self {
            terms: BTreeMap::new(),
        }
    }

    /// Returns the multiplicative identity.
    pub fn one() -> Self {
        Self::monomial(0, 0)
    }

    /// Returns multiplication by the coordinate x.
    pub fn x() -> Self {
        Self::monomial(1, 0)
    }

    /// Returns formal differentiation D with respect to x.
    pub fn derivative() -> Self {
        Self::monomial(0, 1)
    }

    fn monomial(x_degree: usize, derivative_order: usize) -> Self {
        Self {
            terms: BTreeMap::from([((x_degree, derivative_order), BigRational::one())]),
        }
    }

    /// Iterates canonical terms in ascending (x_degree, derivative_order) order.
    pub fn terms(&self) -> impl Iterator<Item = (usize, usize, &BigRational)> + '_ {
        self.terms
            .iter()
            .map(|(&(x_degree, derivative_order), coefficient)| {
                (x_degree, derivative_order, coefficient)
            })
    }

    /// Returns whether this is the zero operator.
    pub fn is_zero(&self) -> bool {
        self.terms.is_empty()
    }

    /// Returns the greatest monomial total degree, or None for zero.
    pub fn degree(&self) -> Option<usize> {
        self.terms
            .keys()
            .map(|(x_degree, derivative_order)| x_degree + derivative_order)
            .max()
    }

    /// Adds two operators and combines equal normal-form monomials.
    ///
    /// # Errors
    /// Returns OreError if the resulting canonical operator exceeds a fixed
    /// term or coefficient bound.
    pub fn add(&self, other: &Self) -> Result<Self, OreError> {
        let mut terms = self.terms.clone();
        for (&monomial, coefficient) in &other.terms {
            add_coefficient(&mut terms, monomial, coefficient.clone())?;
        }
        Ok(Self { terms })
    }

    /// Composes operators, applying other first and then self.
    ///
    /// Products are reduced with D^b x^c = sum_k binom(b,k) (c)_k
    /// x^(c-k) D^(b-k), where (c)_k is a falling factorial. All arithmetic
    /// is exact. The operation is associative when all intermediate results
    /// stay within the fixed resource bounds.
    ///
    /// # Errors
    /// Returns OreError if the exact contribution count, result degree, term
    /// count, or coefficient size exceeds its bound.
    pub fn multiply(&self, other: &Self) -> Result<Self, OreError> {
        let mut product = BTreeMap::new();
        let mut work_steps = 0;
        for (&(left_x, left_d), left_coefficient) in &self.terms {
            for (&(right_x, right_d), right_coefficient) in &other.terms {
                for contraction in 0..=left_d.min(right_x) {
                    work_steps += 1;
                    if work_steps > MAX_ORE_WORK_STEPS {
                        return Err(OreError::WorkLimitExceeded {
                            steps: work_steps,
                            maximum: MAX_ORE_WORK_STEPS,
                        });
                    }
                    let x_degree = left_x
                        .checked_add(right_x)
                        .and_then(|degree| degree.checked_sub(contraction))
                        .unwrap_or(usize::MAX);
                    let derivative_order = left_d
                        .checked_sub(contraction)
                        .and_then(|order| order.checked_add(right_d))
                        .unwrap_or(usize::MAX);
                    check_degree(x_degree, derivative_order)?;

                    let scalar =
                        binomial(left_d, contraction) * falling_factorial(right_x, contraction);
                    let scalar = BigRational::from_integer(scalar);
                    let coefficient = left_coefficient * right_coefficient * &scalar;
                    add_coefficient(&mut product, (x_degree, derivative_order), coefficient)?;
                }
            }
        }
        Ok(Self { terms: product })
    }

    /// Applies this operator to a polynomial with coefficients in Q.
    ///
    /// The input and output are dense coefficient vectors in ascending power
    /// order. Trailing zeros are removed, and the zero polynomial is an empty
    /// vector. The action uses the same exact rational coefficient and work
    /// limits as composition.
    ///
    /// # Errors
    /// Returns OreError if the input polynomial degree, coefficient size,
    /// action work, or output coefficient size exceeds its bound.
    pub fn apply_to_polynomial(
        &self,
        polynomial: &[BigRational],
    ) -> Result<Vec<BigRational>, OreError> {
        let input_degree_bound = polynomial.len().saturating_sub(1);
        if input_degree_bound > MAX_ORE_ACTION_INPUT_DEGREE {
            return Err(OreError::PolynomialDegreeExceeded {
                degree: input_degree_bound,
                maximum: MAX_ORE_ACTION_INPUT_DEGREE,
            });
        }
        if self.is_zero() {
            return Ok(Vec::new());
        }
        let Some(input_degree) = polynomial.iter().rposition(|value| !value.is_zero()) else {
            return Ok(Vec::new());
        };
        for coefficient in &polynomial[..=input_degree] {
            if !coefficient.is_zero() {
                check_coefficient(coefficient)?;
            }
        }

        let max_x_degree = self
            .terms
            .keys()
            .map(|(x_degree, _)| *x_degree)
            .max()
            .unwrap_or(0);
        let output_degree = input_degree + max_x_degree;
        let mut result = vec![BigRational::zero(); output_degree + 1];
        let mut work_steps = 0;
        for (&(x_degree, derivative_order), operator_coefficient) in &self.terms {
            if derivative_order > input_degree {
                continue;
            }
            for (source_degree, source_coefficient) in polynomial
                .iter()
                .enumerate()
                .take(input_degree + 1)
                .skip(derivative_order)
            {
                work_steps += 1;
                if work_steps > MAX_ORE_WORK_STEPS {
                    return Err(OreError::WorkLimitExceeded {
                        steps: work_steps,
                        maximum: MAX_ORE_WORK_STEPS,
                    });
                }
                if source_coefficient.is_zero() {
                    continue;
                }
                let derivative_scale =
                    BigRational::from_integer(falling_factorial(source_degree, derivative_order));
                let contribution = operator_coefficient * source_coefficient * &derivative_scale;
                let target_degree = source_degree - derivative_order + x_degree;
                let updated = &result[target_degree] + contribution;
                if !updated.is_zero() {
                    check_coefficient(&updated)?;
                }
                result[target_degree] = updated;
            }
        }
        while result
            .last()
            .is_some_and(|coefficient| coefficient.is_zero())
        {
            result.pop();
        }
        Ok(result)
    }
}

fn check_degree(x_degree: usize, derivative_order: usize) -> Result<(), OreError> {
    let degree = x_degree.saturating_add(derivative_order);
    if degree > MAX_ORE_TOTAL_DEGREE {
        return Err(OreError::DegreeExceeded {
            degree,
            maximum: MAX_ORE_TOTAL_DEGREE,
        });
    }
    Ok(())
}

fn check_coefficient(coefficient: &BigRational) -> Result<(), OreError> {
    let bits = coefficient.numer().bits().max(coefficient.denom().bits());
    if bits > MAX_ORE_COEFFICIENT_BITS {
        return Err(OreError::CoefficientTooLarge {
            bits,
            maximum: MAX_ORE_COEFFICIENT_BITS,
        });
    }
    Ok(())
}

fn add_coefficient(
    terms: &mut BTreeMap<(usize, usize), BigRational>,
    monomial: (usize, usize),
    coefficient: BigRational,
) -> Result<(), OreError> {
    if coefficient.is_zero() {
        return Ok(());
    }
    let combined = if let Some(previous) = terms.get(&monomial) {
        previous + &coefficient
    } else {
        coefficient
    };
    if combined.is_zero() {
        terms.remove(&monomial);
        return Ok(());
    }
    check_coefficient(&combined)?;
    terms.insert(monomial, combined);
    if terms.len() > MAX_ORE_TERMS {
        return Err(OreError::TooManyTerms {
            terms: terms.len(),
            maximum: MAX_ORE_TERMS,
        });
    }
    Ok(())
}

fn binomial(n: usize, k: usize) -> BigInt {
    let k = k.min(n - k);
    let mut value = BigInt::one();
    for index in 0..k {
        value *= BigInt::from(n - index);
        value /= BigInt::from(index + 1);
    }
    value
}

fn falling_factorial(value: usize, order: usize) -> BigInt {
    let mut result = BigInt::one();
    for offset in 0..order {
        result *= BigInt::from(value - offset);
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rational(numerator: i64, denominator: i64) -> BigRational {
        BigRational::new(BigInt::from(numerator), BigInt::from(denominator))
    }

    fn integer(value: i64) -> BigRational {
        BigRational::from_integer(BigInt::from(value))
    }

    #[test]
    fn normal_order_uses_the_weyl_commutation_relation() {
        let x = DifferentialOreOperator::x();
        let derivative = DifferentialOreOperator::derivative();
        let dx = derivative.multiply(&x).expect("D*x should fit the bounds");
        let xd = x.multiply(&derivative).expect("x*D should fit the bounds");
        let xd_plus_one = xd
            .add(&DifferentialOreOperator::one())
            .expect("the sum should fit the bounds");

        assert_eq!(dx, xd_plus_one);
        assert_ne!(dx, xd);
        assert_eq!(dx.terms().count(), 2);
    }

    #[test]
    fn duplicate_terms_combine_over_exact_rationals() {
        let half = DifferentialOreOperator::constant(rational(1, 2)).unwrap();
        let quarter = half.multiply(&half).unwrap();
        assert_eq!(
            quarter,
            DifferentialOreOperator::constant(rational(1, 4)).unwrap()
        );

        let zero = DifferentialOreOperator::from_terms([
            (1, 0, rational(1, 2)),
            (1, 0, rational(1, 2)),
            (1, 0, rational(-1, 1)),
        ])
        .unwrap();
        assert!(zero.is_zero());
    }

    #[test]
    fn multiplication_is_associative_on_bounded_examples() {
        let x = DifferentialOreOperator::x();
        let derivative = DifferentialOreOperator::derivative();
        let a = x.add(&derivative).unwrap();
        let b = x
            .multiply(&derivative)
            .unwrap()
            .add(&DifferentialOreOperator::one())
            .unwrap();
        let c = derivative
            .multiply(&derivative)
            .unwrap()
            .add(
                &DifferentialOreOperator::constant(integer(2))
                    .unwrap()
                    .multiply(&x)
                    .unwrap(),
            )
            .unwrap();

        assert_eq!(
            a.multiply(&b).unwrap().multiply(&c).unwrap(),
            a.multiply(&b.multiply(&c).unwrap()).unwrap()
        );

        let left_distributive = a.multiply(&b.add(&c).unwrap()).unwrap();
        let left_expanded = a
            .multiply(&b)
            .unwrap()
            .add(&a.multiply(&c).unwrap())
            .unwrap();
        assert_eq!(left_distributive, left_expanded);

        let right_distributive = a.add(&b).unwrap().multiply(&c).unwrap();
        let right_expanded = a
            .multiply(&c)
            .unwrap()
            .add(&b.multiply(&c).unwrap())
            .unwrap();
        assert_eq!(right_distributive, right_expanded);
    }

    #[test]
    fn operator_action_agrees_with_differentiation_and_commutation() {
        let x = DifferentialOreOperator::x();
        let derivative = DifferentialOreOperator::derivative();
        let polynomial = [integer(1), integer(2), integer(3)];

        let dx = derivative.multiply(&x).unwrap();
        let xd_plus_one = x
            .multiply(&derivative)
            .unwrap()
            .add(&DifferentialOreOperator::one())
            .unwrap();
        let expected = vec![integer(1), integer(4), integer(9)];
        assert_eq!(dx.apply_to_polynomial(&polynomial).unwrap(), expected);
        assert_eq!(
            xd_plus_one.apply_to_polynomial(&polynomial).unwrap(),
            expected
        );

        let half_derivative = DifferentialOreOperator::constant(rational(1, 2))
            .unwrap()
            .multiply(&derivative)
            .unwrap();
        assert_eq!(
            half_derivative
                .apply_to_polynomial(&[integer(0), integer(0), integer(3)])
                .unwrap(),
            vec![integer(0), rational(3, 1)]
        );
    }

    #[test]
    fn documented_resource_bounds_are_enforced() {
        assert!(matches!(
            DifferentialOreOperator::from_terms([(MAX_ORE_TOTAL_DEGREE + 1, 0, integer(1))]),
            Err(OreError::DegreeExceeded { .. })
        ));

        let oversized = BigInt::one() << MAX_ORE_COEFFICIENT_BITS as usize;
        assert!(matches!(
            DifferentialOreOperator::constant(BigRational::from_integer(oversized)),
            Err(OreError::CoefficientTooLarge { .. })
        ));

        let too_many_inputs =
            std::iter::repeat_with(|| (0, 0, integer(1))).take(MAX_ORE_INPUT_TERMS + 1);
        assert!(matches!(
            DifferentialOreOperator::from_terms(too_many_inputs),
            Err(OreError::TooManyInputTerms { .. })
        ));

        let too_many_terms = (0..=MAX_ORE_TOTAL_DEGREE)
            .flat_map(|x_degree| {
                (0..=MAX_ORE_TOTAL_DEGREE - x_degree)
                    .map(move |derivative_order| (x_degree, derivative_order, integer(1)))
            })
            .take(MAX_ORE_TERMS + 1);
        assert!(matches!(
            DifferentialOreOperator::from_terms(too_many_terms),
            Err(OreError::TooManyTerms { .. })
        ));

        let action_stress = (0..=MAX_ORE_TOTAL_DEGREE)
            .flat_map(|x_degree| {
                (0..=MAX_ORE_TOTAL_DEGREE - x_degree)
                    .map(move |derivative_order| (x_degree, derivative_order, integer(1)))
            })
            .take(MAX_ORE_TERMS);
        let operator = DifferentialOreOperator::from_terms(action_stress).unwrap();
        let polynomial = vec![integer(1); MAX_ORE_ACTION_INPUT_DEGREE + 1];
        assert!(matches!(
            operator.apply_to_polynomial(&polynomial),
            Err(OreError::WorkLimitExceeded { .. })
        ));

        let too_large_polynomial = vec![integer(0); MAX_ORE_ACTION_INPUT_DEGREE + 2];
        assert!(matches!(
            DifferentialOreOperator::x().apply_to_polynomial(&too_large_polynomial),
            Err(OreError::PolynomialDegreeExceeded { .. })
        ));
    }
}
