//! Sparse normal forms in the first Weyl algebra over the rationals.

use std::collections::{BTreeMap, btree_map::Entry};

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Zero};
use symrs_core::{Cancelled, check_cancelled};
use thiserror::Error;

/// Failure to represent or finish an exact Ore operation.
#[derive(Clone, Debug, Error, Eq, PartialEq)]
#[non_exhaustive]
pub enum OreError {
    #[error(transparent)]
    Cancelled(#[from] Cancelled),
    #[error("Ore total degree or polynomial length exceeds usize")]
    SizeOverflow,
    #[error("cannot allocate a dense Ore action with {coefficients} coefficients")]
    AllocationFailed { coefficients: usize },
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
    /// Constructs and combines terms `(x_degree, derivative_order, coefficient)`.
    /// Duplicate monomials are added and zero coefficients are removed.
    ///
    /// # Errors
    /// Returns an error on cancellation or if a nonzero term's total degree
    /// does not fit in `usize`.
    pub fn from_terms(
        terms: impl IntoIterator<Item = (usize, usize, BigRational)>,
    ) -> Result<Self, OreError> {
        check_cancelled()?;
        let mut operator = Self::zero();
        for (x, d, coefficient) in terms {
            check_cancelled()?;
            if coefficient.is_zero() {
                continue;
            }
            x.checked_add(d).ok_or(OreError::SizeOverflow)?;
            operator.accumulate((x, d), coefficient);
        }
        Ok(operator)
    }

    /// Constructs a rational scalar operator.
    ///
    /// # Errors
    /// Returns an error on cancellation.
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
    /// Returns an error on cancellation.
    pub fn add(&self, other: &Self) -> Result<Self, OreError> {
        Self::from_terms(
            self.terms()
                .chain(other.terms())
                .map(|(x, d, c)| (x, d, c.clone())),
        )
    }

    /// Composes operators, applying `other` first and then `self`.
    ///
    /// # Errors
    /// Returns an error on cancellation or if the product degree exceeds `usize`.
    pub fn multiply(&self, other: &Self) -> Result<Self, OreError> {
        check_cancelled()?;
        let mut product = Self::zero();
        let (Some(left_degree), Some(right_degree)) = (self.degree(), other.degree()) else {
            return Ok(product);
        };
        // The top symbols multiply in Q[x,D], so this degree is exact. Check
        // it before any contractions; all intermediate exponents are smaller
        // than or equal to this sum.
        left_degree
            .checked_add(right_degree)
            .ok_or(OreError::SizeOverflow)?;
        for (a, b, left) in self.terms() {
            for (c, d, right) in other.terms() {
                check_cancelled()?;
                let coefficient = left * right;
                let mut scale = BigInt::one();
                for k in 1..=b.min(c) {
                    check_cancelled()?;
                    // Successive coefficients of D^b x^c are binom(b,k) (c)_k.
                    scale *= b - (k - 1);
                    scale *= c - (k - 1);
                    scale /= k;
                    product.accumulate((a + c - k, b + d - k), &coefficient * &scale);
                }
                product.accumulate((a + c, b + d), coefficient);
            }
        }
        Ok(product)
    }

    /// Applies this operator to a polynomial over the rationals. Coefficients
    /// are in ascending power order, with no trailing zeros in the result.
    ///
    /// # Errors
    /// Returns an error on cancellation or if the dense workspace cannot be
    /// represented or reserved.
    pub fn apply_to_polynomial(
        &self,
        mut polynomial: &[BigRational],
    ) -> Result<Vec<BigRational>, OreError> {
        check_cancelled()?;
        let mut result = Vec::new();
        if self.is_zero() {
            return Ok(result);
        }
        while let Some((last, rest)) = polynomial.split_last() {
            check_cancelled()?;
            if !last.is_zero() {
                break;
            }
            polynomial = rest;
        }
        for (x, order, coefficient) in self.terms() {
            check_cancelled()?;
            if order >= polynomial.len() {
                continue;
            }
            let source = &polynomial[order..];
            let end = x.checked_add(source.len()).ok_or(OreError::SizeOverflow)?;
            extend_coefficients(&mut result, end)?;
            accumulate_derivative(order, coefficient, source, &mut result[x..end])?;
        }
        while result.last().is_some_and(Zero::is_zero) {
            check_cancelled()?;
            result.pop();
        }
        Ok(result)
    }

    fn accumulate(&mut self, monomial: (usize, usize), coefficient: BigRational) {
        match self.terms.entry(monomial) {
            Entry::Vacant(entry) => {
                entry.insert(coefficient);
            }
            Entry::Occupied(mut entry) => {
                *entry.get_mut() += coefficient;
                if entry.get().is_zero() {
                    entry.remove();
                }
            }
        }
    }
}

fn accumulate_derivative(
    order: usize,
    coefficient: &BigRational,
    source: &[BigRational],
    target: &mut [BigRational],
) -> Result<(), Cancelled> {
    let mut scale = BigInt::one();
    let mut previous = 0;
    for (offset, (input, output)) in source.iter().zip(target).enumerate() {
        check_cancelled()?;
        if input.is_zero() {
            continue;
        }
        let mut contribution = coefficient * input;
        if order != 0 {
            let n = offset + order;
            // Slide (n)_order by the exact ratio n/(n-order) for overlapping
            // windows. Across a larger gap, start directly at the new window.
            if n - previous >= order {
                scale = BigInt::one();
                for factor in offset + 1..=n {
                    check_cancelled()?;
                    scale *= factor;
                }
            } else {
                for i in previous + 1..=n {
                    check_cancelled()?;
                    scale *= i;
                    scale /= i - order;
                }
            }
            previous = n;
            contribution *= &scale;
        }
        if output.is_zero() {
            *output = contribution;
        } else {
            *output += contribution;
        }
    }
    Ok(())
}

pub(super) fn extend_coefficients(
    coefficients: &mut Vec<BigRational>,
    len: usize,
) -> Result<(), OreError> {
    if len <= coefficients.len() {
        return Ok(());
    }
    coefficients
        .try_reserve(len - coefficients.len())
        .map_err(|_| OreError::AllocationFailed { coefficients: len })?;
    while coefficients.len() < len {
        check_cancelled()?;
        coefficients.push(BigRational::zero());
    }
    Ok(())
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
        let dx = derivative.multiply(&x).unwrap();
        let xd = x.multiply(&derivative).unwrap();
        let xd_plus_one = xd.add(&DifferentialOreOperator::one()).unwrap();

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
    fn multiplication_is_associative_and_distributive() {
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
    fn large_sparse_operators_combine_without_term_or_bit_limits() {
        let scale = BigInt::one() << 8192usize;
        let value = BigRational::new(1.into(), scale.clone());
        let scalar = DifferentialOreOperator::constant(BigRational::from_integer(scale)).unwrap();
        for count in [512, 2048, 8192] {
            let op =
                DifferentialOreOperator::from_terms((0..count).map(|i| (3 * i, 1, value.clone())))
                    .unwrap();
            let product = scalar.multiply(&op).unwrap();
            assert_eq!(product.degree(), Some(3 * (count - 1) + 1));
            assert_eq!(product.terms().count(), count);
            assert!(
                product
                    .terms()
                    .enumerate()
                    .all(|(i, (x, d, c))| (x, d) == (3 * i, 1) && c.is_one())
            );
        }
    }

    #[test]
    fn high_order_normal_ordering_has_exact_factorial_coefficients() {
        for n in [128, 512, 2048] {
            let left = DifferentialOreOperator::from_terms([(0, n, rational(2, 3))]).unwrap();
            let right = DifferentialOreOperator::from_terms([(n, 0, rational(3, 2))]).unwrap();
            let product = left.multiply(&right).unwrap();
            let factorial: BigInt = (1..=n).map(BigInt::from).product();
            let mut terms = product.terms();
            assert_eq!(
                terms.next(),
                Some((0, 0, &BigRational::from_integer(factorial.clone())))
            );
            assert_eq!(
                terms.next(),
                Some((1, 1, &BigRational::from_integer(factorial * n)))
            );
            assert_eq!(terms.count(), n - 1);
            assert_eq!(product.terms().last(), Some((n, n, &integer(1))));
        }
    }

    #[test]
    fn geometric_sum_product_and_action_agree_at_scale() {
        let count = 160;
        let op =
            DifferentialOreOperator::from_terms((0..count).map(|i| (i, 0, integer(1)))).unwrap();
        let product = op.multiply(&op).unwrap();
        let expected: Vec<_> = (1..=count)
            .chain((1..count).rev())
            .map(|i| BigRational::from_integer(i.into()))
            .collect();
        assert_eq!(
            op.apply_to_polynomial(&vec![integer(1); count]).unwrap(),
            expected
        );
        assert_eq!(
            product.apply_to_polynomial(&[integer(1)]).unwrap(),
            expected
        );
    }

    #[test]
    fn mixed_composition_agrees_with_sequential_action() {
        let left =
            DifferentialOreOperator::from_terms([(4, 97, rational(2, 5)), (1, 0, integer(-1))])
                .unwrap();
        let right = DifferentialOreOperator::from_terms([(103, 3, rational(-7, 11))]).unwrap();
        let input = vec![rational(1, 3); 12];
        let result = left
            .multiply(&right)
            .unwrap()
            .apply_to_polynomial(&input)
            .unwrap();
        assert_eq!(
            result,
            left.apply_to_polynomial(&right.apply_to_polynomial(&input).unwrap())
                .unwrap()
        );

        let euler_minus_one =
            DifferentialOreOperator::from_terms([(1, 1, integer(1)), (0, 0, integer(-1))]).unwrap();
        assert!(
            euler_minus_one
                .apply_to_polynomial(&[integer(0), integer(1)])
                .unwrap()
                .is_empty()
        );
    }

    #[test]
    fn derivative_scales_follow_dense_and_sparse_source_windows() {
        for order in [64, 256, 1024] {
            let op = DifferentialOreOperator::from_terms([(2, order, rational(2, 3))]).unwrap();
            let mut source = vec![integer(0); 3 * order + 3];
            let mut expected = vec![integer(0); 2 * order + 3];
            for n in [order - 1, order, order + 1, order + 7, 3 * order] {
                source[n] = rational(3, 2);
                if n >= order {
                    let factor = (n - order + 1..=n).map(BigInt::from).product();
                    expected[n - order + 2] = BigRational::from_integer(factor);
                }
            }
            assert_eq!(op.apply_to_polynomial(&source).unwrap(), expected);
            let dense = op
                .apply_to_polynomial(&vec![rational(3, 2); 2 * order + 1])
                .unwrap();
            let factor = (order + 1..=2 * order).map(BigInt::from).product();
            assert_eq!(dense.last(), Some(&BigRational::from_integer(factor)));
        }
    }

    #[test]
    fn checked_sizes_distinguish_sparse_degrees_and_dense_workspaces() {
        let max = usize::MAX;
        assert_eq!(
            DifferentialOreOperator::from_terms([(max, 1, integer(1))]),
            Err(OreError::SizeOverflow)
        );
        let x = DifferentialOreOperator::from_terms([(max, 0, integer(1))]).unwrap();
        let d = DifferentialOreOperator::from_terms([(0, max, integer(1))]).unwrap();
        assert_eq!(x.degree(), Some(max));
        for factor in [
            DifferentialOreOperator::x(),
            DifferentialOreOperator::derivative(),
        ] {
            assert_eq!(x.multiply(&factor), Err(OreError::SizeOverflow));
            assert_eq!(d.multiply(&factor), Err(OreError::SizeOverflow));
        }
        assert!(d.apply_to_polynomial(&[integer(1)]).unwrap().is_empty());
        assert!(x.apply_to_polynomial(&[integer(0)]).unwrap().is_empty());
        assert_eq!(
            x.apply_to_polynomial(&[integer(1)]),
            Err(OreError::SizeOverflow)
        );
        let huge = DifferentialOreOperator::from_terms([(max - 1, 0, integer(1))]).unwrap();
        assert_eq!(
            huge.apply_to_polynomial(&[integer(1)]),
            Err(OreError::AllocationFailed { coefficients: max })
        );
        let inert =
            DifferentialOreOperator::from_terms([(max - 1, 1, integer(1)), (0, 0, integer(2))])
                .unwrap();
        assert_eq!(
            inert
                .apply_to_polynomial(&[integer(1), integer(0)])
                .unwrap(),
            [integer(2)]
        );
    }

    #[test]
    fn cancellation_interrupts_input_and_arithmetic() {
        let token = crate::CancellationToken::new();
        let x = DifferentialOreOperator::x();
        crate::with_cancellation(&token, || {
            let terms = (0..100).map(|i| {
                if i == 30 {
                    token.cancel();
                }
                (i, 0, integer(1))
            });
            let cancelled = OreError::Cancelled(Cancelled::requested());
            assert_eq!(
                DifferentialOreOperator::from_terms(terms),
                Err(cancelled.clone())
            );
            assert_eq!(x.add(&x), Err(cancelled.clone()));
            assert_eq!(x.multiply(&x), Err(cancelled.clone()));
            assert_eq!(x.apply_to_polynomial(&[integer(1)]), Err(cancelled));
        });
    }
}
