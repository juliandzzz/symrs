//! Exact polynomial interpolation over rational nodes and data.

use std::collections::BTreeMap;

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Signed, Zero};
use symrs_algebra::UniPolynomial;
use thiserror::Error;

use crate::Expr;

/// Invalid interpolation data or remainder bound.
#[derive(Clone, Debug, Eq, Error, PartialEq)]
#[non_exhaustive]
pub enum InterpolationError {
    /// A polynomial interpolant needs at least one node.
    #[error("interpolation data is empty")]
    EmptyData,
    /// The original input positions of two equal nodes.
    #[error("interpolation nodes at indices {first} and {second} are equal")]
    DuplicateNode { first: usize, second: usize },
    /// A jet must supply at least the function value.
    #[error("the derivative jet at index {index} is empty")]
    EmptyJet { index: usize },
    /// A bound on the magnitude of a derivative cannot be negative.
    #[error("the derivative magnitude bound must be nonnegative")]
    NegativeDerivativeBound,
}

/// Constructs the exact Lagrange interpolating polynomial for `(node, value)` pairs.
///
/// # Errors
/// Returns an error if the input is empty or contains duplicate nodes.
pub fn lagrange_interpolate(
    points: &[(BigRational, BigRational)],
) -> Result<UniPolynomial, InterpolationError> {
    validate_nodes(points.iter().map(|(node, _)| node))?;
    let nodal = nodal_polynomial(points);
    let derivative = nodal.derivative();
    Ok(points
        .iter()
        .map(|(node, value)| {
            nodal
                .exact_quotient(&linear_factor(node))
                .expect("the nodal polynomial contains each node factor")
                .scale(&(value / derivative.evaluate(node)))
        })
        .sum())
}

/// Computes the Newton divided-difference table in input order.
/// `table[k][i]` is the order-`k` difference on nodes `i..=i+k`.
///
/// # Errors
/// Returns an error if the input is empty or contains duplicate nodes.
pub fn newton_divided_difference_table(
    points: &[(BigRational, BigRational)],
) -> Result<Vec<Vec<BigRational>>, InterpolationError> {
    validate_nodes(points.iter().map(|(node, _)| node))?;
    let mut table = Vec::with_capacity(points.len());
    table.push(
        points
            .iter()
            .map(|(_, value)| value.clone())
            .collect::<Vec<_>>(),
    );
    for order in 1..points.len() {
        let previous = &table[order - 1];
        table.push(
            previous
                .windows(2)
                .enumerate()
                .map(|(i, difference)| {
                    (&difference[1] - &difference[0]) / (&points[i + order].0 - &points[i].0)
                })
                .collect(),
        );
    }
    Ok(table)
}

/// Constructs the exact Newton interpolating polynomial for `(node, value)` pairs.
///
/// # Errors
/// Returns an error if the input is empty or contains duplicate nodes.
pub fn newton_interpolate(
    points: &[(BigRational, BigRational)],
) -> Result<UniPolynomial, InterpolationError> {
    let table = newton_divided_difference_table(points)?;
    Ok(expand_newton(
        points.iter().map(|(node, _)| node),
        table.iter().map(|column| &column[0]),
    ))
}

/// Constructs the exact Hermite polynomial for jets of arbitrary, possibly different lengths.
/// Each `(node, derivatives)` pair supplies the unscaled derivatives in order:
/// `[f(node), f'(node), f''(node), ...]`. The degree is less than the sum of jet lengths.
///
/// # Errors
/// Returns an error if the input or a jet is empty, or if two jets share a node.
pub fn hermite_interpolate(
    jets: &[(BigRational, &[BigRational])],
) -> Result<UniPolynomial, InterpolationError> {
    validate_nodes(jets.iter().map(|(node, _)| node))?;
    if let Some(index) = jets
        .iter()
        .position(|(_, derivatives)| derivatives.is_empty())
    {
        return Err(InterpolationError::EmptyJet { index });
    }
    let repeated: Vec<_> = jets
        .iter()
        .flat_map(|(node, derivatives)| {
            std::iter::repeat_n((node, *derivatives), derivatives.len())
        })
        .collect();
    let mut differences: Vec<_> = repeated.iter().map(|(_, jet)| jet[0].clone()).collect();
    let mut coefficients = Vec::with_capacity(repeated.len());
    coefficients.push(differences[0].clone());
    let mut factorial = BigInt::one();
    for order in 1..repeated.len() {
        factorial *= order;
        for i in 0..repeated.len() - order {
            let (left, jet) = repeated[i];
            let (right, _) = repeated[i + order];
            differences[i] = if left == right {
                &jet[order] / &factorial
            } else {
                (&differences[i + 1] - &differences[i]) / (right - left)
            };
        }
        coefficients.push(differences[0].clone());
    }
    Ok(expand_newton(
        repeated.iter().map(|&(node, _)| node),
        coefficients.iter(),
    ))
}

/// An exact barycentric interpolant with precomputed weights.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct BarycentricInterpolator {
    points: Vec<(BigRational, BigRational)>,
    weights: Vec<BigRational>,
}

impl BarycentricInterpolator {
    /// Precomputes exact barycentric weights for `(node, value)` pairs.
    ///
    /// # Errors
    /// Returns an error if the input is empty or contains duplicate nodes.
    pub fn new(points: &[(BigRational, BigRational)]) -> Result<Self, InterpolationError> {
        validate_nodes(points.iter().map(|(node, _)| node))?;
        let derivative = nodal_polynomial(points).derivative();
        let weights = points
            .iter()
            .map(|(node, _)| derivative.evaluate(node).recip())
            .collect();
        Ok(Self {
            points: points.to_vec(),
            weights,
        })
    }

    /// Returns exact `(node, weight)` pairs in input order.
    pub fn nodes_and_weights(&self) -> impl ExactSizeIterator<Item = (&BigRational, &BigRational)> {
        self.points.iter().map(|(node, _)| node).zip(&self.weights)
    }

    /// Evaluates the second barycentric formula, returning the stored value at a node.
    #[must_use]
    pub fn evaluate(&self, x: &BigRational) -> BigRational {
        if let Some((_, value)) = self.points.iter().find(|(node, _)| node == x) {
            return value.clone();
        }
        let mut numerator = BigRational::zero();
        let mut denominator = BigRational::zero();
        for ((node, value), weight) in self.points.iter().zip(&self.weights) {
            let term = weight / (x - node);
            numerator += &term * value;
            denominator += term;
        }
        numerator / denominator
    }

    /// Returns the signed factor `∏(x - x_i) / n!` in the Cauchy interpolation remainder.
    /// For `f` of class `C^n` on the real interval containing all `n` nodes and `x`,
    /// `f(x) - P(x)` is this factor times `f^(n)(ξ)` for some `ξ` in that interval.
    #[must_use]
    pub fn cauchy_remainder_factor(&self, x: &BigRational) -> BigRational {
        let product: BigRational = self.points.iter().map(|(node, _)| x - node).product();
        product * self.remainder_scale()
    }

    /// Builds the symbolic Cauchy remainder with a caller-supplied expression
    /// for the `n`th derivative evaluated at its witness `ξ`.
    /// The witness is not selected by this operation.
    #[must_use]
    pub fn cauchy_remainder_expr(&self, x: &Expr, derivative_at_witness: &Expr) -> Expr {
        let factors = self
            .points
            .iter()
            .map(|(node, _)| Expr::add([x.clone(), Expr::from(-node)]));
        Expr::mul(
            [
                Expr::from(self.remainder_scale()),
                derivative_at_witness.clone(),
            ]
            .into_iter()
            .chain(factors),
        )
    }

    /// Bounds `|f(x) - P(x)|` from a supplied bound on `|f^(n)|` over the interval
    /// containing all nodes and `x`, where `n` is the number of nodes.
    ///
    /// # Errors
    /// Returns an error if the supplied bound is negative.
    pub fn cauchy_remainder_bound(
        &self,
        x: &BigRational,
        derivative_bound: &BigRational,
    ) -> Result<BigRational, InterpolationError> {
        if derivative_bound.is_negative() {
            return Err(InterpolationError::NegativeDerivativeBound);
        }
        Ok(self.cauchy_remainder_factor(x).abs() * derivative_bound)
    }

    fn remainder_scale(&self) -> BigRational {
        BigRational::from_integer((2..=self.points.len()).map(BigInt::from).product()).recip()
    }
}

fn validate_nodes<'a>(
    nodes: impl Iterator<Item = &'a BigRational>,
) -> Result<(), InterpolationError> {
    let mut positions = BTreeMap::new();
    for (second, node) in nodes.enumerate() {
        if let Some(first) = positions.insert(node, second) {
            return Err(InterpolationError::DuplicateNode { first, second });
        }
    }
    if positions.is_empty() {
        return Err(InterpolationError::EmptyData);
    }
    Ok(())
}

fn nodal_polynomial(points: &[(BigRational, BigRational)]) -> UniPolynomial {
    points.iter().map(|(node, _)| linear_factor(node)).product()
}

fn expand_newton<'a>(
    nodes: impl DoubleEndedIterator<Item = &'a BigRational> + ExactSizeIterator,
    mut coefficients: impl DoubleEndedIterator<Item = &'a BigRational> + ExactSizeIterator,
) -> UniPolynomial {
    let leading = coefficients
        .next_back()
        .expect("at least one interpolation node");
    nodes.zip(coefficients).rev().fold(
        UniPolynomial::constant(leading.clone()),
        |polynomial, (node, coefficient)| {
            polynomial * linear_factor(node) + UniPolynomial::constant(coefficient.clone())
        },
    )
}

fn linear_factor(node: &BigRational) -> UniPolynomial {
    UniPolynomial::from_coefficients([-node, BigRational::one()])
}

#[cfg(test)]
mod tests {
    use super::*;

    fn q(value: i32) -> BigRational {
        BigRational::from_integer(value.into())
    }

    #[test]
    fn lagrange_and_newton_recover_polynomial_from_unsorted_nodes() {
        let points = [(q(2), q(5)), (q(0), q(3)), (q(1), q(3))];
        let expected = UniPolynomial::from_coefficients([q(3), q(-1), q(1)]);
        assert_eq!(lagrange_interpolate(&points), Ok(expected.clone()));
        assert_eq!(newton_interpolate(&points), Ok(expected));
        assert_eq!(
            newton_divided_difference_table(&points),
            Ok(vec![vec![q(5), q(3), q(3)], vec![q(1), q(0)], vec![q(1)]])
        );
    }

    #[test]
    fn hermite_matches_multiple_jet_lengths_in_unsorted_order() {
        let at_two = [q(23), q(37), q(52)];
        let at_negative_one = [q(11), q(-11)];
        let jets = [(q(2), &at_two[..]), (q(-1), &at_negative_one[..])];
        let expected = UniPolynomial::from_coefficients([q(5), q(-3), q(2), q(0), q(1)]);
        assert_eq!(hermite_interpolate(&jets), Ok(expected));
    }

    #[test]
    fn hermite_uses_arbitrary_precision_for_high_derivatives() {
        let mut jet = vec![q(0); 22];
        jet[21] = BigRational::from_integer((1..=21).map(BigInt::from).product());
        let expected: UniPolynomial = std::iter::repeat_with(|| linear_factor(&q(2)))
            .take(21)
            .product();
        assert_eq!(hermite_interpolate(&[(q(2), &jet)]), Ok(expected));
    }

    #[test]
    fn barycentric_evaluates_exactly_and_bounds_cauchy_remainder() {
        let points = [(q(2), q(5)), (q(0), q(3)), (q(1), q(3))];
        let interpolator = BarycentricInterpolator::new(&points).unwrap();
        let half = q(1) / q(2);
        let weights: Vec<_> = interpolator
            .nodes_and_weights()
            .map(|(x, w)| (x.clone(), w.clone()))
            .collect();
        assert_eq!(
            weights,
            [(q(2), half.clone()), (q(0), half.clone()), (q(1), q(-1))]
        );
        assert_eq!(interpolator.evaluate(&half), q(11) / q(4));
        assert_eq!(interpolator.cauchy_remainder_factor(&half), q(1) / q(16));
        assert_eq!(
            interpolator.cauchy_remainder_bound(&half, &q(6)),
            Ok(q(3) / q(8))
        );
        for (node, value) in points {
            assert_eq!(interpolator.evaluate(&node), value);
            assert_eq!(interpolator.cauchy_remainder_bound(&node, &q(6)), Ok(q(0)));
        }
        assert_eq!(
            interpolator.cauchy_remainder_bound(&half, &q(-1)),
            Err(InterpolationError::NegativeDerivativeBound)
        );
    }

    #[test]
    fn symbolic_remainder_retains_derivative_witness_and_vanishes_at_the_nodes() {
        use crate::substitute;
        use std::collections::HashMap;

        let interpolator = BarycentricInterpolator::new(&[(q(0), q(0)), (q(1), q(1))]).unwrap();
        let x = Expr::symbol("x");
        let witness = Expr::symbol("f_second_at_xi");
        let remainder = interpolator.cauchy_remainder_expr(&x, &witness);
        for (node, expected) in [(0, 0), (1, 0), (2, 6)] {
            let substitutions = HashMap::from([
                (x.clone(), Expr::integer(node)),
                (witness.clone(), Expr::integer(6)),
            ]);
            assert_eq!(
                substitute(&remainder, &substitutions).unwrap(),
                Expr::integer(expected)
            );
        }
    }

    #[test]
    fn interpolation_rejects_empty_data_duplicate_nodes_and_empty_jets() {
        let duplicates = [(q(1), q(2)), (q(0), q(3)), (q(1), q(4))];
        let duplicate = InterpolationError::DuplicateNode {
            first: 0,
            second: 2,
        };
        assert_eq!(lagrange_interpolate(&duplicates), Err(duplicate.clone()));
        assert_eq!(newton_interpolate(&duplicates), Err(duplicate.clone()));
        assert_eq!(BarycentricInterpolator::new(&duplicates), Err(duplicate));
        assert_eq!(
            lagrange_interpolate(&[]),
            Err(InterpolationError::EmptyData)
        );
        assert_eq!(
            hermite_interpolate(&[(q(0), &[])]),
            Err(InterpolationError::EmptyJet { index: 0 })
        );
        assert_eq!(
            hermite_interpolate(&[(q(1), &[q(2)]), (q(1), &[q(3)])]),
            Err(InterpolationError::DuplicateNode {
                first: 0,
                second: 1
            })
        );
    }
}
