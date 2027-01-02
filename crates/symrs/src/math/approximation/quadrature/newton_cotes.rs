//! Exact equispaced Newton–Cotes rules and their Peano kernels.

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Zero};
use symrs_algebra::UniPolynomial;
use thiserror::Error;

/// Whether integration endpoints are quadrature nodes.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum NewtonCotesKind {
    Closed,
    Open,
}

/// A rational rule on the unit-spaced reference interval `[0, span]`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct NewtonCotesRule {
    span: usize,
    nodes: Vec<BigRational>,
    weights: Vec<BigRational>,
    derivative_order: usize,
    error_coefficient: BigRational,
}

/// Invalid Newton–Cotes rule or affine interval.
#[derive(Clone, Debug, Eq, Error, PartialEq)]
pub enum NewtonCotesError {
    #[error("Newton–Cotes requires 2..=128 closed or 1..=128 open nodes")]
    NodeCount,
    #[error("quadrature requires a strictly increasing interval")]
    Interval,
}

impl NewtonCotesRule {
    /// Constructs weights by exact integration of the cardinal polynomials.
    pub fn new(kind: NewtonCotesKind, count: usize) -> Result<Self, NewtonCotesError> {
        let first = usize::from(kind == NewtonCotesKind::Open);
        if count < 2 - first || count > 128 {
            return Err(NewtonCotesError::NodeCount);
        }
        let span = count + first * 2 - 1;
        let nodes: Vec<_> = (first..first + count).map(integer).collect();
        let weights = cardinal_integrals(&nodes, &integer(span));
        let derivative_order = count + count % 2;
        let p = i32::try_from(derivative_order).expect("bounded Newton–Cotes order");
        let integrated_monomial = integer(span).pow(p + 1) / integer(derivative_order + 1);
        let quadrature_moment: BigRational = nodes
            .iter()
            .zip(&weights)
            .map(|(node, weight)| node.pow(p) * weight)
            .sum();
        let error_coefficient =
            (integrated_monomial - quadrature_moment) / factorial(derivative_order);
        Ok(Self {
            span,
            nodes,
            weights,
            derivative_order,
            error_coefficient,
        })
    }

    /// Maps the nodes and weights exactly to the rational interval `[lower, upper]`.
    pub fn on_interval<'a>(
        &'a self,
        lower: &BigRational,
        upper: &BigRational,
    ) -> Result<impl ExactSizeIterator<Item = (BigRational, BigRational)> + use<'a>, NewtonCotesError>
    {
        if lower >= upper {
            return Err(NewtonCotesError::Interval);
        }
        let step = (upper - lower) / integer(self.span);
        let lower = lower.clone();
        Ok(self
            .nodes
            .iter()
            .zip(&self.weights)
            .map(move |(node, weight)| (&lower + node * &step, weight * &step)))
    }

    /// Order `p` of the derivative in the Peano formula (exactness degree `p - 1`).
    pub const fn derivative_order(&self) -> usize {
        self.derivative_order
    }

    /// Integral of the unit-spacing Peano kernel, for the error `integral - rule`.
    ///
    /// For physical node spacing `h`, the coefficient is this value times
    /// `h^(p+1)`. A single-point derivative remainder follows when the kernel
    /// has one sign; otherwise the kernel integral representation applies.
    pub fn error_coefficient(&self) -> &BigRational {
        &self.error_coefficient
    }

    /// Evaluates the unit-spacing Peano kernel exactly at `t`.
    ///
    /// The error is `integral K(t) f^(p)(t) dt` over the reference interval.
    pub fn peano_kernel(&self, t: &BigRational) -> BigRational {
        let span = integer(self.span);
        if t <= &BigRational::zero() || t >= &span {
            return BigRational::zero();
        }
        let order = self.derivative_order;
        let p = i32::try_from(order).expect("bounded Newton–Cotes order");
        let discrete: BigRational = self
            .nodes
            .iter()
            .zip(&self.weights)
            .filter(|(node, _)| *node > t)
            .map(|(node, weight)| (node - t).pow(p - 1) * weight)
            .sum();
        ((span - t).pow(p) / integer(order) - discrete) / factorial(order - 1)
    }
}

fn cardinal_integrals(nodes: &[BigRational], span: &BigRational) -> Vec<BigRational> {
    let one = BigRational::one();
    let factors: Vec<_> = nodes
        .iter()
        .map(|node| UniPolynomial::from_coefficients([-node, one.clone()]))
        .collect();
    let nodal: UniPolynomial = factors.iter().product();
    let derivative = nodal.derivative();
    factors
        .iter()
        .zip(nodes)
        .map(|(factor, node)| {
            let numerator = nodal
                .exact_quotient(factor)
                .expect("factor of nodal polynomial");
            let antiderivative = UniPolynomial::from_coefficients(
                std::iter::once(BigRational::zero()).chain(
                    numerator
                        .coefficients()
                        .iter()
                        .enumerate()
                        .map(|(degree, c)| c / integer(degree + 1)),
                ),
            );
            antiderivative.evaluate(span) / derivative.evaluate(node)
        })
        .collect()
}

fn factorial(n: usize) -> BigRational {
    BigRational::from_integer((1..=n).map(BigInt::from).product())
}

fn integer(n: usize) -> BigRational {
    BigRational::from_integer(BigInt::from(n))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_invalid_rules_and_intervals() {
        assert_eq!(
            NewtonCotesRule::new(NewtonCotesKind::Closed, 1),
            Err(NewtonCotesError::NodeCount)
        );
        assert_eq!(
            NewtonCotesRule::new(NewtonCotesKind::Open, 129),
            Err(NewtonCotesError::NodeCount)
        );
        let rule = NewtonCotesRule::new(NewtonCotesKind::Closed, 2).unwrap();
        assert!(matches!(
            rule.on_interval(&integer(1), &integer(0)),
            Err(NewtonCotesError::Interval)
        ));
    }

    #[test]
    fn classical_weights_and_peano_constants() {
        let ratio = |n: i64, d: i64| BigRational::new(n.into(), d.into());
        let simpson = NewtonCotesRule::new(NewtonCotesKind::Closed, 3).unwrap();
        assert_eq!(simpson.weights, [ratio(1, 3), ratio(4, 3), ratio(1, 3)]);
        assert_eq!(simpson.derivative_order(), 4);
        assert_eq!(simpson.error_coefficient(), &ratio(-1, 90));
        assert_eq!(simpson.peano_kernel(&integer(1)), ratio(-1, 72));
        let boole = NewtonCotesRule::new(NewtonCotesKind::Closed, 5).unwrap();
        assert_eq!(boole.error_coefficient(), &ratio(-8, 945));
        assert_eq!(boole.derivative_order(), 6);
        let milne = NewtonCotesRule::new(NewtonCotesKind::Open, 3).unwrap();
        assert_eq!(milne.weights, [ratio(8, 3), ratio(-4, 3), ratio(8, 3)]);
        let closed = |n| NewtonCotesRule::new(NewtonCotesKind::Closed, n).unwrap();
        assert_eq!(closed(2).weights, [ratio(1, 2), ratio(1, 2)]);
        assert_eq!(
            closed(4).weights,
            [ratio(3, 8), ratio(9, 8), ratio(9, 8), ratio(3, 8)]
        );
        assert_eq!(
            boole.weights,
            [
                ratio(14, 45),
                ratio(64, 45),
                ratio(24, 45),
                ratio(64, 45),
                ratio(14, 45)
            ]
        );
        let midpoint = NewtonCotesRule::new(NewtonCotesKind::Open, 1).unwrap();
        assert_eq!(midpoint.weights, [integer(2)]);
        assert_eq!(midpoint.error_coefficient(), &ratio(1, 3));
    }

    #[test]
    fn moments_and_interval_mapping_are_exact() {
        for kind in [NewtonCotesKind::Closed, NewtonCotesKind::Open] {
            for count in 2..=9 {
                let rule = NewtonCotesRule::new(kind, count).unwrap();
                let upper = integer(3);
                for k in 0..rule.derivative_order() {
                    let p = i32::try_from(k).unwrap();
                    let sum: BigRational = rule
                        .on_interval(&integer(0), &upper)
                        .unwrap()
                        .map(|(node, weight)| node.pow(p) * weight)
                        .sum();
                    assert_eq!(
                        sum,
                        upper.pow(p + 1) / integer(k + 1),
                        "{kind:?}, {count}, {k}"
                    );
                }
                assert!(!rule.error_coefficient().is_zero());
            }
        }
    }
}
