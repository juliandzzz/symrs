//! Yun square-free factorization over the rational field.

use num_rational::BigRational;
use num_traits::{One, Zero};
use thiserror::Error;

use crate::parametric_polynomial::{
    ParametricPolynomial, ParametricPolynomialError, ParametricSquareFreeFactor,
    ParametricSquareFreeFactorization,
};
use crate::{Polynomial, PolynomialConversionError, Symbol, UniPolynomial};

/// Yun square-free factorization over Q(parameters)[x].
///
/// The returned unit and monic factors reconstruct the input exactly. This is
/// additive to, and independent of, the existing Q-only sparse-polynomial API.
pub fn parametric_square_free_factorization(
    polynomial: &ParametricPolynomial,
) -> Result<ParametricSquareFreeFactorization, ParametricPolynomialError> {
    polynomial.square_free_factorization()
}

/// Public factor record for parameterized square-free decompositions.
pub type ParametricSquareFreeFactorTerm = ParametricSquareFreeFactor;

/// Error while converting or exactly decomposing a univariate polynomial.
#[derive(Clone, Debug, Error, Eq, PartialEq)]
pub enum SquareFreeError {
    /// Input contains a variable other than the selected variable.
    #[error("input is not a polynomial in the selected variable {0}")]
    NotUnivariate(String),
    /// Exact conversion to the dense univariate representation failed.
    #[error("polynomial conversion failed: {0:?}")]
    Conversion(PolynomialConversionError),
    /// Exact quotient invariants failed in Yun's algorithm.
    #[error("square-free factorization invariant failed: {0}")]
    Invariant(&'static str),
    /// The multiplicity counter exceeded the public u32 range.
    #[error("square-free factor multiplicity exceeds u32")]
    MultiplicityOverflow,
}

/// A monic square-free factor and its positive multiplicity.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SquareFreeFactor {
    /// Monic square-free polynomial factor.
    pub factor: Polynomial,
    /// Exact positive multiplicity in the input.
    pub multiplicity: u32,
}

/// Unit times pairwise-coprime monic square-free factors.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SquareFreeFactorization {
    /// Leading coefficient of the input (one for zero and constants).
    pub unit: BigRational,
    /// Factors ordered by increasing multiplicity.
    pub factors: Vec<SquareFreeFactor>,
}

/// Computes the characteristic-zero Yun decomposition over Q.
///
/// Factors and their multiplicities reconstruct the input exactly. Zero is
/// represented as unit 0 with no factors; any constant c is unit c with no
/// factors. Nonconstant factors are monic and sorted by increasing multiplicity.
pub fn square_free_factorization(
    polynomial: &Polynomial,
    variable: &Symbol,
) -> Result<SquareFreeFactorization, SquareFreeError> {
    if polynomial.variables().iter().any(|v| v != variable) {
        return Err(SquareFreeError::NotUnivariate(variable.name().to_owned()));
    }
    let input = UniPolynomial::from_polynomial(polynomial, variable, usize::MAX)
        .map_err(SquareFreeError::Conversion)?;
    let Some(lc) = input.leading_coefficient().cloned() else {
        return Ok(SquareFreeFactorization {
            unit: BigRational::zero(),
            factors: vec![],
        });
    };
    if input.degree() == Some(0) {
        return Ok(SquareFreeFactorization {
            unit: lc,
            factors: vec![],
        });
    }
    let monic = input.scale(&(BigRational::one() / &lc));
    let mut repeated = monic.gcd(&monic.derivative());
    let mut remaining = monic
        .exact_quotient(&repeated)
        .ok_or(SquareFreeError::Invariant(
            "initial derivative gcd quotient",
        ))?;
    let mut multiplicity = 1u32;
    let mut factors = Vec::new();
    while remaining.degree().is_some_and(|d| d > 0) {
        let overlap = remaining.gcd(&repeated);
        let component = remaining
            .exact_quotient(&overlap)
            .ok_or(SquareFreeError::Invariant("component quotient"))?;
        if component.degree().is_some_and(|d| d > 0) {
            factors.push(SquareFreeFactor {
                factor: component.to_polynomial(variable),
                multiplicity,
            });
        }
        remaining = overlap;
        repeated = repeated
            .exact_quotient(&remaining)
            .ok_or(SquareFreeError::Invariant("repeated quotient"))?;
        multiplicity = multiplicity
            .checked_add(1)
            .ok_or(SquareFreeError::MultiplicityOverflow)?;
    }
    Ok(SquareFreeFactorization { unit: lc, factors })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Expr;
    fn p(e: Expr) -> Polynomial {
        Polynomial::from_expr(&e).unwrap()
    }
    #[test]
    fn yun_factors_repeated_polynomial_and_reconstructs() {
        let x = Expr::symbol("x");
        let s = Symbol::new("x");
        let input = p(Expr::mul([
            Expr::pow(Expr::add([x.clone(), Expr::integer(-1)]), 2).unwrap(),
            Expr::pow(Expr::add([x.clone(), Expr::integer(2)]), 3).unwrap(),
        ]));
        let result = square_free_factorization(&input, &s).unwrap();
        assert_eq!(
            result
                .factors
                .iter()
                .map(|f| f.multiplicity)
                .collect::<Vec<_>>(),
            vec![2, 3]
        );
        assert_eq!(
            result.factors[0].factor,
            p(Expr::add([x.clone(), Expr::integer(-1)]))
        );
        assert_eq!(
            result.factors[1].factor,
            p(Expr::add([x.clone(), Expr::integer(2)]))
        );
        let reconstructed =
            result
                .factors
                .iter()
                .fold(UniPolynomial::constant(result.unit), |acc, f| {
                    let dense = UniPolynomial::from_polynomial(&f.factor, &s, usize::MAX).unwrap();
                    (0..f.multiplicity).fold(acc, |value, _| value.mul(&dense))
                });
        assert_eq!(reconstructed.to_polynomial(&s), input);
    }
    #[test]
    fn zero_and_constants_are_explicit() {
        let s = Symbol::new("x");
        assert_eq!(
            square_free_factorization(&Polynomial::zero(), &s).unwrap(),
            SquareFreeFactorization {
                unit: BigRational::zero(),
                factors: vec![]
            }
        );
        let c = p(Expr::integer(-7));
        assert_eq!(
            square_free_factorization(&c, &s).unwrap(),
            SquareFreeFactorization {
                unit: BigRational::from_integer((-7).into()),
                factors: vec![]
            }
        );
    }

    #[test]
    fn parameterized_yun_entry_point_reconstructs() {
        use crate::parametric_polynomial::ParametricPolynomial;
        let x = Expr::symbol("x");
        let xa = Expr::add([x.clone(), Expr::mul([Expr::integer(-1), Expr::symbol("a")])]);
        let xb = Expr::add([x, Expr::mul([Expr::integer(-1), Expr::symbol("b")])]);
        let input = ParametricPolynomial::from_expr(
            &Expr::mul([Expr::pow(xa.clone(), 2).unwrap(), xb]),
            &Symbol::new("x"),
        )
        .unwrap();
        let result = parametric_square_free_factorization(&input).unwrap();
        assert_eq!(
            result
                .factors
                .iter()
                .map(|factor| factor.multiplicity)
                .collect::<Vec<_>>(),
            vec![1, 2]
        );
    }
}
