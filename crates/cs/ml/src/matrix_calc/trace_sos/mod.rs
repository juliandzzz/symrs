//! Dimension-free exact trace sum-of-squares certificates over real matrices.

use num_rational::BigRational;
use num_traits::{One, Signed, Zero};
use symrs::math::real_geometry::{CadLimits, GeometryError, sos::SosCertificate};
use symrs::{Expr, Symbol};
use thiserror::Error;

use super::{MatrixCalcError, MatrixExpr, MatrixExprView as View, Shape, trace_polynomial_is_zero};

#[derive(Debug, Error)]
pub enum TraceSosError {
    #[error("each trace square must have a nonnegative rational weight")]
    InvalidWeight,
    #[error("all Gram basis expressions must have a common matrix shape")]
    GramBasisShape,
    #[error("trace SOS requires a scalar trace polynomial")]
    ExpectedTracePolynomial,
    #[error(transparent)]
    Geometry(#[from] GeometryError),
    #[error(transparent)]
    Matrix(#[from] MatrixCalcError),
}

/// Candidate decomposition `sum_i w_i tr(P_i^T P_i)` with exact positive
/// weights. Use [Self::verify] to check the identity with a target polynomial.
#[derive(Clone, Debug)]
pub struct TraceSosCertificate {
    squares: Vec<(BigRational, MatrixExpr)>,
}

impl TraceSosCertificate {
    pub fn from_weighted_squares(
        squares: Vec<(BigRational, MatrixExpr)>,
    ) -> Result<Self, TraceSosError> {
        let squares = squares
            .into_iter()
            .filter_map(|(weight, factor)| {
                if weight.denom().is_zero() || weight.is_negative() {
                    Some(Err(TraceSosError::InvalidWeight))
                } else if weight.is_zero() {
                    None
                } else {
                    Some(Ok((weight.reduced(), factor)))
                }
            })
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Self { squares })
    }

    /// Converts an exact rational Gram matrix on a same-shaped NC basis to
    /// weighted matrix squares. An indefinite or nonsymmetric Gram matrix has
    /// no certificate. Verify the resulting trace identity independently.
    pub fn from_gram(
        basis: &[MatrixExpr],
        gram: Vec<Vec<BigRational>>,
        limits: CadLimits,
    ) -> Result<Option<Self>, TraceSosError> {
        if let Some(first) = basis.first()
            && basis[1..].iter().any(|e| e.shape() != first.shape())
        {
            return Err(TraceSosError::GramBasisShape);
        }
        // Encode basis indices as distinct formal monomials only to reuse the
        // exact LDL engine. NC multiplication never occurs in this surrogate.
        let n = u32::try_from(basis.len()).map_err(|_| GeometryError::InvalidGramShape)?;
        let monomials = (0..n).map(|i| vec![i]).collect();
        let certificate =
            SosCertificate::from_gram(vec![Symbol::new("basis")], monomials, gram, limits)?;
        let Some(squares) = certificate.weighted_squares(limits)? else {
            return Ok(None);
        };
        let squares = squares
            .into_iter()
            .map(|(weight, factor)| {
                let terms = factor.terms().map(|(powers, coefficient)| {
                    basis[powers[0] as usize]
                        .scale(Expr::from_normalized_rational(coefficient.clone()))
                });
                (weight, balanced_sum(terms.collect()))
            })
            .collect();
        Self::from_weighted_squares(squares).map(Some)
    }

    /// Recognizes an unexpanded sum of nonnegative weighted trace squares.
    /// A returned certificate also passes the exact trace-polynomial identity check.
    pub fn recognize(target: &MatrixExpr) -> Result<Option<Self>, TraceSosError> {
        let mut pending = vec![(BigRational::one(), target)];
        let mut squares = Vec::new();
        while let Some((weight, expression)) = pending.pop() {
            match expression.view() {
                View::Add(left, right) => {
                    pending.push((weight.clone(), right));
                    pending.push((weight, left));
                }
                View::Scale(c, value) => match c.as_rational() {
                    Some(c) if c.is_positive() => pending.push((weight * c, value)),
                    Some(c) if c.is_zero() => {}
                    _ => return Ok(None),
                },
                View::Fill(c) if c.as_rational().is_some_and(Zero::is_zero) => {}
                View::Trace(value) => match value.view() {
                    View::Matmul(a, b)
                        if a.same_expression(&b.transpose())
                            || a.transpose().same_expression(b) =>
                    {
                        squares.push((weight, b.clone()));
                    }
                    View::MatrixPower(base, exponent)
                        if base.is_symmetric()
                            && exponent
                                .as_rational()
                                .is_some_and(|p| *p == BigRational::from_integer(2.into())) =>
                    {
                        squares.push((weight, base.clone()));
                    }
                    _ => return Ok(None),
                },
                _ => return Ok(None),
            }
        }
        let certificate = Self { squares };
        Ok(certificate.verify(target)?.then_some(certificate))
    }

    pub fn weighted_squares(&self) -> &[(BigRational, MatrixExpr)] {
        &self.squares
    }

    /// Checks equality in the cyclic real trace polynomial normal form. True
    /// proves nonnegativity in all positive dimensions, by the Frobenius norm.
    /// False means the given decomposition does not certify the target.
    pub fn verify(&self, target: &MatrixExpr) -> Result<bool, TraceSosError> {
        if target.shape() != &Shape::scalar() {
            return Err(TraceSosError::ExpectedTracePolynomial);
        }
        if self.squares.is_empty() {
            return Ok(trace_polynomial_is_zero(target)?);
        }
        let terms = self.squares.iter().map(|(weight, factor)| {
            factor
                .frobenius_norm_squared()
                .scale(Expr::from_normalized_rational(weight.clone()))
        });
        let candidate = balanced_sum(terms.collect());
        Ok(trace_polynomial_is_zero(&target.minus(&candidate)?)?)
    }
}

fn balanced_sum(mut terms: Vec<MatrixExpr>) -> MatrixExpr {
    debug_assert!(!terms.is_empty());
    while terms.len() > 1 {
        let mut pairs = terms.into_iter();
        terms = std::iter::from_fn(|| {
            let left = pairs.next()?;
            Some(match pairs.next() {
                Some(right) => left.add_unchecked(&right),
                None => left,
            })
        })
        .collect();
    }
    terms.pop().expect("at least one summand")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::matrix_calc::{Dimension, MatrixVar};

    #[test]
    fn trace_cyclic_identity_holds_for_rectangular_factors() {
        let a = variable("A", "m", "n");
        let b = variable("B", "n", "k");
        let product = a.matmul(&b).unwrap();
        let cycled = product
            .matmul(&product.transpose())
            .unwrap()
            .trace()
            .unwrap();
        let certificate =
            TraceSosCertificate::from_weighted_squares(vec![(BigRational::one(), product)])
                .unwrap();
        assert!(certificate.verify(&cycled).unwrap());
        assert!(!certificate.verify(&cycled.scale(Expr::integer(2))).unwrap());
    }

    #[test]
    fn exact_singular_gram_checks_an_expanded_quartic() {
        let a = variable("A", "n", "n");
        let b = variable("B", "n", "n");
        let x = a.matmul(&b).unwrap();
        let y = b.matmul(&a).unwrap();
        let p = x
            .frobenius_norm_squared()
            .plus(&y.frobenius_norm_squared())
            .unwrap();
        let p = p
            .minus(&x.inner(&y).unwrap().scale(Expr::integer(2)))
            .unwrap();
        let z = BigRational::one();
        let gram = vec![vec![z.clone(), -&z], vec![-&z, z.clone()]];
        let proof =
            TraceSosCertificate::from_gram(&[x.clone(), y.clone()], gram, CadLimits::default())
                .unwrap()
                .unwrap();
        assert!(proof.verify(&p).unwrap());
        assert_eq!(proof.weighted_squares().len(), 1);
        let gram = vec![
            vec![z.clone(), BigRational::zero()],
            vec![BigRational::zero(), -z],
        ];
        assert!(
            TraceSosCertificate::from_gram(&[x, y], gram, CadLimits::default())
                .unwrap()
                .is_none()
        );
    }

    #[test]
    fn recognizes_a_positive_weighted_quadratic_but_not_its_negative() {
        let a = variable("A", "m", "n");
        let p = a.frobenius_norm_squared().scale(Expr::integer(3));
        assert!(TraceSosCertificate::recognize(&p).unwrap().is_some());
        assert!(
            TraceSosCertificate::recognize(&p.scale(Expr::integer(-1)))
                .unwrap()
                .is_none()
        );
    }

    fn variable(name: &str, m: &str, n: &str) -> MatrixExpr {
        MatrixExpr::variable(MatrixVar::new(
            name,
            Shape::new(Dimension::named(m), Dimension::named(n)),
        ))
    }
}
