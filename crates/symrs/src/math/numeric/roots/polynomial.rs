//! Exact univariate data for Newton iteration and local certification.

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Signed};
use symrs_algebra::{
    PolynomialConversionError, UniPolynomial,
    rational::univariate_prs::{self, IntUniPoly},
};

use crate::math::{BinaryPrecision, MAX_NUMERIC_RATIONAL_BITS};
use crate::{Expr, Polynomial, Symbol};

use super::{
    MAX_NUMERICAL_ROOT_DEGREE, MAX_NUMERICAL_ROOT_TERMS, NumericalRootError, NumericalRootFailure,
    NumericalRootResource, RootPrecisionEvidence,
};

pub(super) struct PolynomialData {
    pub(super) polynomial: Polynomial,
    pub(super) dense: UniPolynomial,
    pub(super) derivative: UniPolynomial,
    pub(super) integer: IntUniPoly,
}

impl PolynomialData {
    pub(super) fn new(expression: &Expr, variable: &Symbol) -> Result<Self, NumericalRootError> {
        let polynomial = Polynomial::from_expr(expression).map_err(|error| match error {
            symrs_algebra::PolynomialError::Cancelled(cancelled) => {
                NumericalRootError::Cancelled(cancelled)
            }
            _ => NumericalRootError::UnsupportedExpression,
        })?;
        if polynomial.term_count() > MAX_NUMERICAL_ROOT_TERMS {
            return Err(NumericalRootError::ResourceLimit {
                resource: NumericalRootResource::PolynomialTerms,
                limit: MAX_NUMERICAL_ROOT_TERMS,
            });
        }
        let dense =
            UniPolynomial::from_polynomial(&polynomial, variable, MAX_NUMERICAL_ROOT_DEGREE)
                .map_err(|error| match error {
                    PolynomialConversionError::VariableMismatch(symbol) => {
                        NumericalRootError::OtherVariable { name: symbol.0 }
                    }
                    PolynomialConversionError::DegreeLimit { maximum, .. } => {
                        NumericalRootError::ResourceLimit {
                            resource: NumericalRootResource::PolynomialDegree,
                            limit: maximum,
                        }
                    }
                })?;
        if dense.coefficient_bits() > MAX_NUMERIC_RATIONAL_BITS {
            return Err(NumericalRootError::ResourceLimit {
                resource: NumericalRootResource::CoefficientBits,
                limit: usize::try_from(MAX_NUMERIC_RATIONAL_BITS).unwrap_or(usize::MAX),
            });
        }
        match dense.degree() {
            None => return Err(NumericalRootError::InfiniteRootSet),
            Some(0) => {
                return Err(NumericalRootError::NonConvergent {
                    iterations: 0,
                    failure: NumericalRootFailure::ZeroDerivative,
                });
            }
            Some(_) => {}
        }
        let integer = IntUniPoly::try_from_uni_polynomial(&dense)?;
        for (_, multiplicity) in univariate_prs::square_free_decomposition(&integer)? {
            if multiplicity > 1 {
                return Err(NumericalRootError::MultipleRootDetected { multiplicity });
            }
        }
        let derivative = dense.derivative();
        Ok(Self {
            polynomial,
            dense,
            derivative,
            integer,
        })
    }

    // Only needed when the local uniqueness proof was inconclusive. The
    // discriminant is the product of squared distances times lead^(2n-2).
    pub(super) fn check_global_separation(
        &self,
        precision: BinaryPrecision,
    ) -> Result<(), NumericalRootError> {
        let coefficients = self.integer.coefficients();
        let degree = coefficients.len() - 1;
        if degree < 2 {
            return Ok(());
        }
        let lead = coefficients[degree].abs();
        let height = coefficients[..degree]
            .iter()
            .map(Signed::abs)
            .max()
            .unwrap_or_default();
        let diameter = BigRational::new((&lead + height) << 1, lead.clone());
        let product = BigRational::new(
            univariate_prs::discriminant(&self.integer)?.abs(),
            num_traits::pow(lead, 2 * (degree - 1)),
        );
        let lower_bound_squared = product / num_traits::pow(diameter, degree * (degree - 1) - 2);
        let resolution = power_of_two_reciprocal(precision.bits());
        if lower_bound_squared <= &resolution * &resolution {
            return Err(
                NumericalRootError::InsufficientPrecisionToDistinguishRoots {
                    requested_bits: precision.bits(),
                    evidence: RootPrecisionEvidence::GlobalSeparationLowerBound {
                        lower_bound_squared,
                    },
                },
            );
        }
        Ok(())
    }
}

pub(super) fn power_of_two_reciprocal(bits: u32) -> BigRational {
    BigRational::new(BigInt::one(), BigInt::one() << bits)
}
