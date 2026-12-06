//! Certified recurrences for a bounded geometric hypergeometric class.

use std::collections::HashMap;

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Zero};
use thiserror::Error;

use crate::Symbol;
use crate::math::bounded_finite_sums::{
    CertifiedFiniteSum, FiniteSumCertificateError, IntegerIndexRange, certified_hypergeometric_sum,
};
use crate::math::gosper::{GosperCertificate, GosperError, gosper_antidifference};
use crate::math::rational_function::{RationalFunction, RationalFunctionError};

/// Errors from constructing or checking a geometric creative-telescoping certificate.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum CreativeTelescopingError {
    /// The term ratio must be nonzero, matching the bounded finite-sum API.
    #[error("the geometric summand ratio must be nonzero")]
    ZeroGeometricRatio,
    /// The recurrence is only claimed for a nonnegative integer starting index.
    #[error("recurrence start index {index} is outside the nonnegative integer domain")]
    IndexOutOfDomain { index: BigInt },
    /// A bounded exact sum could not be certified by the existing finite-sum API.
    #[error(transparent)]
    FiniteSum(#[from] FiniteSumCertificateError),
    /// The existing exact Gosper algorithm could not construct its certificate.
    #[error(transparent)]
    Gosper(#[from] GosperError),
    /// Exact rational-function arithmetic failed while checking the recurrence.
    #[error(transparent)]
    RationalFunction(#[from] RationalFunctionError),
    /// An internal symbolic identity or endpoint certificate failed verification.
    #[error("creative-telescoping certificate construction or verification failed")]
    InvalidCertificate,
}

/// A verified order-two recurrence for S_n = sum(q^k, k=0..n).
///
/// Coefficients are ordered for S_n, S_(n+1), and S_(n+2), so the
/// recurrence is c[0] S_n + c[1] S_(n+1) + c[2] S_(n+2) = 0.
#[derive(Clone, Debug)]
pub struct CreativeTelescopingCertificate {
    ratio: BigRational,
    index_variable: Symbol,
    recurrence_coefficients: [BigRational; 3],
    gosper_certificate: Option<GosperCertificate>,
    polynomial_antidifference: Option<RationalFunction>,
}

impl CreativeTelescopingCertificate {
    /// The fixed nonzero rational ratio q in the summand q^k.
    pub fn geometric_ratio(&self) -> &BigRational {
        &self.ratio
    }

    /// The three coefficients in the order documented on this type.
    pub fn recurrence_coefficients(&self) -> &[BigRational; 3] {
        &self.recurrence_coefficients
    }

    /// The summation variable used by the internal antidifference certificate.
    pub fn summation_variable(&self) -> &Symbol {
        &self.index_variable
    }

    /// The recurrence is asserted for every integer start index n >= 0.
    pub fn first_valid_index(&self) -> BigInt {
        BigInt::zero()
    }

    /// Returns the inclusive summation interval 0..=n on the stated domain.
    pub fn summation_range(
        &self,
        upper: &BigInt,
    ) -> Result<IntegerIndexRange, CreativeTelescopingError> {
        if upper < &BigInt::zero() {
            return Err(CreativeTelescopingError::IndexOutOfDomain {
                index: upper.clone(),
            });
        }
        Ok(IntegerIndexRange::new(BigInt::zero(), upper.clone()))
    }

    /// Gosper certificate for q != 1.
    pub fn gosper_certificate(&self) -> Option<&GosperCertificate> {
        self.gosper_certificate.as_ref()
    }

    /// Polynomial coefficient G(k) in the antidifference certificate for q = 1.
    pub fn polynomial_antidifference(&self) -> Option<&RationalFunction> {
        self.polynomial_antidifference.as_ref()
    }

    /// Rechecks the symbolic recurrence identity and its summand certificate.
    pub fn verify(&self) -> bool {
        if self.ratio.is_zero()
            || self.recurrence_coefficients != expected_coefficients(&self.ratio)
        {
            return false;
        }
        if self.ratio.is_one() {
            self.gosper_certificate.is_none()
                && self
                    .polynomial_antidifference
                    .as_ref()
                    .is_some_and(|antidifference| self.verify_unit_ratio_recurrence(antidifference))
        } else {
            self.gosper_certificate
                .as_ref()
                .is_some_and(|certificate| self.verify_gosper_recurrence(certificate))
                && self.polynomial_antidifference.is_none()
        }
    }

    /// Rechecks the recurrence against three M14 endpoint-certified finite sums.
    ///
    /// This is an exact concrete-instance check in addition to verify, which
    /// proves the recurrence symbolically for all nonnegative integer indices.
    pub fn verify_at(&self, start_index: &BigInt) -> Result<bool, CreativeTelescopingError> {
        if !self.verify() {
            return Err(CreativeTelescopingError::InvalidCertificate);
        }
        let current_range = self.summation_range(start_index)?;
        let next_index = start_index + BigInt::one();
        let next_next_index = start_index + BigInt::from(2);
        let next_range = self.summation_range(&next_index)?;
        let next_next_range = self.summation_range(&next_next_index)?;

        let summand = RationalFunction::one();
        let current = certified_hypergeometric_sum(
            &summand,
            &self.index_variable,
            &self.ratio,
            current_range.lower_bound(),
            current_range.upper_bound(),
        )?;
        let next = certified_hypergeometric_sum(
            &summand,
            &self.index_variable,
            &self.ratio,
            next_range.lower_bound(),
            next_range.upper_bound(),
        )?;
        let next_next = certified_hypergeometric_sum(
            &summand,
            &self.index_variable,
            &self.ratio,
            next_next_range.lower_bound(),
            next_next_range.upper_bound(),
        )?;
        if !current.verify() || !next.verify() || !next_next.verify() {
            return Err(CreativeTelescopingError::InvalidCertificate);
        }
        Ok(
            recurrence_residual(&self.recurrence_coefficients, &current, &next, &next_next)
                .is_zero(),
        )
    }

    fn verify_gosper_recurrence(&self, certificate: &GosperCertificate) -> bool {
        let expected_ratio = RationalFunction::from_rational(self.ratio.clone());
        let expected_multiplier = RationalFunction::from_rational(
            BigRational::one() / (self.ratio.clone() - BigRational::one()),
        );
        certificate.verify()
            && certificate.variable() == &self.index_variable
            && certificate.shift_quotient() == &expected_ratio
            && certificate.multiplier() == &expected_multiplier
            && self.verify_geometric_recurrence_identity()
    }

    fn verify_geometric_recurrence_identity(&self) -> bool {
        // With z = q^n, the three summatory terms are
        // (q z - 1)/(q - 1), (q^2 z - 1)/(q - 1), and
        // (q^3 z - 1)/(q - 1). Verify their recurrence in Q(z).
        let z = RationalFunction::variable(Symbol::new("creative_telescoping_z"));
        let q = RationalFunction::from_rational(self.ratio.clone());
        let one = RationalFunction::one();
        let denominator = q.sub(&one);
        let Ok(denominator) = denominator else {
            return false;
        };
        let Ok(qz) = q.mul(&z) else {
            return false;
        };
        let Ok(q2z) = q.pow(2).and_then(|q2| q2.mul(&z)) else {
            return false;
        };
        let Ok(q3z) = q.pow(3).and_then(|q3| q3.mul(&z)) else {
            return false;
        };
        let Ok(sum_n) = qz
            .sub(&one)
            .and_then(|numerator| numerator.div(&denominator))
        else {
            return false;
        };
        let Ok(sum_next) = q2z
            .sub(&one)
            .and_then(|numerator| numerator.div(&denominator))
        else {
            return false;
        };
        let Ok(sum_next_next) = q3z
            .sub(&one)
            .and_then(|numerator| numerator.div(&denominator))
        else {
            return false;
        };
        let terms = [sum_n, sum_next, sum_next_next];
        residual_from_terms(&self.recurrence_coefficients, &terms)
            .is_ok_and(|residual| residual.is_zero())
    }

    fn verify_unit_ratio_recurrence(&self, g_k: &RationalFunction) -> bool {
        // A polynomial antidifference has no integer poles; its exact
        // difference and endpoints certify the finite sum on 0..=n.
        if g_k.to_polynomial().is_err() {
            return false;
        }
        let Ok(g_k_next) = shift_rational_function(g_k, &self.index_variable, 1) else {
            return false;
        };
        let Ok(difference) = g_k_next.sub(g_k) else {
            return false;
        };
        if difference != RationalFunction::one() {
            return false;
        }
        let parameter = Symbol::new("n");
        let Ok(endpoint) =
            RationalFunction::variable(parameter.clone()).add(&RationalFunction::one())
        else {
            return false;
        };
        let upper_replacement = HashMap::from([(self.index_variable.clone(), endpoint)]);
        let lower_replacement =
            HashMap::from([(self.index_variable.clone(), RationalFunction::zero())]);
        let Ok(g_upper) = g_k.substitute(&upper_replacement) else {
            return false;
        };
        let Ok(g_lower) = g_k.substitute(&lower_replacement) else {
            return false;
        };
        let Ok(sum_n) = g_upper.sub(&g_lower) else {
            return false;
        };
        let Ok(sum_next) = shift_rational_function(&sum_n, &parameter, 1) else {
            return false;
        };
        let Ok(sum_next_next) = shift_rational_function(&sum_n, &parameter, 2) else {
            return false;
        };
        let terms = [sum_n, sum_next, sum_next_next];
        residual_from_terms(&self.recurrence_coefficients, &terms)
            .is_ok_and(|residual| residual.is_zero())
    }
}

/// Constructs the certified recurrence for S_n = sum(q^k, k=0..n).
///
/// The accepted summand class is the fixed geometric hypergeometric term
/// q^k for a nonzero rational q. For q != 1, the existing Gosper core
/// certifies the antidifference q^k/(q-1); for q = 1, an exact polynomial
/// antidifference handles the sequence n + 1.
/// The resulting order-two recurrence is S_(n+2) - (1+q) S_(n+1) + q S_n = 0
/// for every integer n >= 0.
pub fn creative_telescoping_geometric_sum(
    ratio: &BigRational,
) -> Result<CreativeTelescopingCertificate, CreativeTelescopingError> {
    if ratio.is_zero() {
        return Err(CreativeTelescopingError::ZeroGeometricRatio);
    }
    let index_variable = Symbol::new("k");
    let recurrence_coefficients = expected_coefficients(ratio);
    let (gosper_certificate, polynomial_antidifference) = if ratio.is_one() {
        (
            None,
            Some(RationalFunction::variable(index_variable.clone())),
        )
    } else {
        let gosper = gosper_antidifference(
            &RationalFunction::from_rational(ratio.clone()),
            &index_variable,
        )?;
        (Some(gosper), None)
    };
    let certificate = CreativeTelescopingCertificate {
        ratio: ratio.clone(),
        index_variable,
        recurrence_coefficients,
        gosper_certificate,
        polynomial_antidifference,
    };
    if !certificate.verify() {
        return Err(CreativeTelescopingError::InvalidCertificate);
    }
    Ok(certificate)
}

fn expected_coefficients(ratio: &BigRational) -> [BigRational; 3] {
    [
        ratio.clone(),
        -(BigRational::one() + ratio),
        BigRational::one(),
    ]
}

fn recurrence_residual(
    coefficients: &[BigRational; 3],
    current: &CertifiedFiniteSum,
    next: &CertifiedFiniteSum,
    next_next: &CertifiedFiniteSum,
) -> BigRational {
    &coefficients[0] * current.value()
        + &coefficients[1] * next.value()
        + &coefficients[2] * next_next.value()
}

fn residual_from_terms(
    coefficients: &[BigRational; 3],
    terms: &[RationalFunction; 3],
) -> Result<RationalFunction, RationalFunctionError> {
    terms.iter().zip(coefficients).try_fold(
        RationalFunction::zero(),
        |residual, (term, coefficient)| {
            residual.add(&term.mul(&RationalFunction::from_rational(coefficient.clone()))?)
        },
    )
}

fn shift_rational_function(
    function: &RationalFunction,
    variable: &Symbol,
    amount: i64,
) -> Result<RationalFunction, RationalFunctionError> {
    let shift = RationalFunction::variable(variable.clone()).add(
        &RationalFunction::from_rational(BigRational::from_integer(BigInt::from(amount))),
    )?;
    function.substitute(&HashMap::from([(variable.clone(), shift)]))
}

#[cfg(test)]
mod tests {
    use num_bigint::BigInt;
    use num_rational::BigRational;
    use num_traits::{One, Zero};

    use super::{CreativeTelescopingError, creative_telescoping_geometric_sum};

    #[test]
    fn geometric_recurrence_is_symbolically_certified_by_gosper() {
        let certificate =
            creative_telescoping_geometric_sum(&BigRational::from_integer(2.into())).unwrap();
        assert!(certificate.verify());
        assert!(certificate.gosper_certificate().is_some());
        assert_eq!(
            certificate.recurrence_coefficients(),
            &[
                BigRational::from_integer(2.into()),
                BigRational::from_integer((-3).into()),
                BigRational::one(),
            ]
        );
        for n in 0..8 {
            assert!(certificate.verify_at(&BigInt::from(n)).unwrap());
        }
    }

    #[test]
    fn unit_ratio_recurrence_uses_polynomial_certificate_and_handles_alternating_case() {
        let unit = creative_telescoping_geometric_sum(&BigRational::one()).unwrap();
        assert!(unit.verify());
        assert!(unit.gosper_certificate().is_none());
        assert!(unit.polynomial_antidifference().is_some());
        assert_eq!(
            unit.recurrence_coefficients(),
            &[
                BigRational::one(),
                BigRational::from_integer((-2).into()),
                BigRational::one(),
            ]
        );
        for n in 0..6 {
            assert!(unit.verify_at(&BigInt::from(n)).unwrap());
        }

        let alternating =
            creative_telescoping_geometric_sum(&BigRational::from_integer((-1).into())).unwrap();
        assert!(alternating.verify());
        assert!(alternating.polynomial_antidifference().is_none());
        for n in 0..6 {
            assert!(alternating.verify_at(&BigInt::from(n)).unwrap());
        }
    }

    #[test]
    fn recurrence_domain_and_nonzero_ratio_are_explicit() {
        assert!(matches!(
            creative_telescoping_geometric_sum(&BigRational::zero()),
            Err(CreativeTelescopingError::ZeroGeometricRatio)
        ));
        let certificate = creative_telescoping_geometric_sum(&BigRational::one()).unwrap();
        assert_eq!(certificate.first_valid_index(), BigInt::zero());
        assert!(matches!(
            certificate.summation_range(&BigInt::from(-1)),
            Err(CreativeTelescopingError::IndexOutOfDomain { .. })
        ));
        assert!(matches!(
            certificate.verify_at(&BigInt::from(-1)),
            Err(CreativeTelescopingError::IndexOutOfDomain { .. })
        ));
    }
}
