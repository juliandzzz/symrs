use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Zero};

use crate::Symbol;
use crate::math::gosper::shift_rational_function;
use crate::math::rational_function::RationalFunction;

use super::evaluation::{
    check_evaluation_size, evaluate, function_is_regular, rational_power, summation_interval,
    validate_rational_part,
};
use super::{FiniteSumLimits, SumRequest};

/// Certificate that a rational-geometric term is the exact difference of F(k).
///
/// It stores A(k), q, and G(k) such that f(k)=A(k)q^k and
/// F(k)=G(k)q^k. Verification checks qG(k+1)-G(k)=A(k) as an exact rational
/// function and independently validates every integer point needed by the
/// finite Karr interval, including the antidifference endpoints.
#[derive(Clone, Debug)]
pub struct FiniteDifferenceCertificate {
    rational_part: RationalFunction,
    geometric_ratio: BigRational,
    antidifference_coefficient: RationalFunction,
    variable: Symbol,
    lower: BigInt,
    upper: BigInt,
    value: BigRational,
}

impl FiniteDifferenceCertificate {
    /// Returns the rational factor A(k) of the summand A(k)q^k.
    pub fn rational_part(&self) -> &RationalFunction {
        &self.rational_part
    }

    /// Returns the geometric ratio q.
    pub fn geometric_ratio(&self) -> &BigRational {
        &self.geometric_ratio
    }

    /// Returns G(k), where F(k)=G(k)q^k.
    pub fn antidifference_coefficient(&self) -> &RationalFunction {
        &self.antidifference_coefficient
    }

    /// Returns true only when the identity and interval-domain conditions verify.
    pub fn verify(&self) -> bool {
        self.verify_with_limits(&FiniteSumLimits::default())
    }

    /// Verifies this certificate under explicit pointwise validation limits.
    pub fn verify_with_limits(&self, limits: &FiniteSumLimits) -> bool {
        verify_finite_difference_certificate(self, limits)
    }

    pub(super) fn from_telescoped_sum(
        request: &SumRequest<'_>,
        antidifference_coefficient: &RationalFunction,
        value: BigRational,
    ) -> Self {
        Self {
            rational_part: request.rational_part.clone(),
            geometric_ratio: request.geometric_ratio.clone(),
            antidifference_coefficient: antidifference_coefficient.clone(),
            variable: request.variable.clone(),
            lower: request.lower.clone(),
            upper: request.upper.clone(),
            value,
        }
    }
}

fn verify_finite_difference_certificate(
    certificate: &FiniteDifferenceCertificate,
    limits: &FiniteSumLimits,
) -> bool {
    if certificate.geometric_ratio.is_zero()
        || validate_rational_part(&certificate.rational_part, &certificate.variable).is_err()
        || validate_rational_part(
            &certificate.antidifference_coefficient,
            &certificate.variable,
        )
        .is_err()
    {
        return false;
    }
    let Ok(shifted) = shift_rational_function(
        &certificate.antidifference_coefficient,
        &certificate.variable,
        1,
    ) else {
        return false;
    };
    let Ok(difference) = RationalFunction::from_rational(certificate.geometric_ratio.clone())
        .mul(&shifted)
        .and_then(|product| product.sub(&certificate.antidifference_coefficient))
    else {
        return false;
    };
    if difference != certificate.rational_part {
        return false;
    }
    let Some((term_lower, term_upper, _)) =
        summation_interval(&certificate.lower, &certificate.upper)
    else {
        return certificate.value.is_zero();
    };
    let shifted_upper = &certificate.upper + BigInt::one();
    let (function_lower, function_upper) = if certificate.lower <= shifted_upper {
        (certificate.lower.clone(), shifted_upper)
    } else {
        (shifted_upper, certificate.lower.clone())
    };
    if check_evaluation_size(&certificate.rational_part, &term_lower, limits).is_err()
        || check_evaluation_size(&certificate.rational_part, &term_upper, limits).is_err()
        || check_evaluation_size(
            &certificate.antidifference_coefficient,
            &function_lower,
            limits,
        )
        .is_err()
        || check_evaluation_size(
            &certificate.antidifference_coefficient,
            &function_upper,
            limits,
        )
        .is_err()
    {
        return false;
    }
    if !function_is_regular(
        &certificate.rational_part,
        &certificate.variable,
        &term_lower,
        &term_upper,
        limits,
    )
    .is_ok_and(|regular| regular)
        || !function_is_regular(
            &certificate.antidifference_coefficient,
            &certificate.variable,
            &function_lower,
            &function_upper,
            limits,
        )
        .is_ok_and(|regular| regular)
    {
        return false;
    }
    let function_upper_index = &certificate.upper + BigInt::one();
    let Ok(upper_value) = evaluate(
        &certificate.antidifference_coefficient,
        &certificate.variable,
        &function_upper_index,
    ) else {
        return false;
    };
    let Ok(lower_value) = evaluate(
        &certificate.antidifference_coefficient,
        &certificate.variable,
        &certificate.lower,
    ) else {
        return false;
    };
    let Ok(upper_power) =
        rational_power(&certificate.geometric_ratio, &function_upper_index, limits)
    else {
        return false;
    };
    let Ok(lower_power) = rational_power(&certificate.geometric_ratio, &certificate.lower, limits)
    else {
        return false;
    };
    upper_value * upper_power - lower_value * lower_power == certificate.value
}
