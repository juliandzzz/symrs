use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Zero};

use crate::Symbol;
use crate::math::rational_function::RationalFunction;

use super::evaluation::{
    check_evaluation_size, check_rational_bits, evaluate, rational_power, summation_interval,
};
use super::{FiniteSumError, FiniteSumLimits, FiniteSumMethod, FiniteSumResource, FiniteSumResult};

pub(super) fn direct_sum(
    rational_part: &RationalFunction,
    variable: &Symbol,
    geometric_ratio: &BigRational,
    lower: &BigInt,
    upper: &BigInt,
    limits: &FiniteSumLimits,
) -> Result<FiniteSumResult, FiniteSumError> {
    let Some((mut index, last, sign)) = summation_interval(lower, upper) else {
        return Ok(FiniteSumResult {
            value: BigRational::zero(),
            method: FiniteSumMethod::Empty,
            certificate: None,
        });
    };
    let count = &last - &index + BigInt::one();
    if count > BigInt::from(limits.max_direct_terms) {
        return Err(FiniteSumResource::DirectTerms {
            terms: count,
            maximum: limits.max_direct_terms,
        }
        .into());
    }
    check_evaluation_size(rational_part, &index, limits)?;
    check_evaluation_size(rational_part, &last, limits)?;
    let mut power = rational_power(geometric_ratio, &index, limits)?;
    let mut value = BigRational::zero();
    while index <= last {
        let term = evaluate(rational_part, variable, &index)? * &power;
        value += term;
        check_rational_bits(&value, limits)?;
        if index == last {
            break;
        }
        power *= geometric_ratio;
        check_rational_bits(&power, limits)?;
        index += BigInt::one();
    }
    if sign < 0 {
        value = -value;
    }
    Ok(FiniteSumResult {
        value,
        method: FiniteSumMethod::DirectEnumeration,
        certificate: None,
    })
}
