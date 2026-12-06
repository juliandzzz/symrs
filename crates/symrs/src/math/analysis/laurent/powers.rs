use std::collections::BTreeMap;

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Signed, ToPrimitive, Zero};

use crate::Expr;
use crate::math::MAX_TAYLOR_SERIES_POWER_EXPONENT;

use super::data::{
    INFINITY, LaurentData, check_exp, checked_exp_add, checked_exp_mul, multiply_laurent,
    normalized_data, to_i32,
};
use super::{LaurentError, MAX_INTERNAL_ORDER};

pub(super) fn power_laurent(
    base: &LaurentData,
    exponent: &BigInt,
    recurrence_order: usize,
) -> Result<LaurentData, LaurentError> {
    let magnitude = exponent.abs();
    if magnitude > BigInt::from(MAX_TAYLOR_SERIES_POWER_EXPONENT) {
        return Err(LaurentError::PowerLimitExceeded {
            requested: magnitude,
            maximum: MAX_TAYLOR_SERIES_POWER_EXPONENT,
        });
    }
    let n = magnitude.to_u32().expect("bounded exponent fits u32");
    if exponent.is_zero() {
        return Ok(LaurentData::one());
    }
    if exponent.is_positive() {
        let mut result = LaurentData::one();
        let mut factor = base.clone();
        let mut remaining = n;
        while remaining > 0 {
            if remaining & 1 == 1 {
                result = multiply_laurent(&result, &factor)?;
            }
            remaining >>= 1;
            if remaining > 0 {
                factor = multiply_laurent(&factor, &factor)?;
            }
        }
        return Ok(result);
    }
    let (valuation, leading) =
        base.valuation()
            .ok_or_else(|| LaurentError::LeadingTermUndetermined {
                through: to_i32(base.known_through).unwrap_or(recurrence_order as i32),
            })?;
    let signed = -i64::from(n);
    let result_valuation = checked_exp_mul(valuation, signed)?;
    if base.exact() && base.coefficients.len() == 1 {
        return Ok(normalized_data(
            result_valuation,
            INFINITY,
            BTreeMap::from([(result_valuation, rational_power(leading, signed)?)]),
        ));
    }
    let available = if base.known_through == INFINITY {
        recurrence_order
    } else {
        usize::try_from(
            (base.known_through - valuation)
                .max(0)
                .min(recurrence_order as i64),
        )
        .expect("bounded recurrence order")
    };
    let unit = (0..=available)
        .map(|degree| base.coefficient(valuation + degree as i64))
        .collect::<Vec<_>>();
    let coefficients = power_regular_series(&unit, signed, available)?;
    let known = checked_exp_add(result_valuation, available as i64)?;
    let terms = coefficients
        .into_iter()
        .enumerate()
        .filter_map(|(degree, c)| {
            (!c.is_zero()).then(|| Ok((checked_exp_add(result_valuation, degree as i64)?, c)))
        })
        .collect::<Result<BTreeMap<_, _>, LaurentError>>()?;
    Ok(normalized_data(result_valuation, known, terms))
}

#[derive(Clone, Copy)]
pub(super) enum PowerBranch {
    Laurent,
    Rational,
    Positive,
}

pub(super) fn rational_power_series(
    base: &LaurentData,
    exponent: &BigRational,
    order: usize,
    branch: PowerBranch,
) -> Result<LaurentData, LaurentError> {
    check_rational_power_magnitude(exponent)?;
    let Some((valuation, leading)) = base.valuation() else {
        if base.exact() && matches!(branch, PowerBranch::Positive) {
            return Err(LaurentError::NoRealPowerBranch);
        }
        return zero_base_power(base, exponent).map(|()| LaurentData::zero());
    };
    if valuation != 0 && matches!(branch, PowerBranch::Laurent) {
        return Err(LaurentError::UnsupportedFunction {
            function: "rational power of a zero or pole".to_owned(),
        });
    }
    if leading.is_negative()
        && (even_denominator(exponent) || matches!(branch, PowerBranch::Positive))
    {
        return Err(LaurentError::NoRealPowerBranch);
    }
    let shift = exponent * BigInt::from(valuation);
    assert!(
        shift.is_integer(),
        "ramification must clear all denominators"
    );
    let limit = super::MAX_LAURENT_EXPONENT_MAGNITUDE;
    let shift = check_exp(
        shift
            .numer()
            .to_i64()
            .ok_or(LaurentError::ExponentLimitExceeded {
                requested: i64::MAX,
                maximum: limit,
            })?,
    )?;
    let constant = Expr::pow_rational(
        Expr::from_normalized_rational(leading.clone()),
        exponent.clone(),
    )
    .expect("nonzero constant on its real branch");
    let constant = constant
        .as_rational()
        .ok_or(LaurentError::NonRationalPowerCoefficient)?;
    if base.exact() && base.coefficients.len() == 1 {
        return Ok(normalized_data(
            shift,
            INFINITY,
            BTreeMap::from([(shift, constant.clone())]),
        ));
    }
    let order = (base.known_through.saturating_sub(valuation)).min(order as i64);
    let known = checked_exp_add(shift, order)?;
    let terms = unit_rational_power(base, valuation, &leading, exponent, order as usize)?
        .into_iter()
        .enumerate()
        .map(|(degree, coefficient)| (shift + degree as i64, coefficient * constant))
        .collect();
    Ok(normalized_data(shift, known, terms))
}

pub(super) fn zero_base_power(
    base: &LaurentData,
    exponent: &BigRational,
) -> Result<(), LaurentError> {
    if !base.exact() {
        return Err(base.undetermined_leading_term());
    }
    if exponent.is_positive() {
        Ok(())
    } else {
        Err(LaurentError::NoRealPowerBranch)
    }
}

pub(super) fn unit_rational_power(
    base: &LaurentData,
    valuation: i64,
    leading: &BigRational,
    exponent: &BigRational,
    order: usize,
) -> Result<Vec<BigRational>, LaurentError> {
    if base.exact() && base.coefficients.len() == 1 {
        return Ok(vec![BigRational::one()]);
    }
    if order > MAX_INTERNAL_ORDER {
        return Err(LaurentError::OrderLimitExceeded {
            requested: order,
            maximum: MAX_INTERNAL_ORDER,
        });
    }
    let needed = valuation + order as i64;
    if needed > base.known_through {
        return Err(LaurentError::InsufficientExpansionOrder {
            requested: to_i32(needed)?,
            maximum: to_i32(base.known_through)?,
        });
    }
    let normalized = (1..=order)
        .map(|degree| base.coefficient(valuation + degree as i64) / leading)
        .collect::<Vec<_>>();
    let mut result = Vec::with_capacity(order + 1);
    result.push(BigRational::one());
    // The generalized binomial coefficients satisfy U (U^a)' = a U' U^a.
    let exponent_plus_one = exponent + BigRational::one();
    for degree in 1..=order {
        let n = BigInt::from(degree);
        let coefficient: BigRational = (1..=degree)
            .filter(|&j| !normalized[j - 1].is_zero())
            .map(|j| {
                let weight = &exponent_plus_one * BigInt::from(j) - &n;
                weight * &normalized[j - 1] * &result[degree - j]
            })
            .sum();
        result.push(coefficient / n);
    }
    Ok(result)
}

pub(super) fn even_denominator(exponent: &BigRational) -> bool {
    (exponent.denom() % 2u8).is_zero()
}

pub(super) fn check_rational_power_magnitude(exponent: &BigRational) -> Result<(), LaurentError> {
    let magnitude = exponent.numer().abs();
    if magnitude > BigInt::from(MAX_TAYLOR_SERIES_POWER_EXPONENT) {
        return Err(LaurentError::PowerLimitExceeded {
            requested: magnitude,
            maximum: MAX_TAYLOR_SERIES_POWER_EXPONENT,
        });
    }
    Ok(())
}

fn power_regular_series(
    input: &[BigRational],
    exponent: i64,
    order: usize,
) -> Result<Vec<BigRational>, LaurentError> {
    let mut factor = if exponent < 0 {
        inverse_series(input, order)?
    } else {
        input.to_vec()
    };
    let mut result = vec![BigRational::zero(); order + 1];
    result[0] = BigRational::one();
    let mut remaining = exponent.unsigned_abs();
    while remaining > 0 {
        if remaining & 1 == 1 {
            result = multiply_series(&result, &factor, order);
        }
        remaining >>= 1;
        if remaining > 0 {
            factor = multiply_series(&factor, &factor, order);
        }
    }
    Ok(result)
}

fn inverse_series(input: &[BigRational], order: usize) -> Result<Vec<BigRational>, LaurentError> {
    let constant = input[0].clone();
    if constant.is_zero() {
        return Err(LaurentError::LeadingTermUndetermined {
            through: order as i32,
        });
    }
    let mut result = vec![BigRational::zero(); order + 1];
    result[0] = BigRational::one() / &constant;
    for degree in 1..=order {
        let mut sum = BigRational::zero();
        for j in 1..=degree {
            sum += &input[j] * &result[degree - j];
        }
        result[degree] = -sum / &constant;
    }
    Ok(result)
}

fn multiply_series(a: &[BigRational], b: &[BigRational], order: usize) -> Vec<BigRational> {
    let mut result = vec![BigRational::zero(); order + 1];
    for (i, x) in a.iter().enumerate().take(order + 1) {
        if !x.is_zero() {
            for (j, y) in b.iter().enumerate().take(order + 1 - i) {
                if !y.is_zero() {
                    result[i + j] += x * y;
                }
            }
        }
    }
    result
}

fn rational_power(value: BigRational, exponent: i64) -> Result<BigRational, LaurentError> {
    if value.is_zero() {
        return Err(LaurentError::LeadingTermUndetermined { through: 0 });
    }
    let mut factor = if exponent < 0 {
        BigRational::one() / value
    } else {
        value
    };
    let mut result = BigRational::one();
    let mut remaining = exponent.unsigned_abs();
    while remaining > 0 {
        if remaining & 1 == 1 {
            result *= &factor;
        }
        remaining >>= 1;
        if remaining > 0 {
            factor = &factor * &factor;
        }
    }
    Ok(result)
}
