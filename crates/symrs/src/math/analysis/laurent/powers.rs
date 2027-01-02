use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Signed, ToPrimitive, Zero};
use symrs_algebra::linear::CanonicalField;
use symrs_algebra::series::{TruncatedPowerSeries, pow_by};

use crate::Expr;
use crate::math::MAX_TAYLOR_SERIES_POWER_EXPONENT;

use super::super::series::{kernel_error, power_series};
use super::data::{
    INFINITY, LaurentData, check_exp, checked_exp_add, checked_exp_mul, multiply_laurent,
    normalized_data, to_i32,
};
use super::{LaurentError, MAX_LAURENT_SERIES_ORDER};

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
        return pow_by(
            LaurentData::one(),
            base.clone(),
            n as usize,
            multiply_laurent,
        );
    }
    let Some((valuation, leading)) = base.valuation() else {
        return Err(if base.exact() {
            LaurentError::NoRealPowerBranch
        } else {
            base.undetermined_leading_term()
        });
    };
    let signed = -i64::from(n);
    let result_valuation = checked_exp_mul(valuation, signed)?;
    if base.exact() && base.coefficients.len() == 1 {
        return Ok(normalized_data(
            result_valuation,
            INFINITY,
            vec![(
                result_valuation,
                power_series(&TruncatedPowerSeries::new(vec![leading]), exponent)?
                    .into_coefficients()
                    .remove(0),
            )],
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
    let mut unit = Vec::new();
    for degree in 0..=available {
        crate::check_cancelled()?;
        unit.push(base.coefficient(valuation + degree as i64));
    }
    let coefficients =
        power_series(&TruncatedPowerSeries::new(unit), exponent)?.into_coefficients();
    let known = checked_exp_add(result_valuation, available as i64)?;
    let terms = coefficients
        .into_iter()
        .enumerate()
        .filter_map(|(degree, c)| {
            (!c.is_zero()).then(|| Ok((checked_exp_add(result_valuation, degree as i64)?, c)))
        })
        .collect::<Result<Vec<_>, LaurentError>>()?;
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
            vec![(shift, constant.clone())],
        ));
    }
    let order = if base.exact() {
        order as i64
    } else {
        (base.known_through - valuation).min(order as i64)
    };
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
    if order > MAX_LAURENT_SERIES_ORDER {
        return Err(LaurentError::OrderLimitExceeded {
            requested: order,
            maximum: MAX_LAURENT_SERIES_ORDER,
        });
    }
    let needed = valuation + order as i64;
    if needed > base.known_through {
        return Err(LaurentError::InsufficientExpansionOrder {
            requested: to_i32(needed)?,
            maximum: to_i32(base.known_through)?,
        });
    }
    let mut normalized = vec![BigRational::one()];
    for degree in 1..=order {
        crate::check_cancelled()?;
        normalized.push(base.coefficient(valuation + degree as i64) / leading);
    }
    Ok(TruncatedPowerSeries::new(normalized)
        .unit_pow(exponent, &CanonicalField::new())
        .map_err(kernel_error(order))?
        .into_coefficients())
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
