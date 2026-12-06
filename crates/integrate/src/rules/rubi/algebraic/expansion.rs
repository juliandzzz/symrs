//! Generic nonnegative-integer power expansion across all curated bases.

use super::support::*;
use crate::{CompiledRule, RuleInput, RulePlan, integ_rule};

fn integer_power_expansion(input: &RuleInput<'_>) -> Option<RulePlan> {
    let scan = scan_product(input)?;
    let mut polynomial = scan.polynomial.clone();
    for (base, exponent) in &scan.bases {
        let exponent = integer_value(exponent)?;
        if !(0..=MAX_INTEGER_EXPONENT).contains(&exponent) {
            return None;
        }
        let expanded = polynomial_power(
            &base.coefficients(),
            usize::try_from(exponent).ok()?,
            POLYNOMIAL_LIMIT,
        )?;
        polynomial = multiply_polynomials(&polynomial, &expanded, POLYNOMIAL_LIMIT)?;
    }
    Some(RulePlan::new(integrate_polynomial(
        &polynomial,
        &input.x(),
    )?))
}

pub(super) const INTEGER_POWER_EXPANSION: CompiledRule = integ_rule!(
    "rubi-1-curated-integer-power-expansion",
    554,
    product_pattern,
    integer_power_expansion
);
