use crate::modular_coprime::certifies_coprime;
use crate::structured_coprime::certifies_coprime_linear_powers;
use crate::{CompactPoly, Polynomial};

use super::RationalFunctionError;
use super::polynomial_ops::{aligned, monic_polynomial};

/// Returns the lex-monic GCD over Q on its canonical support.
///
/// The GCD of two zeros is zero. With exactly one zero operand the result is
/// the lex-monic associate of the other operand.
pub fn polynomial_gcd(
    left: &Polynomial,
    right: &Polynomial,
) -> Result<Polynomial, RationalFunctionError> {
    if left.is_zero() {
        return monic_polynomial(right);
    }
    if right.is_zero() {
        return monic_polynomial(left);
    }
    if left.variables().is_empty() || right.variables().is_empty() {
        return Ok(Polynomial::one());
    }

    let (left, right, variables) = aligned(left, right)?;
    if certifies_coprime_linear_powers(&left, &right)
        || (variables.len() >= 2
            && left.term_count().saturating_add(right.term_count()) >= 6
            && certifies_coprime(&left, &right))
    {
        return Ok(Polynomial::one());
    }

    let (a, _) = CompactPoly::from_polynomial(&left);
    let (b, _) = CompactPoly::from_polynomial(&right);
    let g = a.gcd_zp64(&b)?;
    monic_polynomial(&g.to_polynomial())
}
