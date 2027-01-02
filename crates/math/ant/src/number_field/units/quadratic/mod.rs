//! Quadratic units under the embedding with positive square root.

use num_bigint::BigInt;
use num_integer::Integer;
use num_rational::BigRational;
use num_traits::One;

use super::{NumberField, NumberFieldElement, UnitGroupLimits};
use crate::{AntError, Result};

/// Returns the trace and least unit greater than one.
pub(in crate::number_field) fn fundamental_unit(
    field: &NumberField,
    limits: UnitGroupLimits,
) -> Result<(BigInt, NumberFieldElement)> {
    let d = field.discriminant();
    let parity = d.mod_floor(&4.into()).is_one();
    let trace_basis = BigInt::from(u8::from(parity));
    let norm_basis = (&trace_basis - d) / 4_u32;
    let root = d.sqrt();
    let (mut offset, mut denominator) = (-&trace_basis, BigInt::from(2));
    let (mut p_prev, mut p) = (BigInt::from(0), BigInt::from(1));
    let (mut q_prev, mut q) = (BigInt::from(1), BigInt::from(0));
    // For ω = (s + √D)/2, a positive unit p + qω has norm ±1, hence
    // |p/q + ω′| = 1/(q(p + qω)) < 1/(2q²). It occurs among the
    // convergents of −ω′. At D = 5, the first convergent already gives ω.
    for _ in 0..limits.max_candidates {
        symrs_core::check_cancelled()?;
        let a = (&root + &offset).div_floor(&denominator);
        (p_prev, p) = (p.clone(), &a * &p + p_prev);
        (q_prev, q) = (q.clone(), &a * &q + q_prev);
        let norm = &p * (&p + &trace_basis * &q) + &norm_basis * &q * &q;
        if norm.magnitude().is_one() {
            let trace = &p * 2_u32 + &trace_basis * &q;
            let unit = element(field, &trace, &q)?;
            return Ok((trace, unit));
        }
        offset = &a * &denominator - offset;
        denominator = (d - &offset * &offset) / denominator;
    }
    Err(AntError::ResourceLimit("quadratic unit search candidates"))
}

/// Expresses `(x + y√D)/2` in the defining power basis.
pub(in crate::number_field) fn element(
    field: &NumberField,
    x: &BigInt,
    y: &BigInt,
) -> Result<NumberFieldElement> {
    let index = field.index();
    let m = field
        .order_coordinates(&field.generator())
        .iter()
        .fold(BigInt::one(), |d, c| d.lcm(c.denom()));
    let a = (field.0.modulus.coefficient(1) * &m).to_integer();
    field.element(vec![
        BigRational::new(x * index + y * a, index * 2_u32),
        BigRational::new(y * m, index.clone()),
    ])
}
