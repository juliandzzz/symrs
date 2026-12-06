//! Indexed Habicht polynomials and signed variations for exact root queries.

use std::cmp::Ordering;

use num_rational::BigRational;
use num_traits::{One, Zero};
use symrs_algebra::UniPolynomial;

use crate::{Polynomial, Symbol};

use super::limits::{CadLimits, GeometryError, Work};
use super::polynomials::{coefficients, dense, scale, subresultant_coefficient};

/// An endpoint for signed variations. At a finite endpoint a one-sided limit
/// is explicit, including when a member of the sequence vanishes there.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum SturmEndpoint {
    NegativeInfinity,
    Below(BigRational),
    Above(BigRational),
    PositiveInfinity,
}

/// The exact indexed Sturm–Habicht sequence of a nonzero polynomial.
pub struct SturmHabicht {
    indexed: Vec<Polynomial>,
    sturm: Vec<UniPolynomial>,
}

impl SturmHabicht {
    /// Returns H_j, including zero/defective members, for 0 <= j <= degree(P).
    pub fn member(&self, index: usize) -> Option<&Polynomial> {
        self.indexed.get(index)
    }

    /// Computes variations with defective indices compressed and Sturm signs
    /// restored. Roots of the input are counted without multiplicity.
    pub fn variations(
        &self,
        at: &SturmEndpoint,
        limits: CadLimits,
    ) -> Result<usize, GeometryError> {
        variations(&self.sturm, at, &mut Work::new(limits))
    }
}

/// Constructs the determinant-normalized sequence, with H_d = P,
/// H_(d-1) = P′ and H_j = (-1)^((d-j)(d-j-1)/2) Sres_j(P, P′).
pub fn sturm_habicht_sequence(
    polynomial: &Polynomial,
    variable: &Symbol,
    limits: CadLimits,
) -> Result<SturmHabicht, GeometryError> {
    let mut work = Work::new(limits);
    let p = dense(polynomial, variable, &work)?;
    let d = p.degree().ok_or(GeometryError::ZeroPolynomial)?;
    let derivative = p.derivative();
    let sturm = signed_chain(p.clone(), derivative.clone(), &mut work)?;
    let mut indexed = vec![Polynomial::zero(); d + 1];
    indexed[d] = p.to_polynomial(variable);
    if d > 0 {
        indexed[d - 1] = derivative.to_polynomial(variable);
    }
    if d > 1 {
        let left = coefficients(&indexed[d], variable);
        let right = coefficients(&indexed[d - 1], variable);
        let minus_one = -BigRational::one();
        for (j, member) in indexed.iter_mut().enumerate().take(d - 1) {
            let mut values = Vec::new();
            for k in 0..=j {
                let value = subresultant_coefficient(&left, &right, j as u32, k as u32, &mut work)?;
                let value = super::polynomials::constant_value(&value)
                    .expect("rational subresultant coefficient");
                values.push(value);
            }
            let polynomial = UniPolynomial::from_coefficients(values).to_polynomial(variable);
            let distance = d - j;
            *member = if distance % 4 >= 2 {
                scale(&polynomial, &minus_one)
            } else {
                polynomial
            };
        }
    }
    Ok(SturmHabicht { indexed, sturm })
}

/// Returns # {P = 0, Q > 0} minus # {P = 0, Q < 0}, counting distinct real roots.
pub fn tarski_query(
    polynomial: &Polynomial,
    query: &Polynomial,
    variable: &Symbol,
    limits: CadLimits,
) -> Result<i64, GeometryError> {
    let mut work = Work::new(limits);
    let p = dense(polynomial, variable, &work)?;
    let q = dense(query, variable, &work)?;
    if p.is_zero() {
        return Err(GeometryError::ZeroPolynomial);
    }
    if p.degree() == Some(0) || q.is_zero() {
        return Ok(0);
    }
    // The local Cauchy index of P′ Q / P is sign(Q) at each distinct root,
    // even when P has multiplicity > 1 (the residue is multiplied by it).
    let derivative = p.derivative();
    work.step(count(&derivative).saturating_mul(count(&q)))?;
    let numerator = derivative.mul(&q);
    work.validate_bits(numerator.coefficient_bits())?;
    let remainder = remainder(&numerator, &p, &mut work)?;
    let chain = signed_chain(p, remainder, &mut work)?;
    let negative = variations(&chain, &SturmEndpoint::NegativeInfinity, &mut work)?;
    let positive = variations(&chain, &SturmEndpoint::PositiveInfinity, &mut work)?;
    Ok(negative as i64 - positive as i64)
}

/// Counts the distinct real roots of a nonzero rational polynomial.
pub fn count_real_roots(
    polynomial: &Polynomial,
    variable: &Symbol,
    limits: CadLimits,
) -> Result<usize, GeometryError> {
    count_real_roots_in_open_interval(polynomial, variable, None, None, limits)
}

/// Counts distinct real roots in the open interval `(lower, upper)`.
/// An absent bound denotes infinity, and an empty interval contains no roots.
pub fn count_real_roots_in_open_interval(
    polynomial: &Polynomial,
    variable: &Symbol,
    lower: Option<BigRational>,
    upper: Option<BigRational>,
    limits: CadLimits,
) -> Result<usize, GeometryError> {
    let mut work = Work::new(limits);
    let p = dense(polynomial, variable, &work)?;
    if p.is_zero() {
        return Err(GeometryError::ZeroPolynomial);
    }
    if matches!((&lower, &upper), (Some(a), Some(b)) if a >= b) {
        return Ok(0);
    }
    let derivative = p.derivative();
    let chain = signed_chain(p, derivative, &mut work)?;
    let lower = lower.map_or(SturmEndpoint::NegativeInfinity, SturmEndpoint::Above);
    let upper = upper.map_or(SturmEndpoint::PositiveInfinity, SturmEndpoint::Below);
    let left = variations(&chain, &lower, &mut work)?;
    let right = variations(&chain, &upper, &mut work)?;
    left.checked_sub(right)
        .ok_or(GeometryError::Invariant("negative real root count"))
}

fn signed_chain(
    p: UniPolynomial,
    q: UniPolynomial,
    work: &mut Work,
) -> Result<Vec<UniPolynomial>, GeometryError> {
    let mut chain = vec![p];
    if q.is_zero() {
        return Ok(chain);
    }
    chain.push(q);
    loop {
        let tail = chain.len() - 1;
        let next = remainder(&chain[tail - 1], &chain[tail], work)?.neg();
        let Some(leading) = next.leading_coefficient() else {
            break;
        };
        use num_traits::Signed;
        let next = next.scale(&leading.abs().recip());
        work.validate_bits(next.coefficient_bits())?;
        chain.push(next);
    }
    Ok(chain)
}

fn remainder(
    left: &UniPolynomial,
    right: &UniPolynomial,
    work: &mut Work,
) -> Result<UniPolynomial, GeometryError> {
    work.step(
        count(left)
            .saturating_sub(count(right))
            .saturating_add(1)
            .saturating_mul(count(right)),
    )?;
    let (_, remainder) = left.div_rem(right).expect("nonzero Sturm divisor");
    work.validate_bits(remainder.coefficient_bits())?;
    Ok(remainder)
}

fn variations(
    chain: &[UniPolynomial],
    at: &SturmEndpoint,
    work: &mut Work,
) -> Result<usize, GeometryError> {
    let mut previous = None;
    let mut changes = 0;
    for polynomial in chain {
        let sign = endpoint_sign(polynomial, at, work)?;
        if previous.is_some_and(|prior| prior != sign) {
            changes += 1;
        }
        previous = Some(sign);
    }
    Ok(changes)
}

fn endpoint_sign(
    polynomial: &UniPolynomial,
    at: &SturmEndpoint,
    work: &mut Work,
) -> Result<Ordering, GeometryError> {
    let zero = BigRational::zero();
    let leading = polynomial
        .leading_coefficient()
        .expect("nonzero signed sequence member");
    match at {
        SturmEndpoint::PositiveInfinity => Ok(leading.cmp(&zero)),
        SturmEndpoint::NegativeInfinity => {
            let sign = leading.cmp(&zero);
            Ok(if count(polynomial).is_multiple_of(2) {
                sign.reverse()
            } else {
                sign
            })
        }
        SturmEndpoint::Below(point) | SturmEndpoint::Above(point) => {
            let bits = point.numer().bits().max(point.denom().bits());
            let mut derivative = polynomial.clone();
            for multiplicity in 0..count(polynomial) {
                work.step(count(&derivative))?;
                work.validate_bits(bits.saturating_mul(count(&derivative) as u64))?;
                let evaluation = derivative.evaluate(point);
                work.validate_bits(evaluation.numer().bits().max(evaluation.denom().bits()))?;
                let sign = evaluation.cmp(&zero);
                if !sign.is_eq() {
                    return Ok(
                        if multiplicity % 2 == 1 && matches!(at, SturmEndpoint::Below(_)) {
                            sign.reverse()
                        } else {
                            sign
                        },
                    );
                }
                derivative = derivative.derivative();
            }
            Err(GeometryError::Invariant(
                "all derivatives of a nonzero polynomial vanish at one point",
            ))
        }
    }
}

fn count(polynomial: &UniPolynomial) -> usize {
    polynomial.degree().map_or(0, |degree| degree + 1)
}
