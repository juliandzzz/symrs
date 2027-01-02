//! Indexed Habicht polynomials and signed variations for exact root queries.

use num_rational::BigRational;
use num_traits::Zero;
use symrs_algebra::{
    UniPolynomial,
    rational::univariate_prs::{self as prs, IntUniPoly},
};

use crate::{Polynomial, Symbol};

use super::limits::{CadLimits, GeometryError, Work};
use super::polynomials::dense;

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
    sturm: Vec<IntUniPoly>,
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
        match at {
            SturmEndpoint::NegativeInfinity => Ok(prs::sign_variations_inf(&self.sturm, false)?),
            SturmEndpoint::PositiveInfinity => Ok(prs::sign_variations_inf(&self.sturm, true)?),
            SturmEndpoint::Below(point) | SturmEndpoint::Above(point) => {
                let mut work = Work::new(limits);
                work.validate_bits(point.numer().bits().max(point.denom().bits()))?;
                prs::sign_variations_one_sided_with_meter(
                    &self.sturm,
                    point,
                    matches!(at, SturmEndpoint::Above(_)),
                    &mut work,
                )
            }
        }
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
    if d > 1 {
        // The highest-order Sylvester minor is implicit in the Brown recurrence.
        work.validate_matrix(d.saturating_mul(2) - 1)?;
    }
    let (_, integer) = IntUniPoly::from_uni_polynomial_with_meter(&p, &mut work)?;
    let derivative = integer.derivative_with_meter(&mut work)?;
    let sturm = prs::sturm_chain_with_meter(&integer, &mut work)?;
    let members = prs::sturm_habicht_sequence_with_meter(&integer, &derivative, &mut work)?;
    // P = scale * integer. Both top members scale linearly; each lower
    // determinant has 2(d-j)-1 rows, including at a defective index.
    let scale = &p[d] / &integer.coefficients()[d];
    let mut indexed = Vec::with_capacity(d + 1);
    for (j, member) in members.into_iter().enumerate() {
        work.step(member.coefficients().len())?;
        if member.is_zero() {
            indexed.push(Polynomial::zero());
            continue;
        }
        let exponent = if j == d { 1 } else { 2 * (d - j) - 1 };
        let factor = num_traits::pow(scale.clone(), exponent);
        let rational = member.to_uni_polynomial().scale(&factor);
        work.validate_bits(rational.coefficient_bits())?;
        indexed.push(rational.to_polynomial(variable));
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
    let (_, p) = IntUniPoly::from_uni_polynomial_with_meter(&p, &mut work)?;
    let (_, q) = IntUniPoly::from_uni_polynomial_with_meter(&q, &mut work)?;
    prs::tarski_query_with_meter(&p, &q, None, None, &mut work)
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
    for point in lower.iter().chain(upper.iter()) {
        work.validate_bits(point.numer().bits().max(point.denom().bits()))?;
    }
    let (_, p) = IntUniPoly::from_uni_polynomial_with_meter(&p, &mut work)?;
    prs::count_real_roots_in_interval_with_meter(&p, lower.as_ref(), upper.as_ref(), &mut work)
}

/// Descartes filter shared by the sign sweep and sparse power fibers.
pub(super) fn coefficients_vary<'a>(
    coefficients: impl IntoIterator<Item = &'a BigRational>,
) -> bool {
    let mut signs = coefficients
        .into_iter()
        .filter(|q| !q.is_zero())
        .map(|q| q.cmp(&BigRational::zero()));
    signs.next().is_some_and(|first| signs.any(|s| s != first))
}

pub(super) fn positive_root_count(
    p: &UniPolynomial,
    work: &mut Work,
) -> Result<usize, GeometryError> {
    let (_, p) = IntUniPoly::from_uni_polynomial_with_meter(p, work)?;
    prs::count_real_roots_in_interval_with_meter(&p, Some(&BigRational::zero()), None, work)
}

impl prs::PrsMeter for Work {
    type Error = GeometryError;

    fn height_bounded(&self) -> bool {
        self.algebraic().max_coefficient_bits != u64::MAX
    }

    fn step(&mut self, count: usize) -> Result<(), GeometryError> {
        Work::step(self, count)
    }

    fn check_bits(&self, bits: u64) -> Result<(), GeometryError> {
        self.validate_bits(bits)
    }
}
