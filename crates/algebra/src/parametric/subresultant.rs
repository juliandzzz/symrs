//! Exact subresultant polynomial remainder sequences over Q.

use num_rational::BigRational;
use num_traits::{One, Zero};
use thiserror::Error;

use crate::parametric_polynomial::{ParametricPolynomial, ParametricPolynomialError};
use crate::{CoefficientDomain, RationalField, RationalFunction, RationalFunctionField};
use crate::{Polynomial, PolynomialConversionError, Symbol, UniPolynomial};

/// A member of a subresultant PRS over Q(parameters)[x].
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ParametricSubresultantTerm {
    /// Exact degree in the selected polynomial variable.
    pub degree: usize,
    /// Sequence polynomial.
    pub polynomial: ParametricPolynomial,
    /// Leading coefficient in Q(parameters).
    pub coefficient: RationalFunction,
}

/// Computes the signed subresultant PRS over Q(parameters)[x].
///
/// Inputs are monic-normalized before descending-degree ordering. Signs and
/// scales then follow the classical beta/psi pseudo-remainder recurrence.
pub fn parametric_subresultant_sequence(
    left: &ParametricPolynomial,
    right: &ParametricPolynomial,
) -> Result<Vec<ParametricSubresultantTerm>, ParametricPolynomialError> {
    symrs_core::check_cancelled()?;
    left.ensure_variable(right)?;
    let left = left.monic()?;
    let right = right.monic()?;
    let (mut a, mut b) = match (left.degree(), right.degree()) {
        (None, _) => (right, ParametricPolynomial::zero(left.variable().clone())),
        (_, None) => (left, ParametricPolynomial::zero(right.variable().clone())),
        (Some(ld), Some(rd)) if ld >= rd => (left, right),
        _ => (right, left),
    };
    if b.is_zero() {
        return if a.is_zero() {
            Ok(vec![])
        } else {
            Ok(vec![parametric_term(a)?])
        };
    }
    let mut terms = vec![parametric_term(a.clone())?, parametric_term(b.clone())?];
    let mut scale = PrsScale::<RationalFunctionField>::new(terms[0].degree - terms[1].degree);
    while let Some(divisor) = terms.last().filter(|term| term.degree != 0) {
        symrs_core::check_cancelled()?;
        let prem = parametric_pseudo_remainder(&a, &b)?;
        let r = prem.scale_by(&scale.inverse_beta()?)?;
        if r.is_zero() {
            break;
        }
        let next = parametric_term(r.clone())?;
        if next.degree != 0 {
            scale.advance(&divisor.coefficient, divisor.degree - next.degree)?;
        }
        terms.push(next);
        a = b;
        b = r;
    }
    Ok(terms)
}

/// Returns the monic GCD from the final nonzero parameterized subresultant.
pub fn parametric_subresultant_gcd(
    left: &ParametricPolynomial,
    right: &ParametricPolynomial,
) -> Result<ParametricPolynomial, ParametricPolynomialError> {
    let terms = parametric_subresultant_sequence(left, right)?;
    match terms.last() {
        Some(term) => term.polynomial.monic(),
        None => Ok(ParametricPolynomial::zero(left.variable().clone())),
    }
}

fn parametric_term(
    polynomial: ParametricPolynomial,
) -> Result<ParametricSubresultantTerm, ParametricPolynomialError> {
    let degree = polynomial
        .degree()
        .ok_or(ParametricPolynomialError::Invariant("zero PRS term"))?;
    let coefficient =
        polynomial
            .leading_coefficient()
            .cloned()
            .ok_or(ParametricPolynomialError::Invariant(
                "PRS leading coefficient",
            ))?;
    Ok(ParametricSubresultantTerm {
        degree,
        polynomial,
        coefficient,
    })
}

fn parametric_pseudo_remainder(
    a: &ParametricPolynomial,
    b: &ParametricPolynomial,
) -> Result<ParametricPolynomial, ParametricPolynomialError> {
    let db = b.degree().ok_or(ParametricPolynomialError::ZeroDivisor)?;
    let lc = b
        .leading_coefficient()
        .cloned()
        .ok_or(ParametricPolynomialError::Invariant(
            "pseudo-divisor coefficient",
        ))?;
    let target_steps = a.degree().unwrap_or(0).saturating_sub(db) + 1;
    let mut steps = 0usize;
    let mut remainder = a.clone();
    while let Some(dr) = remainder.degree() {
        symrs_core::check_cancelled()?;
        if dr < db {
            break;
        }
        let shift = dr - db;
        let lead = remainder.leading_coefficient().cloned().ok_or(
            ParametricPolynomialError::Invariant("pseudo-remainder coefficient"),
        )?;
        remainder = remainder
            .scale_by(&lc)?
            .sub(&b.shift_degrees(shift).scale_by(&lead)?)?;
        steps += 1;
    }
    remainder.scale_by(&field_power::<RationalFunctionField>(
        &lc,
        target_steps - steps,
    )?)
}

/// Failure while converting or processing an explicitly univariate polynomial.
#[derive(Clone, Debug, Error, Eq, PartialEq)]
pub enum SubresultantError {
    /// The active cancellation token or deadline stopped this computation.
    #[error(transparent)]
    Cancelled(#[from] symrs_core::Cancelled),
    /// Input contains variables other than the selected variable.
    #[error("input is not a polynomial in the selected variable {0}")]
    NotUnivariate(String),
    /// Exact conversion to the dense univariate representation failed.
    #[error("polynomial conversion failed: {0:?}")]
    Conversion(PolynomialConversionError),
    /// A division invariant failed during the PRS recurrence.
    #[error("subresultant PRS invariant failed: {0}")]
    Invariant(&'static str),
}

/// One nonzero member of the subresultant PRS.
///
/// The sequence begins with monic inputs in descending degree order, followed
/// by the classical signed subresultant remainders. Inputs' units are therefore
/// omitted; remainder signs/scales follow the standard pseudo-remainder recurrence.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SubresultantTerm {
    /// Degree of polynomial.
    pub degree: usize,
    /// Exact sparse representation of this sequence member.
    pub polynomial: Polynomial,
    /// Leading coefficient of polynomial (zero is never included).
    pub coefficient: BigRational,
}

/// Computes the classical subresultant PRS for inputs in Q[variable].
///
/// Nonconstant inputs must use only variable. Constants and zero are allowed.
/// Inputs are normalized to monic form before ordering; the output convention
/// is thus invariant under nonzero input scalings.
/// A drop directly from degree > 1 to a constant yields a defective
/// subresultant, not necessarily the resultant; use [`crate::resultant`]
/// for the Sylvester determinant of the original inputs.
pub fn subresultant_sequence(
    left: &Polynomial,
    right: &Polynomial,
    variable: &Symbol,
) -> Result<Vec<SubresultantTerm>, SubresultantError> {
    symrs_core::check_cancelled()?;
    let left = normalize(convert(left, variable)?);
    let right = normalize(convert(right, variable)?);
    let (mut a, mut b) = match (left.degree(), right.degree()) {
        (None, _) => (right, UniPolynomial::zero()),
        (_, None) => (left, UniPolynomial::zero()),
        (Some(ld), Some(rd)) if ld >= rd => (left, right),
        _ => (right, left),
    };
    if b.is_zero() {
        return Ok(if a.is_zero() {
            vec![]
        } else {
            vec![term(&a, variable)?]
        });
    }
    let mut result = vec![term(&a, variable)?, term(&b, variable)?];
    let mut scale = PrsScale::<RationalField>::new(result[0].degree - result[1].degree);
    while let Some(divisor) = result.last().filter(|term| term.degree != 0) {
        symrs_core::check_cancelled()?;
        let multiplier = scale
            .inverse_beta()
            .map_err(|_| SubresultantError::Invariant("zero subresultant divisor"))?;
        let r = pseudo_remainder(&a, &b)?.scale(&multiplier);
        if r.is_zero() {
            break;
        }
        let next = term(&r, variable)?;
        if next.degree != 0 {
            scale
                .advance(&divisor.coefficient, divisor.degree - next.degree)
                .map_err(|_| SubresultantError::Invariant("zero subresultant divisor"))?;
        }
        result.push(next);
        a = b;
        b = r;
    }
    Ok(result)
}

/// Returns the monic GCD from the final nonzero PRS member.
pub fn subresultant_gcd(
    left: &Polynomial,
    right: &Polynomial,
    variable: &Symbol,
) -> Result<Polynomial, SubresultantError> {
    let sequence = subresultant_sequence(left, right, variable)?;
    let Some(last) = sequence.last() else {
        return Ok(Polynomial::zero());
    };
    let dense = UniPolynomial::from_polynomial(&last.polynomial, variable, usize::MAX)
        .map_err(SubresultantError::Conversion)?;
    let lc = dense
        .leading_coefficient()
        .cloned()
        .ok_or(SubresultantError::Invariant("empty final term"))?;
    Ok(dense
        .scale(&(BigRational::one() / lc))
        .to_polynomial(variable))
}

fn convert(p: &Polynomial, variable: &Symbol) -> Result<UniPolynomial, SubresultantError> {
    if p.variables().iter().any(|v| v != variable) {
        return Err(SubresultantError::NotUnivariate(variable.name().to_owned()));
    }
    UniPolynomial::from_polynomial(p, variable, usize::MAX).map_err(SubresultantError::Conversion)
}
fn normalize(p: UniPolynomial) -> UniPolynomial {
    match p.leading_coefficient() {
        Some(lc) => p.scale(&(BigRational::one() / lc)),
        None => p,
    }
}
fn term(p: &UniPolynomial, variable: &Symbol) -> Result<SubresultantTerm, SubresultantError> {
    let degree = p
        .degree()
        .ok_or(SubresultantError::Invariant("zero sequence member"))?;
    let coefficient = p
        .leading_coefficient()
        .cloned()
        .ok_or(SubresultantError::Invariant("missing leading coefficient"))?;
    Ok(SubresultantTerm {
        degree,
        polynomial: p.to_polynomial(variable),
        coefficient,
    })
}
fn pseudo_remainder(
    a: &UniPolynomial,
    b: &UniPolynomial,
) -> Result<UniPolynomial, SubresultantError> {
    let Some(db) = b.degree() else {
        return Ok(UniPolynomial::zero());
    };
    let lc = b
        .leading_coefficient()
        .cloned()
        .unwrap_or_else(BigRational::zero);
    let mut r = a.clone();
    let target_steps = a.degree().unwrap_or(0).saturating_sub(db) + 1;
    let mut steps = 0usize;
    while let Some(dr) = r.degree() {
        symrs_core::check_cancelled()?;
        if dr < db {
            break;
        }
        let shift = dr - db;
        let lead = r
            .leading_coefficient()
            .cloned()
            .unwrap_or_else(BigRational::zero);
        let shifted_b = UniPolynomial::from_coefficients(
            std::iter::repeat_n(BigRational::zero(), shift)
                .chain((0..=db).map(|i| b.coefficient(i))),
        );
        r = r.scale(&lc).sub(&shifted_b.scale(&lead));
        steps += 1;
    }
    Ok(r.scale(&num_traits::pow(lc, target_steps - steps)))
}

// For (a, b) -> (b, r), psi uses deg(a)-deg(b), but the exponent in
// the next beta is deg(b)-deg(r). Both use the leading coefficient of b.
struct PrsScale<F: CoefficientDomain> {
    delta: usize,
    psi: F::Element,
    beta: F::Element,
}

impl<F: CoefficientDomain> PrsScale<F>
where
    F::Element: std::ops::Neg<Output = F::Element>,
{
    fn new(delta: usize) -> Self {
        Self {
            delta,
            psi: -F::one(),
            beta: if delta.is_multiple_of(2) {
                -F::one()
            } else {
                F::one()
            },
        }
    }

    fn inverse_beta(&self) -> Result<F::Element, F::Error> {
        F::div(&F::one(), &self.beta)
    }

    fn advance(&mut self, divisor_lead: &F::Element, next_delta: usize) -> Result<(), F::Error> {
        let negative_lead = -divisor_lead.clone();
        self.psi = match self.delta {
            0 => self.psi.clone(),
            1 => negative_lead.clone(),
            delta => F::div(
                &field_power::<F>(&negative_lead, delta)?,
                &field_power::<F>(&self.psi, delta - 1)?,
            )?,
        };
        self.beta = F::mul(&negative_lead, &field_power::<F>(&self.psi, next_delta)?)?;
        self.delta = next_delta;
        Ok(())
    }
}

fn field_power<F: CoefficientDomain>(
    base: &F::Element,
    exponent: usize,
) -> Result<F::Element, F::Error> {
    match exponent {
        0 => Ok(F::one()),
        1 => Ok(base.clone()),
        _ => {
            let half = field_power::<F>(base, exponent / 2)?;
            let square = F::mul(&half, &half)?;
            if exponent.is_multiple_of(2) {
                Ok(square)
            } else {
                F::mul(&square, base)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Expr;
    fn p(e: Expr) -> Polynomial {
        Polynomial::from_expr(&e).unwrap()
    }
    fn dense(coefficients: &[i64]) -> Polynomial {
        UniPolynomial::from_coefficients(
            coefficients
                .iter()
                .map(|&n| BigRational::from_integer(n.into())),
        )
        .to_polynomial(&Symbol::new("x"))
    }

    #[test]
    fn signed_remainders_agree_with_sylvester_for_regular_and_skipped_degrees() {
        let x = Symbol::new("x");
        type Case = (
            &'static [i64],
            &'static [i64],
            &'static [&'static [i64]],
            i64,
        );
        let cases: &[Case] = &[
            (
                &[1, 1, 2, 0, 1],
                &[1, 0, 0, 1],
                &[&[1, 0, 2], &[4, -2], &[9]],
                9,
            ),
            // A drop from degree four to one follows a non-monic remainder.
            (
                &[1, 1, 0, 0, 2, 0, 1],
                &[1, 0, 0, 0, 0, 1],
                &[&[1, 0, 0, 0, 2], &[4, -2], &[33]],
                33,
            ),
            // A gap of two enters psi before a regular step.
            (
                &[1, 2, 0, 2, 1, 0, 1],
                &[1, 0, 0, 1, 0, 1],
                &[&[1, 1, 0, 2], &[-6, 2, 4], &[-1, 9], &[-29]],
                -29,
            ),
            (&[1, 2, 0, 1], &[0, 0, 0, 1], &[&[-1, -2], &[-1]], -1),
            (
                &[1, 0, 0, 0, 0, 1],
                &[2, 0, 0, 1],
                &[&[-1, 0, 2], &[8, 2], &[31]],
                31,
            ),
            // A defective final subresultant is not the Sylvester determinant.
            (&[2, 0, 0, 0, 0, 1], &[0, 0, 1], &[&[2]], 4),
            (&[0, 1, 1, 1], &[0, 2, 1], &[&[0, 3]], 0),
        ];
        for &(a, b, remainders, resultant) in cases {
            let (a, b) = (dense(a), dense(b));
            assert_eq!(crate::resultant(&a, &b, &x).unwrap(), dense(&[resultant]));
            let sequence = subresultant_sequence(&a, &b, &x).unwrap();
            let parametric =
                |p: &Polynomial| ParametricPolynomial::from_expr(&p.to_expr(), &x).unwrap();
            let parameters =
                parametric_subresultant_sequence(&parametric(&a), &parametric(&b)).unwrap();
            assert_eq!(sequence.len(), 2 + remainders.len());
            assert_eq!(parameters.len(), sequence.len());
            for (i, coefficients) in remainders.iter().enumerate() {
                let expected = dense(coefficients);
                assert_eq!(sequence[i + 2].polynomial, expected);
                assert_eq!(parameters[i + 2].polynomial, parametric(&expected));
            }
        }
    }

    #[test]
    fn prs_normalizes_input_units_but_resultant_retains_them() {
        let x = Symbol::new("x");
        let a = dense(&[1, 1, 2, 0, 1]);
        let b = dense(&[1, 0, 0, 1]);
        let scaled_a = dense(&[-2, -2, -4, 0, -2]);
        let scaled_b = dense(&[3, 0, 0, 3]);
        let normalized = subresultant_sequence(&a, &b, &x).unwrap();
        assert_eq!(
            subresultant_sequence(&scaled_b, &scaled_a, &x).unwrap(),
            normalized
        );
        assert_eq!(
            crate::resultant(&scaled_a, &scaled_b, &x).unwrap(),
            dense(&[-5832])
        );
    }

    #[test]
    fn parameter_dependent_scale_survives_a_degree_drop() {
        let x = Symbol::new("x");
        let t = Expr::symbol("t");
        let a = Expr::add([
            dense(&[1, 1, 0, 0, 0, 0, 1]).to_expr(),
            Expr::mul([t.clone(), Expr::pow(Expr::symbol("x"), 4).unwrap()]),
        ]);
        let b = dense(&[1, 0, 0, 0, 0, 1]);
        let expected = p(Expr::add([Expr::pow(t, 5).unwrap(), Expr::integer(1)]));
        let sequence = parametric_subresultant_sequence(
            &ParametricPolynomial::from_expr(&a, &x).unwrap(),
            &ParametricPolynomial::from_expr(&b.to_expr(), &x).unwrap(),
        )
        .unwrap();
        assert_eq!(
            sequence.iter().map(|term| term.degree).collect::<Vec<_>>(),
            [6, 5, 4, 1, 0]
        );
        assert_eq!(crate::resultant(&p(a), &b, &x).unwrap(), expected);
        assert_eq!(
            sequence.last().unwrap().coefficient,
            RationalFunction::from(expected)
        );
    }

    #[test]
    fn prs_gcd_sign_degree_and_edge_cases() {
        let x = Expr::symbol("x");
        let s = Symbol::new("x");
        let common = Expr::add([x.clone(), Expr::integer(-1)]);
        let a = p(Expr::mul([
            common.clone(),
            Expr::add([x.clone(), Expr::integer(2)]),
        ]));
        let b = p(Expr::mul([
            common.clone(),
            Expr::add([x.clone(), Expr::integer(3)]),
        ]));
        let seq = subresultant_sequence(&a, &b, &s).unwrap();
        assert_eq!(
            seq.iter().map(|t| t.degree).collect::<Vec<_>>(),
            vec![2, 2, 1]
        );
        assert_eq!(subresultant_gcd(&a, &b, &s).unwrap(), p(common));
        assert_eq!(
            subresultant_gcd(
                &p(Expr::add([x.clone(), Expr::integer(1)])),
                &p(Expr::add([x.clone(), Expr::integer(2)])),
                &s
            )
            .unwrap(),
            Polynomial::one()
        );
        let coprime_prs = subresultant_sequence(
            &p(Expr::add([x.clone(), Expr::integer(1)])),
            &p(Expr::add([x.clone(), Expr::integer(2)])),
            &s,
        )
        .unwrap();
        assert_eq!(
            coprime_prs.iter().map(|t| t.degree).collect::<Vec<_>>(),
            vec![1, 1, 0]
        );
        assert_eq!(coprime_prs.last().unwrap().polynomial, Polynomial::one());
        assert_eq!(
            subresultant_gcd(&Polynomial::zero(), &a, &s).unwrap(),
            normalize(UniPolynomial::from_polynomial(&a, &s, usize::MAX).unwrap())
                .to_polynomial(&s)
        );
        assert_eq!(
            subresultant_gcd(&Polynomial::zero(), &Polynomial::zero(), &s).unwrap(),
            Polynomial::zero()
        );
        assert_eq!(
            subresultant_gcd(&Polynomial::one(), &a, &s).unwrap(),
            Polynomial::one()
        );
        assert_eq!(seq.last().unwrap().coefficient, BigRational::one());
    }

    #[test]
    fn parameterized_prs_preserves_exact_rational_function_coefficients() {
        use crate::parametric_polynomial::ParametricPolynomial;
        let x = Expr::symbol("x");
        let xa = Expr::add([x.clone(), Expr::mul([Expr::integer(-1), Expr::symbol("a")])]);
        let xb = Expr::add([x.clone(), Expr::mul([Expr::integer(-1), Expr::symbol("b")])]);
        let f = ParametricPolynomial::from_expr(
            &Expr::mul([Expr::pow(xa.clone(), 2).unwrap(), xb.clone()]),
            &Symbol::new("x"),
        )
        .unwrap();
        let g = ParametricPolynomial::from_expr(
            &Expr::mul([xa.clone(), Expr::pow(xb.clone(), 2).unwrap()]),
            &Symbol::new("x"),
        )
        .unwrap();
        let expected =
            ParametricPolynomial::from_expr(&Expr::mul([xa, xb]), &Symbol::new("x")).unwrap();
        let prs = parametric_subresultant_sequence(&f, &g).unwrap();
        assert_eq!(
            prs.iter().map(|term| term.degree).collect::<Vec<_>>(),
            vec![3, 3, 2]
        );
        assert_eq!(parametric_subresultant_gcd(&f, &g).unwrap(), expected);
        assert_eq!(f.gcd(&g).unwrap(), expected);
    }
}
