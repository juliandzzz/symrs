//! Exact subresultant polynomial remainder sequences over Q.

use num_rational::BigRational;
use num_traits::{One, Zero};
use thiserror::Error;

use crate::RationalFunction;
use crate::parametric_polynomial::{ParametricPolynomial, ParametricPolynomialError};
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
    let delta = a.degree().unwrap() - b.degree().unwrap();
    let mut beta = RationalFunction::from_rational(if (delta + 1) % 2 == 0 {
        num_rational::BigRational::from_integer(1.into())
    } else {
        num_rational::BigRational::from_integer((-1).into())
    });
    let mut psi =
        RationalFunction::from_rational(num_rational::BigRational::from_integer((-1).into()));
    loop {
        let prem = parametric_pseudo_remainder(&a, &b)?;
        let r = prem.scale_by(&beta.reciprocal()?)?;
        if r.is_zero() {
            break;
        }
        let d = b
            .degree()
            .ok_or(ParametricPolynomialError::Invariant("PRS divisor degree"))?
            - r.degree()
                .ok_or(ParametricPolynomialError::Invariant("PRS remainder degree"))?;
        let lc_a = a
            .leading_coefficient()
            .cloned()
            .ok_or(ParametricPolynomialError::Invariant(
                "PRS dividend coefficient",
            ))?;
        let lc_b = b
            .leading_coefficient()
            .cloned()
            .ok_or(ParametricPolynomialError::Invariant(
                "PRS divisor coefficient",
            ))?;
        terms.push(parametric_term(r.clone())?);
        psi = if d > 1 {
            lc_b.neg().pow(d as u32)?.div(&psi.pow((d - 1) as u32)?)?
        } else {
            lc_b.neg()
        };
        beta = lc_a.neg().mul(&psi.pow(d as u32)?)?;
        if beta.is_zero() {
            return Err(ParametricPolynomialError::Invariant(
                "zero subresultant divisor",
            ));
        }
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
    remainder.scale_by(&lc.pow((target_steps - steps) as u32)?)
}

/// Failure while converting or processing an explicitly univariate polynomial.
#[derive(Clone, Debug, Error, Eq, PartialEq)]
pub enum SubresultantError {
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
pub fn subresultant_sequence(
    left: &Polynomial,
    right: &Polynomial,
    variable: &Symbol,
) -> Result<Vec<SubresultantTerm>, SubresultantError> {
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
            vec![term(a, variable)?]
        });
    }
    let mut result = vec![term(a.clone(), variable)?, term(b.clone(), variable)?];
    let delta = a.degree().unwrap() - b.degree().unwrap();
    let mut beta = if (delta + 1) % 2 == 0 {
        BigRational::one()
    } else {
        -BigRational::one()
    };
    let mut psi = -BigRational::one();
    loop {
        let r = pseudo_remainder(&a, &b).scale(&(BigRational::one() / &beta));
        if r.is_zero() {
            break;
        }
        let d = b
            .degree()
            .ok_or(SubresultantError::Invariant("missing divisor degree"))?
            - r.degree()
                .ok_or(SubresultantError::Invariant("missing remainder degree"))?;
        let lc_a = a
            .leading_coefficient()
            .cloned()
            .ok_or(SubresultantError::Invariant("missing dividend coefficient"))?;
        let lc_b = b
            .leading_coefficient()
            .cloned()
            .ok_or(SubresultantError::Invariant("missing divisor coefficient"))?;
        result.push(term(r.clone(), variable)?);
        psi = if d > 1 {
            (-lc_b.clone()).pow(d as i32) / psi.pow((d - 1) as i32)
        } else {
            -lc_b
        };
        beta = -lc_a * psi.pow(d as i32);
        if beta.is_zero() {
            return Err(SubresultantError::Invariant("zero subresultant divisor"));
        }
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
fn term(p: UniPolynomial, variable: &Symbol) -> Result<SubresultantTerm, SubresultantError> {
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
fn pseudo_remainder(a: &UniPolynomial, b: &UniPolynomial) -> UniPolynomial {
    let Some(db) = b.degree() else {
        return UniPolynomial::zero();
    };
    let lc = b
        .leading_coefficient()
        .cloned()
        .unwrap_or_else(BigRational::zero);
    let mut r = a.clone();
    let target_steps = a.degree().unwrap_or(0).saturating_sub(db) + 1;
    let mut steps = 0usize;
    while let Some(dr) = r.degree() {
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
    r.scale(&lc.pow((target_steps - steps) as i32))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Expr;
    fn p(e: Expr) -> Polynomial {
        Polynomial::from_expr(&e).unwrap()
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
