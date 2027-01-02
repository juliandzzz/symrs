//! Rothstein–Trager normal residues, grouped into rational conjugacy classes.

use num_rational::BigRational;
use num_traits::{Signed, Zero};
use symrs_algebra::{ParametricPolynomial as Poly, UniPolynomial};

use super::hermite::{Reduced, polynomial_derivative};
use super::polynomial::{
    as_function, fraction, inverse_mod, rational_factors, residue_polynomial, scalar,
};
use super::{DifferentialTower, NonElementaryReason, Result, RischUnsupported};
use crate::{Expr, RationalFunction as Function};

pub(super) enum Logarithms {
    Terms(Vec<Term>),
    Obstruction(NonElementaryReason),
}

pub(super) enum Term {
    Rational {
        residue: BigRational,
        argument: Function,
    },
    Conjugate {
        delta: BigRational,
        ratio: Function,
    },
}

impl Term {
    pub(super) fn derivative(&self, tower: &DifferentialTower) -> Result<Function> {
        Ok(match self {
            Self::Rational { residue, argument } => tower
                .derive(argument)?
                .div(argument)?
                .mul(&Function::from_rational(residue.clone()))?,
            Self::Conjugate { delta, ratio } => {
                let delta = Function::from_rational(delta.clone());
                tower
                    .derive(ratio)?
                    .mul(&scalar(2))?
                    .mul(&delta)?
                    .div(&ratio.pow(2)?.sub(&delta)?)?
            }
        })
    }

    pub(super) fn to_expr(&self) -> Result<Expr> {
        Ok(match self {
            Self::Rational { residue, argument } => Expr::mul([
                Expr::from(residue.clone()),
                Expr::log_abs(argument.to_expr()?),
            ]),
            Self::Conjugate { delta, ratio } => {
                let root = Expr::pow_rational(
                    Expr::from(delta.abs()),
                    BigRational::new(1.into(), 2.into()),
                )?;
                let u = ratio.to_expr()?;
                if delta.is_negative() {
                    let angle = Expr::arctan(Expr::mul([u, Expr::pow(root.clone(), -1)?]));
                    Expr::mul([Expr::from(-2), root, angle])
                } else {
                    let minus = Expr::add([u.clone(), Expr::mul([Expr::from(-1), root.clone()])]);
                    let plus = Expr::add([u, root.clone()]);
                    Expr::mul([
                        root,
                        Expr::log_abs(Expr::mul([minus, Expr::pow(plus, -1)?])),
                    ])
                }
            }
        })
    }
}

pub(super) fn logarithms(tower: &DifferentialTower, reduced: &Reduced) -> Result<Logarithms> {
    let numerator = &reduced.normal_numerator;
    let denominator = &reduced.normal_denominator;
    if numerator.is_zero() {
        return Ok(Logarithms::Terms(Vec::new()));
    }
    let residue_variable = tower.fresh_symbol("residue");
    let derivative = polynomial_derivative(tower, denominator)?;
    let residues = residue_polynomial(denominator, numerator, &derivative, &residue_variable)?;
    let coefficients: Option<Vec<_>> = (0..=residues.degree().expect("nonzero resultant"))
        .map(|degree| residues.coefficient(degree).as_rational())
        .collect();
    let Some(coefficients) = coefficients else {
        return Ok(Logarithms::Obstruction(
            NonElementaryReason::NonConstantResidues {
                generator: denominator.variable().clone(),
                residue_variable,
                polynomial: as_function(&residues)?,
            },
        ));
    };
    let mut terms = Vec::new();
    for (factor, _) in rational_factors(
        &UniPolynomial::from_coefficients(coefficients),
        &residue_variable,
    )? {
        symrs_core::check_cancelled()?;
        match factor.degree() {
            Some(1) => {
                let residue = -factor.coefficient(0);
                if !residue.is_zero() {
                    let shifted = numerator
                        .sub(&derivative.scale_by(&Function::from_rational(residue.clone()))?)?;
                    let argument = denominator.gcd(&shifted)?;
                    terms.push(Term::Rational {
                        residue,
                        argument: as_function(&argument)?,
                    });
                }
            }
            Some(2) => {
                let center = -factor.coefficient(1) / BigRational::from_integer(2.into());
                let delta = &center * &center - factor.coefficient(0);
                let shifted = numerator
                    .sub(&derivative.scale_by(&Function::from_rational(center.clone()))?)?;
                let norm = shifted.mul(&shifted)?.sub(
                    &derivative
                        .mul(&derivative)?
                        .scale_by(&Function::from_rational(delta.clone()))?,
                )?;
                let support = denominator.gcd(&norm)?;
                if !center.is_zero() {
                    terms.push(Term::Rational {
                        residue: center,
                        argument: as_function(&support)?,
                    });
                }
                let ratio = conjugate_ratio(&support, &shifted, &derivative)?;
                terms.push(Term::Conjugate { delta, ratio });
            }
            _ => return Err(RischUnsupported::AlgebraicResidues.into()),
        }
    }
    Ok(Logarithms::Terms(terms))
}

// On the paired poles, r = (N - center D′)/D′ satisfies r² = delta.
// Reconstruct A/B ≡ r mod support with both degrees ≤ deg(support)/2.
// Then A² - delta B² is a nonzero constant multiple of support, so
// sqrt(delta) log((A/B-sqrt(delta))/(A/B+sqrt(delta))) adds no other poles.
fn conjugate_ratio(support: &Poly, shifted: &Poly, derivative: &Poly) -> Result<Function> {
    let half = support.degree().expect("nonzero support") / 2;
    let mut previous = support.clone();
    let mut a = shifted
        .mul(&inverse_mod(derivative, support)?)?
        .div_rem(support)?
        .1;
    let mut previous_b = Poly::zero(support.variable().clone());
    let mut b = Poly::one(support.variable().clone());
    while a.degree().is_some_and(|degree| degree > half) {
        symrs_core::check_cancelled()?;
        let (quotient, next) = previous.div_rem(&a)?;
        (previous, a) = (a, next);
        let next_b = previous_b.sub(&quotient.mul(&b)?)?;
        (previous_b, b) = (b, next_b);
    }
    fraction(&a, &b)
}
