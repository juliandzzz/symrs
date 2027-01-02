use symrs_core::expr::ExactConstant;

use super::{GreenError, difference, neg, quotient};
use crate::math::{REAL_POSITIVE_DOMAIN_PREDICATE, bessel_j, bessel_y, gamma};
use crate::{DomainCondition, Expr, cos, ln, pi, sin};

fn sphere_area(dimension: u32) -> Result<Expr, GreenError> {
    let n = dimension / 2;
    let (constant, factorial) = if dimension.is_multiple_of(2) {
        (Expr::integer(2), gamma(&Expr::integer(n))?)
    } else {
        // Γ(n + 1/2) = √π (2n)!/(4^n n!); cancel the √π in the sphere area.
        let denominator = gamma(&Expr::integer(dimension))?;
        let numerator = Expr::mul([
            Expr::pow(Expr::integer(4), n)?,
            Expr::integer(2),
            gamma(&Expr::integer(n + 1))?,
        ]);
        (numerator, denominator)
    };
    quotient(Expr::mul([constant, Expr::pow(pi(), n)?]), factorial)
}

pub(super) fn laplace(dimension: u32, radius: Expr) -> Result<Expr, GreenError> {
    let d = i64::from(dimension);
    if d == 2 {
        return quotient(neg(real_log(radius)), Expr::mul([Expr::integer(2), pi()]));
    }
    quotient(
        Expr::pow(radius, 2 - d)?,
        Expr::mul([Expr::integer(d - 2), sphere_area(dimension)?]),
    )
}

pub(super) fn biharmonic(dimension: u32, radius: Expr) -> Result<Expr, GreenError> {
    let d = i64::from(dimension);
    match d {
        1 => quotient(Expr::pow(radius, 3)?, Expr::integer(12)),
        2 => quotient(
            Expr::mul([Expr::pow(radius.clone(), 2)?, real_log(radius)]),
            Expr::mul([Expr::integer(8), pi()]),
        ),
        4 => quotient(
            neg(real_log(radius)),
            Expr::mul([Expr::integer(8), Expr::pow(pi(), 2)?]),
        ),
        _ => quotient(
            Expr::pow(radius, 4 - d)?,
            Expr::mul([
                Expr::integer(2),
                Expr::integer(4 - d),
                Expr::integer(2 - d),
                sphere_area(dimension)?,
            ]),
        ),
    }
}

fn real_log(radius: Expr) -> Expr {
    ln(&radius).with_domain_condition(DomainCondition::predicate(
        REAL_POSITIVE_DOMAIN_PREDICATE,
        [radius],
    ))
}

pub(super) fn helmholtz(dimension: u32, radius: Expr, k: &Expr) -> Result<Expr, GreenError> {
    let z = Expr::mul([k.clone(), radius.clone()]);
    let i = Expr::exact_constant(ExactConstant::ImaginaryUnit);
    match dimension {
        1 => quotient(
            difference(Expr::mul([i, cos(&z)]), sin(&z)),
            Expr::mul([Expr::integer(2), k.clone()]),
        ),
        2 => quotient(
            difference(Expr::mul([i, bessel_j(0, z.clone())?]), bessel_y(0, z)?),
            Expr::integer(4),
        ),
        3 => quotient(
            Expr::add([cos(&z), Expr::mul([i, sin(&z)])]),
            Expr::mul([Expr::integer(4), pi(), radius]),
        ),
        _ => unreachable!("checked Helmholtz dimension"),
    }
}
