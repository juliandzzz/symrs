//! Real logarithmic columns. Conjugate logarithms are kept together so their
//! derivatives, and thus the entire coefficient matrix, remain rational.

use num_rational::BigRational;
use num_traits::{One, Signed, Zero};
use symrs_core::check_cancelled;

use crate::math::RationalFunctionError;
use crate::{Expr, RationalFunction as Function};

use super::super::polynomial::rational_factors;
use super::{Poly, Result, Tower, scalar};

pub(super) fn logarithms(
    tower: &Tower<'_>,
    poles: &Poly,
    rational_sheet: bool,
) -> Result<Vec<(Expr, Function)>> {
    let mut columns = Vec::new();
    if let Some(unit) = pell_unit(tower)? {
        columns.push(unit);
    }
    // A branch prime cannot split. With no rational component there is
    // no residue column there, so avoid factoring the branch polynomial.
    let mut support = poles
        .exact_quotient(&poles.gcd(&poles.derivative()))
        .expect("GCD divides poles");
    if !rational_sheet {
        support = support
            .exact_quotient(&support.gcd(&tower.q))
            .expect("GCD divides support");
    }
    for (p, _) in rational_factors(&support, tower.x)? {
        check_cancelled()?;
        if rational_sheet {
            let factor = p.to_polynomial(tower.x).to_expr();
            let growth = p.derivative().to_rational_function(&p, tower.x)?;
            columns.push((Expr::log_abs(factor), growth));
            if p.degree() == Some(2) {
                let shift = p.coefficient(1) / num_bigint::BigInt::from(2);
                let c = &shift * &shift - p.coefficient(0);
                let u = Expr::from(tower.x) + Expr::from(shift);
                let primitive = real_pair(&u, &Expr::from(1), &c)?;
                columns.push((primitive, Poly::one().to_rational_function(&p, tower.x)?));
            }
        }
        if tower.degree() == 2 {
            split_units(tower, poles, &p, &mut columns)?;
        }
    }
    Ok(columns)
}

// At the two infinite places the polynomial part S of sqrt(q/lc(q)) is
// unique. If q - lc(q) S² is a nonzero constant we have a Pell unit.
fn pell_unit(tower: &Tower<'_>) -> Result<Option<(Expr, Function)>> {
    let q = &tower.q;
    let degree = q.degree().expect("nonzero radicand");
    if tower.degree() != 2 || !degree.is_multiple_of(2) {
        return Ok(None);
    }
    let a = q.coefficient(degree);
    let m = degree / 2;
    let mut s = Poly::monomial(m, BigRational::one());
    let mut remainder = q
        .scale(&a.recip())
        .sub(&Poly::monomial(degree, BigRational::one()));
    while let Some(d) = remainder.degree().filter(|&d| d >= m) {
        check_cancelled()?;
        let delta = Poly::monomial(
            d - m,
            remainder.coefficient(d) / num_bigint::BigInt::from(2),
        );
        let next = s.add(&delta);
        let correction = delta
            .try_mul(&s.add(&next))
            .map_err(RationalFunctionError::from)?;
        remainder = remainder.sub(&correction);
        s = next;
    }
    if remainder.degree() != Some(0) {
        return Ok(None);
    }
    let y = tower.field.simple_root()?.expect("quadratic extension");
    let scale = sqrt_abs(&a)?;
    let u = &scale * s.to_polynomial(tower.x).to_expr();
    let primitive = if a.is_positive() {
        Expr::log_abs(u + &y.expression)
    } else {
        Expr::arctan(u.div(&y.expression)?)
    };
    let inverse = Function::variable(y.symbol.clone()).div(&y.radicand)?;
    let ds = Function::from_polynomial(s.derivative().to_polynomial(tower.x));
    Ok(Some((primitive.div(&scale)?, ds.mul(&inverse)?)))
}

// Search split sheets q = c u² mod p. Consecutive Hensel lifts realize
// higher-order contact; keep only norms supported on the allowed places.
fn split_units(
    tower: &Tower<'_>,
    poles: &Poly,
    p: &Poly,
    columns: &mut Vec<(Expr, Function)>,
) -> Result<()> {
    let q = &tower.q;
    let residue = q.clone().try_residue(p)?.expect("nonzero prime");
    let Some(leading) = residue.leading_coefficient() else {
        return Ok(());
    };
    let root = tower.field.simple_root()?.expect("quadratic extension");
    let y = Function::variable(root.symbol.clone());
    let mut candidates = Vec::new();
    let degree = q.degree().expect("nonconstant radicand") / 2;
    for k in 0..=degree {
        check_cancelled()?;
        let class = Poly::monomial(2 * k, BigRational::one())
            .try_residue(p)?
            .expect("nonzero prime");
        if class.degree() != residue.degree() {
            continue;
        }
        let c = leading / class.leading_coefficient().expect("nonzero class");
        if class.scale(&c) == residue {
            candidates.push((Poly::monomial(k, BigRational::one()), c));
        }
    }
    if residue.degree() == Some(0) {
        let c = residue.coefficient(0);
        let mut u = Poly::one();
        let mut modulus = p.clone();
        while modulus.degree() <= Some(degree) {
            check_cancelled()?;
            let error = q.sub(&product(&u, &u)?.scale(&c));
            let quotient = error
                .exact_quotient(&modulus)
                .expect("lifted root modulo p^k");
            let class = quotient.try_residue(p)?.expect("nonzero prime");
            if !class.is_zero() {
                let delta = class.scale(&(&c + &c).recip());
                u = u.add(&product(&modulus, &delta)?);
                if u.degree() > Some(degree) {
                    break;
                }
                candidates.push((u.clone(), c.clone()));
            }
            modulus = product(&modulus, p)?;
        }
    } else if p.degree() == Some(2) {
        // In Q[x]/(x²+bx+d), solve r1 x+r0=c(x+k)² by eliminating c.
        let r = residue.coefficient(0) / leading;
        let discriminant = &r * &r - &r * p.coefficient(1) + p.coefficient(0);
        if !discriminant.is_negative()
            && let Some(s) = sqrt_abs(&discriminant)?.as_rational()
        {
            for k in [&r + s, &r - s] {
                let slope = &k + &k - p.coefficient(1);
                if !slope.is_zero() {
                    candidates.push((
                        Poly::from_coefficients([k, BigRational::one()]),
                        leading / slope,
                    ));
                }
            }
        } else if q.degree() == Some(2)
            && p.coefficient(1).pow(2) < p.coefficient(0) * num_bigint::BigInt::from(4)
        {
            conjugate_columns(tower, p, &residue, &r, &discriminant, columns)?;
        }
    }
    let allowed = product(poles, q)?;
    for (u, c) in candidates {
        check_cancelled()?;
        let norm = q.sub(&product(&u, &u)?.scale(&c));
        if norm.is_zero() {
            continue;
        }
        let support = norm
            .exact_quotient(&norm.gcd(&norm.derivative()))
            .expect("GCD divides norm");
        if allowed.exact_quotient(&support).is_none() {
            continue;
        }
        let primitive = real_pair(&root.expression, &u.to_polynomial(tower.x).to_expr(), &c)?;
        // D(y/u)/((y/u)^2-c) = (u q' - 2 u' q)/(2 y (q - c u^2)).
        let first = product(&u, &q.derivative())?;
        let second = product(&u.derivative(), q)?;
        let image = first
            .sub(&second.add(&second))
            .to_rational_function(&norm, tower.x)?;
        let derivative = image.mul(&y)?.div(&root.radicand)?.div(&scalar(2))?;
        columns.push((primitive, derivative));
    }
    Ok(())
}

fn product(a: &Poly, b: &Poly) -> Result<Poly> {
    Ok(a.try_mul(b).map_err(RationalFunctionError::from)?)
}

// For a conic and a definite quadratic prime p, the two real sheet slopes
// lie in Q(sqrt(discriminant)). Taking the trace and divided difference of
// 2(a-c) Phi(y/(x+k)) keeps both matrix columns in Q(x,y).
fn conjugate_columns(
    tower: &Tower<'_>,
    p: &Poly,
    residue: &Poly,
    r: &BigRational,
    discriminant: &BigRational,
    columns: &mut Vec<(Expr, Function)>,
) -> Result<()> {
    let q = &tower.q;
    let root = tower.field.simple_root()?.expect("quadratic extension");
    let a = q.coefficient(2);
    let coefficient = residue.coefficient(1);
    let s = sqrt_abs(discriminant)?;
    let conjugate = |positive: bool| -> Result<Expr> {
        let k = Expr::from(r.clone()) + if positive { s.clone() } else { -&s };
        let c = Expr::from(coefficient.clone()).div(&(2 * &k - Expr::from(p.coefficient(1))))?;
        let u = Expr::from(tower.x) + k;
        let has_real_split = positive == coefficient.is_positive();
        let abs = if has_real_split { c.clone() } else { -&c };
        let scale = Expr::pow_rational(abs, BigRational::new(1.into(), 2.into()))?;
        let pair = pair_with_scale(&root.expression, &u, &scale, has_real_split)?;
        Ok(2 * (Expr::from(a.clone()) - c) * pair)
    };
    let plus = conjugate(true)?;
    let minus = conjugate(false)?;
    let inverse = Function::variable(root.symbol.clone()).div(&root.radicand)?;
    let image = |n: Poly| n.to_rational_function(p, tower.x)?.mul(&inverse);
    let shift = Poly::from_coefficients([
        q.coefficient(0) * num_bigint::BigInt::from(2),
        q.coefficient(1),
    ]);
    columns.push(((&plus - &minus).div(&(2 * s))?, image(q.derivative())?));
    columns.push((
        (plus + minus).div(&Expr::from(2))?,
        image(q.derivative().scale(r).sub(&shift))?,
    ));
    Ok(())
}

/// Integral of d(a/b)/((a/b)^2 - c), without introducing a pole at b=0.
fn real_pair(a: &Expr, b: &Expr, c: &BigRational) -> Result<Expr> {
    let s = sqrt_abs(c)?;
    pair_with_scale(a, b, &s, c.is_positive())
}

fn pair_with_scale(a: &Expr, b: &Expr, s: &Expr, positive: bool) -> Result<Expr> {
    let sb = s * b;
    if positive {
        Ok(Expr::log_abs((a - &sb).div(&(a + sb))?).div(&(2 * s))?)
    } else {
        let angle = if b == &Expr::from(1) {
            Expr::arctan(a.div(&sb)?)
        } else {
            -Expr::arctan(sb.div(a)?)
        };
        Ok(angle.div(s)?)
    }
}

fn sqrt_abs(value: &BigRational) -> Result<Expr> {
    Ok(Expr::pow_rational(
        Expr::from(value.abs()),
        BigRational::new(1.into(), 2.into()),
    )?)
}
