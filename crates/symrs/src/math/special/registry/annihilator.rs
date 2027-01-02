//! Exact scalar equations, in the coordinate of the final argument.

use num_bigint::BigInt;
use num_rational::BigRational as Q;
use num_traits::{One, Signed, ToPrimitive, Zero};

use crate::math::multivariate_ore::{self, OreAction, OreAlgebra, OreLimits, TermOrder};
use crate::math::special::{elliptic, polylog};
use crate::math::{DifferentialOreOperator as Differential, RationalFunction};
use crate::{Expr, ExprView, Symbol, check_cancelled};

use super::{FunctionError, OreOperator, Result, hypergeometric_parameters};

pub(super) fn for_head(head: &str, args: &[Expr]) -> Result<Option<OreOperator>> {
    let Some((x, parameters)) = args.split_last() else {
        return Ok(None);
    };
    if matches!(head, "EllipticF" | "EllipticE")
        && let [amplitude] = parameters
    {
        if amplitude != &elliptic::half_pi() {
            return Ok(None);
        }
        let first = head == "EllipticF";
        // complete_elliptic_k(m) is stored as EllipticF(pi/2, sqrt(m)).
        let equation = match x.view() {
            ExprView::RationalPow { base, exponent }
                if base.as_symbol().is_some() && *exponent == half() =>
            {
                complete_elliptic(first)?
            }
            ExprView::Symbol(_) => integer_terms([
                (1, 2, 1),
                (3, 2, -1),
                (0, 1, 1),
                (2, 1, if first { -3 } else { -1 }),
                (1, 0, if first { -1 } else { 1 }),
            ])?,
            _ => return Ok(None),
        };
        return Ok(Some(OreOperator::Differential(equation)));
    }
    // A nonlinear argument is not the independent variable of this operator.
    let Some(variable) = x.as_symbol() else {
        return Ok(None);
    };
    match (head, parameters) {
        ("gamma", []) => return Ok(Some(shift(variable, None)?)),
        ("digamma" | "trigamma", []) => {
            return Ok(Some(shift(
                variable,
                Some(if head == "digamma" { 1 } else { 2 }),
            )?));
        }
        ("PolyGamma", [n]) => {
            let Some(order) = n
                .as_rational()
                .filter(|n| n.is_integer() && !n.is_negative())
            else {
                return Ok(None);
            };
            let power = order
                .numer()
                .to_u32()
                .and_then(|n| n.checked_add(1))
                .ok_or(FunctionError::SizeOverflow)?;
            return Ok(Some(shift(variable, Some(power))?));
        }
        _ => {}
    }
    let op = if let Some((upper, lower, _)) = hypergeometric_parameters(head, args)? {
        hypergeometric(upper, lower)?
    } else {
        let Some(params) = parameters
            .iter()
            .map(|x| x.as_rational().cloned())
            .collect::<Option<Vec<_>>>()
        else {
            return Ok(None);
        };
        differential(head, &params)?
    };
    Ok(op.map(OreOperator::Differential))
}

fn differential(head: &str, params: &[Q]) -> Result<Option<Differential>> {
    let op = match (head, params) {
        ("AiryAi" | "AiryBi", []) => integer_terms([(0, 2, 1), (1, 0, -1)])?,
        ("AiryAiPrime" | "AiryBiPrime", []) => integer_terms([(1, 2, 1), (0, 1, -1), (2, 0, -1)])?,
        ("erf" | "Erfc" | "Erfi", []) => {
            integer_terms([(0, 2, 1), (1, 1, if head == "Erfi" { -2 } else { 2 })])?
        }
        ("ExpIntegralEi", []) => integer_terms([(1, 2, 1), (0, 1, 1), (1, 1, -1)])?,
        ("ExpIntegralE", [n]) => Differential::from_terms([
            (1, 2, q(1)),
            (1, 1, q(1)),
            (0, 1, q(2) - n),
            (0, 0, q(1) - n),
        ])?,
        ("gamma", [a]) => Differential::from_terms([(1, 2, q(1)), (1, 1, q(1)), (0, 1, q(1) - a)])?,
        ("SinIntegral" | "CosIntegral" | "SinhIntegral" | "CoshIntegral", []) => {
            let sign = if matches!(head, "SinIntegral" | "CosIntegral") {
                1
            } else {
                -1
            };
            integer_terms([(1, 3, 1), (0, 2, 2), (1, 1, sign)])?
        }
        ("BesselJ" | "BesselY" | "BesselI" | "BesselK", [nu]) => {
            let sign = if matches!(head, "BesselJ" | "BesselY") {
                1
            } else {
                -1
            };
            Differential::from_terms([
                (2, 2, q(1)),
                (1, 1, q(1)),
                (2, 0, q(sign)),
                (0, 0, -(nu * nu)),
            ])?
        }
        ("EllipticK" | "EllipticE", []) => complete_elliptic(head == "EllipticK")?,
        ("PolyLog", [n]) if n.is_integer() => polylogarithm(n.numer())?,
        (_, [n, ..]) if n.is_integer() && !n.is_negative() => {
            return orthogonal(head, n, &params[1..]);
        }
        _ => return Ok(None),
    };
    Ok(Some(op))
}

fn orthogonal(head: &str, n: &Q, parameters: &[Q]) -> Result<Option<Differential>> {
    let (a, b) = match (head, parameters) {
        ("HermiteH" | "HermiteHe", []) => {
            let scale = q(if head == "HermiteH" { 2 } else { 1 });
            return Ok(Some(Differential::from_terms([
                (0, 2, q(1)),
                (1, 1, -&scale),
                (0, 0, n * scale),
            ])?));
        }
        ("LaguerreL", [] | [_]) => {
            let alpha = parameters.first().cloned().unwrap_or_default();
            return Ok(Some(Differential::from_terms([
                (1, 2, q(1)),
                (1, 1, q(-1)),
                (0, 1, alpha + q(1)),
                (0, 0, n.clone()),
            ])?));
        }
        ("LegendreP", []) => (q(0), q(0)),
        ("ChebyshevT", []) => (-half(), -half()),
        ("ChebyshevU", []) => (half(), half()),
        ("GegenbauerC", [lambda]) => (lambda - half(), lambda - half()),
        ("JacobiP", [a, b]) => (a.clone(), b.clone()),
        _ => return Ok(None),
    };
    let sum = &a + &b;
    Ok(Some(Differential::from_terms([
        (0, 2, q(1)),
        (2, 2, q(-1)),
        (0, 1, b - a),
        (1, 1, -&sum - q(2)),
        (0, 0, n * (n + sum + q(1))),
    ])?))
}

fn complete_elliptic(first: bool) -> Result<Differential> {
    gauss(&if first { half() } else { -half() }, &half(), &Q::one())
}

fn gauss(a: &Q, b: &Q, c: &Q) -> Result<Differential> {
    Ok(Differential::from_terms([
        (1, 2, q(1)),
        (2, 2, q(-1)),
        (0, 1, c.clone()),
        (1, 1, -(a + b + q(1))),
        (0, 0, -(a * b)),
    ])?)
}

fn hypergeometric(upper: &[Expr], lower: &[Expr]) -> Result<Option<Differential>> {
    for parameter in upper.iter().chain(lower) {
        check_cancelled()?;
        if parameter.as_rational().is_none() {
            return Ok(None);
        }
    }
    fn rational(p: &Expr) -> &Q {
        p.as_rational().expect("rational parameters")
    }
    if let ([a, b], [c]) = (upper, lower) {
        return Ok(Some(gauss(rational(a), rational(b), rational(c))?));
    }
    // [theta prod(theta+b-1) - x prod(theta+a)] / x.
    let left = std::iter::once(Q::zero()).chain(lower.iter().map(|b| rational(b) - q(1)));
    let right = upper.iter().map(|a| rational(a).clone());
    Ok(Some(euler_equation(left, right, 1)?))
}

fn polylogarithm(order: &BigInt) -> Result<Differential> {
    let n = order
        .magnitude()
        .to_usize()
        .ok_or(FunctionError::SizeOverflow)?;
    // Both signs require a dense coefficient row before sparse normalization.
    std::alloc::Layout::array::<Q>(n.checked_add(2).ok_or(FunctionError::SizeOverflow)?)
        .map_err(|_| FunctionError::SizeOverflow)?;
    if order.is_positive() {
        // theta^n Li_n = x/(1-x); after normalization the common content is x².
        let powers = std::iter::repeat_n(Q::zero(), n);
        return euler_equation(powers.clone().chain([q(-1)]), powers.chain([q(0)]), 2);
    }
    // y = P/(1-x)^(n+1): (1-x)P y' - ((1-x)P' + (n+1)P) y = 0.
    let row = polylog::negative_order_coefficients(n)?;
    let terms = row.into_iter().enumerate().flat_map(|(j, c)| {
        [
            (j + 1, 1, Q::from_integer(c.clone())),
            (j + 2, 1, Q::from_integer(-&c)),
            (j, 0, Q::from_integer(-(&c * (j + 1)))),
            (j + 1, 0, Q::from_integer(-(c * (n - j)))),
        ]
    });
    Ok(Differential::from_terms(terms)?)
}

/// Normal order `(A(theta) - x B(theta)) / x^content` without Weyl products.
fn euler_equation(
    left: impl Iterator<Item = Q>,
    right: impl Iterator<Item = Q>,
    content: usize,
) -> Result<Differential> {
    let a = euler_product(left)?;
    let b = euler_product(right)?;
    let lhs = a
        .into_iter()
        .enumerate()
        .skip(content)
        .map(|(k, c)| (k - content, k, c));
    let rhs = b
        .into_iter()
        .enumerate()
        .skip(content - 1)
        .map(|(k, c)| (k + 1 - content, k, -c));
    Ok(Differential::from_terms(lhs.chain(rhs))?)
}

/// (theta + a) x^k D^k = x^(k+1) D^(k+1) + (k+a) x^k D^k.
/// One integer row with a shared denominator avoids quadratic rational reductions.
fn euler_product(factors: impl Iterator<Item = Q>) -> Result<Vec<Q>> {
    let mut row = vec![BigInt::one()];
    let mut denominator = BigInt::one();
    row.try_reserve(factors.size_hint().0)
        .map_err(|_| FunctionError::SizeOverflow)?;
    for a in factors {
        check_cancelled()?;
        let (p, d) = a.into_raw();
        denominator *= &d;
        row.push(BigInt::zero());
        for k in (1..row.len()).rev() {
            check_cancelled()?;
            row[k] = &row[k - 1] * &d + &row[k] * (&p + &d * k);
        }
        row[0] *= p;
    }
    row.into_iter()
        .map(|c| {
            check_cancelled()?;
            Ok(Q::new(c, denominator.clone()))
        })
        .collect()
}

/// Gamma: S - x. For psi^(m), x^(m+1)(S-1)psi^(m) is constant.
fn shift(variable: &Symbol, power: Option<u32>) -> multivariate_ore::Result<OreOperator> {
    let algebra = OreAlgebra::new(
        vec![variable.clone()],
        vec![OreAction::Shift(variable.clone())],
        TermOrder::Top,
    )?;
    let x = RationalFunction::variable(variable.clone());
    let s = algebra.generator(0)?;
    let operator = if let Some(power) = power {
        let delta = s.sub(&algebra.scalar(RationalFunction::one())?)?;
        let weighted = delta.scale(x.pow(power)?)?;
        algebra.multiply(&delta, &weighted, OreLimits::unbounded())?
    } else {
        s.sub(&algebra.scalar(x)?)?
    };
    Ok(OreOperator::Shift { algebra, operator })
}

fn integer_terms<const N: usize>(terms: [(usize, usize, i64); N]) -> Result<Differential> {
    Ok(Differential::from_terms(
        terms.map(|(i, j, c)| (i, j, q(c))),
    )?)
}

fn half() -> Q {
    Q::new(1.into(), 2.into())
}
fn q(n: i64) -> Q {
    Q::from_integer(n.into())
}
