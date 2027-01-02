//! Non-recursive direct partial derivatives for special functions.
//! Shared by `math::analysis::calculus` and `math::special_function_registry`
//! without introducing a module dependency cycle.

use num_traits::{Signed, ToPrimitive};

use crate::{ExactConstant, Expr};

use super::bessel_hypergeometric::{self as hyper, HypergeometricError};

/// Non-recursive direct partial derivatives for registered special heads not
/// handled by the built-in elementary/special differentiation table.
pub(crate) fn direct_partial_derivative(
    head: &str,
    args: &[Expr],
    index: usize,
) -> Result<Option<Expr>, HypergeometricError> {
    let Some((x, params)) = args.split_last() else {
        return Ok(None);
    };
    if index != params.len() {
        return Ok(None);
    }
    let partial = match (head, params) {
        ("AiryAi", []) => Expr::apply("AiryAiPrime", [x.clone()]),
        ("AiryBi", []) => Expr::apply("AiryBiPrime", [x.clone()]),
        ("AiryAiPrime" | "AiryBiPrime", []) => Expr::mul([
            x.clone(),
            Expr::apply(head.trim_end_matches("Prime"), [x.clone()]),
        ]),
        ("EllipticK", []) => complete_elliptic_partial(head, x)?,
        ("Hypergeometric0F1", [_]) | ("Hypergeometric1F1", [_, _]) => {
            let (upper, lower) = match head {
                "Hypergeometric0F1" => params.split_at(0),
                "Hypergeometric1F1" => params.split_at(1),
                _ => unreachable!(),
            };
            hyper::validate_hypergeometric(upper, lower, x)?;
            hyper::hypergeometric_pfq_derivative(upper, lower, x.clone())?
        }
        (
            "LegendreP" | "ChebyshevT" | "ChebyshevU" | "HermiteH" | "HermiteHe" | "LaguerreL"
            | "JacobiP" | "GegenbauerC",
            _,
        ) => return orthogonal_partial(head, params, x),
        _ => return Ok(None),
    };
    Ok(Some(partial))
}

pub(crate) fn complete_elliptic_partial(head: &str, x: &Expr) -> Result<Expr, HypergeometricError> {
    if x.is_zero() {
        return Ok(Expr::mul([
            Expr::rational(if head == "EllipticK" { 1 } else { -1 }, 8)?,
            Expr::exact_constant(ExactConstant::Pi),
        ]));
    }
    let mut e = Expr::apply("EllipticE", [x.clone()]);
    if head == "EllipticK" {
        let one_minus = Expr::add([Expr::integer(1), Expr::mul([Expr::integer(-1), x.clone()])]);
        e = Expr::mul([e, Expr::pow(one_minus, -1)?]);
    }
    let minus_k = Expr::mul([Expr::integer(-1), Expr::apply("EllipticK", [x.clone()])]);
    Ok(Expr::mul([
        Expr::add([e, minus_k]),
        Expr::rational(1, 2)?,
        Expr::pow(x.clone(), -1)?,
    ]))
}

fn orthogonal_partial(
    head: &str,
    params: &[Expr],
    x: &Expr,
) -> Result<Option<Expr>, HypergeometricError> {
    let n = &params[0];
    if !n
        .as_rational()
        .is_some_and(|n| n.is_integer() && !n.is_negative() && n.numer().to_usize().is_some())
    {
        return Ok(None);
    }
    if n.is_zero() {
        return Ok(Some(Expr::integer(0)));
    }
    let prev = Expr::add([n.clone(), Expr::integer(-1)]);
    let next = |a: &Expr| Expr::add([a.clone(), Expr::integer(1)]);
    let (scale, lower) = match head {
        "ChebyshevT" => (n.clone(), Expr::apply("ChebyshevU", [prev, x.clone()])),
        "ChebyshevU" => (
            Expr::integer(2),
            Expr::apply("GegenbauerC", [prev, Expr::integer(2), x.clone()]),
        ),
        "GegenbauerC" => (
            Expr::mul([Expr::integer(2), params[1].clone()]),
            Expr::apply(head, [prev, next(&params[1]), x.clone()]),
        ),
        "LaguerreL" => (
            Expr::integer(-1),
            Expr::apply(
                head,
                [
                    prev,
                    params.get(1).map_or_else(|| Expr::integer(1), next),
                    x.clone(),
                ],
            ),
        ),
        "HermiteH" | "HermiteHe" => {
            let scale = if head == "HermiteH" {
                Expr::mul([Expr::integer(2), n.clone()])
            } else {
                n.clone()
            };
            (scale, Expr::apply(head, [prev, x.clone()]))
        }
        _ => {
            let [a, b] = if head == "LegendreP" {
                [Expr::integer(1), Expr::integer(1)]
            } else {
                [next(&params[1]), next(&params[2])]
            };
            let sum = Expr::add(params.iter().cloned().chain([Expr::integer(1)]));
            (
                Expr::mul([sum, Expr::rational(1, 2)?]),
                Expr::apply("JacobiP", [prev, a, b, x.clone()]),
            )
        }
    };
    Ok(Some(Expr::mul([scale, lower])))
}
