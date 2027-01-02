//! Built-in heads and their symbolic and certified numerical capabilities.

use std::collections::HashMap;
use std::ops::RangeInclusive;

use num_rational::BigRational as Q;
use num_traits::Signed;
use symrs_algebra::ball::{BallSpecial, ComplexBall};

use crate::math::domain_predicates::REAL_POSITIVE_DOMAIN_PREDICATE;
use crate::math::special::{
    bessel_hypergeometric as hyper, derivatives, elliptic, erf, gamma, integrals, log_integral,
    polygamma, polylog, zeta,
};
use crate::math::{DifferentiationError, differentiate};
use crate::{DomainCondition, ExactConstant, Expr, Symbol, check_cancelled, substitute};

use super::{
    CustomFunctionSpec, FunctionError, OreOperator, Result, annihilator, hypergeometric_parameters,
};

pub(super) fn specs() -> impl Iterator<Item = impl CustomFunctionSpec> {
    [
        (
            1..=1,
            &[
                "AiryAi",
                "AiryBi",
                "AiryAiPrime",
                "AiryBiPrime",
                "erf",
                "Erfc",
                "Erfi",
                "digamma",
                "trigamma",
                "LogGamma",
                "EllipticK",
                "ExpIntegralEi",
                "SinIntegral",
                "CosIntegral",
                "SinhIntegral",
                "CoshIntegral",
                "FresnelS",
                "FresnelC",
                "LogIntegral",
                "ProductLog",
            ][..],
        ),
        (1..=2, &["gamma", "EllipticE", "Zeta"]),
        (
            2..=2,
            &[
                "BesselJ",
                "BesselY",
                "BesselI",
                "BesselK",
                "PolyGamma",
                "PolyLog",
                "EllipticF",
                "ExpIntegralE",
                "Hypergeometric0F1",
                "LegendreP",
                "ChebyshevT",
                "ChebyshevU",
                "HermiteH",
                "HermiteHe",
            ],
        ),
        (2..=3, &["LaguerreL"]),
        (3..=3, &["EllipticPi", "GegenbauerC", "Hypergeometric1F1"]),
        (4..=4, &["JacobiP", "Hypergeometric2F1"]),
        (6..=6, &["AppellF1"]),
        (3..=usize::MAX, &["HypergeometricPFQ"]),
    ]
    .into_iter()
    .flat_map(|(arity, heads)| {
        heads.iter().map(move |&head| Builtin {
            head,
            arity: arity.clone(),
        })
    })
}

struct Builtin {
    head: &'static str,
    arity: RangeInclusive<usize>,
}

impl CustomFunctionSpec for Builtin {
    fn head(&self) -> &str {
        self.head
    }

    fn arity(&self) -> RangeInclusive<usize> {
        self.arity.clone()
    }

    fn annihilator(&self, args: &[Expr]) -> Result<Option<OreOperator>> {
        annihilator::for_head(self.head, args)
    }

    fn branch_guards(&self, args: &[Expr]) -> Result<Vec<DomainCondition>> {
        if let Some((upper, lower, x)) = hypergeometric_parameters(self.head, args)? {
            return Ok(hyper::hypergeometric_domain(
                lower,
                x,
                upper.len() > lower.len(),
            ));
        }
        let mut guards = Vec::new();
        let (x, params) = args.split_last().expect("nonempty built-in signature");
        let source = match (self.head, params) {
            ("erf", []) => erf::erf(x.clone()),
            ("gamma" | "digamma" | "trigamma", []) => {
                if let Some(value) = x.as_rational() {
                    if value.is_integer() && !value.is_positive() {
                        return Err(FunctionError::InvalidArgument("gamma pole"));
                    }
                } else {
                    guards.push(DomainCondition::predicate(
                        gamma::REAL_GAMMA_DOMAIN_PREDICATE,
                        [x.clone()],
                    ));
                }
                return Ok(guards);
            }
            ("PolyGamma", [n]) => {
                if n.as_rational()
                    .is_some_and(|n| !n.is_integer() || n.is_negative())
                    || x.as_rational().is_some_and(|x| !x.is_positive())
                {
                    return Err(FunctionError::InvalidArgument(
                        "PolyGamma requires a nonnegative integer order and positive argument",
                    ));
                }
                if n.as_rational().is_none() || x.as_rational().is_none() {
                    guards.push(DomainCondition::predicate(
                        polygamma::REAL_POLYGAMMA_DOMAIN_PREDICATE,
                        args.iter().cloned(),
                    ));
                }
                return Ok(guards);
            }
            ("PolyLog", [n])
                if n.as_rational()
                    .is_some_and(|n| n.is_integer() && !n.is_positive()) =>
            {
                polylog::polylog(0, x.clone())?
            }
            ("PolyLog", [n]) => polylog::polylog_with_order(n.clone(), x.clone())?,
            ("BesselJ" | "BesselI", [n]) if n.as_rational().is_some_and(Q::is_integer) => {
                return Ok(guards);
            }
            (
                "BesselJ" | "BesselI" | "BesselY" | "BesselK" | "LogGamma" | "ExpIntegralE"
                | "CosIntegral" | "CoshIntegral" | "gamma",
                _,
            ) => return positive(x),
            ("EllipticK" | "EllipticE", []) => return positive(&one_minus(x)),
            ("EllipticF", _) => elliptic::elliptic_f(args)?,
            ("EllipticE", _) => elliptic::elliptic_e(args)?,
            ("EllipticPi", _) => elliptic::elliptic_pi(args)?,
            ("AppellF1", _) => elliptic::appell_f1(args)?,
            ("ExpIntegralEi", []) => integrals::exp_integral_ei(x.clone()),
            ("Zeta", [s]) => zeta::hurwitz_zeta(s.clone(), x.clone()),
            ("Zeta", []) => return Ok(vec![DomainCondition::NonZero(one_minus(x))]),
            ("LogIntegral", []) => {
                return Ok(vec![DomainCondition::predicate(
                    log_integral::REAL_LOG_INTEGRAL_DOMAIN_PREDICATE,
                    [x.clone()],
                )]);
            }
            ("ProductLog", []) => {
                return Ok(vec![DomainCondition::predicate(
                    integrals::REAL_PRODUCT_LOG_DOMAIN_PREDICATE,
                    [x.clone()],
                )]);
            }
            _ => return Ok(guards),
        };
        Ok(source.domain_conditions().to_vec())
    }

    fn partial_derivative(&self, args: &[Expr], index: usize) -> Result<Option<Expr>> {
        let (x, params) = args.split_last().expect("nonempty built-in signature");
        let partial = match (self.head, params, index) {
            ("EllipticF", [_], _) => {
                return elliptic_partial(elliptic::elliptic_f_derivative(args, index));
            }
            ("EllipticE", [_], _) => {
                return elliptic_partial(elliptic::elliptic_e_derivative(args, index));
            }
            ("EllipticPi", _, _) => {
                return elliptic_partial(elliptic::elliptic_pi_derivative(args, index));
            }
            ("AppellF1", _, 4) => elliptic::appell_f1_x_derivative(args)?,
            ("AppellF1", _, 5) => elliptic::appell_f1_y_derivative(args)?,
            _ if index != params.len() => return Ok(None),
            _ => {
                if let Some(direct) =
                    derivatives::direct_partial_derivative(self.head, args, index)?
                {
                    return Ok(Some(direct));
                }
                match (self.head, params) {
                    ("EllipticE", []) => derivatives::complete_elliptic_partial(self.head, x)?,
                    ("Hypergeometric2F1", _) => elliptic::hypergeometric_2f1_x_derivative(args)?,
                    ("HypergeometricPFQ", _) => {
                        let (upper, lower, _) = hypergeometric_parameters(self.head, args)?
                            .expect("hypergeometric signature");
                        hyper::hypergeometric_pfq_derivative(upper, lower, x.clone())?
                    }
                    ("Zeta", []) => return Ok(None),
                    ("SinIntegral" | "SinhIntegral" | "PolyLog", _) if x.is_zero() => {
                        Expr::integer(1)
                    }
                    _ => return calculus_partial(self.head, params, x),
                }
            }
        };
        Ok(Some(partial))
    }

    fn evaluate(&self, args: &[ComplexBall]) -> Result<Option<ComplexBall>> {
        Ok(BallSpecial::resolve(self.head, args.len())
            .map(|head| head.evaluate(args))
            .transpose()?)
    }

    fn leading_term(&self, args: &[Expr]) -> Result<Option<Expr>> {
        let (x, params) = args.split_last().expect("nonempty built-in signature");
        let Some(variable) = x.as_symbol() else {
            return Ok(None);
        };
        for p in params {
            check_cancelled()?;
            if p.contains_symbol(variable) {
                return Ok(None);
            }
        }
        let term = match (self.head, params) {
            ("erf" | "Erfi", []) => Expr::mul([
                Expr::integer(2),
                x.clone(),
                Expr::pow_rational(
                    Expr::exact_constant(ExactConstant::Pi),
                    Q::new((-1).into(), 2.into()),
                )?,
            ]),
            (
                "Erfc" | "Hypergeometric0F1" | "Hypergeometric1F1" | "Hypergeometric2F1"
                | "HypergeometricPFQ",
                _,
            ) => Expr::integer(1),
            ("gamma", []) => Expr::pow(x.clone(), -1)?,
            ("digamma", []) => Expr::mul([Expr::integer(-1), Expr::pow(x.clone(), -1)?]),
            ("trigamma", []) => Expr::pow(x.clone(), -2)?,
            ("ExpIntegralEi" | "CosIntegral" | "CoshIntegral", []) => {
                Expr::apply("log", [x.clone()])
            }
            ("LogGamma", []) => Expr::mul([Expr::integer(-1), Expr::apply("log", [x.clone()])]),
            ("SinIntegral" | "SinhIntegral" | "PolyLog" | "ProductLog" | "FresnelC", _) => {
                x.clone()
            }
            ("EllipticK" | "EllipticE", []) => elliptic::half_pi(),
            ("BesselJ" | "BesselI", [n]) if n.is_zero() => Expr::integer(1),
            ("AiryAi" | "AiryBi", []) => Expr::apply(self.head, [Expr::integer(0)]),
            _ => return Ok(None),
        };
        Ok(Some(term))
    }
}

fn positive(x: &Expr) -> Result<Vec<DomainCondition>> {
    match x.as_rational() {
        Some(value) if !value.is_positive() => Err(FunctionError::InvalidArgument(
            "expected a positive real argument",
        )),
        Some(_) => Ok(Vec::new()),
        None => Ok(vec![DomainCondition::predicate(
            REAL_POSITIVE_DOMAIN_PREDICATE,
            [x.clone()],
        )]),
    }
}

fn one_minus(x: &Expr) -> Expr {
    Expr::add([Expr::integer(1), Expr::mul([Expr::integer(-1), x.clone()])])
}

fn elliptic_partial(
    value: std::result::Result<Expr, elliptic::SpecialEllipticError>,
) -> Result<Option<Expr>> {
    match value {
        Err(elliptic::SpecialEllipticError::Unsupported { .. }) => Ok(None),
        other => Ok(Some(other?)),
    }
}

/// Use the calculus rules directly on a free coordinate. A fresh coordinate
/// is only needed for a composite argument or a symbol shared with a parameter.
fn calculus_partial(head: &str, params: &[Expr], x: &Expr) -> Result<Option<Expr>> {
    let direct = x
        .as_symbol()
        .filter(|v| !params.iter().any(|a| a.contains_symbol(v)));
    let mut variable = direct.cloned().unwrap_or_else(|| Symbol::new("_partial"));
    if direct.is_none() {
        while params.iter().any(|a| a.contains_symbol(&variable)) {
            check_cancelled()?;
            variable = Symbol::new(format!("{}_", variable.name()));
        }
    }
    let coordinate = Expr::symbol(variable.name());
    let call = Expr::apply(head, params.iter().cloned().chain([coordinate.clone()]));
    let partial = match differentiate(&call, &variable) {
        Ok(value) => value,
        Err(DifferentiationError::UnsupportedFunction { .. }) => {
            check_cancelled()?;
            return Ok(None);
        }
        Err(error) => return Err(error.into()),
    };
    if direct.is_some() {
        return Ok(Some(partial));
    }
    Ok(Some(substitute(
        &partial,
        &HashMap::from([(coordinate, x.clone())]),
    )?))
}
