//! One dispatch table for expression, registry and point evaluation.

use num_rational::BigRational;
use num_traits::ToPrimitive;
use symrs_core::{ExactConstant, Expr, ExprView};

use super::{ComplexBall, Error, RealBallSpecialFunctions, Result};

/// Special-function heads with a certified rectangular enclosure kernel.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum BallSpecial {
    Gamma,
    LogGamma,
    Zeta,
    EllipticK,
    EllipticE,
    EllipticCompleteKModulus,
    EllipticCompleteEModulus,
    BesselJ,
    PolyLog,
    Dilog,
    ProductLog,
    Erf,
    Erfc,
    Erfi,
    Hypergeometric0F1,
    Hypergeometric1F1,
    Hypergeometric2F1,
    HypergeometricPFQ,
}

impl BallSpecial {
    /// Recognizes only supported signatures (e.g. Riemann, not Hurwitz, zeta).
    pub fn resolve(name: &str, arity: usize) -> Option<Self> {
        Some(match (name, arity) {
            ("Gamma" | "gamma", 1) => Self::Gamma,
            ("LogGamma" | "ln_gamma" | "loggamma" | "log_gamma", 1) => Self::LogGamma,
            ("Zeta" | "zeta", 1) => Self::Zeta,
            ("EllipticK" | "elliptic_k", 1) => Self::EllipticK,
            ("EllipticE" | "elliptic_e", 1) => Self::EllipticE,
            ("EllipticCompleteKModulus", 1) => Self::EllipticCompleteKModulus,
            ("EllipticCompleteEModulus", 1) => Self::EllipticCompleteEModulus,
            ("BesselJ" | "besselj" | "bessel_j", 2) => Self::BesselJ,
            ("PolyLog" | "polylog" | "Li", 2) => Self::PolyLog,
            ("Li2", 1) => Self::Dilog,
            (
                "ProductLog" | "productlog" | "product_log" | "LambertW" | "lambertw" | "lambert_w",
                1 | 2,
            ) => Self::ProductLog,
            ("erf" | "Erf", 1) => Self::Erf,
            ("erfc" | "Erfc", 1) => Self::Erfc,
            ("erfi" | "Erfi", 1) => Self::Erfi,
            ("Hypergeometric0F1", 2) => Self::Hypergeometric0F1,
            ("Hypergeometric1F1", 3) => Self::Hypergeometric1F1,
            ("Hypergeometric2F1", 4) => Self::Hypergeometric2F1,
            ("HypergeometricPFQ", 3..) => Self::HypergeometricPFQ,
            _ => return None,
        })
    }

    /// Resolves both direct heads and exact complete elliptic forms `EllipticF(Pi/2, k)` / `EllipticE(Pi/2, k)`.
    pub fn resolve_expr(name: &str, args: &[Expr]) -> Option<Self> {
        if let Some(head) = Self::resolve(name, args.len()) {
            return Some(head);
        }
        match (name, args) {
            ("EllipticF", [phi, _]) if is_half_pi(phi) => Some(Self::EllipticCompleteKModulus),
            ("EllipticE", [phi, _]) if is_half_pi(phi) => Some(Self::EllipticCompleteEModulus),
            _ => None,
        }
    }

    /// Evaluate on the kernels’ principal branches. PFQ uses `[p, q, upper..., lower..., z]`.
    pub fn evaluate(self, args: &[ComplexBall]) -> Result<ComplexBall> {
        symrs_core::check_cancelled()?;
        match (self, args) {
            (Self::Gamma, [z]) => z.gamma(),
            (Self::LogGamma, [z]) => z.ln_gamma(),
            (Self::Zeta, [z]) => z.zeta(),
            (Self::EllipticK, [z]) => z.elliptic_k(),
            (Self::EllipticE, [z]) => z.elliptic_e(),
            (Self::EllipticCompleteKModulus, [k]) => k.mul(k).elliptic_k(),
            (Self::EllipticCompleteEModulus, [k]) => k.mul(k).elliptic_e(),
            (Self::BesselJ, [nu, z]) => z.bessel_j(nu),
            (Self::PolyLog, [order, z]) => z.polylog_complex(order),
            (Self::Dilog, [z]) => z.polylog(2),
            (Self::ProductLog, [z]) => z.lambert_w(0),
            (Self::ProductLog, [branch, z]) => {
                let k = branch
                    .exact_integer()
                    .and_then(ToPrimitive::to_i64)
                    .ok_or(Error::Domain("ProductLog requires an exact integer branch"))?;
                z.lambert_w(k)
            }
            (Self::Erf, [z]) => z.erf(),
            (Self::Erfc, [z]) => z.erfc(),
            (Self::Erfi, [z]) => z.erfi(),
            (Self::Hypergeometric0F1, [_, z]) => z.hypergeometric_pfq(&[], &args[..1]),
            (Self::Hypergeometric1F1, [_, _, z]) => z.hypergeometric_pfq(&args[..1], &args[1..2]),
            (Self::Hypergeometric2F1, [_, _, _, z]) => {
                z.hypergeometric_pfq(&args[..2], &args[2..3])
            }
            (Self::HypergeometricPFQ, [p, q, parameters @ .., z]) => {
                let count = |n: &ComplexBall| n.exact_integer().and_then(ToPrimitive::to_usize);
                let invalid = Error::Domain("pFq requires exact counts p, q and p+q parameters");
                let (Some(p), Some(q)) = (count(p), count(q)) else {
                    return Err(invalid);
                };
                if p.checked_add(q) != Some(parameters.len()) {
                    return Err(invalid);
                }
                let (upper, lower) = parameters.split_at(p);
                z.hypergeometric_pfq(upper, lower)
            }
            _ => Err(Error::UnsupportedExpression(format!(
                "{self:?}/{}",
                args.len()
            ))),
        }
    }

    // Real intervals can include a branch endpoint that a rectangular continuation rejects.
    pub(super) fn evaluate_real(self, args: &[ComplexBall]) -> Result<ComplexBall> {
        let value = match (self, args) {
            (Self::ProductLog, [z]) => z.real().product_log(0)?,
            (Self::ProductLog, [k, z]) if k.is_zero() => z.real().product_log(0)?,
            (Self::ProductLog, [_, _]) => {
                return Err(Error::UnsupportedExpression(
                    "nonprincipal real ProductLog".into(),
                ));
            }
            (Self::BesselJ, [nu, z]) => z.real().bessel_j(nu.real())?,
            (Self::PolyLog, [order, z]) => {
                let n = order.exact_integer().ok_or(Error::Domain(
                    "polylogarithm requires an exact integer order",
                ))?;
                z.real()
                    .polylog(n.to_i32().ok_or(Error::Limit("polylogarithm order"))?)?
            }
            (Self::LogGamma, [z]) => z.real().ln_gamma()?,
            (Self::EllipticCompleteKModulus, [k]) => k.real().mul(k.real()).elliptic_k()?,
            (Self::EllipticCompleteEModulus, [k]) => k.real().mul(k.real()).elliptic_e()?,
            _ => return self.evaluate(args),
        };
        Ok(value.into())
    }
}

pub(super) fn is_half_pi(expr: &Expr) -> bool {
    let ExprView::Mul([a, b]) = expr.view() else {
        return false;
    };
    let half = BigRational::new(1.into(), 2.into());
    let is_pi = |node: &Expr| {
        matches!(
            node.view(),
            ExprView::Function { function, args: [] }
                if ExactConstant::from_name(function.name()) == Some(ExactConstant::Pi)
        )
    };
    (a.as_rational() == Some(&half) && is_pi(b)) || (b.as_rational() == Some(&half) && is_pi(a))
}
