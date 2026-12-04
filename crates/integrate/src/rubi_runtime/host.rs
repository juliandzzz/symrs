//! Adapter from source-named typed IR operations to the existing RUBI utilities.

mod arithmetic;
mod classification;
mod predicates;
mod reparametrize;
mod root;
mod transforms;

use symrs_core::{DomainCondition, Expr, ExprView, Symbol};

use crate::rubi_ir::ir::{BuiltinId, PredId, RubiHost};

use super::{RubiBuiltin, RubiPred, eval_builtin_guarded, eval_predicate};

pub(crate) use transforms::int_sum;

/// Pure utility host; recursive integration is owned by the integration engine.
pub(crate) struct RuntimeHost;

impl RubiHost for RuntimeHost {
    fn eval_builtin(&self, id: BuiltinId, args: &[Expr], var: &Symbol) -> Option<Expr> {
        if !operands_bounded(args) {
            return None;
        }
        let name = id.name();
        match name {
            "DerivativeDivides" => transforms::derivative_divides(args, var),
            "Root" => root::eval(args),
            "Head"
            | "InverseFunctionOfLinear"
            | "SubstForInverseFunction"
            | "FunctionOfExponential"
            | "FunctionOfExponentialFunction" => reparametrize::eval(name, args),
            _ => match builtin_id(name) {
                Some(id) => eval_builtin_guarded(id, args, var),
                None => arithmetic::eval(name, args).or_else(|| transforms::eval(name, args, var)),
            },
        }
    }

    fn eval_pred(&self, id: PredId, args: &[Expr], var: &Symbol) -> bool {
        self.try_eval_pred(id, args, var).unwrap_or(false)
    }

    fn try_eval_pred(&self, id: PredId, args: &[Expr], var: &Symbol) -> Option<bool> {
        if !operands_bounded(args) {
            return None;
        }
        match predicate_id(id.name()) {
            Some(
                id @ (RubiPred::GtQ
                | RubiPred::LtQ
                | RubiPred::GeQ
                | RubiPred::LeQ
                | RubiPred::IGtQ
                | RubiPred::ILtQ
                | RubiPred::IGeQ
                | RubiPred::ILeQ
                | RubiPred::PosQ
                | RubiPred::NegQ
                | RubiPred::NonPosQ
                | RubiPred::NonNegQ),
            ) => predicates::ordered(id, args),
            Some(id) => Some(eval_predicate(id, args, var)),
            None => predicates::eval(id.name(), args, var),
        }
    }

    fn recurse_integrate(&mut self, _: &Expr, _: &Symbol) -> Option<Expr> {
        None
    }
}

fn operands_bounded(args: &[Expr]) -> bool {
    fn bounded(u: &Expr, depth: u16, remaining: &mut usize) -> bool {
        if depth > 128 || *remaining == 0 {
            return false;
        }
        *remaining -= 1;
        let exact_bits = match u.view() {
            ExprView::Rational(r) | ExprView::RationalPow { exponent: r, .. } => {
                r.numer().bits().max(r.denom().bits())
            }
            ExprView::Pow { exponent, .. } => exponent.bits(),
            _ => 0,
        };
        let mut next = |node| bounded(node, depth + 1, remaining);
        exact_bits <= 65_536
            && u.children().iter().all(&mut next)
            && u.domain_conditions()
                .iter()
                .all(|condition| match condition {
                    DomainCondition::NonZero(u) => next(u),
                    DomainCondition::Predicate { args, .. } => args.iter().all(&mut next),
                })
    }
    let mut remaining = 16_384;
    args.iter().all(|u| bounded(u, 0, &mut remaining))
}

fn bool_expr(value: bool) -> Expr {
    Expr::symbol(if value { "True" } else { "False" })
}

fn list(args: impl IntoIterator<Item = Expr>) -> Expr {
    Expr::apply("List", args)
}

fn builtin_id(name: &str) -> Option<RubiBuiltin> {
    use RubiBuiltin::*;
    Some(match name {
        "IntPart" => IntPart,
        "FracPart" => FracPart,
        "BinomialDegree" => BinomialDegree,
        "Expon" => Expon,
        "ExponMin" => ExponMin,
        "ExponList" => ExponList,
        "Coeff" => Coeff,
        "PolynomialQuotient" => PolynomialQuotient,
        "PolynomialRemainder" => PolynomialRemainder,
        "Numerator" => Numerator,
        "Denominator" => Denominator,
        "SmartNumerator" => SmartNumerator,
        "SmartDenominator" => SmartDenominator,
        "FreeFactors" => FreeFactors,
        "NonfreeFactors" => NonfreeFactors,
        "RemoveContent" => RemoveContent,
        "FactorNumericGcd" => FactorNumericGcd,
        "Rt" => Rt,
        "ExpandToSum" => ExpandToSum,
        "ExpandIntegrand" => ExpandIntegrand,
        "SimplifyIntegrand" => SimplifyIntegrand,
        "Simp" => Simp,
        "SimplifyAntiderivative" => SimplifyAntiderivative,
        "Subst" => Subst,
        "SubstFor" => SubstFor,
        "DerivativeDivides" => DerivativeDivides,
        "DiffExpr" => DiffExpr,
        "FunctionOfTrig" => FunctionOfTrig,
        "ActivateTrig" => ActivateTrig,
        "DeactivateTrig" => DeactivateTrig,
        "ExpandTrig" => ExpandTrig,
        "ExpandTrigReduce" => ExpandTrigReduce,
        _ => return None,
    })
}

fn predicate_id(name: &str) -> Option<RubiPred> {
    use RubiPred::*;
    Some(match name {
        "FreeQ" => FreeQ,
        "EqQ" => EqQ,
        "NeQ" => NeQ,
        "IntegerQ" => IntegerQ,
        "IntegersQ" => IntegersQ,
        "RationalQ" => RationalQ,
        "FractionQ" => FractionQ,
        "IGtQ" => IGtQ,
        "ILtQ" => ILtQ,
        "IGeQ" => IGeQ,
        "ILeQ" => ILeQ,
        "GtQ" => GtQ,
        "LtQ" => LtQ,
        "GeQ" => GeQ,
        "LeQ" => LeQ,
        "PosQ" => PosQ,
        "NegQ" => NegQ,
        "NonPosQ" => NonPosQ,
        "NonNegQ" => NonNegQ,
        "FalseQ" => FalseQ,
        "NotQ" => NotQ,
        "SumQ" => SumQ,
        "NonsumQ" => NonsumQ,
        "ProductQ" => ProductQ,
        "PowerQ" => PowerQ,
        "SumSimplerQ" => SumSimplerQ,
        "SimplerQ" => SimplerQ,
        "SimplerSqrtQ" => SimplerSqrtQ,
        "InverseFunctionFreeQ" => InverseFunctionFreeQ,
        "NiceSqrtQ" => NiceSqrtQ,
        "PerfectSquareQ" => PerfectSquareQ,
        "HalfIntegerQ" => HalfIntegerQ,
        "PolyQ" => PolyQ,
        "PolynomialQ" => PolynomialQ,
        "LinearQ" => LinearQ,
        "LinearMatchQ" => LinearMatchQ,
        "QuadraticQ" => QuadraticQ,
        "QuadraticMatchQ" => QuadraticMatchQ,
        "BinomialQ" => BinomialQ,
        "BinomialMatchQ" => BinomialMatchQ,
        "TrinomialQ" => TrinomialQ,
        "TrinomialMatchQ" => TrinomialMatchQ,
        "RationalFunctionQ" => RationalFunctionQ,
        "PiecewiseLinearQ" => PiecewiseLinearQ,
        "FunctionOfQ" => FunctionOfQ,
        "KnownSineIntegrandQ" => KnownSineIntegrandQ,
        "KnownSecantIntegrandQ" => KnownSecantIntegrandQ,
        "KnownTrigIntegrandQ" => KnownTrigIntegrandQ,
        _ => return None,
    })
}

#[cfg(test)]
mod tests;
