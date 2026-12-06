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
mod tests {
    use symrs_core::Expr;

    use super::*;

    #[test]
    fn star_distributes_and_unknown_predicates_do_not_succeed_when_negated() {
        let x = Expr::symbol("x");
        let v = Expr::add([x.clone(), Expr::integer(1)]);
        let var = x.as_symbol().unwrap();
        let result = RuntimeHost.eval_builtin(BuiltinId::new("Star"), &[Expr::integer(2), v], var);
        assert_eq!(
            result,
            Some(Expr::add([
                Expr::mul([Expr::integer(2), x.clone()]),
                Expr::integer(2)
            ]))
        );
        assert_eq!(
            RuntimeHost.try_eval_pred(PredId::new("unknown"), std::slice::from_ref(&x), var),
            None
        );
    }

    #[test]
    fn recognizes_placeholder_integrals_and_decides_only_supported_relations() {
        use symrs_core::Symbol;
        let var = Symbol::new("x");
        let x = Expr::symbol("x");
        let pending = Expr::apply("Integrate", [x.clone(), x.clone()]);
        assert_eq!(
            RuntimeHost.try_eval_pred(PredId::new("IntegralFreeQ"), &[pending], &var),
            Some(false)
        );
        assert_eq!(
            RuntimeHost.try_eval_pred(PredId::new("Equal"), &[x, Expr::integer(1)], &var),
            None
        );
        assert_eq!(
            RuntimeHost.try_eval_pred(
                PredId::new("Unequal"),
                &[Expr::integer(1), Expr::integer(2), Expr::integer(1)],
                &var
            ),
            Some(false)
        );
    }

    #[test]
    fn differentiates_explicit_orders_and_recognizes_typed_symbolic_power() {
        let x = Expr::symbol("x");
        let var = x.as_symbol().unwrap();
        let u = Expr::pow(x.clone(), 4).unwrap();
        let spec = Expr::apply("List", [x.clone(), Expr::integer(4)]);
        assert_eq!(
            RuntimeHost.eval_builtin(BuiltinId::new("D"), &[u, spec], var),
            Some(Expr::integer(24))
        );
        let p = symrs::math::real_power(x.clone(), Expr::symbol("m"));
        assert_eq!(
            RuntimeHost.try_eval_pred(PredId::new("PowerQ"), &[p], var),
            Some(true)
        );
    }

    #[test]
    fn literal_replacement_is_simultaneous_first_match_and_budgeted() {
        let x = Expr::symbol("x");
        let var = x.as_symbol().unwrap();
        let y = Expr::symbol("y");
        let rule = |old: Expr, new: Expr| Expr::apply("Rule", [old, new]);
        let u = Expr::apply("List", [x.clone(), y.clone()]);
        let replacements = Expr::apply(
            "List",
            [
                rule(x.clone(), y.clone()),
                rule(y.clone(), Expr::integer(3)),
                rule(x.clone(), Expr::integer(9)),
            ],
        );
        let eval =
            |u, rules| RuntimeHost.eval_builtin(BuiltinId::new("ReplaceAll"), &[u, rules], var);
        assert_eq!(
            eval(u, replacements),
            Some(Expr::apply("List", [y.clone(), Expr::integer(3)]))
        );
        assert_eq!(
            eval(
                Expr::pow(x.clone(), -1).unwrap(),
                rule(x.clone(), y.clone())
            ),
            Expr::pow(y, -1).ok()
        );
        assert!(
            eval(
                Expr::pow(x.clone(), 100_000).unwrap(),
                rule(x.clone(), Expr::integer(2))
            )
            .is_none()
        );
    }

    #[test]
    fn integrates_intsum_linear_terms_without_recursing_on_the_sum() {
        let x = Expr::symbol("x");
        let u = Expr::add([Expr::integer(2), x.clone(), Expr::apply("sin", [x.clone()])]);
        let mut calls = Vec::new();
        let value = int_sum(&[u.clone(), x.clone()], |kernel, x| {
            calls.push(kernel.clone());
            Some(Expr::mul([
                Expr::integer(-1),
                Expr::apply("cos", [Expr::symbol(x.name())]),
            ]))
        })
        .unwrap();
        assert_eq!(calls, [Expr::apply("sin", [x.clone()])]);
        let derivative = symrs::math::differentiate(&value, x.as_symbol().unwrap()).unwrap();
        assert!(crate::rubi_runtime::predicates::eq_q(&derivative, &u));
    }

    #[test]
    fn source_local_integrability_guards_check_explicit_exponent_classes() {
        let x = Expr::symbol("x");
        let var = x.as_symbol().unwrap();
        let ones = [
            Expr::integer(1),
            Expr::integer(1),
            Expr::integer(1),
            Expr::integer(1),
        ];
        let p = Expr::rational(-1, 3).unwrap();
        let solve = |n| {
            let mut args = ones.to_vec();
            args.extend([Expr::integer(n), p.clone(), Expr::integer(-2), x.clone()]);
            RuntimeHost.try_eval_pred(PredId::new("IntBinomialQ"), &args, var)
        };
        assert_eq!(solve(3), Some(true));
        assert_eq!(solve(5), Some(false));
    }

    #[test]
    fn rational_degrees_do_not_cancel_preexisting_factors() {
        let x = Expr::symbol("x");
        let var = x.as_symbol().unwrap();
        let numerator = Expr::add([Expr::pow(x.clone(), 2).unwrap(), Expr::integer(-1)]);
        let denominator = Expr::add([x.clone(), Expr::integer(-1)]);
        let u = Expr::mul([numerator, Expr::pow(denominator, -1).unwrap()]);
        assert_eq!(
            RuntimeHost.eval_builtin(BuiltinId::new("RationalFunctionExponents"), &[u], var),
            Some(list([Expr::integer(2), Expr::integer(1)]))
        );
    }

    #[test]
    fn ordered_guards_do_not_assign_unknown_symbols_to_real_branches() {
        let x = Symbol::new("x");
        let a = Expr::symbol("a");
        let zero = Expr::integer(0);
        let pred = |name, args: &[Expr]| RuntimeHost.try_eval_pred(PredId::new(name), args, &x);
        assert_eq!(pred("GtQ", &[a.clone(), zero.clone()]), None);
        assert_eq!(pred("PosQ", std::slice::from_ref(&a)), None);
        assert_eq!(pred("IGtQ", &[Expr::integer(2), a]), None);
        assert_eq!(pred("GtQ", &[Expr::integer(-2), zero]), Some(false));
        let sqrt_two = Expr::pow_rational(
            Expr::integer(2),
            Expr::rational(1, 2).unwrap().as_rational().unwrap().clone(),
        )
        .unwrap();
        assert_eq!(pred("GtQ", &[sqrt_two, Expr::integer(1)]), Some(true));
    }

    #[test]
    fn typed_simp_retains_value_restrictions_and_legacy_simp_stays_unchecked() {
        use symrs_core::DomainCondition;
        let x = Expr::symbol("x");
        let var = x.as_symbol().unwrap();
        let guarded = Expr::integer(2).with_domain_condition(DomainCondition::NonZero(x.clone()));
        let args = std::slice::from_ref(&guarded);
        assert_eq!(
            RuntimeHost.eval_builtin(BuiltinId::new("Simp"), args, var),
            Some(guarded.clone())
        );
        assert_eq!(
            crate::rubi_runtime::eval_builtin(RubiBuiltin::Simp, args, var),
            Some(Expr::integer(2))
        );
    }

    #[test]
    fn derivative_divides_respects_source_applicability() {
        let x = Expr::symbol("x");
        let var = x.as_symbol().unwrap();
        let native = |y, u| {
            RuntimeHost.eval_builtin(BuiltinId::new("DerivativeDivides"), &[y, u, x.clone()], var)
        };
        assert_eq!(native(x.clone(), Expr::integer(1)), Some(bool_expr(false)));
        assert_eq!(
            native(Expr::pow(x.clone(), 2).unwrap(), x.clone())
                .unwrap()
                .as_rational(),
            Expr::rational(1, 2).unwrap().as_rational()
        );
        let product = Expr::mul([
            Expr::apply("sin", [x.clone()]),
            Expr::apply("cos", [x.clone()]),
        ]);
        assert_eq!(native(product, Expr::integer(1)), Some(bool_expr(false)));
    }

    #[test]
    fn split_product_supports_the_source_sum_base_callback() {
        let x = Expr::symbol("x");
        let sum = Expr::add([x.clone(), Expr::integer(1)]);
        let odd = Expr::pow(sum.clone(), 3).unwrap();
        let even = Expr::pow(sum, 2).unwrap();
        let call = |pred, factor| {
            RuntimeHost.eval_builtin(
                BuiltinId::new("SplitProduct"),
                &[Expr::symbol(pred), Expr::mul([Expr::integer(2), factor])],
                x.as_symbol().unwrap(),
            )
        };
        assert_eq!(
            call("SumBaseQ", odd.clone()),
            Some(list([odd, Expr::integer(2)]))
        );
        assert_eq!(call("SumBaseQ", even.clone()), Some(bool_expr(false)));
        assert_eq!(call("UnknownCallback", even), None);
    }

    #[test]
    fn direct_trig_predicates_distinguish_active_inert_and_hyperbolic_heads() {
        let x = Expr::symbol("x");
        let var = x.as_symbol().unwrap();
        let check = |name, args: &[Expr]| RuntimeHost.try_eval_pred(PredId::new(name), args, var);
        for (name, value, expected) in [
            ("TrigQ", Expr::symbol("sin"), true),
            ("TrigQ", Expr::apply("Cos", [x.clone()]), true),
            ("TrigQ", Expr::symbol("ArcSin"), false),
            ("TrigQ", Expr::symbol("rubi::tan"), false),
            ("HyperbolicQ", Expr::symbol("sech"), true),
            ("HyperbolicQ", Expr::apply("Sinh", [x.clone()]), true),
            ("HyperbolicQ", Expr::symbol("sin"), false),
            ("InertTrigQ", Expr::symbol("rubi::sin"), true),
            ("InertTrigQ", Expr::symbol("sin"), false),
            ("InertTrigQ", Expr::apply("rubi::sin", [x.clone()]), false),
        ] {
            assert_eq!(check(name, &[value]), Some(expected), "{name}");
        }
        let inert = |names: &[&str]| names.iter().map(Expr::symbol).collect::<Vec<_>>();
        for (names, expected) in [
            (["rubi::sin", "rubi::csc", "rubi::sin"], true),
            (["rubi::cos", "rubi::sec", "rubi::cot"], false),
        ] {
            assert_eq!(check("InertTrigQ", &inert(&names)), Some(expected));
        }
        assert_eq!(check("TrigQ", &[]), None);
    }

    #[test]
    fn direct_trig_classifier_accepts_only_source_algebraic_shapes() {
        let x = Expr::symbol("x");
        let affine = |a, b| Expr::add([Expr::integer(a), Expr::mul([Expr::integer(b), x.clone()])]);
        let sin = |arg| Expr::apply("sin", [arg]);
        let cos = |arg| Expr::apply("cos", [arg]);
        let sinh = |arg| Expr::apply("sinh", [arg]);
        let check = |u| {
            RuntimeHost.try_eval_pred(
                PredId::new("FunctionOfTrigOfLinearQ"),
                &[u, x.clone()],
                x.as_symbol().unwrap(),
            )
        };
        let sine = sin(affine(1, 2));
        let shifted_sine = Expr::add([Expr::apply("f", [Expr::symbol("a")]), sine.clone()]);
        let linear_times_trig = Expr::mul([
            Expr::pow(affine(4, 3), 2).unwrap(),
            Expr::pow(shifted_sine, 3).unwrap(),
        ]);
        for (u, expected) in [
            (linear_times_trig, true),
            (Expr::add([sine.clone(), cos(affine(3, 6))]), true),
            (Expr::add([sinh(affine(1, 2)), sinh(affine(3, 6))]), true),
            (Expr::add([sine.clone(), cos(affine(2, 2))]), false),
            (Expr::add([sine.clone(), sinh(affine(1, 2))]), false),
            (Expr::add([x.clone(), sine.clone()]), false),
            (Expr::apply("exp", [sine]), false),
            (sin(Expr::pow(x.clone(), 2).unwrap()), false),
            (cos(Expr::integer(2)), false),
            (Expr::apply("rubi::cos", [x.clone()]), false),
        ] {
            assert_eq!(check(u.clone()), Some(expected), "{u}");
        }
    }

    #[test]
    fn direct_member_q_checks_only_structurally_equal_list_elements() {
        let x = Symbol::new("x");
        let check =
            |items, value| RuntimeHost.try_eval_pred(PredId::new("MemberQ"), &[items, value], &x);
        let sine = Expr::symbol("sin");
        let inert_sine = Expr::symbol("rubi::sin");
        let items = list([sine.clone(), list([inert_sine.clone()])]);
        assert_eq!(check(items.clone(), sine), Some(true));
        assert_eq!(check(items, inert_sine), Some(false));
        assert_eq!(check(list([]), Expr::symbol("x")), Some(false));
        assert_eq!(
            check(Expr::apply("f", [Expr::symbol("x")]), Expr::symbol("x")),
            None
        );
    }

    #[test]
    fn direct_calculus_free_q_checks_nested_calculus_bindings_and_held_forms() {
        let x = Expr::symbol("x");
        let y = Expr::symbol("y");
        let check = |u| {
            RuntimeHost.try_eval_pred(
                PredId::new("CalculusFreeQ"),
                &[u, x.clone()],
                x.as_symbol().unwrap(),
            )
        };
        assert_eq!(check(Expr::symbol("Int")), Some(true));
        assert_eq!(
            check(Expr::apply("Int", [x.clone(), y.clone()])),
            Some(true)
        );
        assert_eq!(
            check(Expr::apply("Int", [y.clone(), x.clone()])),
            Some(false)
        );
        let derivative = Expr::apply("D", [y.clone(), list([x.clone(), Expr::integer(2)])]);
        assert_eq!(check(Expr::apply("f", [derivative])), Some(false));
        assert_eq!(check(Expr::apply("HoldForm", [y])), Some(false));
    }

    #[test]
    fn direct_discriminant_uses_exact_sparse_elimination_with_parameter_coefficients() {
        let x = Expr::symbol("x");
        let y = Expr::symbol("y");
        let a = Expr::apply("f", [y.clone()]);
        let b = Expr::symbol("b");
        let c = Expr::symbol("c");
        let x_squared = Expr::pow(x.clone(), 2).unwrap();
        let u = Expr::add([
            Expr::mul([a.clone(), x_squared.clone()]),
            Expr::mul([b.clone(), x.clone()]),
            c.clone(),
        ]);
        let expected = Expr::add([
            Expr::pow(b, 2).unwrap(),
            Expr::mul([Expr::integer(-4), a, c]),
        ]);
        let check = |u, v| {
            RuntimeHost.eval_builtin(
                BuiltinId::new("Discriminant"),
                &[u, v],
                y.as_symbol().unwrap(),
            )
        };
        assert_eq!(check(u, x.clone()), Some(expected));
        let scaled = Expr::mul([
            Expr::add([x_squared, Expr::integer(1)]),
            Expr::pow(y.clone(), -1).unwrap(),
        ]);
        let discriminant = check(scaled, x.clone()).unwrap();
        let expected = Expr::mul([Expr::integer(-4), Expr::pow(y.clone(), -2).unwrap()]);
        assert!(crate::rubi_runtime::predicates::eq_q(
            &discriminant,
            &expected
        ));
        assert_eq!(
            discriminant.domain_conditions(),
            expected.domain_conditions()
        );
        assert_eq!(check(Expr::apply("sin", [x.clone()]), x.clone()), None);
        assert_eq!(check(Expr::pow(x.clone(), 30).unwrap(), x.clone()), None);
        assert_eq!(check(x, Expr::integer(1)), None);
    }

    #[test]
    fn direct_function_of_log_requires_one_common_monomial_argument() {
        let x = Expr::symbol("x");
        let log = |u| Expr::apply("log", [u]);
        let f = |u, v| Expr::apply("f", [u, v]);
        let check = |u| {
            RuntimeHost.eval_builtin(
                BuiltinId::new("FunctionOfLog"),
                &[u, x.clone()],
                x.as_symbol().unwrap(),
            )
        };
        let argument = Expr::mul([Expr::integer(3), Expr::pow(x.clone(), 2).unwrap()]);
        let value = f(
            log(argument.clone()),
            Expr::apply("Log", [argument.clone()]),
        );
        assert_eq!(
            check(value),
            Some(list([
                f(x.clone(), x.clone()),
                argument.clone(),
                Expr::integer(2)
            ]))
        );
        let nested = log(log(x.clone()));
        assert_eq!(
            check(nested),
            Some(list([log(x.clone()), x.clone(), Expr::integer(1)]))
        );
        let argument = Expr::pow(x.clone(), -2).unwrap();
        assert_eq!(
            check(log(argument.clone())),
            Some(list([x.clone(), argument, Expr::integer(-2)]))
        );
        for u in [
            f(log(x.clone()), x.clone()),
            f(log(x.clone()), log(Expr::pow(x.clone(), 2).unwrap())),
            log(Expr::add([x.clone(), Expr::integer(1)])),
            f(
                log(x.clone()),
                Expr::apply("Int", [Expr::integer(1), Expr::symbol("y")]),
            ),
            Expr::symbol("a"),
        ] {
            assert_eq!(check(u), Some(bool_expr(false)));
        }
    }

    #[test]
    fn direct_factorial_evaluates_exact_integers_and_lowers_symbolic_arguments() {
        let x = Expr::symbol("x");
        let check =
            |u| RuntimeHost.eval_builtin(BuiltinId::new("Factorial"), &[u], x.as_symbol().unwrap());
        assert_eq!(check(Expr::integer(5)), Some(Expr::integer(120)));
        assert_eq!(check(Expr::integer(-1)), None);
        assert_eq!(check(Expr::integer(1025)), None);
        assert_eq!(
            check(x.clone()),
            Some(Expr::apply("gamma", [Expr::add([x, Expr::integer(1)])]))
        );
    }

    #[test]
    fn direct_expand_trig_expand_distributes_exact_circular_and_hyperbolic_multiples() {
        let x = Expr::symbol("x");
        let factor = Expr::add([x.clone(), Expr::integer(3)]);
        let call = |head, multiple| {
            RuntimeHost.eval_builtin(
                BuiltinId::new("ExpandTrigExpand"),
                &[
                    factor.clone(),
                    Expr::symbol(head),
                    x.clone(),
                    Expr::integer(1),
                    Expr::integer(multiple),
                    x.clone(),
                ],
                x.as_symbol().unwrap(),
            )
        };
        let square = |head| Expr::pow(Expr::apply(head, [x.clone()]), 2).unwrap();
        assert_eq!(
            call("cos", 2),
            Some(Expr::add([
                Expr::mul([factor.clone(), square("cos")]),
                Expr::mul([Expr::integer(-1), factor.clone(), square("sin")]),
            ])),
        );
        assert_eq!(
            call("cosh", 2),
            Some(Expr::add([
                Expr::mul([factor.clone(), square("cosh")]),
                Expr::mul([factor.clone(), square("sinh")]),
            ])),
        );
        assert_eq!(call("sec", 2), None);
        assert_eq!(call("cos", 17), None);
    }

    #[test]
    fn direct_expand_trig_to_exp_combines_only_supported_affine_harmonics() {
        let x = Expr::symbol("x");
        let exp = |u| Expr::apply("exp", [u]);
        let cosh = |u| Expr::apply("cosh", [u]);
        let call = |u, v| {
            RuntimeHost.eval_builtin(
                BuiltinId::new("ExpandTrigToExp"),
                &[u, v, x.clone()],
                x.as_symbol().unwrap(),
            )
        };
        let half = Expr::rational(1, 2).unwrap();
        assert_eq!(
            call(exp(x.clone()), cosh(x.clone())),
            Some(Expr::add([
                half.clone(),
                Expr::mul([half, exp(Expr::mul([Expr::integer(2), x.clone()])),])
            ])),
        );
        let imaginary = Expr::exact_constant(symrs_core::ExactConstant::ImaginaryUnit);
        let half_imaginary = Expr::mul([Expr::rational(1, 2).unwrap(), imaginary.clone()]);
        let positive = exp(Expr::mul([imaginary, x.clone()]));
        let negative = exp(Expr::mul([
            Expr::integer(-1),
            Expr::exact_constant(symrs_core::ExactConstant::ImaginaryUnit),
            x.clone(),
        ]));
        let sine = Expr::apply("sin", [x.clone()]);
        assert_eq!(
            call(Expr::integer(1), sine.clone()),
            Some(Expr::add([
                Expr::mul([Expr::integer(-1), half_imaginary.clone(), positive]),
                Expr::mul([half_imaginary, negative]),
            ])),
        );
        assert_eq!(call(exp(x.clone()), Expr::apply("sech", [x.clone()])), None);
        assert_eq!(call(exp(x.clone()), Expr::pow(sine, 17).unwrap()), None);
        assert_eq!(
            call(exp(x.clone()), cosh(Expr::pow(x.clone(), 2).unwrap())),
            None
        );
    }
}
