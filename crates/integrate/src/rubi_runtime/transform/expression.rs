use std::collections::HashMap;

use symrs_core::{DomainCondition, ExactConstant, Expr, ExprView};

use crate::rule::algebraic;

use super::super::predicates::free_of_symbol;

pub(super) fn unchecked(expr: &Expr) -> Expr {
    algebraic(expr).expect("zero-pass algebraic rewrite")
}

pub(in crate::rubi_runtime) fn atom(u: &Expr) -> bool {
    match u.view() {
        ExprView::Rational(_) | ExprView::Symbol(_) => true,
        ExprView::Function { function, args: [] } => {
            ExactConstant::from_name(function.name()).is_some()
        }
        ExprView::Function {
            function,
            args: [a, b],
        } if matches!(function.name(), "Complex" | "complex") => {
            a.as_rational().is_some() && b.as_rational().is_some()
        }
        _ => false,
    }
}

pub(super) fn calculus_head(expr: &Expr) -> bool {
    matches!(expr.view(), ExprView::Function { function, .. }
        if matches!(function.name(), "D" | "Integrate" | "Integral" | "Sum" | "Product" | "Int" | "Unintegrable" | "CannotIntegrate" | "Dif" | "Subst"))
}

pub(in crate::rubi_runtime) fn calculus_free_q(expr: &Expr, x: &Expr) -> bool {
    if let ExprView::Function { function, args } = expr.view() {
        if matches!(function.name(), "Hold" | "HoldForm" | "Defer" | "Pattern") {
            return false;
        }
        if calculus_head(expr) && args.get(1).is_some_and(|binding| {
            binding == x
                || matches!(binding.view(), ExprView::Function { function, args: [variable, ..] }
                    if function.name() == "List" && variable == x)
        }) {
            return false;
        }
    }
    expr.children()
        .iter()
        .all(|child| calculus_free_q(child, x))
}

pub(super) fn binding_capture(expr: &Expr, new: &Expr, acts_on: &impl Fn(&Expr) -> bool) -> bool {
    let ExprView::Function {
        function,
        args: [body, bindings @ ..],
    } = expr.view()
    else {
        return false;
    };
    if !calculus_head(expr) {
        return false;
    }
    let count = if matches!(function.name(), "D" | "Integrate" | "Sum" | "Product") {
        bindings.len()
    } else {
        1
    };
    bindings.iter().take(count).enumerate().any(|(i, binding)| {
        let dummy = match binding.view() {
            ExprView::Function {
                function,
                args: [dummy, ..],
            } if function.name() == "List" => dummy,
            _ => binding,
        };
        let new_uses_dummy = dummy.as_symbol().map_or_else(
            || contains(new, &|node| node == dummy),
            |symbol| !free_of_symbol(new, symbol),
        );
        contains(dummy, acts_on)
            || new_uses_dummy
                && (contains(body, acts_on)
                    || bindings[..i]
                        .iter()
                        .any(|earlier| contains(earlier, acts_on)))
    })
}

fn contains(expr: &Expr, acts_on: &impl Fn(&Expr) -> bool) -> bool {
    let mut found = false;
    expr.visit_unique(|node| found |= acts_on(node));
    found
}

pub(super) fn rebuild(
    expr: &Expr,
    mut visit: impl FnMut(&Expr) -> Expr,
) -> Result<Expr, symrs_core::ExprError> {
    Ok(match expr.view() {
        ExprView::Add(terms) => Expr::add(terms.iter().map(&mut visit)),
        ExprView::Mul(factors) => Expr::mul(factors.iter().map(&mut visit)),
        ExprView::Pow { base, exponent } => Expr::pow(visit(base), exponent.clone())?,
        ExprView::RationalPow { base, exponent } => {
            Expr::pow_rational(visit(base), exponent.clone())?
        }
        ExprView::Function { function, args } => {
            Expr::apply(function.name(), args.iter().map(&mut visit))
        }
        _ => unchecked(expr),
    })
}

#[allow(clippy::mutable_key_type)] // Expr has only an interior cache for its immutable hash.
pub(super) fn rewrite_tree(expr: &Expr, rule: &impl Fn(&Expr) -> Option<Expr>) -> Expr {
    fn visit(
        expr: &Expr,
        rule: &impl Fn(&Expr) -> Option<Expr>,
        memo: &mut HashMap<Expr, Expr>,
    ) -> Expr {
        if let Some(result) = memo.get(expr) {
            return result.clone();
        }
        let mut recur = |child: &Expr| visit(child, rule, memo);
        let rebuilt = rebuild(expr, &mut recur).unwrap_or_else(|_| expr.clone());
        let result = rule(&rebuilt)
            .unwrap_or(rebuilt)
            .with_conditions(mapped_conditions(expr, recur));
        memo.insert(expr.clone(), result.clone());
        result
    }
    visit(expr, rule, &mut HashMap::new())
}

pub(super) fn mapped_conditions(
    expr: &Expr,
    mut visit: impl FnMut(&Expr) -> Expr,
) -> Vec<DomainCondition> {
    expr.domain_conditions()
        .iter()
        .map(|condition| match condition {
            DomainCondition::NonZero(value) => DomainCondition::NonZero(visit(value)),
            DomainCondition::Predicate { name, args } => {
                DomainCondition::predicate(name, args.iter().map(&mut visit))
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::super::*;
    use super::DomainCondition;

    #[test]
    fn calculus_dummies_do_not_capture_replacement_symbols() {
        let x = Expr::symbol("x");
        let y = Expr::symbol("y");
        let f = |argument| Expr::apply("f", [argument]);
        let bounds = |upper| Expr::apply("List", [x.clone(), Expr::integer(0), upper]);
        for binder in [x.clone(), bounds(Expr::integer(1))] {
            let integral = Expr::apply("Integrate", [f(y.clone()), binder]);
            let expected = Expr::apply("Subst", [integral.clone(), y.clone(), x.clone()]);
            assert_eq!(subst(&integral, &y, &x), expected);
            assert_eq!(subst_for(&integral, &y, &x), expected);
        }
        let integral = Expr::apply("Integrate", [f(x.clone()), bounds(y.clone())]);
        let expected = Expr::apply("Integrate", [f(x.clone()), bounds(x.clone())]);
        assert_eq!(subst(&integral, &y, &x), expected);
    }

    #[test]
    fn trig_substitution_does_not_choose_a_complementary_branch() {
        let x = Expr::symbol("x");
        let y = Expr::symbol("y");
        let sine = Expr::apply("sin", [x.clone()]);
        let cosine = Expr::apply("cos", [x.clone()]);
        assert_eq!(subst_for(&cosine, &sine, &y), cosine);
        let mixed = Expr::add([sine.clone(), cosine.clone()]);
        assert_eq!(subst_for(&mixed, &sine, &y), Expr::add([y, cosine]));
    }

    #[test]
    fn substitution_is_structural_and_keeps_constants() {
        let x = Expr::symbol("x");
        let y = Expr::symbol("y");
        let old = Expr::pow(x.clone(), 2).unwrap();
        let fourth_power = Expr::pow(Expr::symbol("x"), 4).unwrap();
        let expr = Expr::add([Expr::integer(7), Expr::apply("f", [fourth_power])]);
        let expected = Expr::add([
            Expr::integer(7),
            Expr::apply("f", [Expr::pow(y.clone(), 2).unwrap()]),
        ]);
        assert_eq!(subst(&expr, &old, &y), expected);

        let integral = Expr::apply("Int", [x.clone(), x.clone()]);
        let deferred = Expr::apply("Subst", [integral.clone(), x.clone(), y.clone()]);
        assert_eq!(subst(&integral, &x, &y), deferred);
        assert_eq!(
            subst(&Expr::pow(x.clone(), -1).unwrap(), &x, &y),
            Expr::pow(y, -1).unwrap()
        );
    }

    #[test]
    fn derivative_quotient_cancels_but_must_be_constant() {
        let x = Expr::symbol("x");
        let symbol = x.as_symbol().unwrap();
        let x_plus_one = Expr::add([x.clone(), Expr::integer(1)]);
        let y = Expr::add([
            Expr::pow(x.clone(), 2).unwrap(),
            Expr::mul([Expr::integer(2), x.clone()]),
        ]);
        assert_eq!(
            derivative_divides(&y, &x_plus_one, symbol),
            Some(Expr::rational(1, 2).unwrap())
        );
        assert!(derivative_divides(&y, &x, symbol).is_none());
        assert_eq!(
            derivative_divides(&x, &Expr::integer(2), symbol),
            Some(Expr::integer(2))
        );
        assert_eq!(
            derivative_divides(&y, &Expr::integer(0), symbol),
            Some(Expr::integer(0))
        );
        assert!(derivative_divides(&Expr::integer(5), &Expr::integer(0), symbol).is_none());

        let phase = Expr::mul([Expr::integer(3), x.clone()]);
        let sine = Expr::apply("sin", [phase.clone()]);
        let cosine = Expr::apply("cos", [phase]);
        assert_eq!(
            derivative_divides(&sine, &cosine, symbol),
            Some(Expr::rational(1, 3).unwrap())
        );
        let parameter = Expr::apply("unknown", [Expr::symbol("a")]);
        assert_eq!(
            diff_expr(&Expr::mul([parameter.clone(), x.clone()]), symbol),
            Some(parameter)
        );
    }

    #[test]
    fn structural_function_detection_ignores_value_domain_metadata() {
        let x = Expr::symbol("x");
        let symbol = x.as_symbol().unwrap();
        let source = Expr::apply("log", [x.clone()])
            .with_domain_condition(DomainCondition::NonZero(x.clone()));
        let target = Expr::pow(source.clone(), 2).unwrap();
        assert!(function_of_q(&source, &target, symbol));
    }

    #[test]
    fn non_pure_trig_dependency_admits_pythagorean_replacements() {
        let x = Expr::symbol("x");
        let z = Expr::symbol("z");
        let symbol = x.as_symbol().unwrap();
        let sine = Expr::apply("sin", [x.clone()]);
        let cosine = Expr::apply("cos", [x.clone()]);
        let cosine_squared = Expr::pow(cosine.clone(), 2).unwrap();
        assert!(function_of_q(&sine, &cosine_squared, symbol));
        assert!(!function_of_q_with_purity(
            &sine,
            &cosine_squared,
            symbol,
            true
        ));
        assert!(!function_of_q(&sine, &cosine, symbol));
        assert!(!function_of_q(&sine, &Expr::integer(2), symbol));
        assert_eq!(
            unchecked(&subst_for(&cosine_squared, &sine, &z)),
            Expr::add([
                Expr::integer(1),
                Expr::mul([Expr::integer(-1), Expr::pow(z.clone(), 2).unwrap()])
            ])
        );
        let cosine_of_double = Expr::apply("cos", [Expr::mul([Expr::integer(2), x.clone()])]);
        assert_eq!(
            unchecked(&subst_for(&cosine_of_double, &sine, &z)),
            Expr::add([
                Expr::integer(1),
                Expr::mul([Expr::integer(-2), Expr::pow(z, 2).unwrap()])
            ])
        );
    }

    #[test]
    fn representative_trig_phase_preserves_shifts_and_rejects_mismatches() {
        let x = Expr::symbol("x");
        let symbol = x.as_symbol().unwrap();
        let phase = Expr::add([Expr::symbol("a"), x.clone()]);
        let twice = Expr::apply("sin", [Expr::mul([Expr::integer(2), phase.clone()])]);
        let thrice = Expr::apply("rubi::cos", [Expr::mul([Expr::integer(3), phase.clone()])]);
        assert_eq!(
            function_of_trig(&Expr::add([twice.clone(), thrice]), symbol),
            Some(phase)
        );
        assert!(
            function_of_trig(
                &Expr::add([twice.clone(), Expr::apply("cos", [x.clone()])]),
                symbol
            )
            .is_none()
        );
        assert!(function_of_trig(&Expr::mul([twice, x.clone()]), symbol).is_none());
        let sine_of_square = Expr::apply("sin", [Expr::pow(x.clone(), 2).unwrap()]);
        assert_eq!(deactivate_trig(&sine_of_square, symbol), sine_of_square);
    }

    #[test]
    fn inert_trig_and_product_reduction_are_distinct_operations() {
        let x = Expr::symbol("x");
        let symbol = x.as_symbol().unwrap();
        let sine = Expr::apply("sin", [x.clone()]);
        let inert = deactivate_trig(&sine, symbol);
        assert_eq!(inert, Expr::apply("rubi::sin", [x.clone()]));
        assert_eq!(activate_trig(&inert), sine);
        let sum = Expr::add([Expr::integer(1), inert]);
        assert_eq!(
            expand_trig(&Expr::pow(sum, 2).unwrap(), symbol),
            Expr::add([
                Expr::integer(1),
                Expr::mul([Expr::integer(2), sine.clone()]),
                Expr::pow(sine.clone(), 2).unwrap()
            ])
        );
        let double = Expr::mul([Expr::integer(2), x.clone()]);
        let multiple_angle = Expr::apply("sin", [double.clone()]);
        assert_eq!(expand_trig(&multiple_angle, symbol), multiple_angle);
        let half = Expr::rational(1, 2).unwrap();
        let expected = Expr::add([
            half,
            Expr::mul([Expr::rational(-1, 2).unwrap(), Expr::apply("cos", [double])]),
        ]);
        assert_eq!(
            expand_trig_reduce(&Expr::pow(sine, 2).unwrap(), symbol),
            expected
        );
    }

    #[test]
    fn known_trig_shapes_require_one_allowed_head_and_phase() {
        let x = Expr::symbol("x");
        let symbol = x.as_symbol().unwrap();
        let sine = Expr::apply("rubi::sin", [x.clone()]);
        let secant = Expr::apply("sec", [x.clone()]);
        let base = Expr::add([Expr::integer(1), sine.clone()]);
        let quadratic = Expr::add([Expr::integer(2), Expr::pow(sine.clone(), 2).unwrap()]);
        let product = Expr::mul([Expr::pow(base, -2).unwrap(), quadratic]);
        assert!(known_sine_integrand_q(&product, symbol));
        assert!(!known_secant_integrand_q(&product, symbol));
        assert!(known_secant_integrand_q(&secant, symbol));
        assert!(known_trig_integrand_q(
            &[Expr::symbol("rubi::sin")],
            &product,
            symbol
        ));
        assert!(!known_sine_integrand_q(
            &Expr::add([sine.clone(), Expr::apply("cos", [x.clone()])]),
            symbol
        ));
        assert!(!known_sine_integrand_q(
            &Expr::mul([sine, x.clone()]),
            symbol
        ));
    }
}
