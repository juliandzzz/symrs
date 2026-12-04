use symrs_core::{DomainCondition, ExactConstant};

use super::*;

fn ratio(numerator: i64, denominator: i64) -> Expr {
    Expr::rational(numerator, denominator).expect("nonzero test denominator")
}

#[test]
fn free_q_visits_heads_subexpressions_and_exponents_but_not_guards() {
    let x = Expr::symbol("x");
    let y = Expr::symbol("y");
    let sum = Expr::add([x.clone(), Expr::integer(1)]);
    let guarded_sum = sum.with_domain_condition(DomainCondition::NonZero(y.clone()));
    let call = Expr::apply("f", [Expr::pow(guarded_sum, 3).unwrap()]);
    let list = Expr::apply("List", [call.clone(), Expr::integer(2)]);
    assert!(!free_q(&list, &x));
    assert!(!free_q(&list, &Expr::symbol("f")));
    assert!(!free_q(&list, &Expr::symbol("Power")));
    assert!(!free_q(&list, &Expr::integer(3)));
    assert!(!free_q(&list, &sum));
    assert!(free_q(&list, &y));
    assert!(free_q(&list, &Expr::apply("List", [])));
    assert!(!free_q(&list, &Expr::apply("List", [x, y])));
    assert!(free_q(&call, &Expr::symbol("ff")));
}

#[test]
fn equality_is_exact_and_neq_is_the_complement() {
    let x = Expr::symbol("x");
    let y = Expr::symbol("y");
    let left = Expr::mul([
        Expr::add([x.clone(), Expr::integer(1)]),
        Expr::add([x.clone(), Expr::integer(-1)]),
    ]);
    let right = Expr::add([Expr::pow(x.clone(), 2).unwrap(), Expr::integer(-1)]);
    assert!(eq_q(&left, &right));
    assert!(!ne_q(&left, &right));
    assert!(!eq_q(&x, &y));
    assert!(ne_q(&x, &y));
    assert!(eq_q(
        &Expr::apply("sin", [Expr::integer(0)]),
        &Expr::integer(0)
    ));
    let guarded = Expr::mul([
        left,
        Expr::pow(Expr::add([x.clone(), Expr::integer(-1)]), -1).unwrap(),
    ]);
    assert!(eq_q(&guarded, &Expr::add([x, Expr::integer(1)])));
    let root8 = Expr::pow_rational(Expr::integer(8), half()).unwrap();
    let root2 = Expr::pow_rational(Expr::integer(2), half()).unwrap();
    assert!(eq_q(&root8, &Expr::mul([Expr::integer(2), root2])));
}

#[test]
fn numerical_heads_distinguish_integers_fractions_and_half_integers() {
    let i = Expr::integer(2);
    let h = ratio(-5, 2);
    let r = ratio(1, 3);
    let x = Expr::symbol("x");
    assert!(integer_q(&i));
    assert!(!integers_q(&[]));
    assert!(integers_q(&[i.clone(), Expr::integer(-7)]));
    assert!(!integers_q(&[i.clone(), h.clone()]));
    assert!(rational_q(&i));
    assert!(rational_q(&h));
    assert!(!rational_q(&x));
    assert!(fraction_q(&h));
    assert!(!fraction_q(&i));
    assert!(half_integer_q(&h));
    assert!(!half_integer_q(&r));
    assert!(!half_integer_q(&i));
    assert!(igt_q(&i, &r));
    assert!(!ilt_q(&h, &i));
    assert!(ige_q(&i, &i));
    assert!(ile_q(&i, &ratio(5, 2)));
}

#[test]
fn real_order_is_proved_without_coercing_unknown_or_complex_signs() {
    let zero = Expr::integer(0);
    let x = Expr::symbol("x");
    let square = Expr::pow(x.clone(), 2).unwrap();
    let i = Expr::exact_constant(ExactConstant::ImaginaryUnit);
    let root = Expr::pow_rational(Expr::integer(2), half()).unwrap();
    assert!(gt_q(&root, &ratio(7, 5)));
    assert!(lt_q(&root, &ratio(3, 2)));
    assert!(pos_q(&Expr::add([root.clone(), Expr::integer(-1)])));
    assert!(neg_q(&Expr::add([root.clone(), Expr::integer(-2)])));
    let root_sum = Expr::add([
        root.clone(),
        Expr::pow_rational(Expr::integer(3), half()).unwrap(),
    ]);
    assert!(gt_q(&root_sum, &Expr::integer(3)));
    assert!(gt_q(&root_sum, &ratio(3_146_264, 1_000_000)));
    assert!(lt_q(&root_sum, &ratio(3_146_265, 1_000_000)));
    assert!(neg_q(&Expr::mul([Expr::integer(-1), root])));
    assert!(non_neg_q(&square));
    assert!(!pos_q(&square));
    assert!(non_neg_q(&zero));
    assert!(non_pos_q(&zero));
    assert!(!pos_q(&x));
    assert!(!neg_q(&x));
    assert!(!non_pos_q(&x));
    assert!(!non_neg_q(&x));
    assert!(!ge_q(&i, &i));
    assert!(!le_q(&i, &zero));
}

#[test]
fn boolean_and_structural_guards_do_not_coerce_nonboolean_atoms() {
    let x = Expr::symbol("x");
    let sum = Expr::add([x.clone(), Expr::integer(1)]);
    let product = Expr::mul([x.clone(), Expr::integer(2)]);
    let root = Expr::pow_rational(x.clone(), half()).unwrap();
    let not_true = Expr::apply("Not", [Expr::symbol("True")]);
    assert!(false_q(&Expr::symbol("False")));
    assert!(!false_q(&not_true));
    assert!(not_q(&not_true));
    assert!(!not_q(&x));
    assert!(sum_q(&sum));
    assert!(!nonsum_q(&sum));
    assert!(nonsum_q(&product));
    assert!(product_q(&product));
    assert!(!product_q(&sum));
    assert!(power_q(&root));
    assert!(power_q(&Expr::pow(x, 2).unwrap()));
}

#[test]
fn simpler_predicates_follow_coefficient_ties_and_numeric_priorities() {
    let x = Expr::symbol("x");
    let negative = Expr::mul([Expr::integer(-1), x.clone()]);
    assert!(sum_simpler_q(
        &negative,
        &Expr::mul([Expr::integer(2), x.clone()])
    ));
    assert!(!sum_simpler_q(
        &x,
        &Expr::mul([Expr::integer(-2), x.clone()])
    ));
    let left = Expr::mul([
        Expr::add([x.clone(), Expr::integer(1)]),
        Expr::add([x.clone(), Expr::integer(-1)]),
    ]);
    let x_squared = Expr::pow(x.clone(), 2).unwrap();
    assert!(sum_simpler_q(
        &left,
        &Expr::mul([Expr::integer(-1), x_squared])
    ));
    assert!(!sum_simpler_q(&Expr::integer(-1), &Expr::integer(1)));
    assert!(simpler_q(&Expr::integer(4), &Expr::integer(-4)));
    assert!(simpler_q(&ratio(9, 2), &ratio(1, 3)));
    assert!(simpler_q(&x, &left));
    assert!(!simpler_q(&left, &left));
    assert!(simpler_sqrt_q(&Expr::integer(4), &ratio(1, 4)));
    assert!(simpler_sqrt_q(&Expr::integer(2), &Expr::integer(-4)));
    assert!(!simpler_sqrt_q(&Expr::integer(2), &Expr::integer(2)));
}

#[test]
fn inverse_function_free_q_only_rejects_relevant_applications() {
    let x = Expr::symbol("x");
    let y = Expr::symbol("y");
    let log_y = Expr::apply("Log", [y]);
    let arctan2 = Expr::apply("ArcTan", [x.clone(), Expr::integer(1)]);
    let with_log_y = Expr::apply("f", [log_y, arctan2.clone()]);
    let variable = x.as_symbol().unwrap();
    assert!(inverse_function_free_q(&with_log_y, variable));
    assert!(inverse_function_free_q(&arctan2, variable));
    for head in ["ArcTan", "ArcSinh", "Int", "Hypergeometric2F1", "PolyLog"] {
        let call = Expr::apply("f", [Expr::apply(head, [x.clone()])]);
        assert!(!inverse_function_free_q(&call, variable), "{head}");
    }
}

#[test]
fn parts_truncate_toward_zero_and_distribute_only_over_scaled_sums() {
    let x = Expr::symbol("x");
    assert_eq!(int_part(&ratio(-7, 3), None), Expr::integer(-2));
    assert_eq!(frac_part(&ratio(-7, 3), None), ratio(-1, 3));
    let sum = Expr::add([ratio(3, 2), x.clone()]);
    let expr = Expr::mul([ratio(1, 2), sum]);
    let scale = Expr::integer(3);
    assert_eq!(int_part(&expr, Some(&scale)), Expr::integer(2));
    assert_eq!(
        frac_part(&expr, Some(&scale)),
        Expr::add([ratio(1, 4), Expr::mul([ratio(3, 2), x.clone()])]),
    );
    assert_eq!(
        int_part(&Expr::pow(x.clone(), -1).unwrap(), None),
        Expr::integer(0).with_domain_condition(DomainCondition::NonZero(x.clone()))
    );
    assert_eq!(
        int_part(&Expr::integer(2), Some(&x)),
        Expr::apply("IntegerPart", [Expr::mul([Expr::integer(2), x])])
    );
}

#[test]
fn nice_and_perfect_square_are_distinct() {
    let x = Expr::symbol("x");
    let square = Expr::pow(x.clone(), 2).unwrap();
    let expanded = Expr::add([
        square.clone(),
        Expr::mul([Expr::integer(2), x.clone()]),
        Expr::integer(1),
    ]);
    assert!(nice_sqrt_q(&Expr::integer(2)));
    assert!(!perfect_square_q(&Expr::integer(2)));
    assert!(perfect_square_q(&ratio(9, 4)));
    assert!(perfect_square_q(&Expr::integer(0)));
    assert!(!nice_sqrt_q(&Expr::integer(0)));
    assert!(!nice_sqrt_q(&Expr::integer(-4)));
    assert!(!perfect_square_q(&Expr::integer(-4)));
    assert!(nice_sqrt_q(&square));
    assert!(perfect_square_q(&expanded));
    assert!(nice_sqrt_q(&expanded));
    assert!(!nice_sqrt_q(&x));
}
