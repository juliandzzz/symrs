use super::*;

use crate::DomainCondition;
use crate::math::REAL_POSITIVE_DOMAIN_PREDICATE;

fn integer(value: i64) -> Expr {
    Expr::integer(value)
}

fn rational(numerator: i64, denominator: i64) -> Expr {
    Expr::rational(numerator, denominator).expect("nonzero denominator")
}

#[test]
fn exact_integer_rational_and_fraction_membership_is_tristate() {
    assert_eq!(is_exact_integer(&integer(-7)), PredicateDecision::True);
    assert_eq!(is_exact_integer(&rational(6, 2)), PredicateDecision::True);
    assert_eq!(is_exact_integer(&rational(1, 2)), PredicateDecision::False);
    assert_eq!(is_exact_rational(&rational(-5, 3)), PredicateDecision::True);
    assert_eq!(is_exact_fraction(&rational(-5, 3)), PredicateDecision::True);
    assert_eq!(is_exact_fraction(&integer(4)), PredicateDecision::False);
    let x = Expr::symbol("x");
    assert_eq!(is_exact_integer(&x), PredicateDecision::Unknown);
    assert_eq!(is_exact_rational(&x), PredicateDecision::Unknown);
    assert_eq!(is_exact_fraction(&x), PredicateDecision::Unknown);
}

#[test]
fn rational_function_normalization_decides_symbolic_identities_only() {
    let x = Expr::symbol("x");
    let x_inverse = Expr::pow(x.clone(), -1).expect("x is not known zero");
    let canceled = Expr::mul([x.clone(), x_inverse]);
    assert_eq!(is_exact_integer(&canceled), PredicateDecision::True);
    let x_plus_one = Expr::add([x.clone(), integer(1)]);
    let x_plus_two = Expr::add([x.clone(), integer(2)]);
    assert_eq!(
        exact_greater_than(&x_plus_two, &x_plus_one),
        PredicateDecision::True
    );
    assert_eq!(
        exact_equal(&x_plus_two, &x_plus_one),
        PredicateDecision::False
    );
    let square = Expr::pow(x.clone(), 2).expect("square");
    assert_eq!(
        exact_equal(&square, &integer(0)),
        PredicateDecision::Unknown
    );
    assert_eq!(
        exact_greater_than(&x, &integer(0)),
        PredicateDecision::Unknown
    );
}

#[test]
fn exact_equality_proves_safe_algebraic_and_elementary_identities() {
    let x = Expr::symbol("x");
    let x_plus_one = Expr::add([x.clone(), integer(1)]);
    let expanded = Expr::add([Expr::mul([integer(2), x.clone()]), integer(2)]);
    let factored = Expr::mul([integer(2), x_plus_one.clone()]);
    assert_eq!(exact_equal(&expanded, &factored), PredicateDecision::True);
    assert_eq!(
        exact_not_equal(&expanded, &factored),
        PredicateDecision::False
    );
    assert_eq!(
        exact_equal(&x_plus_one, &Expr::add([x.clone(), integer(2)])),
        PredicateDecision::False
    );

    let sine = Expr::apply("sin", [x.clone()]);
    let cosine = Expr::apply("cos", [x]);
    let pythagorean = Expr::add([
        Expr::pow(sine, 2).expect("sine square"),
        Expr::pow(cosine, 2).expect("cosine square"),
    ]);
    assert_eq!(
        exact_equal(&pythagorean, &integer(1)),
        PredicateDecision::True
    );
}

#[test]
fn exact_gaussian_rational_equalities_are_decided_conservatively() {
    let imaginary = Expr::exact_constant(crate::ExactConstant::ImaginaryUnit);
    let zero = integer(0);
    let one = integer(1);
    let negative_imaginary = Expr::mul([integer(-1), imaginary.clone()]);

    assert_eq!(exact_equal(&imaginary, &zero), PredicateDecision::False);
    assert_eq!(exact_not_equal(&imaginary, &zero), PredicateDecision::True);
    assert_eq!(
        exact_equal(&imaginary, &negative_imaginary),
        PredicateDecision::False
    );
    assert_eq!(
        exact_not_equal(&imaginary, &negative_imaginary),
        PredicateDecision::True
    );

    let one_plus_i = Expr::add([one.clone(), imaginary.clone()]);
    let one_minus_i = Expr::add([one, negative_imaginary]);
    assert_eq!(
        exact_equal(&one_plus_i, &one_minus_i),
        PredicateDecision::False
    );
    assert_eq!(
        exact_not_equal(&one_plus_i, &one_minus_i),
        PredicateDecision::True
    );

    let square = Expr::pow(
        Expr::add([integer(2), Expr::mul([integer(3), imaginary.clone()])]),
        2,
    )
    .expect("positive integer power");
    let expected = Expr::add([integer(-5), Expr::mul([integer(12), imaginary.clone()])]);
    assert_eq!(exact_equal(&square, &expected), PredicateDecision::True);
    assert_eq!(
        exact_equal(
            &Expr::pow(imaginary.clone(), 2).expect("imaginary square"),
            &integer(-1),
        ),
        PredicateDecision::True
    );

    let symbolic = Expr::add([Expr::symbol("x"), imaginary]);
    assert_eq!(exact_equal(&symbolic, &zero), PredicateDecision::Unknown);
    assert_eq!(
        exact_not_equal(&symbolic, &zero),
        PredicateDecision::Unknown
    );
}

#[test]
fn rational_cancellation_keeps_removable_holes_unknown() {
    let x = Expr::symbol("x");
    let denominator = Expr::add([x.clone(), integer(-1)]);
    let numerator = Expr::add([Expr::pow(x.clone(), 2).expect("square"), integer(-1)]);
    let quotient = Expr::mul([
        numerator,
        Expr::pow(denominator, -1).expect("symbolic denominator"),
    ]);
    let expected = Expr::add([x, integer(1)]);

    assert!(
        quotient
            .domain_conditions()
            .iter()
            .any(|condition| matches!(condition, DomainCondition::NonZero(_)))
    );
    assert_eq!(
        exact_equal(&quotient, &expected),
        PredicateDecision::Unknown
    );
    assert_eq!(
        exact_not_equal(&quotient, &expected),
        PredicateDecision::Unknown
    );
}

#[test]
fn exp_log_equality_requires_its_positive_domain_condition() {
    let x = Expr::symbol("x");
    let exp_log = Expr::apply("exp", [Expr::apply("log", [x.clone()])]);
    assert_eq!(exact_equal(&exp_log, &x), PredicateDecision::Unknown);

    let positive_x = x.with_domain_condition(DomainCondition::predicate(
        REAL_POSITIVE_DOMAIN_PREDICATE,
        [Expr::symbol("x")],
    ));
    assert_eq!(exact_equal(&exp_log, &positive_x), PredicateDecision::True);
}

#[test]
fn nonzero_symbolic_polynomial_difference_remains_unknown() {
    let a = Expr::symbol("a");
    let b = Expr::symbol("b");
    let c = Expr::symbol("c");
    let d = Expr::symbol("d");
    let m = Expr::symbol("m");
    let determinant = Expr::add([
        Expr::mul([a, d]),
        Expr::mul([integer(-1), b, c, Expr::add([m, integer(2)])]),
    ]);
    assert_eq!(
        exact_equal(&determinant, &integer(0)),
        PredicateDecision::Unknown
    );
    assert_eq!(
        exact_not_equal(&determinant, &integer(0)),
        PredicateDecision::Unknown
    );
}

#[test]
fn exact_signs_cover_exponentials_squares_and_hyperbolic_identities() {
    let x = Expr::symbol("x");
    let exponential = Expr::apply("exp", [x.clone()]);
    assert_eq!(is_exact_positive(&exponential), PredicateDecision::True);
    assert_eq!(
        is_exact_negative(&Expr::apply("cosh", [x.clone()])),
        PredicateDecision::False
    );

    let square = Expr::pow(x.clone(), 2).expect("square");
    assert_eq!(
        exact_greater_or_equal(&square, &integer(0)),
        PredicateDecision::True
    );
    assert_eq!(
        exact_less_than(&square, &integer(0)),
        PredicateDecision::False
    );
    assert_eq!(
        exact_greater_than(&square, &integer(0)),
        PredicateDecision::Unknown
    );

    let hyperbolic_identity = Expr::add([
        Expr::pow(Expr::apply("cosh", [x.clone()]), 2).expect("cosh square"),
        Expr::mul([
            integer(-1),
            Expr::pow(Expr::apply("sinh", [x]), 2).expect("sinh square"),
        ]),
    ]);
    assert_eq!(
        exact_equal(&hyperbolic_identity, &integer(1)),
        PredicateDecision::True
    );
}

#[test]
fn supported_domain_guards_answer_sign_and_nonzero_queries() {
    let x = Expr::symbol("x");
    let positive = x.with_domain_condition(DomainCondition::predicate(
        REAL_POSITIVE_DOMAIN_PREDICATE,
        [x.clone()],
    ));
    assert_eq!(is_exact_positive(&positive), PredicateDecision::True);
    assert_eq!(
        exact_greater_than(&positive, &integer(0)),
        PredicateDecision::True
    );
    assert_eq!(
        exact_less_or_equal(&positive, &integer(0)),
        PredicateDecision::False
    );
    assert_eq!(is_exact_integer(&positive), PredicateDecision::Unknown);
    let nonzero = x.with_domain_condition(DomainCondition::NonZero(x.clone()));
    assert_eq!(exact_equal(&nonzero, &integer(0)), PredicateDecision::False);
    assert_eq!(
        exact_not_equal(&nonzero, &integer(0)),
        PredicateDecision::True
    );
}

#[test]
fn unsupported_symbolic_expressions_remain_unknown_not_false() {
    let x = Expr::symbol("x");
    let sine = Expr::apply("Sin", [x.clone()]);
    assert_eq!(is_exact_rational(&sine), PredicateDecision::Unknown);
    assert_eq!(is_exact_integer(&sine), PredicateDecision::Unknown);
    assert_eq!(
        exact_greater_than(&sine, &integer(0)),
        PredicateDecision::Unknown
    );
    let huge_power = Expr::pow(Expr::symbol("x"), 1_000_000).expect("positive integer power");
    assert_eq!(is_exact_rational(&huge_power), PredicateDecision::Unknown);
}

#[test]
fn direct_all_predicates_have_logical_empty_conjunctions() {
    assert_eq!(all_exact_integers(&[]), PredicateDecision::True);
    assert_eq!(all_exact_rationals(&[]), PredicateDecision::True);
    assert_eq!(all_exact_fractions(&[]), PredicateDecision::True);
}
