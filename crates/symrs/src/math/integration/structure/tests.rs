use super::normalize;
use crate::math::REAL_POSITIVE_DOMAIN_PREDICATE;
use crate::{
    CancellationToken, DomainCondition, Expr, ExprError, Symbol, cos, exp, ln, sin, sqrt, tan,
    with_cancellation,
};

fn normalize_x(source: &Expr) -> Expr {
    normalize(source, &Symbol::new("x")).unwrap()
}

fn positive(value: Expr) -> DomainCondition {
    DomainCondition::predicate(REAL_POSITIVE_DOMAIN_PREDICATE, [value])
}

#[test]
fn polynomial_divisors_cancel_only_on_the_source_log_branches() {
    let x = Expr::symbol("x");
    let left = &x - 1;
    let right = &x + 1;
    let product = &x * &x - 1;
    let identity = ln(&product) - ln(&left) - ln(&right);
    let expected =
        Expr::integer(0).with_conditions([positive(left), positive(right), positive(product)]);
    assert_eq!(normalize_x(&identity), expected);
    assert_eq!(normalize_x(&(&identity + &x)), &expected + &x);
}

#[test]
fn log_units_and_multiplicities_survive_divisor_elimination() {
    let x = Expr::symbol("x");
    let scaled = ln(&x * 6) - ln(&x);
    assert_eq!(
        normalize_x(&scaled).without_conditions(),
        ln(Expr::integer(6))
    );
    let relation = scaled - ln(Expr::integer(2)) - ln(Expr::integer(3));
    assert!(normalize_x(&relation).is_zero());
    let power = Expr::pow(&x + 1, 150).unwrap();
    assert!(normalize_x(&(ln(power) - ln(&x + 1) * 150)).is_zero());
}

#[test]
fn closed_log_and_radical_relations_require_tower_proofs() {
    let logs = ln(Expr::integer(6)) - ln(Expr::integer(2)) - ln(Expr::integer(3));
    assert_eq!(normalize_x(&logs), Expr::integer(0));
    let y = Expr::symbol("y");
    assert_eq!(normalize_x(&(&logs + &y)), y);
    let near = &logs + ln(Expr::rational(1000001, 1000000).unwrap());
    assert_eq!(normalize_x(&near), near);
    let radicals = sqrt(Expr::integer(8)) - sqrt(Expr::integer(2)) * 2;
    assert_eq!(normalize_x(&radicals), Expr::integer(0));
}

#[test]
fn rational_exponential_lattice_uses_integral_powers_of_a_common_generator() {
    let x = Expr::symbol("x");
    let square = Expr::pow(exp(&x), 2).unwrap();
    assert_eq!(normalize_x(&(exp(&x * 2) - &square)), Expr::integer(0));
    let half = &x * Expr::rational(1, 2).unwrap();
    let mixture = exp(&x * 3) + exp(&half * 5);
    let generator = exp(half);
    let expected = Expr::pow(generator.clone(), 6).unwrap() + Expr::pow(generator, 5).unwrap();
    assert_eq!(normalize_x(&mixture), expected);
    let phase = sin(&x);
    let relation = exp(&x + &phase) - exp(&x) * exp(&phase);
    assert_eq!(normalize_x(&relation), Expr::integer(0));
}

#[test]
fn trigonometric_poles_survive_algebraic_cancellation() {
    let x = Expr::symbol("x");
    let ratio = sin(&x) * Expr::pow(cos(&x), -1).unwrap();
    let zero = normalize_x(&(tan(&x) - ratio));
    assert_eq!(
        zero,
        Expr::integer(0).with_domain_condition(DomainCondition::NonZero(cos(&x)))
    );
    let circle = Expr::pow(sin(&x), 2).unwrap() + Expr::pow(cos(&x), 2).unwrap();
    assert_eq!(normalize_x(&circle), Expr::integer(1));
}

#[test]
fn guards_and_unsupported_branches_do_not_collapse_to_unconditional_values() {
    let x = Expr::symbol("x");
    let guard = DomainCondition::NonZero(&x - 5);
    let inverse = (exp(ln(&x)) - &x).with_domain_condition(guard.clone());
    assert_eq!(
        normalize_x(&inverse),
        Expr::integer(0).with_conditions([guard, positive(x.clone())])
    );
    let negative = ln(Expr::integer(-1)) * 2 - ln(Expr::integer(1));
    assert_eq!(normalize_x(&negative), negative);
    let opaque = Expr::apply("unknown", [inverse]);
    assert_eq!(normalize_x(&opaque), opaque);
    let independent = exp(&x) + exp(&x * &x);
    assert_eq!(normalize_x(&independent), independent);
}

#[test]
fn sparse_exponential_projection_scales_without_expanding_the_powers() {
    let x = Expr::symbol("x");
    for count in [16, 64, 256] {
        let source = Expr::add((1..=count).map(|i| exp(&x * i)));
        let expected = Expr::add((1..=count).map(|i| Expr::pow(exp(&x), i).unwrap()));
        assert_eq!(normalize_x(&source), expected);
    }
}

#[test]
fn cancelled_normalization_never_reports_a_relation() {
    let token = CancellationToken::new();
    token.cancel();
    let x = Symbol::new("x");
    let input = exp(Expr::from(&x));
    let result = with_cancellation(&token, || normalize(&input, &x));
    assert!(matches!(result, Err(ExprError::Cancelled(_))));
}

#[test]
fn dependent_exponentials_in_a_denominator_retain_the_original_pole() {
    let x = Expr::symbol("x");
    let denominator = exp(&x * 2) + 1;
    let guard = DomainCondition::NonZero(denominator.clone());
    let cancels = (Expr::pow(exp(&x), 2).unwrap() + 1) * Expr::pow(denominator, -1).unwrap();
    let normalized = normalize_x(&cancels);
    assert_eq!(normalized.without_conditions(), Expr::integer(1));
    assert!(normalized.domain_conditions().contains(&guard));
    let impossible = exp(&x * 2) - Expr::pow(exp(&x), 2).unwrap();
    let reciprocal = Expr::pow(impossible, -1).unwrap();
    assert_eq!(
        normalize(&reciprocal, &Symbol::new("x")),
        Err(ExprError::UndefinedZeroPower)
    );
}

#[test]
fn inner_root_powers_reduce_but_outer_roots_do_not_change_sign() {
    let x = Expr::symbol("x");
    let radical = Expr::pow_rational(
        x.clone(),
        num_rational::BigRational::new(1.into(), 2.into()),
    )
    .unwrap();
    let square = Expr::pow(radical.clone(), 2).unwrap();
    let reduced = normalize_x(&(square - &x));
    assert!(reduced.is_zero());
    assert_eq!(reduced.domain_conditions(), radical.domain_conditions());
    assert!(!normalize_x(&(sqrt(&x * &x) - &x)).is_zero());
}
