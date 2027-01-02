use std::collections::HashMap;

use super::{
    GosperInput, SumInputLimits,
    SummationBound::{Finite, PositiveInfinity},
    SummationError, gosper_sum, rational_geometric_term, summation, summation_bound,
};
use crate::math::{
    REAL_NONNEGATIVE_DOMAIN_PREDICATE, SYMBOL_ASSUMPTION_DOMAIN_PREDICATE, SymbolAssumptionKind,
};
use crate::{DomainCondition, Expr, Symbol, pi, simplify_full, substitute};
use num_rational::BigRational;

fn sum_between(expr: &Expr, k: &Symbol, lower: Expr, upper: Expr) -> super::Result<Expr> {
    summation(
        expr,
        k,
        Finite(lower),
        Finite(upper),
        SumInputLimits::default(),
    )
}

fn series(expr: &Expr, k: &Symbol, lower: &Expr) -> super::Result<Expr> {
    summation(
        expr,
        k,
        Finite(lower.clone()),
        PositiveInfinity,
        SumInputLimits::default(),
    )
}

#[test]
fn input_limits_check_depth_node_count_and_integer_size() {
    let k = Symbol::new("k");
    let term = Expr::add([Expr::symbol("k"), Expr::integer(1)]);
    let evaluate = |limits| {
        summation(
            &term,
            &k,
            Finite(Expr::integer(1)),
            Finite(Expr::integer(2)),
            limits,
        )
    };
    let limits = SumInputLimits::default()
        .with_max_index_bits(2)
        .with_max_depth(2)
        .with_max_nodes(3);
    assert_eq!(evaluate(limits).unwrap(), Expr::integer(5));
    assert!(matches!(
        evaluate(limits.with_max_index_bits(1)),
        Err(SummationError::IndexBits)
    ));
    assert!(matches!(
        evaluate(limits.with_max_depth(1)),
        Err(SummationError::Traversal)
    ));
    assert!(matches!(
        evaluate(limits.with_max_nodes(2)),
        Err(SummationError::Traversal)
    ));
}

#[test]
fn gosper_retains_the_term_only_when_it_was_supplied() {
    let k = Symbol::new("k");
    let certify = |input| {
        gosper_sum(input, &k, SumInputLimits::default())
            .unwrap()
            .unwrap()
    };
    let quotient = certify(GosperInput::ShiftQuotient(Expr::integer(2)));
    assert!(quotient.certificate().verify());
    assert_eq!(quotient.antidifference().unwrap(), None);
    let term = super::real_power(Expr::integer(2), Expr::symbol("k"));
    let sum = certify(GosperInput::Term(term.clone()));
    assert!(sum.certificate().verify());
    assert_eq!(sum.antidifference().unwrap(), Some(term));
}

#[test]
fn cancelled_pole_checks_are_errors_for_both_endpoint_kinds() {
    use crate::cancel::{CancellationToken, with_cancellation};
    let denominator = super::UniPolynomial::monomial(1, BigRational::from_integer(1.into()));
    let token = CancellationToken::new();
    token.cancel();
    let upper = 2.into();
    for high in [Some(&upper), None] {
        let check = |limit| super::pole_free(&denominator, &(-2).into(), high, limit);
        let error = with_cancellation(&token, || check(8)).unwrap_err();
        assert!(matches!(error, SummationError::Cancelled(_)));
        assert!(
            !check(0).unwrap(),
            "an inconclusive scan cannot certify the interval"
        );
        assert!(!check(8).unwrap(), "zero is a pole");
        assert!(super::pole_free(&denominator, &1.into(), high, 8).unwrap());
    }
}

#[test]
fn integer_declared_symbol_is_accepted_as_a_sum_bound() {
    let n = Expr::symbol("n");
    let declared = n.clone().with_conditions([DomainCondition::predicate(
        SYMBOL_ASSUMPTION_DOMAIN_PREDICATE,
        [
            n.clone(),
            Expr::integer(SymbolAssumptionKind::Integer.encode(true)),
        ],
    )]);
    assert_eq!(
        summation_bound(&declared, SumInputLimits::default()).unwrap(),
        None
    );
}

#[test]
fn reciprocal_geometric_power_is_recognized() {
    let k = Symbol::new("k");
    let expression = Expr::pow(
        super::real_power(Expr::integer(2), Expr::symbol(k.name())),
        -1,
    )
    .unwrap();
    let (rational, geometric) =
        rational_geometric_term(&expression, &k, SumInputLimits::default()).unwrap();
    assert!(rational.is_one());
    assert_eq!(geometric, BigRational::new(1.into(), 2.into()));
}

#[test]
fn infinite_p_series_is_the_expected_zeta_value() {
    let k = Symbol::new("k");
    let expression = Expr::pow(Expr::symbol(k.name()), -2).unwrap();
    let value = series(&expression, &k, &Expr::integer(1)).unwrap();
    let expected = Expr::mul([
        Expr::from_normalized_rational(BigRational::new(1.into(), 6.into())),
        Expr::pow(pi(), 2).unwrap(),
    ]);
    assert_eq!(value.without_conditions(), expected.without_conditions());
}

#[test]
fn infinite_even_p_series_folds_and_odd_series_stays_named() {
    let k = Symbol::new("k");
    let fourth = Expr::pow(Expr::symbol(k.name()), -4).unwrap();
    let fourth_value = series(&fourth, &k, &Expr::integer(1)).unwrap();
    let expected = Expr::mul([
        Expr::from_normalized_rational(BigRational::new(1.into(), 90.into())),
        Expr::pow(pi(), 4).unwrap(),
    ]);
    assert_eq!(
        fourth_value.without_conditions(),
        expected.without_conditions()
    );

    let cube = Expr::pow(Expr::symbol(k.name()), -3).unwrap();
    let cube_value = series(&cube, &k, &Expr::integer(1)).unwrap();
    assert_eq!(
        cube_value.without_conditions(),
        Expr::apply("zeta", [Expr::integer(3)]).without_conditions()
    );
}

#[test]
fn telescoping_rational_sum_has_a_symbolic_upper_bound() {
    let k = Symbol::new("k");
    let expression = Expr::pow(
        Expr::mul([
            Expr::symbol(k.name()),
            Expr::add([Expr::symbol(k.name()), Expr::integer(1)]),
        ]),
        -1,
    )
    .unwrap();
    let result = sum_between(&expression, &k, Expr::integer(1), Expr::symbol("n")).unwrap();
    let range_guard = DomainCondition::predicate(
        REAL_NONNEGATIVE_DOMAIN_PREDICATE,
        [Expr::add([
            Expr::symbol("n"),
            Expr::integer(-1),
            Expr::integer(1),
        ])],
    );
    assert!(result.domain_conditions().contains(&range_guard));
    let substituted = substitute(
        &result,
        &HashMap::from([(Expr::symbol("n"), Expr::integer(4))]),
    )
    .unwrap();
    assert_eq!(
        substituted.without_conditions(),
        Expr::from_normalized_rational(BigRational::new(4.into(), 5.into()))
    );
}

#[test]
fn symbolic_geometric_sum_keeps_the_geometric_factor() {
    let k = Symbol::new("k");
    let expression = super::real_power(Expr::integer(2), Expr::symbol(k.name()));
    let result = sum_between(&expression, &k, Expr::integer(1), Expr::symbol("n")).unwrap();
    let substituted = substitute(
        &result,
        &HashMap::from([(Expr::symbol("n"), Expr::integer(4))]),
    )
    .unwrap();
    let substituted = simplify_full(&substituted, None);
    assert_eq!(substituted.without_conditions(), Expr::integer(30));
    let concrete = sum_between(&expression, &k, Expr::integer(1), Expr::integer(4)).unwrap();
    assert_eq!(concrete.without_conditions(), Expr::integer(30));
}

#[test]
fn symbolic_polynomial_geometric_sum_uses_gosper() {
    let k = Symbol::new("k");
    let expression = Expr::mul([
        Expr::symbol(k.name()),
        super::real_power(Expr::integer(2), Expr::symbol(k.name())),
    ]);
    let result = sum_between(&expression, &k, Expr::integer(1), Expr::symbol("n")).unwrap();
    let substituted = substitute(
        &result,
        &HashMap::from([(Expr::symbol("n"), Expr::integer(4))]),
    )
    .unwrap();
    let substituted = simplify_full(&substituted, None);
    assert_eq!(substituted.without_conditions(), Expr::integer(98));
    let concrete = sum_between(&expression, &k, Expr::integer(1), Expr::integer(4)).unwrap();
    assert_eq!(concrete.without_conditions(), Expr::integer(98));
}

#[test]
fn symbolic_rational_sum_rejects_an_interior_integer_pole() {
    let k = Symbol::new("k");
    let expression = Expr::pow(
        Expr::mul([
            Expr::add([Expr::symbol(k.name()), Expr::integer(-2)]),
            Expr::add([Expr::symbol(k.name()), Expr::integer(-3)]),
        ]),
        -1,
    )
    .unwrap();
    assert!(sum_between(&expression, &k, Expr::integer(1), Expr::symbol("n")).is_err());
}
