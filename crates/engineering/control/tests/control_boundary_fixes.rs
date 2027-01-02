use std::collections::{BTreeMap, HashMap};
use std::f64::consts::FRAC_1_SQRT_2;

use num_rational::BigRational;

use symrs::math::{SYMBOL_ASSUMPTION_DOMAIN_PREDICATE, SymbolAssumptionKind};
use symrs::real_geometry::CadLimits;
use symrs::{
    DomainCondition, Expr, RealAlgebraic, Symbol, SymbolicExprMatrix, cos, simplify_full,
    substitute,
};
use symrs_control::ControlError;
use symrs_control::nonlinear::{FeedbackLinearizationError, feedback_linearize};
use symrs_control::riccati::solve_lqr;
use symrs_control::routh::RouthTable;
use symrs_control::state_space::StateSpace;

#[test]
fn positive_symbolic_damping_is_uniformly_hurwitz() {
    let a = positive("a");
    let table = RouthTable::new(&[n(1), a, n(1)]).unwrap();
    assert!(table.is_hurwitz().unwrap());
    let region = table.stability_region().unwrap();
    assert!(
        region
            .evaluate(&sample([("a", 1)]), CadLimits::default())
            .unwrap()
    );
    assert!(
        !region
            .evaluate(&sample([("a", -1)]), CadLimits::default())
            .unwrap()
    );

    // Without a declared sign the same polynomial is not uniformly Hurwitz.
    let plain = RouthTable::new(&[n(1), Expr::symbol("a"), n(1)]).unwrap();
    assert!(!plain.is_hurwitz().unwrap());
}

#[test]
fn positive_symbolic_scalar_weight_gets_closed_form_lqr() {
    let q = positive("q");
    let solution = solve_lqr(
        &matrix([[n(0)]]),
        &matrix([[n(1)]]),
        &matrix([[q.clone()]]),
        &matrix([[n(1)]]),
    )
    .unwrap();
    let expected = Expr::pow_rational(q, half()).unwrap();
    let p = solution.riccati_matrix().entry(0, 0).unwrap();
    let gain = solution.feedback_gain().entry(0, 0).unwrap();
    assert_eq!(p.without_conditions(), expected.without_conditions());
    assert_eq!(gain.without_conditions(), expected.without_conditions());
    assert!(!solution.riccati_matrix().domain_conditions().is_empty());
    assert!(
        solution
            .riccati_matrix()
            .domain_conditions()
            .iter()
            .any(|condition| matches!(
                condition,
                DomainCondition::Predicate { name, args }
                    if name.as_ref() == SYMBOL_ASSUMPTION_DOMAIN_PREDICATE
                        && args
                            .first()
                            .and_then(Expr::as_symbol)
                            .is_some_and(|symbol| symbol.name() == "q")
            ))
    );

    let plain = solve_lqr(
        &matrix([[n(0)]]),
        &matrix([[n(1)]]),
        &matrix([[Expr::symbol("q")]]),
        &matrix([[n(1)]]),
    );
    assert!(matches!(plain, Err(ControlError::ParameterizedCare)));
}

#[test]
fn trigonometric_decoupling_is_accepted_on_its_regular_domain() {
    let states = [Symbol::new("x"), Symbol::new("v")];
    let command = Symbol::new("w");
    let x = Expr::symbol("x");
    let v = Expr::symbol("v");
    let f = [v, n(0)];
    let g = [n(0), cos(x.clone())];
    let feedback = feedback_linearize(&states, &f, &g, &x, &command).unwrap();
    assert_eq!(feedback.relative_degree(), 2);
    assert_eq!(
        feedback.decoupling_coefficient().without_conditions(),
        cos(x.clone())
    );
    let law = feedback.control_law();
    assert_eq!(
        law.without_conditions(),
        Expr::mul([Expr::symbol("w"), Expr::pow(cos(x.clone()), -1).unwrap()]).without_conditions()
    );

    // A non-rational coefficient with an unresolved origin guard fails closed.
    let singular = [
        n(0),
        Expr::mul([cos(x.clone()), Expr::pow(x.clone(), -1).unwrap()]),
    ];
    assert!(matches!(
        feedback_linearize(&states, &f, &singular, &x, &command),
        Err(FeedbackLinearizationError::UndecidableRelativeDegree(2)),
    ));
    assert!(
        law.domain_conditions()
            .contains(&DomainCondition::NonZero(cos(x)))
    );
    assert!(feedback.closed_loop_residual(law).unwrap().is_zero());
}

#[test]
fn stability_region_keeps_removable_coefficient_hole() {
    let k = Expr::symbol("k");
    let ratio = Expr::integer(1).with_domain_condition(DomainCondition::NonZero(k));
    let table = RouthTable::new(&[n(1), n(1), ratio]).unwrap();
    let region = table.stability_region().unwrap();
    assert!(
        region
            .evaluate(&sample([("k", 2)]), CadLimits::default())
            .unwrap()
    );
    assert!(
        !region
            .evaluate(&sample([("k", 0)]), CadLimits::default())
            .unwrap()
    );
    assert!(table.is_hurwitz().unwrap());
    assert_eq!(table.stability_inequalities().len(), 2);
}

#[test]
fn bode_magnitude_of_first_order_plant_is_exact_real() {
    let s = Symbol::new("s");
    let plant = StateSpace::new(
        matrix([[n(-1)]]),
        matrix([[n(1)]]),
        matrix([[n(1)]]),
        matrix([[n(0)]]),
    )
    .unwrap();
    let value = plant
        .magnitude_response(&s, &Expr::symbol("w"))
        .unwrap()
        .entry(0, 0)
        .unwrap();
    let w = Expr::symbol("w");
    let norm = Expr::add([n(1), Expr::pow(w.clone(), 2).unwrap()]);
    let expected = Expr::pow_rational(norm, BigRational::new((-1).into(), 2.into())).unwrap();
    assert_eq!(value.without_conditions(), expected.without_conditions());
    let imaginary_frequency =
        Expr::mul([Expr::exact_constant(symrs::ExactConstant::ImaginaryUnit), w]);
    assert!(
        value
            .domain_conditions()
            .contains(&DomainCondition::NonZero(Expr::add([
                n(1),
                imaginary_frequency,
            ])))
    );
    let precision = symrs::math::BinaryPrecision::new(192).unwrap();
    let bindings = BTreeMap::from([(
        Symbol::new("w"),
        symrs::math::HighPrecisionReal::from_f64(1.0, precision).unwrap(),
    )]);
    let numeric = symrs::CompiledEvaluator::compile(&value)
        .unwrap()
        .evaluate_binary64(&bindings)
        .unwrap();
    assert!((numeric - FRAC_1_SQRT_2).abs() < 1e-12);
}

#[test]
fn bode_magnitude_rejects_a_zero_frequency_pole() {
    let s = Symbol::new("s");
    let w = Expr::symbol("w");
    let integrator = StateSpace::new(
        matrix([[n(0)]]),
        matrix([[n(1)]]),
        matrix([[n(1)]]),
        matrix([[n(0)]]),
    )
    .unwrap();
    let value = integrator
        .magnitude_response(&s, &w)
        .unwrap()
        .entry(0, 0)
        .unwrap();
    let at = |frequency: f64| {
        let precision = symrs::math::BinaryPrecision::new(192).unwrap();
        let bindings = BTreeMap::from([(
            Symbol::new("w"),
            symrs::math::HighPrecisionReal::from_f64(frequency, precision).unwrap(),
        )]);
        symrs::CompiledEvaluator::compile(&value)
            .unwrap()
            .evaluate_binary64(&bindings)
    };
    assert!(at(1.0).is_ok());
    assert!(at(0.0).is_err());
}

#[test]
#[allow(clippy::mutable_key_type)] // Expr keys only cache their derived hash.
fn bode_magnitude_of_second_order_plant_matches_resonance() {
    let s = Symbol::new("s");
    let w = Expr::symbol("w");
    let zeta = Expr::rational(1, 2).unwrap();
    let damping = Expr::mul([n(-4), zeta]);
    let plant = StateSpace::new(
        matrix([[n(0), n(1)], [n(-4), damping]]),
        matrix([[n(0)], [n(1)]]),
        matrix([[n(4), n(0)]]),
        matrix([[n(0)]]),
    )
    .unwrap();
    let value = plant
        .magnitude_response(&s, &w)
        .unwrap()
        .entry(0, 0)
        .unwrap();
    let substitution = HashMap::from([(w, Expr::integer(2))]);
    let at_resonance = simplify_full(&substitute(&value, &substitution).unwrap(), None);
    assert_eq!(at_resonance, n(1));
}

#[test]
fn integer_symbol_assumptions_are_rejected_not_dropped() {
    for code in [
        Expr::integer(SymbolAssumptionKind::Integer.encode(true)),
        Expr::rational(1, 2).unwrap(),
    ] {
        let k = Expr::symbol("k").with_domain_condition(DomainCondition::predicate(
            SYMBOL_ASSUMPTION_DOMAIN_PREDICATE,
            [Expr::symbol("k"), code],
        ));
        let table = RouthTable::new(&[n(1), k, n(1)]).unwrap();
        assert!(matches!(
            table.is_hurwitz(),
            Err(ControlError::UnsupportedPredicate(_))
        ));
    }
}

#[test]
fn empty_coefficient_domain_is_not_vacuously_hurwitz() {
    let zero_guard =
        Expr::integer(1).with_domain_condition(DomainCondition::NonZero(Expr::integer(0)));
    let table = RouthTable::new(&[n(1), n(1), zero_guard]).unwrap();
    assert!(!table.is_hurwitz().unwrap());
}

#[test]
fn contradictory_lqr_domain_does_not_accept_a_candidate() {
    let q = Expr::symbol("q")
        .with_domain_condition(DomainCondition::predicate(
            SYMBOL_ASSUMPTION_DOMAIN_PREDICATE,
            [
                Expr::symbol("q"),
                Expr::integer(SymbolAssumptionKind::Positive.encode(true)),
            ],
        ))
        .with_domain_condition(DomainCondition::predicate(
            SYMBOL_ASSUMPTION_DOMAIN_PREDICATE,
            [
                Expr::symbol("q"),
                Expr::integer(SymbolAssumptionKind::Negative.encode(true)),
            ],
        ));
    let result = solve_lqr(
        &matrix([[n(0)]]),
        &matrix([[n(1)]]),
        &matrix([[q]]),
        &matrix([[n(1)]]),
    );
    assert!(matches!(result, Err(ControlError::ParameterizedCare)));
}

fn positive(name: &str) -> Expr {
    let symbol = Expr::symbol(name);
    symbol.with_domain_condition(DomainCondition::predicate(
        SYMBOL_ASSUMPTION_DOMAIN_PREDICATE,
        [
            Expr::symbol(name),
            Expr::integer(SymbolAssumptionKind::Positive.encode(true)),
        ],
    ))
}

fn n(value: i32) -> Expr {
    Expr::integer(value)
}

fn half() -> BigRational {
    BigRational::new(1.into(), 2.into())
}

fn matrix<const M: usize, const N: usize>(entries: [[Expr; N]; M]) -> SymbolicExprMatrix {
    SymbolicExprMatrix::from_rows(entries.into_iter().map(Vec::from).collect()).unwrap()
}

fn sample<const N: usize>(pairs: [(&str, i32); N]) -> [(Symbol, RealAlgebraic); N] {
    pairs.map(|(symbol, value)| {
        (
            Symbol::new(symbol),
            RealAlgebraic::from_rational(BigRational::from_integer(value.into())).unwrap(),
        )
    })
}
