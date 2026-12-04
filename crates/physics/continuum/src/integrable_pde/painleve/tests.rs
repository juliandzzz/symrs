use num_rational::BigRational;
use symrs_algebra::Polynomial;
use symrs_core::Expr;

use super::{
    DifferentialMonomial, LaurentCompatibility, PainleveError, RecurrenceExclusion,
    analyze_kruskal_poles,
};
use crate::symbolic::{integer, ratio};

#[test]
fn kdv_dominant_balance_and_laurent_compatibility() {
    let terms = [monomial(6, &[0, 1]), monomial(1, &[3])];
    let balances = analyze_kruskal_poles(&terms, 6).expect("KdV analysis");
    let [balance] = balances.as_slice() else {
        panic!("expected one balance")
    };
    assert_eq!(balance.power(), &rational(-2));
    assert_eq!(balance.dominant_exponent(), &rational(-5));
    assert!(!balance.has_nonrational_amplitudes());
    let a = Expr::symbol("a");
    assert_polynomial(
        balance.leading_polynomial(),
        -integer(12) * &a * (&a + integer(2)),
    );
    let [branch] = balance.branches() else {
        panic!("expected one nonzero branch")
    };
    assert_eq!(branch.amplitude(), &rational(-2));
    let r = Expr::symbol("r");
    assert_polynomial(
        branch.resonance_polynomial(),
        (&r + integer(1)) * (&r - integer(4)) * (&r - integer(6)),
    );
    assert_eq!(branch.rational_resonances(), &[-1, 4, 6].map(rational));
    assert!(!branch.has_nonrational_resonances());
    let LaurentCompatibility::Compatible { coefficients } = branch.compatibility() else {
        panic!(
            "expected compatibility through both resonances: {:?}",
            branch.compatibility()
        );
    };
    assert_eq!(
        coefficients,
        &[
            integer(-2),
            integer(0),
            ratio(1, 6) * Expr::symbol("xi[1]"),
            integer(0),
            Expr::symbol("a4[0]"),
            ratio(1, 36) * Expr::symbol("xi[2]"),
            Expr::symbol("a6[0]"),
        ]
    );
}

#[test]
fn kdv_burgers_viscosity_obstructs_the_sixth_resonance() {
    let terms = [monomial(6, &[1, 0]), monomial(1, &[3]), monomial(1, &[2])];
    let balances = analyze_kruskal_poles(&terms, 6).expect("KdV–Burgers analysis");
    let [balance] = balances.as_slice() else {
        panic!("expected one balance")
    };
    let [branch] = balance.branches() else {
        panic!("expected one branch")
    };
    assert_eq!(branch.rational_resonances(), &[-1, 4, 6].map(rational));
    let LaurentCompatibility::Obstructed {
        resonance,
        residual,
    } = branch.compatibility()
    else {
        panic!(
            "expected failed compatibility: {:?}",
            branch.compatibility()
        );
    };
    assert_eq!(*resonance, 6);
    let expected =
        integer(8) * Expr::symbol("a4[0]") + ratio(3, 10) * Expr::symbol("xi[2]") + ratio(1, 9375);
    assert_eq!(polynomial(residual), polynomial(&expected));
}

#[test]
fn nonlinear_perturbation_has_certified_irrational_resonances() {
    let terms = [
        monomial(-5, &[0, 0, 1]),
        monomial(1, &[1, 1]),
        monomial(1, &[3]),
    ];
    let balances = analyze_kruskal_poles(&terms, 12).expect("exact analysis");
    let [balance] = balances.as_slice() else {
        panic!("expected one balance")
    };
    assert_eq!(balance.power(), &rational(-1));
    let [negative, positive] = balance.branches() else {
        panic!("expected two branches")
    };
    assert_eq!(
        negative.amplitude(),
        &BigRational::new((-6).into(), 5.into())
    );
    assert_eq!(positive.amplitude(), &rational(1));
    let r = Expr::symbol("r");
    assert_polynomial(
        positive.resonance_polynomial(),
        (&r + integer(1)) * (&r * &r - integer(7) * &r + integer(11)),
    );
    assert_eq!(positive.rational_resonances(), &[rational(-1)]);
    assert!(positive.has_nonrational_resonances());
    assert_eq!(
        positive.compatibility(),
        &LaurentCompatibility::NotChecked(RecurrenceExclusion::NonintegerResonance)
    );
}

#[test]
fn exact_rational_input_merges_identical_terms_before_balancing() {
    let terms = [
        DifferentialMonomial::new(&ratio(3, 2), &[0, 1]).expect("rational term"),
        DifferentialMonomial::new(&ratio(1, 2), &[1, 0]).expect("rational term"),
        monomial(1, &[3]),
        monomial(1, &[4]),
        monomial(-1, &[4]),
    ];
    let balances = analyze_kruskal_poles(&terms, 5).expect("exact analysis");
    let [balance] = balances.as_slice() else {
        panic!("expected one balance")
    };
    let [branch] = balance.branches() else {
        panic!("expected one branch")
    };
    assert_eq!(branch.amplitude(), &rational(-6));
    assert_eq!(branch.rational_resonances(), &[-1, 4, 6].map(rational));
    assert_eq!(
        branch.compatibility(),
        &LaurentCompatibility::NotChecked(RecurrenceExclusion::IndexLimit {
            highest: 6.into(),
            limit: 5
        })
    );
}

#[test]
fn fractional_leading_power_is_reported_without_a_laurent_recurrence() {
    let terms = [monomial(105, &[0, 0, 0]), monomial(8, &[3])];
    let balances = analyze_kruskal_poles(&terms, 8).expect("fractional balance");
    let [balance] = balances.as_slice() else {
        panic!("expected one balance")
    };
    assert_eq!(balance.power(), &BigRational::new((-3).into(), 2.into()));
    let [negative, positive] = balance.branches() else {
        panic!("expected two branches")
    };
    assert_eq!(negative.amplitude(), &rational(-1));
    assert_eq!(positive.amplitude(), &rational(1));
    for branch in [negative, positive] {
        assert_eq!(
            branch.compatibility(),
            &LaurentCompatibility::NotChecked(RecurrenceExclusion::FractionalLeadingPower)
        );
    }
}

#[test]
fn reports_irrational_leading_amplitudes_without_substituting_them() {
    let balances = analyze_kruskal_poles(&[monomial(-3, &[0, 0, 1]), monomial(1, &[3])], 6)
        .expect("exact analysis");
    let [balance] = balances.as_slice() else {
        panic!("expected one balance")
    };
    assert_eq!(balance.power(), &rational(-1));
    assert!(balance.has_nonrational_amplitudes());
    assert!(balance.branches().is_empty());
}

#[test]
fn a_multiple_leading_root_can_have_an_indeterminate_resonance_spectrum() {
    // u_t + (u_xx + u^2)^2 = 0. Its spatial linearization vanishes on the leading branch.
    let terms = [
        monomial(1, &[2, 2]),
        monomial(2, &[0, 0, 2]),
        monomial(1, &[0, 0, 0, 0]),
    ];
    let balances = analyze_kruskal_poles(&terms, 8).expect("exact analysis");
    let [balance] = balances.as_slice() else {
        panic!("expected one balance")
    };
    assert_eq!(balance.power(), &rational(-2));
    let [branch] = balance.branches() else {
        panic!("expected one branch")
    };
    assert_eq!(branch.amplitude(), &rational(-6));
    assert!(branch.resonance_polynomial().is_zero());
    assert!(branch.rational_resonances().is_empty());
    assert_eq!(
        branch.compatibility(),
        &LaurentCompatibility::NotChecked(RecurrenceExclusion::NonprincipalSpectrum)
    );
}

#[test]
fn rejects_out_of_scope_coefficients_and_spatial_order() {
    assert!(matches!(
        DifferentialMonomial::new(&Expr::symbol("c"), &[3]),
        Err(PainleveError::NonrationalCoefficient)
    ));
    assert!(matches!(
        analyze_kruskal_poles(&[monomial(1, &[0, 1])], 8),
        Err(PainleveError::SpatialOrderTooLow)
    ));
}

fn monomial(coefficient: i64, orders: &[u32]) -> DifferentialMonomial {
    DifferentialMonomial::new(&integer(coefficient), orders).expect("integer term")
}

fn rational(n: i64) -> BigRational {
    BigRational::from_integer(n.into())
}

fn assert_polynomial(actual: &Polynomial, expected: Expr) {
    assert_eq!(actual, &polynomial(&expected));
}

fn polynomial(expression: &Expr) -> Polynomial {
    Polynomial::from_expr(expression).expect("exact polynomial")
}
