//! Cross-check independent calculus and semialgebraic certificate engines.
use std::collections::HashMap;

use num_rational::BigRational;
use symrs_algebra::Polynomial;
use symrs_core::{Expr, Symbol, substitute, sym};
use symrs_integrate::{IntegrateOutcome, integrate};
use symrs_tcs::{
    TcsLimits,
    algorithms::master_theorem,
    proof_complexity::{
        PositivstellensatzCertificate, SosConstraints, SosPreorderTerm, WeightedSquare,
    },
};
use symrs_verify::sos::{SosOptions, putinar_certificate};

#[test]
fn akra_bazzi_critical_integral_matches_rule_based_calculus() {
    let x = Symbol::new("x");
    let t = Symbol::new("t");
    let log_x = Expr::apply("log", [Expr::from(&x)]);
    let toll = Expr::mul([Expr::from(&x), log_x.clone()]);
    let two = BigRational::from_integer(2.into());
    let limits = TcsLimits::default();
    let result = master_theorem(two.clone(), two, &toll, &x, &limits).unwrap();
    // The change t=log(u) gives t dt, with lower endpoint zero.
    let oracle = integrate(&Expr::from(&t), &t, &Default::default()).unwrap();
    let IntegrateOutcome::Solved(primitive) = oracle.outcome() else {
        panic!("expected a polynomial primitive");
    };
    let at = |v| substitute(primitive, &HashMap::from([(Expr::from(&t), v)])).unwrap();
    let definite = Expr::add([
        at(log_x),
        Expr::mul([Expr::integer(-1), at(Expr::integer(0))]),
    ]);
    assert_eq!(
        result
            .akra_bazzi_integral(&x, &Symbol::new("p"), &limits)
            .unwrap(),
        definite
    );
}

#[test]
fn replays_independently_generated_putinar_witness_and_rejects_mutation() {
    let (x, y) = (sym("x"), sym("y"));
    let disk = Expr::add([
        Expr::integer(1),
        Expr::mul([Expr::integer(-1), x.clone(), x.clone()]),
        Expr::mul([Expr::integer(-1), y.clone(), y.clone()]),
    ]);
    let target =
        Polynomial::from_expr(&Expr::add([disk.clone(), Expr::mul([x, y.clone()])])).unwrap();
    let inequalities = [Polynomial::from_expr(&disk).unwrap()];
    let equalities = [Polynomial::from_expr(&y).unwrap()];
    let constraints = SosConstraints {
        equalities: &equalities,
        inequalities: &inequalities,
    };
    let putinar = putinar_certificate(
        &target,
        &inequalities,
        &equalities,
        2,
        SosOptions::default(),
    )
    .unwrap()
    .unwrap();
    let squares = std::iter::once(putinar.sigma0()).chain(putinar.inequality_multipliers());
    let mut witness = PositivstellensatzCertificate {
        equality_cofactors: putinar.equality_multipliers().to_vec(),
        terms: squares
            .enumerate()
            .map(|(i, sigma)| SosPreorderTerm {
                inequalities: i.checked_sub(1).into_iter().collect(),
                squares: sigma
                    .weighted_squares()
                    .iter()
                    .cloned()
                    .map(|(weight, polynomial)| WeightedSquare { weight, polynomial })
                    .collect(),
            })
            .collect(),
    };
    assert!(
        witness
            .verify(&target, constraints, 2, Default::default())
            .unwrap()
    );
    witness.equality_cofactors[0] = Polynomial::zero();
    assert!(
        !witness
            .verify(&target, constraints, 2, Default::default())
            .unwrap()
    );
}
