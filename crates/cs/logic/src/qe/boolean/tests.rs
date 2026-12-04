use super::*;
use symrs::math::logic::{entails as sat_entails, is_equivalent};

#[test]
fn existential_strategy_responds_to_the_universal_move() {
    let formula = QbfFormula::ForAll(
        "x".into(),
        Box::new(QbfFormula::Exists(
            "y".into(),
            Box::new(QbfFormula::Matrix(
                BoolExpr::var("x").equivalent(BoolExpr::var("y")),
            )),
        )),
    );
    let l = LogicLimits::default();
    let mut decision = decide_qbf(&formula, &l).unwrap();
    assert!(decision.value && verify_qbf_certificate(&formula, &decision, &l).unwrap());
    let QbfStrategy::Moves(branches) = &mut decision.strategy else {
        panic!("expected universal replies")
    };
    branches.swap(0, 1);
    assert!(!verify_qbf_certificate(&formula, &decision, &l).unwrap());
    let QbfStrategy::Moves(branches) = &mut decision.strategy else {
        unreachable!()
    };
    branches.swap(0, 1);
    let QbfStrategy::Moves(choices) = &mut branches[0].1 else {
        unreachable!()
    };
    choices[0].0 = 1;
    assert!(!verify_qbf_certificate(&formula, &decision, &l).unwrap());
}

#[test]
fn false_games_nested_shadowing_and_free_input() {
    use QbfFormula::*;
    let x = || Matrix(BoolExpr::var("x"));
    let formula = ForAll(
        "x".into(),
        Box::new(And(vec![Exists("x".into(), Box::new(x())), x()])),
    );
    let l = LogicLimits::default();
    let decision = decide_qbf(&formula, &l).unwrap();
    assert!(!decision.value && verify_qbf_certificate(&formula, &decision, &l).unwrap());
    let not = Not(Box::new(formula));
    let proof = decide_qbf(&not, &l).unwrap();
    assert!(proof.value && verify_qbf_certificate(&not, &proof, &l).unwrap());
    let open = Or(vec![Matrix(BoolExpr::True), x()]);
    assert!(matches!(
        decide_qbf(&open, &l),
        Err(LogicError::InvalidInput(_))
    ));
    for (f, v) in [(And(vec![]), true), (Or(vec![]), false)] {
        let p = decide_qbf(&f, &l).unwrap();
        assert_eq!(p.value, v);
        assert!(verify_qbf_certificate(&f, &p, &l).unwrap());
    }
}

#[test]
fn projection_is_strongest_and_verified_with_independent_cdcl() {
    let (a, b, p, q) = (
        BoolExpr::var("a"),
        BoolExpr::var("b"),
        BoolExpr::var("p"),
        BoolExpr::var("q"),
    );
    let xor = BoolExpr::xor([p.clone(), q.clone()]);
    let premise = BoolExpr::and([a.clone(), a.equivalent(xor.clone())]);
    let conclusion = BoolExpr::or([b, xor.clone()]);
    let l = LogicLimits::default();
    let i = craig_interpolant(&premise, &conclusion, &l).unwrap();
    assert!(sat_entails(&premise, &i) && sat_entails(&i, &conclusion));
    assert!(is_equivalent(&i, &xor));
    assert!(!verify_interpolant(&premise, &conclusion, &premise, &l).unwrap());
    assert!(!verify_interpolant(&premise, &conclusion, &p, &l).unwrap());
}

#[test]
fn no_shared_variables_and_resource_exhaustion_are_distinct() {
    let l = LogicLimits::default();
    let p = BoolExpr::var("p");
    let q = BoolExpr::var("q");
    assert_eq!(
        craig_interpolant(&BoolExpr::and([p.clone(), !p.clone()]), &q, &l).unwrap(),
        BoolExpr::False
    );
    assert_eq!(
        craig_interpolant(&p, &BoolExpr::or([q.clone(), !q.clone()]), &l).unwrap(),
        BoolExpr::True
    );
    assert!(matches!(
        craig_interpolant(&p, &q, &l),
        Err(LogicError::InvalidInput(_))
    ));
    let tiny = LogicLimits { max_steps: 1, ..l };
    assert!(matches!(
        craig_interpolant(&p, &p, &tiny),
        Err(LogicError::LimitExceeded(_))
    ));
}

fn truth_table(mask: u8, x: &str, y: &str) -> BoolExpr {
    BoolExpr::or((0..4).filter(|row| (mask >> row) & 1 == 1).map(|row| {
        let literal = |name, bit| {
            if bit {
                BoolExpr::var(name)
            } else {
                !BoolExpr::var(name)
            }
        };
        BoolExpr::and([literal(x, row & 2 != 0), literal(y, row & 1 != 0)])
    }))
}

#[test]
fn alternating_game_certificates_agree_with_every_binary_truth_table() {
    fn quantify(existential: bool, name: &str, body: QbfFormula) -> QbfFormula {
        if existential {
            QbfFormula::Exists(name.into(), Box::new(body))
        } else {
            QbfFormula::ForAll(name.into(), Box::new(body))
        }
    }
    let l = LogicLimits::default();
    for mask in 0..16 {
        for qx in [true, false] {
            for qy in [true, false] {
                let inner = |x| (0..2).any(|y| (mask & (1u8 << (2 * x + y)) != 0u8) == qy) == qy;
                let truth = (0..2).any(|x| inner(x) == qx) == qx;
                let sentence = quantify(
                    qx,
                    "x",
                    quantify(qy, "y", QbfFormula::Matrix(truth_table(mask, "x", "y"))),
                );
                let result = decide_qbf(&sentence, &l).unwrap();
                assert_eq!(result.value, truth);
                assert!(verify_qbf_certificate(&sentence, &result, &l).unwrap());
            }
        }
    }
}

#[test]
fn all_two_by_two_projections_agree_with_cdcl() {
    let l = LogicLimits::default();
    for left in 0..16 {
        let a = truth_table(left, "common", "hidden_a");
        for right in 0..16 {
            let b = truth_table(right, "common", "hidden_b");
            if sat_entails(&a, &b) {
                let i = craig_interpolant(&a, &b, &l).unwrap();
                assert!(sat_entails(&a, &i) && sat_entails(&i, &b));
                assert!(i.free_vars().iter().all(|v| v == "common"));
            } else {
                assert!(matches!(
                    craig_interpolant(&a, &b, &l),
                    Err(LogicError::InvalidInput(_))
                ));
            }
        }
    }
}
