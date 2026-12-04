use super::*;
use ModalFormula::{Box as Necessity, Diamond, Iff, Imp, Not, Or, Top};
use SequentLogic::{Classical, Intuitionistic, K, S4, S5, T};

fn model<const N: usize>(rows: [[bool; N]; N], atoms: [&[&str]; N]) -> KripkeModel {
    KripkeModel {
        accessibility: rows.into_iter().map(Vec::from).collect(),
        valuations: atoms
            .into_iter()
            .map(|names| names.iter().map(|&name| name.to_owned()).collect())
            .collect(),
        root: 0,
    }
}

#[test]
fn frame_checks_distinguish_the_logics() {
    let limits = LogicLimits::default();
    let dead_end = model([[false]], [&[]]);
    let nontransitive = model(
        [[true, true, false], [true, true, true], [false, true, true]],
        [&[], &[], &[]],
    );
    let preorder = model([[true, true], [false, true]], [&[], &["p"]]);
    let equivalence = model([[true, true], [true, true]], [&[], &["p"]]);
    for (frame, logic, expected) in [
        (&dead_end, Classical, true),
        (&dead_end, K, true),
        (&dead_end, T, false),
        (&nontransitive, T, true),
        (&nontransitive, S4, false),
        (&nontransitive, S5, false),
        (&nontransitive, Intuitionistic, false),
        (&preorder, S4, true),
        (&preorder, S5, false),
        (&preorder, Intuitionistic, true),
        (&equivalence, S5, true),
        (&equivalence, Intuitionistic, false),
    ] {
        assert_eq!(verify_frame(frame, logic, &limits), Ok(expected));
    }
    assert!(matches!(
        evaluate_kripke(&Top, &equivalence, 0, Intuitionistic, &limits),
        Err(LogicError::InvalidInput(_))
    ));
    let absurdity = Sequent {
        antecedent: vec![],
        succedent: vec![],
    };
    assert_eq!(
        verify_countermodel(&absurdity, &equivalence, Intuitionistic, &limits),
        Ok(false)
    );
}

#[test]
fn intuitionistic_implication_negation_and_equivalence_consider_future_worlds() {
    let limits = LogicLimits::default();
    let frame = model([[true, true], [false, true]], [&[], &["p"]]);
    let p = || Box::new(ModalFormula::Atom("p".into()));
    let q = || Box::new(ModalFormula::Atom("q".into()));
    let excluded_middle = Or(p(), Box::new(Not(p())));
    for formula in [
        Not(p()),
        Imp(p(), q()),
        Iff(p(), q()),
        excluded_middle.clone(),
    ] {
        assert_eq!(
            evaluate_kripke(&formula, &frame, 0, Intuitionistic, &limits),
            Ok(false)
        );
        assert_eq!(
            evaluate_kripke(&formula, &frame, 0, Classical, &limits),
            Ok(true)
        );
    }
    assert_eq!(
        evaluate_kripke(&excluded_middle, &frame, 1, Intuitionistic, &limits),
        Ok(true)
    );
}

#[test]
fn modal_refutation_uses_the_designated_world_and_all_sequent_formulas() {
    let limits = LogicLimits::default();
    let mut frame = model([[false, true], [false, false]], [&["p"], &[]]);
    frame.root = 1;
    let p = || Box::new(ModalFormula::Atom("p".into()));
    let mut sequent = Sequent {
        antecedent: vec![Top, Necessity(p())],
        succedent: vec![Diamond(p()), *p()],
    };
    assert_eq!(verify_countermodel(&sequent, &frame, K, &limits), Ok(true));
    sequent.succedent.push(Top);
    assert_eq!(verify_countermodel(&sequent, &frame, K, &limits), Ok(false));
    sequent.succedent.truncate(2);
    sequent.antecedent.push(Diamond(Box::new(Top)));
    assert_eq!(verify_countermodel(&sequent, &frame, K, &limits), Ok(false));
    assert_eq!(
        evaluate_kripke(&Necessity(p()), &frame, 0, K, &limits),
        Ok(false)
    );
    assert_eq!(
        evaluate_kripke(&Diamond(Box::new(Top)), &frame, 0, K, &limits),
        Ok(true)
    );
}

#[test]
fn malformed_models_and_worlds_are_errors() {
    let limits = LogicLimits::default();
    let valid = model([[false]], [&[]]);
    assert!(matches!(
        evaluate_kripke(&Top, &valid, 1, K, &limits),
        Err(LogicError::InvalidInput(_))
    ));
    for malformed in [
        model([], []),
        KripkeModel {
            accessibility: vec![vec![]],
            ..valid.clone()
        },
        KripkeModel {
            valuations: vec![],
            ..valid.clone()
        },
        KripkeModel { root: 1, ..valid },
    ] {
        assert!(matches!(
            verify_frame(&malformed, K, &limits),
            Err(LogicError::InvalidInput(_))
        ));
    }
}

#[test]
fn frame_and_evaluation_work_are_budgeted() {
    let frame = model([[true; 4]; 4], [&["p"], &[], &[], &[]]);
    let mut limits = LogicLimits {
        max_nodes: 16,
        ..LogicLimits::default()
    };
    assert!(matches!(
        verify_frame(&frame, K, &limits),
        Err(LogicError::LimitExceeded(_))
    ));
    limits.max_nodes = 17;
    limits.max_steps = 8;
    assert_eq!(verify_frame(&frame, T, &limits), Ok(true));
    assert!(matches!(
        verify_frame(&frame, S4, &limits),
        Err(LogicError::LimitExceeded(_))
    ));
    assert!(matches!(
        evaluate_kripke(&Necessity(Box::new(Top)), &frame, 0, K, &limits),
        Err(LogicError::LimitExceeded(_))
    ));
}
