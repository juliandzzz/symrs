use symrs::{Expr, Symbol};

use super::*;
use crate::smt::{Formula, SmtBackend, SmtLimits};

const BACKENDS: [SmtBackend; 2] = [SmtBackend::Cad, SmtBackend::Nlsat];

#[test]
fn standard_script_lowers_exact_arithmetic_and_boolean_terms() {
    let input = r#"
        ; SMT-LIB metadata may contain parentheses and quotes.
        (set-info :source "sample (exact) ""demonstration""")
        (set-option :produce-models true)
        (set-logic QF_LRA)
        (declare-const |x rent; (local)| Real)
        (declare-fun y () Real)
        (declare-const p Bool)
        (declare-const unused Bool)
        (declare-const z Real)
        (assert (and
            (= |x rent; (local)| (/ (- 1) 3))
            (= y (- 1.25 (/ 2 4) 1))
            (< |x rent; (local)| y 0)
            (<= (- 1) |x rent; (local)| y)
            (> 0 y |x rent; (local)|)
            (>= y (- 0.25))
            (distinct |x rent; (local)| y 0)
            (or p false)
            (xor true false p true)
            (=> false true false)
            (not (distinct p true))
            (= p true (not false))))
        (check-sat)
        (get-model)
        (exit)
    "#;
    let script = parse_smtlib2(input).unwrap();
    assert_eq!(script.logic(), Some("QF_LRA"));
    assert_eq!(script.assertions().len(), 1);
    assert_eq!(script.declarations()["x rent; (local)"], SmtLib2Sort::Real);
    assert_eq!(script.declarations()["p"], SmtLib2Sort::Bool);
    assert!(script.check_sat());
    assert!(script.include_get_model());
    for backend in BACKENDS {
        let outcome = SmtSolver::default()
            .with_backend(backend)
            .solve_smtlib2(input)
            .unwrap();
        let model = outcome
            .model()
            .unwrap_or_else(|| panic!("{backend:?}: {outcome:?}"));
        assert!(
            model
                .satisfies(&script.assertions()[0], SmtLimits::default())
                .unwrap()
        );
        assert_eq!(model.proposition("p"), Some(true));
        assert_eq!(model.proposition("unused"), Some(false));
        assert!(model.real(&Symbol::new("z")).is_some());
    }
}

#[test]
fn let_bindings_are_simultaneous_and_shadow_lexically() {
    let input = r#"
        (declare-const x Real)
        (declare-fun a () Bool)
        (assert (= |x| 2))
        (assert (not a))
        (assert (let ((x 5) (snapshot x) (a true) (saved a))
            (and (= x 5) (= snapshot 2) a (not saved)
                 (let ((x (+ x snapshot)) (y x)) (= x (+ y 2))))))
    "#;
    let script = parse_smtlib2(input).unwrap();
    assert_eq!(script.logic(), None);
    assert!(!script.check_sat());
    for backend in BACKENDS {
        assert!(
            SmtSolver::default()
                .with_backend(backend)
                .solve_smtlib2(input)
                .unwrap()
                .is_sat()
        );
    }
    let bad = "(assert (let ((x 1) (y x)) (= x y)))";
    assert!(
        parse_smtlib2(bad)
            .unwrap_err()
            .to_string()
            .contains("undeclared symbol")
    );
}

#[test]
fn nonlinear_round_trip_retains_models_and_unsatisfiability() {
    let x = Expr::symbol("pos/x");
    let x_squared = Expr::pow(x.clone(), 2).unwrap();
    let p = Formula::Prop("paid ; gate".to_owned());
    let formula = vec![
        Formula::expr_eq(&x_squared, &Expr::integer(2)).unwrap(),
        Formula::expr_gt(&x, &Expr::integer(0)).unwrap(),
        Formula::Iff(Box::new(p.clone()), Box::new(Formula::True)),
    ];
    let input = export_smtlib2(&formula, "QF_NRA", true).unwrap();
    assert!(input.starts_with("(set-logic QF_NRA)"));
    assert!(input.contains("(set-option :produce-models true)"));
    assert!(input.contains("(declare-const |paid ; gate| Bool)"));
    assert!(input.ends_with("(check-sat)\n(get-model)\n"));
    assert!(!input.contains("(^ "));
    let powers = "(set-logic QF_NRA)(declare-fun x () Real)(assert (= (^ x 2) 2))(assert (< x 0))(check-sat)";
    let impossible = format!(
        "{}(assert false)(check-sat)",
        input.split_once("(check-sat)").unwrap().0
    );
    for backend in BACKENDS {
        let solver = SmtSolver::default().with_backend(backend);
        let result = solver.solve_smtlib2(&input).unwrap();
        let model = result
            .model()
            .unwrap_or_else(|| panic!("{backend:?}: {result:?}"));
        for assertion in &formula {
            assert!(model.satisfies(assertion, SmtLimits::default()).unwrap());
        }
        model
            .real(&Symbol::new("pos/x"))
            .unwrap()
            .verify_certificate()
            .unwrap();
        assert!(solver.solve_smtlib2(&impossible).unwrap().is_unsat());
        assert!(solver.solve_smtlib2(powers).unwrap().is_sat());
    }
}

#[test]
fn large_powers_use_standard_let_without_symbol_capture() {
    let x = Expr::symbol("symrs.pow0");
    let power = Expr::pow(x, u32::MAX).unwrap();
    let formula = Formula::expr_eq(&power, &Expr::integer(1)).unwrap();
    let text = export_smtlib2(std::slice::from_ref(&formula), "QF_NRA", false).unwrap();
    assert!(text.len() < 4_000);
    assert!(text.contains("(let ((symrs.pow0 symrs.pow0))"));
    assert_eq!(parse_smtlib2(&text).unwrap().assertions(), &[formula]);
}

#[test]
fn exported_rational_coefficients_remain_exact() {
    let inp = "(set-logic QF_LRA)(declare-const x Real)(assert (= (* (/ (- 1) 7) x) 0.3))";
    let parsed = parse_smtlib2(inp).unwrap();
    let text = export_smtlib2(parsed.assertions(), "QF_LRA", false).unwrap();
    assert!(text.contains("(- (/ 1 7))"));
    assert_eq!(
        parse_smtlib2(&text).unwrap().assertions(),
        parsed.assertions()
    );
}

#[test]
fn unsupported_or_malformed_input_is_not_silently_solved() {
    let scripts = [
        "(set-logic QF_UF)",
        "(declare-const x Real)(set-logic QF_LRA)",
        "(declare-const x Bool)(declare-fun |x| () Real)",
        "(declare-fun f (Real) Real)",
        "(declare-const i Int)",
        "(declare-const |bad\\name| Real)",
        "(declare-const |unclosed Real)",
        r#"(set-info :source "unclosed)"#,
        "(assert (= 1 x))",
        "(assert (= 1 true))",
        "(assert (not 1))",
        "(assert (+ 1 2))",
        "(assert (and true))",
        "(assert (= (/ 1 0) 0))",
        "(declare-const x Real)(assert (= (/ x x) 1))",
        "(assert (= (^ 3 (- 1)) 0))",
        "(set-logic QF_LRA)(declare-const x Real)(assert (= (* x x) 4))",
        "(assert (let ((x true) (|x| false)) x))",
        "(assert (let () true))",
        "(check-sat)(assert false)",
        "(check-sat)(check-sat)",
        "(get-model)(check-sat)",
        "(set-option :produce-models false)(check-sat)(get-model)",
        "(set-option :global-declarations true)",
        "(push 1)",
        "(exit)(assert false)",
        "(assert (not true)",
        "(assert true))",
    ];
    for script in scripts {
        assert!(parse_smtlib2(script).is_err(), "accepted {script:?}");
        assert!(
            SmtSolver::default().solve_smtlib2(script).is_err(),
            "solved {script:?}"
        );
    }
    let nested = format!("(assert {}true{})", "(not ".repeat(300), ")".repeat(300));
    assert!(parse_smtlib2(&nested).is_err());
}

#[test]
fn exporter_rejects_names_and_logics_it_cannot_preserve() {
    let x = Expr::symbol("x");
    let x_nonzero = Formula::expr_ne(&x, &Expr::integer(0)).unwrap();
    assert!(matches!(
        export_smtlib2(&[x_nonzero, Formula::Prop("x".into())], "QF_NRA", false),
        Err(SmtLib2Error::SortConflict(name)) if name == "x"
    ));
    for name in ["x|y", "back\\slash", "true"] {
        assert!(matches!(
            export_smtlib2(&[Formula::Prop(name.into())], "QF_NRA", false),
            Err(SmtLib2Error::Symbol(_))
        ));
    }
    let quadratic = Formula::expr_eq(&Expr::pow(x, 2).unwrap(), &Expr::integer(1)).unwrap();
    assert!(matches!(
        export_smtlib2(&[quadratic], "QF_LRA", false),
        Err(SmtLib2Error::Nonlinear)
    ));
    assert!(matches!(
        export_smtlib2(&[], "QF_BV", false),
        Err(SmtLib2Error::Logic(_))
    ));
}

#[test]
fn search_limits_report_unknown_not_input_errors() {
    let solver = SmtSolver::new(SmtLimits::new(0, 0, Default::default()));
    assert!(
        solver
            .solve_smtlib2("(assert true)(check-sat)")
            .unwrap()
            .is_unknown()
    );
}
