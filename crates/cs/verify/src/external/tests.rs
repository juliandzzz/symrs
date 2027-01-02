use std::fmt::Write;
use std::time::Instant;

use num_rational::BigRational;
use num_traits::One;
use symrs::math::real_geometry::formula::RealFormula;
use symrs::math::real_geometry::{CadLimits, GeometryError};
use symrs::{Polynomial, Symbol};

use super::*;
use crate::certificates::{NullstellensatzCertificate, PositivstellensatzSosCertificate};
use crate::smt::BACKENDS;
use crate::test_support::{n, p, pow, sub, v};

const TIMEOUT: Duration = Duration::from_secs(30);

struct Mock<'a>(&'a str, Option<ProofCertificate>);

impl ExternalSmtBackend for Mock<'_> {
    fn name(&self) -> &str {
        "mock"
    }

    fn query(&self, script: &str, _: Duration) -> Result<ExternalSmtReply, ProcessError> {
        assert!(script.ends_with("(check-sat)\n(get-model)\n"));
        Ok(ExternalSmtReply {
            stdout: self.0.to_owned(),
            diagnostics: "mock transcript".into(),
            proof: self.1.clone().map(Box::new),
        })
    }
}

fn ask(formula: &SmtFormula, reply: &str) -> ExternalSmtOutcome {
    SmtSolver::default()
        .check_external(formula, "QF_NRA", &Mock(reply, None), TIMEOUT)
        .unwrap()
}

#[test]
fn exact_fractions_and_all_boolean_branches_are_checked() {
    let x = p(v("x rent"));
    let zero = Polynomial::zero();
    let third = SmtFormula::expr_eq(&v("x rent"), &symrs::Expr::rational(-1, 3).unwrap()).unwrap();
    let gate = SmtFormula::Prop("p".into());
    let formula = SmtFormula::And(vec![
        third,
        SmtFormula::Iff(Box::new(gate.clone()), Box::new(SmtFormula::lt(&x, &zero))),
        gate.clone().implies(SmtFormula::ne(&x, &zero)),
        SmtFormula::Or(vec![gate, SmtFormula::gt(&x, &zero)]),
    ]);
    let good =
        "sat\n(model (define-fun |x rent| () Real (- (/ 1.0 3.0))) (define-fun p () Bool true))";
    let ExternalSmtOutcome::VerifiedSat(model) = ask(&formula, good) else {
        panic!("fraction rejected")
    };
    assert_eq!(model.proposition("p"), Some(true));
    assert_eq!(
        model.real(&Symbol::new("x rent")).unwrap().exact_rational(),
        Some(BigRational::new((-1).into(), 3.into()))
    );
    for lie in [
        good.replace("3.0", "3.000000000000000001"),
        good.replace("true", "false"),
    ] {
        assert!(matches!(
            ask(&formula, &lie),
            ExternalSmtOutcome::UnverifiedSat { .. }
        ));
    }
    for dead in [
        SmtFormula::Prop("missing".into()),
        SmtFormula::gt(&x, &zero),
    ] {
        let query = SmtFormula::Or(vec![SmtFormula::True, dead]);
        assert!(matches!(
            ask(&query, "sat ()"),
            ExternalSmtOutcome::UnverifiedSat { .. }
        ));
    }
}

#[test]
fn exact_root_index_isolated_and_decimal_candidates_never_prove_irrational_equality() {
    let formula = SmtFormula::eq(&p(pow(v("x"), 2)), &p(n(2)))
        & SmtFormula::gt(&p(v("x")), &Polynomial::zero());
    let root = "sat ((define-fun x () Real (root-obj (+ (^ x 2) (- 2)) 2)))";
    assert!(matches!(
        ask(&formula, root),
        ExternalSmtOutcome::VerifiedSat(_)
    ));
    for bad in [
        root.replace(" 2)))", " 1)))"),
        root.replace(" 2)))", " 3)))"),
        "sat ((define-fun x () Real 1.4142135623730951?))".into(),
        "sat ((define-fun x () Real (/ 1 0)))".into(),
        "sat ((define-fun x () Real 1)(define-fun x () Real 2))".into(),
        "sat ((define-fun x () Real 1)) (error)".into(),
    ] {
        assert!(
            matches!(
                ask(&formula, &bad),
                ExternalSmtOutcome::UnverifiedSat { .. }
            ),
            "{bad}"
        );
    }
    let positive = SmtFormula::gt(&p(v("x")), &Polynomial::one());
    assert!(matches!(
        ask(&positive, "sat ((define-fun x () Real 1.41?))"),
        ExternalSmtOutcome::VerifiedSat(_)
    ));
}

#[test]
fn integer_logic_is_never_silently_relaxed_to_reals() {
    let x = p(v("x"));
    let positive = SmtFormula::gt(&x, &Polynomial::zero());
    let script = export_smtlib2(std::slice::from_ref(&positive), "QF_LIA", true).unwrap();
    assert!(script.starts_with("(set-logic QF_LIA)"));
    assert!(script.contains("(declare-const x Int)"));
    assert!(crate::parse_smtlib2(&script).is_err());
    let check = |text| {
        SmtSolver::default()
            .check_external(&positive, "QF_LIA", &Mock(text, None), TIMEOUT)
            .unwrap()
    };
    assert!(matches!(
        check("sat ((define-fun x () Int 2))"),
        ExternalSmtOutcome::VerifiedSat(_)
    ));
    for bad in [
        "sat ((define-fun x () Real 2))",
        "sat ((define-fun x () Int (/ 1 2)))",
    ] {
        assert!(matches!(
            check(bad),
            ExternalSmtOutcome::UnverifiedSat { .. }
        ));
    }
    let square = SmtFormula::gt(&p(pow(v("x"), 2)), &Polynomial::zero());
    assert!(matches!(
        export_smtlib2(&[square], "QF_LIA", true),
        Err(SmtLib2Error::Nonlinear)
    ));
    let half = SmtFormula::expr_eq(&v("x"), &symrs::Expr::rational(1, 2).unwrap()).unwrap();
    assert!(matches!(
        export_smtlib2(&[half], "QF_LIA", true),
        Err(SmtLib2Error::NonintegerCoefficient)
    ));
}

#[test]
fn a_refutation_must_prove_the_requested_system_not_just_any_system() {
    let x = p(v("x"));
    let x1 = p(sub(v("x"), n(1)));
    let zero = Polynomial::zero();
    let first = SmtFormula::eq(&x, &zero);
    let second = SmtFormula::eq(&x1, &zero);
    let contradictory = first.clone() & second.clone();
    let proof = ProofCertificate::Nullstellensatz(NullstellensatzCertificate {
        terms: vec![
            (x.clone(), Polynomial::one()),
            (x1.clone(), -Polynomial::one()),
        ],
    });
    let check = |formula: &SmtFormula, proof| {
        SmtSolver::default()
            .check_external(formula, "QF_LRA", &Mock("unsat", Some(proof)), TIMEOUT)
            .unwrap()
    };
    assert!(matches!(
        check(&contradictory, proof.clone()),
        ExternalSmtOutcome::VerifiedUnsat(_)
    ));
    assert!(matches!(
        check(&(first | second), proof),
        ExternalSmtOutcome::UnverifiedUnsat { .. }
    ));
    assert!(matches!(
        ask(&contradictory, "unsat"),
        ExternalSmtOutcome::UnverifiedUnsat { .. }
    ));
    let inequalities = SmtFormula::le(&x, &zero) & SmtFormula::ge(&x1, &zero);
    let unit = vec![(BigRational::one(), Polynomial::one())];
    let mut farkas = PositivstellensatzSosCertificate {
        target: -Polynomial::one(),
        squares: vec![],
        products: vec![],
        equalities: vec![],
        inequalities: vec![(-x, unit.clone()), (x1, unit)],
    };
    assert!(matches!(
        check(
            &inequalities,
            ProofCertificate::PositivstellensatzSos(farkas.clone())
        ),
        ExternalSmtOutcome::VerifiedUnsat(_)
    ));
    farkas.inequalities.pop();
    assert!(matches!(
        check(
            &inequalities,
            ProofCertificate::PositivstellensatzSos(farkas)
        ),
        ExternalSmtOutcome::UnverifiedUnsat { .. }
    ));
}

#[cfg(unix)]
#[test]
fn solver_drivers_send_smtlib_on_stdin_and_replay_models() {
    use std::{fs, os::unix::fs::PermissionsExt};
    use symrs::math::solving::linear_program::solver_process::Workspace;

    let dir = Workspace::new().unwrap();
    let z3 = Z3Backend(dir.path().join("fake z3"));
    let cvc5 = Cvc5Backend(dir.path().join("fake cvc5"));
    let formula = SmtFormula::gt(&p(v("x")), &Polynomial::zero());
    let drivers: [(&dyn ExternalSmtBackend, _, _); 2] =
        [(&z3, &z3.0, "-smt2 -in"), (&cvc5, &cvc5.0, "--lang smt2")];
    for (backend, path, flags) in drivers {
        let script = format!(
            r#"#!/bin/sh
[ "$*" = "{flags}" ] || exit 1
input=$(cat)
case "$input" in
  *'(set-logic QF_NRA)'*'(assert '*'(check-sat)'*'(get-model)') ;;
  *) exit 2 ;;
esac
echo 'sat ((define-fun x () Real (/ 1 2)))'
"#
        );
        fs::write(path, script).unwrap();
        fs::set_permissions(path, fs::Permissions::from_mode(0o700)).unwrap();
        let outcome = SmtSolver::default()
            .check_external(&formula, "QF_NRA", backend, TIMEOUT)
            .unwrap();
        let ExternalSmtOutcome::VerifiedSat(model) = outcome else {
            panic!("{}: {outcome:?}", backend.name());
        };
        assert!(model.satisfies(&formula, SmtLimits::default()).unwrap());
    }
}

#[test]
fn native_fallback_handles_unknown_lies_and_unavailable_processes() {
    let positive = SmtFormula::gt(&p(v("x")), &Polynomial::zero());
    let missing = Cvc5Backend("/missing/symrs-cvc5".into());
    for backend in BACKENDS {
        let solver = SmtSolver::default().with_backend(backend);
        let oracles: [&dyn ExternalSmtBackend; 4] = [
            &Mock("unsat", None),
            &Mock("unknown", None),
            &Mock("sat ((define-fun x () Real 0))", None),
            &missing,
        ];
        for oracle in oracles {
            let result = solver
                .solve_with_external(&positive, oracle, TIMEOUT)
                .unwrap();
            assert!(
                result
                    .model()
                    .unwrap()
                    .satisfies(&positive, SmtLimits::default())
                    .unwrap()
            );
        }
        let false_query = positive.clone() & !positive.clone();
        assert!(
            solver
                .solve_with_external(
                    &false_query,
                    &Mock("sat ((define-fun x () Real 1))", None),
                    TIMEOUT
                )
                .unwrap()
                .is_unsat()
        );
    }
}

#[test]
fn caller_cancellation_is_never_an_oracle_miss() {
    struct Interrupt(symrs_core::CancellationToken);
    impl ExternalSmtBackend for Interrupt {
        fn name(&self) -> &str {
            "interrupt"
        }
        fn query(&self, _: &str, _: Duration) -> Result<ExternalSmtReply, ProcessError> {
            self.0.cancel();
            Ok(ExternalSmtReply {
                stdout: "sat ()".into(),
                ..Default::default()
            })
        }
    }
    let solver = SmtSolver::default();
    let oracle = Interrupt(symrs_core::CancellationToken::new());
    symrs_core::with_cancellation(&oracle.0, || {
        assert!(
            matches!(solver.solve_with_external(&SmtFormula::True, &oracle, TIMEOUT),
            Err(SmtUnknown::Theory(GeometryError::Cancelled(e))) if e.is_requested())
        );
    });
    let mock = Mock("sat ()", None);
    assert!(matches!(
        solver.check_external(&SmtFormula::True, "QF_NRA", &mock, Duration::ZERO),
        Err(ExternalSmtError::Process(ProcessError::Timeout))
    ));
    assert!(
        solver
            .solve_with_external(&SmtFormula::True, &mock, Duration::ZERO)
            .unwrap()
            .is_sat()
    );
}

#[cfg(unix)]
#[test]
fn timed_out_and_cancelled_children_are_reaped_even_with_unread_input() {
    use std::process::Command;
    use symrs::math::solving::linear_program::solver_process::{Workspace, run};

    struct Stalled(Workspace);
    impl ExternalSmtBackend for Stalled {
        fn name(&self) -> &str {
            "stalled"
        }
        fn query(&self, _: &str, timeout: Duration) -> Result<ExternalSmtReply, ProcessError> {
            let mut command = Command::new("/bin/sh");
            command
                .args(["-c", "echo $$ > pid; exec /bin/sleep 30"])
                .current_dir(self.0.path());
            run(&mut command, &vec![0; 1024 * 1024], timeout)?;
            unreachable!("process outlived its deadline");
        }
    }
    let solver = SmtSolver::default();
    for cancel in [true, false] {
        let oracle = Stalled(Workspace::new().unwrap());
        let pid_path = oracle.0.path().join("pid");
        if cancel {
            let token = symrs_core::CancellationToken::new();
            std::thread::scope(|scope| {
                scope.spawn(|| {
                    let start = Instant::now();
                    while !std::fs::read_to_string(&pid_path).is_ok_and(|pid| pid.ends_with('\n')) {
                        assert!(start.elapsed() < TIMEOUT, "solver did not signal readiness");
                        std::thread::sleep(Duration::from_millis(2));
                    }
                    token.cancel();
                });
                let result = symrs_core::with_cancellation(&token, || {
                    solver.solve_with_external(&SmtFormula::True, &oracle, TIMEOUT)
                });
                assert!(
                    matches!(result, Err(SmtUnknown::Theory(GeometryError::Cancelled(e))) if e.is_requested())
                );
            });
        } else {
            assert!(matches!(
                solver.check_external(&SmtFormula::True, "QF_NRA", &oracle, Duration::from_secs(1)),
                Err(ExternalSmtError::Process(ProcessError::Timeout))
            ));
            // A deadline also covers writing stdin and spawning, before the child can report its PID.
            if !pid_path.exists() {
                continue;
            }
        }
        let pid = std::fs::read_to_string(pid_path).unwrap();
        let probe = Command::new("/bin/kill")
            .args(["-0", pid.trim()])
            .output()
            .unwrap();
        assert!(
            !probe.status.success(),
            "solver {} is still alive or unreaped",
            pid.trim()
        );
    }
}

#[test]
fn live_z3_exact_models_and_proofless_unsat_when_installed() {
    let z3 = Z3Backend::default();
    if let Err(error) = std::process::Command::new(&z3.0).arg("-version").output() {
        assert_eq!(error.kind(), std::io::ErrorKind::NotFound, "{error}");
        return;
    }
    let solver = SmtSolver::default();
    let x = p(v("x"));
    let positive = SmtFormula::gt(&x, &Polynomial::zero());
    let quadratic = positive.clone() & SmtFormula::eq(&p(pow(v("x"), 2)), &p(n(2)));
    let rational = SmtFormula::expr_eq(&v("x"), &symrs::Expr::rational(-2, 3).unwrap()).unwrap();
    let integer = SmtFormula::eq(&x, &p(n(-2)));
    for (logic, formula) in [
        ("QF_NRA", quadratic),
        ("QF_LRA", rational),
        ("QF_LIA", integer),
    ] {
        let result = solver
            .check_external(&formula, logic, &z3, TIMEOUT)
            .unwrap();
        let ExternalSmtOutcome::VerifiedSat(model) = result else {
            panic!("{result:?}")
        };
        assert!(model.satisfies(&formula, SmtLimits::default()).unwrap());
    }
    let contradiction = positive.clone() & !positive;
    assert!(matches!(
        solver
            .check_external(&contradiction, "QF_NRA", &z3, TIMEOUT)
            .unwrap(),
        ExternalSmtOutcome::UnverifiedUnsat { .. }
    ));
}

#[test]
fn sparse_model_replay_scales_with_atom_support_without_native_theory_search() {
    let limits = SmtLimits::unbounded().with_max_theory_checks(0);
    let solver = SmtSolver::new(limits);
    for size in [64, 192, 576] {
        let mut reply = String::from("sat (");
        let mut queries = Vec::new();
        for i in 0..size {
            let id = format!("x{i}");
            write!(reply, "(define-fun {id} () Real 1)").unwrap();
            queries.push(SmtFormula::eq(&p(v(&id)), &Polynomial::one()));
        }
        reply.push(')');
        let formula = SmtFormula::And(queries);
        let result = solver
            .solve_with_external(&formula, &Mock(&reply, None), TIMEOUT)
            .unwrap();
        let model = result.model().unwrap();
        let sample: Vec<_> = model
            .real_assignments()
            .map(|(key, value)| (key.clone(), value.clone()))
            .collect();
        assert_eq!(sample.len(), size);
        let start = Instant::now();
        assert!(model.replay_all(&formula, limits).unwrap());
        let indexed = start.elapsed();
        let SmtFormula::And(queries) = &formula else {
            unreachable!()
        };
        let start = Instant::now();
        let mut projected = 0;
        for query in queries {
            let SmtFormula::Atom(poly, relation) = query else {
                unreachable!()
            };
            projected += poly.variables().len();
            assert!(
                RealFormula::atom(poly.clone(), *relation)
                    .evaluate(&sample, CadLimits::default())
                    .unwrap()
            );
        }
        let baseline = start.elapsed();
        assert_eq!(projected, size);
        eprintln!(
            "SMT atoms={size}: projected={projected} {indexed:?}, full_sample={} {baseline:?}",
            size * sample.len()
        );
    }
}
