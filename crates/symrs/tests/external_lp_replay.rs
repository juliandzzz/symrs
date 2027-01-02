//! Exact replay of numerical bases and mixed-integer incumbents.

use num_rational::BigRational;
use symrs::math::solving::ilp::external::ExternalMilpOracle;
use symrs::math::solving::ilp::{MilpError, MilpLimits, MilpOutcome, MixedIntegerLinearProgram};
use symrs::math::solving::linear_program::external::{
    ClarabelJsonBackend, ExternalLpOracle, HighsBackend, LpHint, OracleError, solve_with_oracle,
};
use symrs::math::solving::linear_program::{
    LinearProgramError, LinearProgramLimits, LinearProgramOutcome, LinearProgramResource,
    StandardFormLinearProgram,
};

const DIRECT: LinearProgramLimits = LinearProgramLimits::unbounded().with_max_pivots(0);

struct Proposal(LpHint);

impl ExternalLpOracle for Proposal {
    fn suggest(&self, _: &StandardFormLinearProgram) -> Result<LpHint, OracleError> {
        Ok(self.0.clone())
    }
}

impl ExternalMilpOracle for Proposal {
    fn suggest_milp(
        &self,
        problem: &StandardFormLinearProgram,
        integer: &[bool],
    ) -> Result<LpHint, OracleError> {
        assert_eq!(integer.len(), problem.variable_count());
        self.suggest(problem)
    }
}

fn q(i: i64) -> BigRational {
    BigRational::from_integer(i.into())
}

fn thirds() -> StandardFormLinearProgram {
    StandardFormLinearProgram::new(vec![vec![q(3), q(1)]], vec![q(1)], vec![q(1), q(0)]).unwrap()
}

#[test]
fn explicit_basis_reconstructs_both_exact_vectors_despite_lying_values() {
    let lp = thirds();
    let hint = Proposal(LpHint {
        basis: vec![0],
        primal: vec![99.0, -42.0],
        dual: vec![-5.0],
    });
    let result = solve_with_oracle(&lp, &hint, DIRECT).unwrap();
    assert!(lp.verify_outcome(&result));
    let LinearProgramOutcome::Optimal(mut certificate) = result else {
        panic!()
    };
    let third = q(1) / q(3);
    assert_eq!(certificate.primal, [third.clone(), q(0)]);
    assert_eq!(
        certificate.boundedness.dual_multipliers,
        std::slice::from_ref(&third)
    );
    assert_eq!(certificate.boundedness.objective_upper_bound, third);
    assert_eq!(certificate.objective_value, third);
    certificate.boundedness.dual_multipliers[0] = q(0);
    assert!(!lp.verify_outcome(&LinearProgramOutcome::Optimal(certificate)));
}

#[test]
fn degenerate_vertex_uses_dual_tightness_and_skips_dependent_columns() {
    let lp = StandardFormLinearProgram::new(
        vec![vec![q(1), q(1), q(0), q(0)], vec![q(0), q(0), q(1), q(1)]],
        vec![q(1), q(0)],
        vec![q(2), q(2), q(0), q(1)],
    )
    .unwrap();
    let hint = Proposal(LpHint {
        basis: vec![0, 0],
        primal: vec![1.0, 0.0, 1e-10, 0.0],
        dual: vec![2.0, 1.0],
    });
    let result = solve_with_oracle(&lp, &hint, DIRECT).unwrap();
    assert!(lp.verify_outcome(&result));
    let LinearProgramOutcome::Optimal(cert) = result else {
        panic!()
    };
    assert_eq!(cert.boundedness.dual_multipliers, [q(2), q(1)]);
}

#[test]
fn wrong_or_missing_basis_requires_exact_search_and_cancellation_propagates() {
    let lp = thirds();
    let wrong = Proposal(LpHint {
        basis: vec![1],
        ..LpHint::default()
    });
    assert!(matches!(
        solve_with_oracle(&lp, &wrong, DIRECT),
        Err(LinearProgramError::ResourceLimit {
            resource: LinearProgramResource::Pivots,
            ..
        })
    ));
    let missing = ClarabelJsonBackend(|_: &str| Err(OracleError::NoSolution));
    let malformed = Proposal(LpHint {
        basis: vec![usize::MAX],
        primal: vec![f64::NAN, 0.0],
        dual: vec![f64::INFINITY],
    });
    for oracle in [&wrong as &dyn ExternalLpOracle, &missing, &malformed] {
        assert_eq!(
            solve_with_oracle(&lp, oracle, LinearProgramLimits::unbounded()),
            lp.solve()
        );
    }
    let cancelled =
        ClarabelJsonBackend(|_: &str| Err(OracleError::Cancelled(symrs::Cancelled::requested())));
    assert!(matches!(
        solve_with_oracle(&lp, &cancelled, LinearProgramLimits::unbounded()),
        Err(LinearProgramError::Cancelled(_))
    ));
}

#[test]
fn false_feasibility_and_boundedness_are_not_certificates() {
    for lp in [
        StandardFormLinearProgram::new(vec![vec![q(1)]], vec![q(-1)], vec![q(1)]).unwrap(),
        StandardFormLinearProgram::new(vec![vec![q(0)]], vec![q(0)], vec![q(1)]).unwrap(),
    ] {
        let lie = Proposal(LpHint {
            basis: vec![0],
            primal: vec![0.0],
            dual: vec![1.0],
        });
        let result = solve_with_oracle(&lp, &lie, LinearProgramLimits::unbounded()).unwrap();
        assert!(!matches!(result, LinearProgramOutcome::Optimal(_)));
        assert!(lp.verify_outcome(&result));
    }
}

#[test]
fn independent_capacity_rows_need_m_cold_pivots_but_no_replay_pivots() {
    for m in [16, 48, 96] {
        let mut matrix = vec![vec![q(0); 2 * m]; m];
        for (i, row) in matrix.iter_mut().enumerate() {
            row[i] = q(3);
            row[m + i] = q(1);
        }
        let costs = (0..2 * m)
            .map(|j| if j < m { q(1) } else { q(0) })
            .collect();
        let lp = StandardFormLinearProgram::new(matrix, vec![q(1); m], costs).unwrap();
        assert!(matches!(
            lp.solve_with_limits(DIRECT.with_max_pivots(m - 1)),
            Err(LinearProgramError::ResourceLimit {
                resource: LinearProgramResource::Pivots,
                ..
            })
        ));
        let mut primal = vec![0.0; 2 * m];
        primal[..m].fill(0.33333333);
        let oracle = Proposal(LpHint {
            primal,
            ..LpHint::default()
        });
        let result = solve_with_oracle(&lp, &oracle, DIRECT).unwrap();
        assert!(lp.verify_outcome(&result));
        let LinearProgramOutcome::Optimal(cert) = result else {
            panic!()
        };
        assert_eq!(cert.objective_value, BigRational::new(m.into(), 3.into()));
    }
}

#[test]
fn exact_incumbent_closes_a_fractional_root_but_a_rounded_lie_cannot_prune() {
    let milp = MixedIntegerLinearProgram::new(
        vec![vec![q(2), q(1)]],
        vec![q(3)],
        vec![q(2), q(1)],
        vec![true, false],
    )
    .unwrap();
    let limits = MilpLimits::unbounded()
        .with_max_cuts(0)
        .with_max_nodes(1)
        .with_relaxation_limits(DIRECT);
    let candidate = |primal| {
        Proposal(LpHint {
            basis: vec![0],
            primal,
            dual: vec![],
        })
    };
    let result = milp
        .solve_with_oracle(&candidate(vec![1.00000001, 1.0]), limits)
        .unwrap();
    assert!(milp.verify_outcome(&result, limits).unwrap());
    let MilpOutcome::Optimal(cert) = result else {
        panic!()
    };
    assert_eq!(cert.primal, [q(1), q(1)]);
    assert_eq!(cert.proof.steps().len(), 1);
    let lie = candidate(vec![1.5, 0.0]);
    assert_eq!(
        milp.solve_with_oracle(&lie, limits),
        Err(MilpError::NodeLimit { limit: 1 })
    );
    let search = MilpLimits::unbounded().with_max_cuts(0);
    let result = milp.solve_with_oracle(&lie, search).unwrap();
    assert!(milp.verify_outcome(&result, search).unwrap());
    let MilpOutcome::Optimal(cert) = result else {
        panic!()
    };
    assert_eq!(cert.objective_value, q(3));
    assert_eq!(cert.proof.steps().len(), 3);
}

#[test]
fn clarabel_callback_gets_minimization_csc_and_returns_full_cone_dual() {
    let lp = thirds();
    let oracle = ClarabelJsonBackend(|json: &str| {
        assert_eq!(
            json,
            concat!(
                r#"{"P":{"m":2,"n":2,"colptr":[0,0,0],"rowval":[],"nzval":[]},"q":[-1,-0],"#,
                r#""A":{"m":3,"n":2,"colptr":[0,2,4],"rowval":[0,1,0,2],"nzval":[3,-1,1,-1]},"#,
                r#""b":[1,0,0],"cones":[{"ZeroConeT":1},{"NonnegativeConeT":2}]}"#,
            )
        );
        Ok(LpHint {
            dual: vec![1.0 / 3.0, 0.0, 1.0 / 3.0],
            ..LpHint::default()
        })
    });
    let result = solve_with_oracle(&lp, &oracle, DIRECT).unwrap();
    assert!(lp.verify_outcome(&result));
}

const REPORT: &str = "Model status\nOptimal\n\n# Primal solution values\nFeasible\nObjective -9\n# Columns 2\nX1 0\nX0 0.3333\n# Rows 1\nR0 1\n\n# Dual solution values\nFeasible\n# Columns 2\nX0 0\nX1 0.3333\n# Rows 1\nR0 -0.3333\n\n# Basis\nHiGHS_basis_file v2\nValid\n# Columns 2\nX0 1\nX1 0\n# Rows 1\nR0 0\n";

#[test]
fn highs_signs_names_and_integer_columns_round_trip_as_untrusted_data() {
    let lp = thirds();
    let mut mps = Vec::new();
    HighsBackend::write_mps(&lp, Some(&[true, false]), &mut mps).unwrap();
    let mps = String::from_utf8(mps).unwrap();
    assert!(mps.contains("OBJSENSE\n MIN\n"));
    assert!(mps.contains(" X0 OBJ -1e0\n X0 R0 3e0"));
    assert!(mps.ends_with("BOUNDS\n LI BND X0 0\nENDATA\n"));
    let hint = HighsBackend::parse_solution(&lp, REPORT).unwrap();
    assert_eq!(hint.primal, [0.3333, 0.0]);
    assert_eq!(hint.dual, [0.3333]);
    assert_eq!(hint.basis, [0]);
    for malformed in [
        REPORT.replacen("X1 0", "X0 0", 1),
        REPORT.replace("X0 0.3333", "X0 nan"),
        REPORT.replace("# Columns 2", "# Columns 9999"),
    ] {
        assert!(HighsBackend::parse_solution(&lp, &malformed).is_err());
    }
}

#[cfg(unix)]
#[test]
fn highs_cli_uses_private_model_and_solution_files() {
    use std::{fs, os::unix::fs::PermissionsExt, time::Duration};
    use symrs::math::solving::linear_program::solver_process::Workspace;
    let dir = Workspace::new().unwrap();
    let executable = dir.path().join("test highs");
    fs::write(&executable, format!("#!/bin/sh\n[ \"$1\" = --model_file ] && [ -s \"$2\" ] && [ \"$3\" = --solution_file ] || exit 1\nprintf '%s' '{REPORT}' > \"$4\"\n")).unwrap();
    fs::set_permissions(&executable, fs::Permissions::from_mode(0o700)).unwrap();
    let oracle = HighsBackend::new(executable, Duration::from_secs(10));
    let lp = thirds();
    let result = solve_with_oracle(&lp, &oracle, DIRECT).unwrap();
    assert!(lp.verify_outcome(&result));
}

#[test]
fn highs_rejects_records_past_declared_vector_boundaries() {
    let lp = thirds();
    for (last, extra) in [
        ("X0 0.3333", "X0 1"),
        ("X0 0.3333", "X2 0"),
        ("X0 0.3333", "# Columns 2\nX0 1\nX1 0"),
        ("R0 1", "R0 2"),
        ("X1 0.3333", "X1 1"),
        ("R0 -0.3333", "\nR0 2"),
        ("R0 -0.3333", "# Rows 1\nR0 2"),
        ("X0 1\nX1 0", "X1 1"),
        ("R0 0", "R1 0"),
    ] {
        let malformed = REPORT.replace(last, &format!("{last}\n{extra}"));
        assert!(
            matches!(
                HighsBackend::parse_solution(&lp, &malformed),
                Err(OracleError::InvalidData(_))
            ),
            "accepted {extra:?} after {last:?}"
        );
    }
}

#[test]
fn highs_allows_absent_dual_and_basis_for_integer_solutions() {
    let (primal, _) = REPORT.split_once("# Dual solution values").unwrap();
    let report =
        format!("{primal}# Dual solution values\nNone\n\n# Basis\nHiGHS_basis_file v2\nNone\n");
    let hint = HighsBackend::parse_solution(&thirds(), &report).unwrap();
    assert_eq!(hint.primal, [0.3333, 0.0]);
    assert!(hint.dual.is_empty() && hint.basis.is_empty());
}

#[cfg(unix)]
mod solver_group {
    use std::{
        fs,
        process::Command,
        thread,
        time::{Duration, Instant},
    };
    use symrs::math::solving::linear_program::solver_process::{ProcessError, Workspace, run};
    use symrs_core::{CancellationToken, with_cancellation};

    fn wrapper(dir: &Workspace, action: &str) -> Command {
        let mut command = Command::new("/bin/sh");
        command
            .current_dir(dir.path())
            .arg("-c")
            .arg(format!("/bin/sleep 30 & echo $$ $! > pids; {action}"));
        command
    }

    fn assert_group_gone(dir: &Workspace) {
        let pids = fs::read_to_string(dir.path().join("pids")).unwrap();
        let (wrapper, worker) = pids.trim().split_once(' ').unwrap();
        assert_ne!(wrapper, worker);
        // The orphan reaper may run after the direct child has been waited on.
        let deadline = Instant::now() + Duration::from_secs(5);
        for pid in [wrapper, worker] {
            while Command::new("/bin/kill")
                .args(["-0", pid])
                .output()
                .unwrap()
                .status
                .success()
            {
                assert!(Instant::now() < deadline, "solver PID {pid} still present");
                thread::sleep(Duration::from_millis(10));
            }
        }
    }

    #[test]
    fn timeout_kills_wrapper_and_worker() {
        let dir = Workspace::new().unwrap();
        let result = run(&mut wrapper(&dir, "wait"), &[], Duration::from_secs(1));
        assert!(matches!(result, Err(ProcessError::Timeout)));
        assert_group_gone(&dir);
    }

    #[test]
    fn cancellation_kills_wrapper_and_worker() {
        let dir = Workspace::new().unwrap();
        let token = CancellationToken::new();
        let result = thread::scope(|scope| {
            scope.spawn(|| {
                let deadline = Instant::now() + Duration::from_secs(5);
                let path = dir.path().join("pids");
                while !fs::read_to_string(&path).is_ok_and(|s| s.ends_with('\n')) {
                    assert!(Instant::now() < deadline, "wrapper did not start");
                    thread::sleep(Duration::from_millis(10));
                }
                token.cancel();
            });
            with_cancellation(&token, || {
                run(&mut wrapper(&dir, "wait"), &[], Duration::from_secs(10))
            })
        });
        assert!(matches!(result, Err(ProcessError::Cancelled(_))));
        assert_group_gone(&dir);
    }

    #[test]
    fn worker_is_terminated_when_wrapper_exits_first() {
        let dir = Workspace::new().unwrap();
        let output = run(&mut wrapper(&dir, "exit 7"), &[], Duration::from_secs(10)).unwrap();
        assert_eq!(output.status.code(), Some(7));
        assert_group_gone(&dir);
    }
}
