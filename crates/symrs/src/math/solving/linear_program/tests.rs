use num_bigint::BigInt;
use num_rational::BigRational;

use super::*;

fn q(value: i64) -> BigRational {
    BigRational::from_integer(BigInt::from(value))
}

fn frac(num: i64, den: i64) -> BigRational {
    BigRational::new(BigInt::from(num), BigInt::from(den))
}

fn lp(matrix: Vec<Vec<i64>>, rhs: Vec<i64>, objective: Vec<i64>) -> StandardFormLinearProgram {
    StandardFormLinearProgram::new(
        matrix
            .into_iter()
            .map(|row| row.into_iter().map(q).collect())
            .collect(),
        rhs.into_iter().map(q).collect(),
        objective.into_iter().map(q).collect(),
    )
    .expect("valid standard form")
}

#[test]
fn wide_simplex_honors_explicit_limits_and_cancellation() {
    const LIMITS: LinearProgramLimits = LinearProgramLimits::unbounded();
    let problem = lp(vec![vec![1; 1_024]], vec![2], vec![1; 1_024]);
    let outcome = problem.solve().unwrap();
    assert!(matches!(&outcome, LinearProgramOutcome::Optimal(c) if c.objective_value == q(2)));
    assert_eq!(problem.solve_with_limits(LIMITS).unwrap(), outcome);
    assert_eq!(
        problem.solve_with_limits(LIMITS.with_max_variables(512)),
        Err(LinearProgramError::ResourceLimit {
            resource: LinearProgramResource::Variables,
            limit: 512
        })
    );
    assert!(matches!(
        LIMITS.check_dimensions(usize::MAX / 2, 0),
        Err(LinearProgramError::ResourceLimit {
            resource: LinearProgramResource::Variables,
            ..
        })
    ));
    assert!(matches!(
        LIMITS.check_dimensions(1, usize::MAX),
        Err(LinearProgramError::ResourceLimit {
            resource: LinearProgramResource::TableauCells,
            ..
        })
    ));
    let token = crate::CancellationToken::new();
    token.cancel();
    crate::with_cancellation(&token, || {
        let cancelled = LinearProgramError::Cancelled(crate::Cancelled::requested());
        assert_eq!(problem.solve_with_limits(LIMITS), Err(cancelled.clone()));
        assert_eq!(
            problem.verify_outcome_with_limits(&outcome, LIMITS),
            Err(cancelled)
        );
    });
}

#[test]
fn exact_optimality_certificate_matches_primal_and_dual() {
    let problem = lp(
        vec![
            vec![1, 1, 1, 0, 0],
            vec![1, 0, 0, 1, 0],
            vec![0, 1, 0, 0, 1],
        ],
        vec![4, 2, 3],
        vec![3, 2, 0, 0, 0],
    );
    let outcome = problem.solve().expect("finite exact optimum");
    let LinearProgramOutcome::Optimal(certificate) = &outcome else {
        panic!("expected an optimum");
    };
    assert_eq!(certificate.objective_value, q(10));
    assert_eq!(certificate.primal[0], q(2));
    assert_eq!(certificate.primal[1], q(2));
    assert_eq!(certificate.boundedness.objective_upper_bound, q(10));
    assert!(problem.verify_outcome(&outcome));
}

#[test]
fn infeasible_phase_one_returns_a_farkas_certificate() {
    let problem = lp(vec![vec![1], vec![1]], vec![0, 1], vec![1]);
    let outcome = problem.solve().expect("infeasibility is certified");
    assert!(matches!(outcome, LinearProgramOutcome::Infeasible(_)));
    assert!(problem.verify_outcome(&outcome));

    let negative_rhs = lp(vec![vec![1, 1]], vec![-1], vec![1, 0]);
    let outcome = negative_rhs
        .solve()
        .expect("nonnegative variables cannot satisfy a negative sum");
    assert!(matches!(outcome, LinearProgramOutcome::Infeasible(_)));
    assert!(negative_rhs.verify_outcome(&outcome));
}

#[test]
fn unbounded_phase_two_returns_a_feasible_improving_ray() {
    let problem = lp(vec![vec![1, -1]], vec![0], vec![1, 1]);
    let outcome = problem.solve().expect("unboundedness is certified");
    let LinearProgramOutcome::Unbounded(certificate) = &outcome else {
        panic!("expected an improving ray");
    };
    assert_eq!(certificate.improving_ray, vec![q(1), q(1)]);
    assert!(problem.verify_outcome(&outcome));
}

#[test]
fn negative_rhs_redundant_rows_and_bounded_objective_are_exact() {
    let problem = lp(vec![vec![-1, 0], vec![1, 0]], vec![-1, 1], vec![1, 0]);
    let outcome = problem.solve().expect("redundant rows are removed exactly");
    let LinearProgramOutcome::Optimal(certificate) = &outcome else {
        panic!("expected an optimum");
    };
    assert_eq!(certificate.primal, vec![q(1), q(0)]);
    assert_eq!(certificate.objective_value, q(1));
    assert!(problem.verify_outcome(&outcome));
}

#[test]
fn scaling_redundant_equations_above_default_64_variables() {
    for (columns, rows) in [(65, 129), (128, 256)] {
        let mut matrix = vec![vec![0; columns]; rows];
        for (i, row) in matrix.iter_mut().enumerate() {
            row[i % columns] = 1;
        }
        let problem = lp(matrix, vec![2; rows], vec![1; columns]);
        let outcome = problem.solve().expect("redundant equations are consistent");
        assert!(problem.verify_outcome(&outcome));
        let LinearProgramOutcome::Optimal(certificate) = outcome else {
            panic!("expected a finite optimum");
        };
        assert_eq!(certificate.primal, vec![q(2); columns]);
        assert_eq!(
            certificate.objective_value,
            q(2 * i64::try_from(columns).unwrap())
        );
    }
}

#[test]
fn independent_dimension_and_cell_limits_bound_the_tableau() {
    let problem = lp(vec![vec![1, 1]], vec![1], vec![1, 2]);
    let limits = LinearProgramLimits::default();
    for (budget, resource, cap) in [
        (
            limits.with_max_variables(1),
            LinearProgramResource::Variables,
            1,
        ),
        (
            limits.with_max_constraints(0),
            LinearProgramResource::Constraints,
            0,
        ),
        (
            limits.with_max_tableau_cells(3),
            LinearProgramResource::TableauCells,
            3,
        ),
        (
            limits.with_max_coefficient_bits(1),
            LinearProgramResource::CoefficientBits,
            1,
        ),
    ] {
        assert_eq!(
            problem.solve_with_limits(budget),
            Err(LinearProgramError::ResourceLimit {
                resource,
                limit: cap
            })
        );
    }
}

#[test]
fn pivot_limit_is_shared_across_phases() {
    let problem = lp(vec![vec![1, 1]], vec![1], vec![1, 2]);
    let result = problem.solve_with_limits(LinearProgramLimits::default().with_max_pivots(1));
    assert!(matches!(
        result,
        Err(LinearProgramError::ResourceLimit {
            resource: LinearProgramResource::Pivots,
            limit: 1
        })
    ));
}

#[test]
fn degenerate_zero_rhs_pivots_preserve_exact_optimality() {
    let problem = lp(vec![vec![1, 0], vec![0, 1]], vec![0, 0], vec![1, 1]);
    let outcome = problem.solve().expect("degenerate exact optimum");
    let LinearProgramOutcome::Optimal(certificate) = &outcome else {
        panic!("expected an optimal certificate");
    };
    assert_eq!(certificate.primal, vec![q(0), q(0)]);
    assert_eq!(certificate.objective_value, q(0));
    assert!(problem.verify_outcome(&outcome));
}

#[test]
fn beale_cycling_lp_terminates_at_exact_optimum() {
    // Classic Beale (1955) cycling LP in standard maximization form:
    // max (3/4)x1 - 20 x2 + (1/2)x3 - 6 x4
    // s.t. (1/4)x1 - 8 x2 - x3 + 9 x4 + s1 = 0
    //      (1/2)x1 - 12 x2 - (1/2)x3 + 3 x4 + s2 = 0
    //      x3 + s3 = 1, x, s >= 0. Exact optimum = 5/4.
    let matrix = vec![
        vec![frac(1, 4), q(-8), q(-1), q(9), q(1), q(0), q(0)],
        vec![frac(1, 2), q(-12), frac(-1, 2), q(3), q(0), q(1), q(0)],
        vec![q(0), q(0), q(1), q(0), q(0), q(0), q(1)],
    ];
    let rhs = vec![q(0), q(0), q(1)];
    let objective = vec![frac(3, 4), q(-20), frac(1, 2), q(-6), q(0), q(0), q(0)];
    let problem = StandardFormLinearProgram::new(matrix, rhs, objective).unwrap();
    let outcome = problem.solve().expect("Beale cycling LP terminates");
    let LinearProgramOutcome::Optimal(cert) = &outcome else {
        panic!("expected finite optimum");
    };
    assert_eq!(cert.objective_value, frac(5, 4));
    assert!(problem.verify_outcome(&outcome));
}

#[test]
fn klee_minty_cube_solves_efficiently_and_exactly() {
    // 8-dimensional Klee-Minty cube: exponential (255) pivots under naive Dantzig.
    let n = 8usize;
    let mut matrix = vec![vec![q(0); 2 * n]; n];
    let mut rhs = Vec::with_capacity(n);
    let mut objective = vec![q(0); 2 * n];
    for (i, row) in matrix.iter_mut().enumerate() {
        for (j, entry) in row[..i].iter_mut().enumerate() {
            *entry = q(1 << (i - j + 1));
        }
        row[i] = q(1);
        row[n + i] = q(1);
        rhs.push(q(5_i64.pow(u32::try_from(i + 1).unwrap())));
        objective[i] = q(1 << (n - 1 - i));
    }
    let problem = StandardFormLinearProgram::new(matrix, rhs, objective).unwrap();
    let limits = LinearProgramLimits::default().with_max_pivots(64);
    let outcome = problem
        .solve_with_limits(limits)
        .expect("Devex solves Klee-Minty quickly");
    let LinearProgramOutcome::Optimal(cert) = &outcome else {
        panic!("expected optimal Klee-Minty solution");
    };
    assert_eq!(
        cert.objective_value,
        q(5_i64.pow(u32::try_from(n).unwrap()))
    );
    assert!(problem.verify_outcome(&outcome));
}

#[test]
fn warm_start_initial_basis_skips_phase_one_and_handles_partial_or_infeasible_hints() {
    let problem = lp(
        vec![
            vec![1, 1, 1, 0, 0],
            vec![1, 0, 0, 1, 0],
            vec![0, 1, 0, 0, 1],
        ],
        vec![4, 2, 3],
        vec![3, 2, 0, 0, 0],
    );
    let (cold, opt_basis) = problem
        .solve_with_basis_info(None, LinearProgramLimits::default())
        .unwrap();
    // Exact optimal basis solves with ZERO simplex pivots!
    let warm = problem
        .solve_with_initial_basis(
            &opt_basis,
            LinearProgramLimits::default().with_max_pivots(0),
        )
        .expect("optimal warm-start basis needs 0 pivots");
    assert_eq!(warm, cold);

    // Partial hint and infeasible/suboptimal hints still produce the exact optimum.
    for hint in [vec![0usize], vec![0, 1], vec![2, 3, 4], vec![0, 2, 3]] {
        let res = problem
            .solve_with_initial_basis(&hint, LinearProgramLimits::default())
            .expect("warm-start hint converges");
        assert_eq!(res, cold);
    }

    // Invalid initial basis inputs fail fast.
    for bad in [vec![5usize], vec![0, 0], vec![0, 1, 2, 3]] {
        assert!(matches!(
            problem.solve_with_initial_basis(&bad, LinearProgramLimits::default()),
            Err(LinearProgramError::InvalidInitialBasis(_))
        ));
    }
}

#[test]
fn scaling_dense_272_column_eft_moment_lp_cold_shuffled_and_warm_started() {
    // Realistic EFT-style k=12 rational moment LP with 272 columns (13 constraints:
    // moment normalization + 12 higher-spin/mass-grid spectral moments).
    // Columns span many orders of magnitude in m^2, with optimal gap-contact columns
    // placed at the END (worst case for pure Bland's rule).
    let k = 12usize;
    let rows = k + 1;
    let cols = 272usize;
    let mut matrix = vec![vec![q(0); cols]; rows];
    let mut objective = vec![q(0); cols];
    // Build 272 spectral columns at rational points x_j = 1 / m_j^2 in (0, 1],
    // placing smaller x_j (far from gap) FIRST and gap-contact points (x_j ~ 1) LAST.
    for j in 0..cols {
        let m_sq = i64::try_from(cols - j).unwrap(); // m_sq = 272 down to 1
        let x = frac(1, m_sq);
        let mut pow = q(1);
        for row in matrix.iter_mut() {
            row[j] = pow.clone();
            pow *= &x;
        }
        // Objective: maximize sum_j (x_j^(k+1)) * w_j (next moment upper bound).
        objective[j] = pow;
    }
    // Construct a feasible RHS from a convex combination of gap + interior points.
    let mut rhs = vec![q(0); rows];
    let support = [
        (271usize, frac(1, 3)),
        (270, frac(1, 4)),
        (260, frac(1, 6)),
        (200, frac(1, 8)),
        (50, frac(1, 8)),
    ];
    for (col, weight) in &support {
        for (r, rhs_val) in rhs.iter_mut().enumerate() {
            *rhs_val += &matrix[r][*col] * weight;
        }
    }
    let problem = StandardFormLinearProgram::new(matrix, rhs, objective).unwrap();
    let limits = LinearProgramLimits::default().with_max_pivots(128);
    let (cold, opt_basis) = problem
        .solve_with_basis_info(None, limits)
        .expect("272-column EFT moment LP solves cleanly cold");
    assert!(problem.verify_outcome_with_limits(&cold, limits).unwrap());
    assert!(matches!(cold, LinearProgramOutcome::Optimal(_)));
    assert!(!opt_basis.is_empty());

    // Warm-start with the optimal basis completes in 0 pivots.
    let warm = problem
        .solve_with_initial_basis(&opt_basis, limits.with_max_pivots(0))
        .expect("warm-start optimal basis needs 0 pivots");
    assert_eq!(warm, cold);

    // Shuffled column permutation reaches the exact same certified objective quickly.
    let mut perm: Vec<usize> = (0..cols).collect();
    let mut state = 0x5eed_cafe_u64;
    for i in (1..cols).rev() {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1);
        let j = usize::try_from(state % u64::try_from(i + 1).unwrap()).unwrap();
        perm.swap(i, j);
    }
    let shuf_matrix: Vec<Vec<BigRational>> = problem
        .matrix
        .iter()
        .map(|row| perm.iter().map(|&idx| row[idx].clone()).collect())
        .collect();
    let shuf_obj: Vec<BigRational> = perm
        .iter()
        .map(|&idx| problem.objective[idx].clone())
        .collect();
    let shuf_problem =
        StandardFormLinearProgram::new(shuf_matrix, problem.rhs.clone(), shuf_obj).unwrap();
    let shuf_out = shuf_problem
        .solve_with_limits(limits)
        .expect("shuffled 272-column EFT LP solves cleanly");
    assert!(
        shuf_problem
            .verify_outcome_with_limits(&shuf_out, limits)
            .unwrap()
    );
    let (LinearProgramOutcome::Optimal(c_cert), LinearProgramOutcome::Optimal(s_cert)) =
        (&cold, &shuf_out)
    else {
        panic!("expected optimal solutions");
    };
    assert_eq!(c_cert.objective_value, s_cert.objective_value);

    // Perturbed RHS warm-started from the previous optimal basis solves in very few pivots.
    let mut perturbed_rhs = vec![q(0); rows];
    let perturbed_support = [
        (271usize, frac(2, 5)),
        (270, frac(1, 5)),
        (255, frac(1, 5)),
        (180, frac(1, 10)),
        (40, frac(1, 10)),
    ];
    for (col, weight) in &perturbed_support {
        for (r, rhs_val) in perturbed_rhs.iter_mut().enumerate() {
            *rhs_val += &problem.matrix[r][*col] * weight;
        }
    }
    let perturbed = StandardFormLinearProgram::new(
        problem.matrix.clone(),
        perturbed_rhs,
        problem.objective.clone(),
    )
    .unwrap();
    let warm_perturbed = perturbed
        .solve_with_initial_basis(&opt_basis, limits)
        .expect("warm-started perturbed EFT LP solves");
    assert!(
        perturbed
            .verify_outcome_with_limits(&warm_perturbed, limits)
            .unwrap()
    );
}

#[test]
fn warm_start_on_infeasible_lp_still_produces_exact_farkas_certificate() {
    let problem = lp(vec![vec![1, 1], vec![1, 1]], vec![1, 2], vec![1, 0]);
    let outcome = problem
        .solve_with_initial_basis(&[0], LinearProgramLimits::default())
        .expect("infeasible LP with warm-start hint certifies infeasibility");
    assert!(matches!(outcome, LinearProgramOutcome::Infeasible(_)));
    assert!(problem.verify_outcome(&outcome));
}
