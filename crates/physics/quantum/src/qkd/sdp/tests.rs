use std::collections::BTreeMap;

use super::super::npa::{
    NpaLevel, NpaMatrix, NpaWord, Observable, chsh_terms, i3322_terms, tilted_chsh_terms,
};
use super::matrix::{Cholesky, Matrix};
use super::{
    NpaConstraint, SdpError, SdpOptions, SdpProblem, SdpSolution, SdpaError, npa_to_sdpa_sparse,
    parse_sdpa_solution, solve_npa_bound, solve_npa_bound_with_constraints,
};

#[test]
fn primal_dual_witness_for_trace_one_off_diagonal_problem() {
    let problem =
        SdpProblem::new(2, &[0.0, 1.0, 1.0, 0.0], &[(vec![1.0, 0.0, 0.0, 1.0], 1.0)]).unwrap();
    let result = problem.solve(SdpOptions::default()).unwrap();
    verify_witness(&result, -1.0);
    assert!((result.primal[1] + 0.5).abs() < 1e-8);
    assert!((result.primal[2] + 0.5).abs() < 1e-8);
    assert!((result.dual[0] + 1.0).abs() < 1e-8);
    assert!((result.slack[0] - 1.0).abs() < 1e-8);
}

#[test]
fn chsh_reaches_the_tsirelson_bound_at_each_available_level() {
    let terms = chsh_terms().map(|(word, coefficient)| (word, f64::from(coefficient)));
    for level in [NpaLevel::One, NpaLevel::OnePlusAb, NpaLevel::Two] {
        let matrix = NpaMatrix::for_chsh(level).unwrap();
        let result = solve_npa_bound(&matrix, &terms, SdpOptions::default()).unwrap();
        verify_witness(&result, -2.0 * 2.0_f64.sqrt());
        let mut values = BTreeMap::new();
        for row in 0..matrix.dimension() {
            for col in 0..matrix.dimension() {
                let value = result.primal[row * matrix.dimension() + col];
                let word = matrix.entry(row, col).unwrap();
                if row == col {
                    assert!((value - 1.0).abs() < 1e-7);
                }
                if let Some(previous) = values.insert(word, value) {
                    assert!((value - previous).abs() < 1e-7);
                }
            }
        }
        let reconstructed: f64 = terms
            .iter()
            .map(|(word, weight)| values[word] * weight)
            .sum();
        assert!((reconstructed + result.primal_objective).abs() < 1e-7);
    }
}

#[test]
fn tilted_chsh_uses_marginals_in_a_stronger_relaxation() {
    let tilt = 1.0;
    let matrix = NpaMatrix::for_chsh(NpaLevel::OnePlusAb).unwrap();
    let result = solve_npa_bound(&matrix, &tilted_chsh_terms(tilt), SdpOptions::default()).unwrap();
    verify_witness(&result, -(8.0 + 2.0 * tilt * tilt).sqrt());
}

#[test]
fn i3322_matches_local_normalization_and_nonlocal_npa_bound() {
    let matrix = NpaMatrix::new(NpaLevel::OnePlusAb, 3, 3).unwrap();
    let terms = i3322_terms();
    let local = (0_u8..64)
        .map(|bits| {
            terms
                .iter()
                .map(|(word, value)| {
                    value
                        * word
                            .observables()
                            .map(|op| {
                                let setting = match op {
                                    Observable::Alice(i) => i,
                                    Observable::Bob(i) => 3 + i,
                                };
                                if (bits >> setting) & 1 == 0 {
                                    1.0
                                } else {
                                    -1.0
                                }
                            })
                            .product::<f64>()
                })
                .sum::<f64>()
        })
        .fold(f64::NEG_INFINITY, f64::max);
    assert_eq!(local, 0.0);
    let result = solve_npa_bound(&matrix, &terms, SdpOptions::default()).unwrap();
    verify_witness(&result, -0.251_470_9);
}

#[test]
fn observed_correlator_conditions_a_bell_bound() {
    let matrix = NpaMatrix::for_chsh(NpaLevel::One).unwrap();
    let terms = chsh_terms().map(|(word, coefficient)| (word, f64::from(coefficient)));
    let a0b0 = NpaWord::new(&[Observable::Alice(0), Observable::Bob(0)]).unwrap();
    let observed = NpaConstraint {
        terms: vec![(a0b0, 1.0)],
        value: 0.0,
    };
    let result =
        solve_npa_bound_with_constraints(&matrix, &terms, &[observed], SdpOptions::default())
            .unwrap();
    verify_witness(&result, -1.5 * 3.0_f64.sqrt());
}

#[test]
fn error_for_malformed_objective_or_missing_moment() {
    assert!(matches!(
        SdpProblem::new(2, &[0.0, 1.0, 0.0, 0.0], &[]),
        Err(SdpError::Objective)
    ));
    let matrix = NpaMatrix::for_chsh(NpaLevel::One).unwrap();
    let absent = NpaWord::new(&[Observable::Alice(5)]).unwrap();
    assert_eq!(
        solve_npa_bound(&matrix, &[(absent.clone(), 1.0)], SdpOptions::default()),
        Err(SdpError::MissingMoment(absent))
    );
}

#[test]
fn detects_dependent_equalities_without_claiming_a_certificate() {
    let row = vec![1.0, 0.0, 0.0, 1.0];
    let problem =
        SdpProblem::new(2, &[1.0, 0.0, 0.0, 1.0], &[(row.clone(), 1.0), (row, 2.0)]).unwrap();
    assert!(matches!(
        problem.solve(SdpOptions::default()),
        Err(SdpError::SingularNewtonSystem(0))
    ));
}

#[test]
fn handles_an_empty_equality_operator() {
    let problem = SdpProblem::new(1, &[2.0], &[]).unwrap();
    let result = problem.solve(SdpOptions::default()).unwrap();
    verify_witness(&result, 0.0);
    assert!(result.dual.is_empty());
    assert!((result.slack[0] - 2.0).abs() < 1e-8);
    let sparse = problem.to_sdpa_sparse();
    assert_eq!(
        SdpProblem::from_sdpa_sparse(&sparse)
            .unwrap()
            .to_sdpa_sparse(),
        sparse,
    );
}

#[test]
fn sdpa_sparse_round_trip_uses_official_signs_and_upper_triangle() {
    let problem = SdpProblem::new(
        2,
        &[2.0, -1.0, -1.0, 4.0],
        &[(vec![1.0, 0.5, 0.5, 1.0], 3.0)],
    )
    .unwrap();
    let sparse = problem.to_sdpa_sparse();
    assert_eq!(
        sparse,
        concat!(
            "1\n1\n2\n-3e0\n",
            "0 1 1 1 -2e0\n0 1 1 2 1e0\n0 1 2 2 -4e0\n",
            "1 1 1 1 -1e0\n1 1 1 2 -5e-1\n1 1 2 2 -1e0\n",
        )
    );
    assert_eq!(
        SdpProblem::from_sdpa_sparse(&sparse)
            .unwrap()
            .to_sdpa_sparse(),
        sparse
    );
}

#[test]
fn sdpa_sparse_preserves_mixed_blocks_and_their_optimization() {
    let text = concat!(
        "* Example with a full PSD block and a diagonal block\n",
        "\"objective matrices follow\"\n",
        "1 = mDIM\n2 = nBLOCK\n{2, -2} = bLOCKsTRUCT\n(-1)\n",
        "0 1 1 1 -2\n0 1 2 1 1\n0 1 2 2 -2\n",
        "0 2 1 1 -3\n0 2 2 2 -4\n",
        "1 1 1 1 -1\n1 1 2 2 -1\n1 2 1 1 -1\n1 2 2 2 -1\n",
    );
    let problem = SdpProblem::from_sdpa_sparse(text).unwrap();
    let canonical = problem.to_sdpa_sparse();
    assert!(canonical.starts_with("1\n2\n2 -2\n-1e0\n"));
    assert!(canonical.contains("0 1 1 2 1e0\n"));
    assert!(canonical.contains("0 2 2 2 -4e0\n"));
    let imported = SdpProblem::from_sdpa_sparse(&canonical).unwrap();
    assert_eq!(imported.to_sdpa_sparse(), canonical);
    verify_witness(&imported.solve(SdpOptions::default()).unwrap(), 1.0);
}

#[test]
fn sdpa_sparse_rejects_malformed_input_and_duplicate_coordinates() {
    let duplicate = "1\n1\n2\n-1\n0 1 1 2 0\n0 1 2 1 -1\n";
    assert!(matches!(
        SdpProblem::from_sdpa_sparse(duplicate),
        Err(SdpaError::DuplicateEntry { line: 6 })
    ));
    for text in [
        "",
        "1\n0\n",
        "1\n1\n0\n",
        "1\n1\n1\nNaN\n",
        "1\n1\n1\n1\n2 1 1 1 1\n",
        "1\n1\n1\n1\n0 2 1 1 1\n",
        "1\n1\n1\n1\n0 1 0 1 1\n",
        "1\n1\n1\n1\n0 1 1 2 1\n",
        "1\n1\n1\n1\n0 1 1 1 inf\n",
        "1\n1\n1\n1\n0 1 1 1\n",
        "1\n1\n-2\n1\n0 1 1 2 1\n",
        "1\n2\n512 512\n1\n",
    ] {
        assert!(
            SdpProblem::from_sdpa_sparse(text).is_err(),
            "accepted {text:?}"
        );
    }
}

#[test]
fn npa_sdpa_round_trip_preserves_chsh_and_observations() {
    let moments = NpaMatrix::for_chsh(NpaLevel::One).unwrap();
    let terms = chsh_terms().map(|(word, weight)| (word, f64::from(weight)));
    let observations = [NpaConstraint {
        terms: vec![terms[0].clone()],
        value: std::f64::consts::FRAC_1_SQRT_2,
    }];
    for constraints in [&[][..], &observations[..]] {
        let sparse = npa_to_sdpa_sparse(&moments, &terms, constraints).unwrap();
        let imported = SdpProblem::from_sdpa_sparse(&sparse).unwrap();
        assert_eq!(sparse, imported.to_sdpa_sparse());
        let result = imported.solve(SdpOptions::default()).unwrap();
        verify_witness(&result, -2.0 * 2.0_f64.sqrt());
        let direct =
            solve_npa_bound_with_constraints(&moments, &terms, constraints, SdpOptions::default())
                .unwrap();
        assert_eq!(result, direct);
    }
}

const SDPA_MIXED_REPORT: &str = concat!(
    "SDPA start at [test fixture]\n",
    "phase.value  = pdOPT\n   Iteration = 12\n        gap  = +3.0e-1\n",
    "objValPrimal = -5.7e0\nobjValDual = -6.0e0\n",
    "p.feas.error = +1.0e-8\nd.feas.error = +2.0e-8\n",
    "xVec =\n{+1.9e0,-2.0e0}\n",
    "xMat =\n{\n{ {+0.1,+0.0},\n  {+0.0,+1.0} }\n{+2.0,+3.0}\n}\n",
    "yMat =\n{\n{ {+3.0,+1.0},\n  {+1.0,+4.0} }\n{+4.0,+5.0}\n}\n",
    "SDPA end at [test fixture]\n",
);

#[test]
fn sdpa_solution_maps_cli_witness_to_symrs_conventions() {
    let solution = parse_sdpa_solution(SDPA_MIXED_REPORT).unwrap();
    assert_eq!(solution.dimension, 4);
    assert_eq!(
        solution.primal,
        [
            3., 1., 0., 0., 1., 4., 0., 0., 0., 0., 4., 0., 0., 0., 0., 5.
        ]
    );
    assert_eq!(solution.dual, [1.9, -2.]);
    assert_eq!(
        solution.slack,
        [
            0.1, 0., 0., 0., 0., 1., 0., 0., 0., 0., 2., 0., 0., 0., 0., 3.
        ]
    );
    assert_eq!(solution.primal_objective, 6.0);
    assert_eq!(solution.dual_objective, 5.7);
    assert_eq!(solution.duality_gap, 0.3);
    assert_eq!(solution.primal_feasibility_error, 2e-8);
    assert_eq!(solution.dual_feasibility_error, 1e-8);
    assert_eq!(solution.iterations, 12);
}

#[test]
fn sdpa_solution_rejects_wrong_phase_and_malformed_witnesses() {
    assert_eq!(
        parse_sdpa_solution(&SDPA_MIXED_REPORT.replace("pdOPT", "pINF_dFEAS")),
        Err(SdpaError::SolverPhase("pINF_dFEAS".into()))
    );
    for (before, after) in [
        ("xVec =", "xVec -"),
        ("{+4.0,+5.0}", "{+4.0}"),
        ("{+1.0,+4.0}", "{+1.0}"),
        ("{+1.0,+4.0}", "{+1.0,+4.0"),
        ("-6.0e0", "NaN"),
        ("+2.0e-8", "-2.0e-8"),
    ] {
        let malformed = SDPA_MIXED_REPORT.replace(before, after);
        assert!(
            parse_sdpa_solution(&malformed).is_err(),
            "accepted {malformed:?}"
        );
    }
}

fn verify_witness(solution: &SdpSolution, optimal: f64) {
    assert!(
        (solution.primal_objective - optimal).abs() < 1e-7,
        "{} != {optimal}",
        solution.primal_objective
    );
    assert!((solution.dual_objective - optimal).abs() < 1e-7);
    assert!(solution.duality_gap < 1e-7);
    assert!(solution.primal_residual < 1e-7);
    assert!(solution.dual_residual < 1e-7);
    for data in [&solution.primal, &solution.slack] {
        let matrix = Matrix::symmetric(solution.dimension, data).unwrap();
        assert!(Cholesky::factor(matrix).is_some());
    }
}
