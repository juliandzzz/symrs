use num_bigint::BigInt;

use super::*;

#[test]
fn verifies_rank_deficient_affine_matrix_witness_with_both_gram_blocks() {
    // P(t,x) = (a+xb)(a+xb)ᵀ + xccᵀ + (3t−1)E₀₀.
    let constraint = AffinePolynomialMatrix::new(
        matrix(2, &[&[0, 2, 2, 4], &[-1, -2, -2, 5], &[1, -1, -1, 1]]),
        vec![matrix(2, &[&[3, 0, 0, 0]])],
    )
    .unwrap();
    assert_eq!(constraint.gram_orders(), [4, 2]);
    let program = PolynomialMatrixProgram::new(rationals(&[3]), vec![constraint]).unwrap();
    let parameters = [BigRational::new(1.into(), 3.into())];
    let gram = GramPair {
        unweighted: outer(&[1, 2, -1, 1]),
        weighted: outer(&[1, -1]),
    };
    assert_eq!(
        program.verify(&parameters, std::slice::from_ref(&gram)),
        Ok(q(1))
    );
    assert_eq!(
        program.verify(&[q(0)], &[gram]),
        Err(PmpError::CoefficientMismatch {
            constraint: 0,
            power: 0,
            row: 0,
            column: 0
        })
    );
}

#[test]
fn rejects_psd_witness_that_disagrees_at_highest_power() {
    let program = fixed_program(matrix(1, &[&[0], &[1], &[1]]));
    let gram = GramPair {
        unweighted: rationals(&[0, 0, 0, 2]),
        weighted: rationals(&[1]),
    };
    assert_eq!(
        program.verify(&[], &[gram]),
        Err(PmpError::CoefficientMismatch {
            constraint: 0,
            power: 2,
            row: 0,
            column: 0
        })
    );
}

#[test]
fn rejects_matching_indefinite_or_negative_gram_blocks() {
    for values in [[0, 1, 1, 0], [1, 2, 2, 1]] {
        let program = fixed_program(matrix(2, &[&values]));
        let gram = GramPair {
            unweighted: rationals(&values),
            weighted: vec![],
        };
        assert_eq!(
            program.verify(&[], &[gram]),
            Err(PmpError::NotPositiveSemidefinite {
                constraint: 0,
                block: 0
            })
        );
    }
    let program = fixed_program(matrix(1, &[&[1], &[-1]]));
    let gram = GramPair {
        unweighted: rationals(&[1]),
        weighted: rationals(&[-1]),
    };
    assert_eq!(
        program.verify(&[], &[gram]),
        Err(PmpError::NotPositiveSemidefinite {
            constraint: 0,
            block: 1
        })
    );
}

#[test]
fn validates_model_and_witness_shapes_and_rationals() {
    let invalid = BigRational::new_raw(1.into(), 0.into());
    assert_eq!(
        PolynomialMatrix::new(1, vec![vec![invalid.clone()]]),
        Err(PmpError::InvalidRational)
    );
    assert_eq!(
        PolynomialMatrix::new(usize::MAX, vec![]),
        Err(PmpError::MatrixOrder)
    );
    assert_eq!(
        PolynomialMatrix::new(2, vec![rationals(&[1, 2, 3, 4])]),
        Err(PmpError::CoefficientShape { power: 0, order: 2 })
    );
    let program = fixed_program(matrix(1, &[&[1]]));
    assert_eq!(
        program.verify(&[], &[]),
        Err(PmpError::GramPairCount {
            expected: 1,
            actual: 0
        })
    );
    let gram = GramPair {
        unweighted: rationals(&[1]),
        weighted: rationals(&[0]),
    };
    assert_eq!(
        program.verify(&[], &[gram]),
        Err(PmpError::GramShape {
            constraint: 0,
            block: 1,
            order: 0
        })
    );
    let gram = GramPair {
        unweighted: vec![invalid],
        weighted: vec![],
    };
    assert_eq!(program.verify(&[], &[gram]), Err(PmpError::InvalidRational));
}

#[test]
fn numerically_maximizes_quadratic_nonnegativity_on_the_half_line() {
    // (x−1)²−t is nonnegative exactly when t <= 0.
    let program = one_parameter(matrix(1, &[&[1], &[-2], &[1]]), matrix(1, &[&[-1]]));
    let options = NumericalOptions::default();
    let solution = solve(&program, &[(-1.0, 1.0)], options);
    assert!(solution.rounds > 1, "the LP relaxation must need a PSD cut");
    assert!(solution.objective.abs() < 5e-8, "{solution:?}");
    let gram = GramPair {
        unweighted: rationals(&[1, -1, -1, 1]),
        weighted: rationals(&[0]),
    };
    assert_eq!(program.verify(&[q(0)], &[gram]), Ok(q(0)));
}

#[test]
fn numerically_optimizes_matrix_constraint_with_irrational_optimum() {
    // [[1+x,t],[t,2+x²]] is PSD on x>=0 iff t² <= 2.
    let program = one_parameter(
        matrix(2, &[&[1, 0, 0, 2], &[1, 0, 0, 0], &[0, 0, 0, 1]]),
        matrix(2, &[&[0, 1, 1, 0]]),
    );
    let solution = solve(&program, &[(-2.0, 2.0)], NumericalOptions::default());
    assert!(solution.rounds > 1, "missing PSD cutting planes");
    assert!(
        (solution.objective - 2.0_f64.sqrt()).abs() < 1e-7,
        "{solution:?}"
    );
}

#[test]
fn combines_constraints_with_a_fixed_parameter_and_checks_exact_feasibility() {
    let lower = AffinePolynomialMatrix::new(
        matrix(1, &[&[0], &[1]]),
        vec![matrix(1, &[&[1]]), matrix(1, &[&[-1]])],
    )
    .unwrap();
    let upper = AffinePolynomialMatrix::new(
        matrix(1, &[&[1], &[0], &[1]]),
        vec![matrix(1, &[&[-1]]), matrix(1, &[])],
    )
    .unwrap();
    let program = PolynomialMatrixProgram::new(rationals(&[1, 0]), vec![lower, upper]).unwrap();
    let solution = solve(
        &program,
        &[(-1.0, 2.0), (0.25, 0.25)],
        NumericalOptions::default(),
    );
    assert!((solution.objective - 1.0).abs() < 1e-8, "{solution:?}");
    let t = [q(1), BigRational::new(1.into(), 4.into())];
    let grams = [
        GramPair {
            unweighted: vec![BigRational::new(3.into(), 4.into())],
            weighted: rationals(&[1]),
        },
        GramPair {
            unweighted: rationals(&[0, 0, 0, 1]),
            weighted: rationals(&[0]),
        },
    ];
    assert_eq!(program.verify(&t, &grams), Ok(q(1)));
}

#[test]
fn distinguishes_too_small_a_box_from_exact_infeasibility() {
    let program = fixed_program(matrix(1, &[&[3], &[1]]));
    let options = NumericalOptions {
        gram_entry_bound: 2.0,
        ..NumericalOptions::default()
    };
    assert!(matches!(
        program.solve_numerically(&[], options),
        Ok(NumericalOutcome::BoundedRelaxationInfeasible { .. })
    ));
    let solution = solve(&program, &[], NumericalOptions::default());
    assert!((solution.grams[0].unweighted[0] - 3.0).abs() < 1e-8);
    assert_eq!(
        program.verify(
            &[],
            &[GramPair {
                unweighted: rationals(&[3]),
                weighted: rationals(&[1])
            }]
        ),
        Ok(q(0))
    );
}

#[test]
fn numerical_cancellation_is_not_a_failed_psd_cut() {
    let program = one_parameter(matrix(1, &[&[1], &[-2], &[1]]), matrix(1, &[&[-1]]));
    let token = symrs_core::CancellationToken::new();
    token.cancel();
    let result = symrs_core::with_cancellation(&token, || {
        program.solve_numerically(&[(-1.0, 1.0)], NumericalOptions::default())
    });
    assert!(matches!(result, Err(PmpError::Cancelled(_))));
}

#[test]
fn reports_round_limit_and_invalid_numerical_inputs() {
    let program = one_parameter(matrix(1, &[&[1], &[-2], &[1]]), matrix(1, &[&[-1]]));
    let options = NumericalOptions {
        max_rounds: 1,
        ..NumericalOptions::default()
    };
    let NumericalOutcome::RoundLimit(candidate) =
        program.solve_numerically(&[(-1.0, 1.0)], options).unwrap()
    else {
        panic!("expected the initial LP candidate to need a PSD cut");
    };
    assert_eq!(candidate.rounds, 1);
    assert!(candidate.psd_residual > options.tolerance);
    assert_eq!(
        program.solve_numerically(&[(0.0, f64::INFINITY)], options),
        Err(PmpError::ParameterRange { parameter: 0 })
    );
    let huge = BigRational::from_integer(BigInt::from(1) << 2048);
    let huge_program = PolynomialMatrixProgram::new(vec![huge], vec![]).unwrap();
    assert_eq!(
        huge_program.solve_numerically(&[(0.0, 1.0)], options),
        Err(PmpError::FloatConversion)
    );
}

fn solve(
    program: &PolynomialMatrixProgram,
    bounds: &[(f64, f64)],
    options: NumericalOptions,
) -> NumericalSolution {
    let outcome = program.solve_numerically(bounds, options).unwrap();
    let NumericalOutcome::Approximate(solution) = outcome else {
        panic!("{outcome:?}");
    };
    assert!(solution.coefficient_residual <= options.tolerance);
    assert!(solution.psd_residual <= options.tolerance);
    assert!(solution.box_residual <= options.tolerance);
    solution
}

fn fixed_program(p: PolynomialMatrix) -> PolynomialMatrixProgram {
    PolynomialMatrixProgram::new(
        vec![],
        vec![AffinePolynomialMatrix::new(p, vec![]).unwrap()],
    )
    .unwrap()
}

fn one_parameter(p: PolynomialMatrix, a: PolynomialMatrix) -> PolynomialMatrixProgram {
    PolynomialMatrixProgram::new(
        rationals(&[1]),
        vec![AffinePolynomialMatrix::new(p, vec![a]).unwrap()],
    )
    .unwrap()
}

fn matrix(order: usize, coefficients: &[&[i64]]) -> PolynomialMatrix {
    PolynomialMatrix::new(
        order,
        coefficients
            .iter()
            .map(|values| rationals(values))
            .collect(),
    )
    .unwrap()
}

fn outer(values: &[i64]) -> Vec<BigRational> {
    values
        .iter()
        .flat_map(|&a| values.iter().map(move |&b| q(a * b)))
        .collect()
}

fn rationals(values: &[i64]) -> Vec<BigRational> {
    values.iter().copied().map(q).collect()
}

fn q(n: i64) -> BigRational {
    BigRational::from_integer(n.into())
}
