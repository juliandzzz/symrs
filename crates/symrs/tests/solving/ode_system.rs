use num_rational::BigRational;
use symrs::{
    Expr, LinearOdeSystemError, LinearOdeSystemSolution, MAX_LINEAR_ODE_SYSTEM_DIMENSION, Symbol,
    solve_linear_ode_system,
};

fn integer(value: i64) -> BigRational {
    BigRational::from_integer(value.into())
}

fn ratio(numerator: i64, denominator: i64) -> BigRational {
    BigRational::new(numerator.into(), denominator.into())
}

fn matrix<const N: usize>(entries: [[i64; N]; N]) -> Vec<Vec<BigRational>> {
    entries
        .into_iter()
        .map(|row| row.map(integer).into())
        .collect()
}

fn assert_certified(solution: &LinearOdeSystemSolution, expected: &[Expr]) {
    assert_eq!(solution.expressions(), expected);
    assert_eq!(
        solution.verification_residuals(),
        vec![Expr::integer(0); expected.len()],
    );
    assert!(
        solution
            .expressions()
            .iter()
            .all(|expr| expr.domain_conditions().is_empty())
    );
}

#[test]
fn certifies_every_two_by_two_matrix_with_entries_in_minus_one_to_one() {
    let x = Symbol::new("x");
    let point = ratio(3, 5);
    let y0 = [ratio(2, 3), ratio(-3, 4)];
    for mut pattern in 0..3_i64.pow(4) {
        let entries = std::array::from_fn(|_| {
            std::array::from_fn(|_| {
                let value = pattern % 3 - 1;
                pattern /= 3;
                value
            })
        });
        let a = matrix::<2>(entries);
        let solution = solve_linear_ode_system(&a, &x, &point, &y0)
            .unwrap_or_else(|error| panic!("matrix {entries:?}: {error}"));
        assert_eq!(
            solution.verification_residuals(),
            &[Expr::integer(0), Expr::integer(0)]
        );
        assert!(
            solution
                .expressions()
                .iter()
                .all(|expr| expr.domain_conditions().is_empty())
        );
    }
}

#[test]
fn real_distinct_irrational_modes_with_exact_residuals() {
    let x = Expr::symbol("x");
    let root = Expr::pow_rational(Expr::integer(2), ratio(1, 2)).unwrap();
    let angle = Expr::mul([root.clone(), x]);
    let even = Expr::apply("cosh", [angle.clone()]);
    let odd = Expr::apply("sinh", [angle]);
    let solution = solve_linear_ode_system(
        &matrix([[0, 2], [1, 0]]),
        &Symbol::new("x"),
        &integer(0),
        &[integer(2), integer(3)],
    )
    .unwrap();
    assert_certified(
        &solution,
        &[
            Expr::add([
                Expr::mul([Expr::integer(2), even.clone()]),
                Expr::mul([Expr::integer(3), root.clone(), odd.clone()]),
            ]),
            Expr::add([Expr::mul([Expr::integer(3), even]), Expr::mul([root, odd])]),
        ],
    );
}

#[test]
fn real_distinct_rational_modes_fold_the_frequency_exactly() {
    let x = Expr::symbol("x");
    let growth = Expr::apply("exp", [Expr::mul([Expr::integer(3), x.clone()])]);
    let solution = solve_linear_ode_system(
        &matrix([[3, 1], [1, 3]]),
        &Symbol::new("x"),
        &integer(0),
        &[integer(2), integer(0)],
    )
    .unwrap();
    assert_certified(
        &solution,
        &[
            Expr::mul([
                Expr::integer(2),
                growth.clone(),
                Expr::apply("cosh", [x.clone()]),
            ]),
            Expr::mul([Expr::integer(2), growth, Expr::apply("sinh", [x])]),
        ],
    );
}

#[test]
fn complex_eigenvalues_use_real_trigonometric_solution_and_shifted_initial_point() {
    let time = Expr::add([
        Expr::symbol("x"),
        Expr::from_normalized_rational(ratio(-2, 3)),
    ]);
    let root = Expr::pow_rational(Expr::integer(2), ratio(1, 2)).unwrap();
    let angle = Expr::mul([root.clone(), time.clone()]);
    let growth = Expr::apply("exp", [time]);
    let solution = solve_linear_ode_system(
        &matrix([[1, -2], [1, 1]]),
        &Symbol::new("x"),
        &ratio(2, 3),
        &[integer(1), integer(0)],
    )
    .unwrap();
    assert_certified(
        &solution,
        &[
            Expr::mul([growth.clone(), Expr::apply("cos", [angle.clone()])]),
            Expr::mul([
                Expr::from_normalized_rational(ratio(1, 2)),
                root,
                growth,
                Expr::apply("sin", [angle]),
            ]),
        ],
    );
}

#[test]
fn defective_nondiagonal_pair_keeps_both_polynomial_modes() {
    let time = Expr::add([
        Expr::symbol("x"),
        Expr::from_normalized_rational(ratio(-7, 5)),
    ]);
    let growth = Expr::apply("exp", [Expr::mul([Expr::integer(2), time.clone()])]);
    let solution = solve_linear_ode_system(
        &matrix([[3, 1], [-1, 1]]),
        &Symbol::new("x"),
        &ratio(7, 5),
        &[integer(2), integer(3)],
    )
    .unwrap();
    assert_certified(
        &solution,
        &[
            Expr::add([
                Expr::mul([Expr::integer(2), growth.clone()]),
                Expr::mul([Expr::integer(5), time.clone(), growth.clone()]),
            ]),
            Expr::add([
                Expr::mul([Expr::integer(3), growth.clone()]),
                Expr::mul([Expr::integer(-5), time, growth]),
            ]),
        ],
    );
}

#[test]
fn handles_independent_interleaved_pair_and_permuted_triangular_blocks() {
    let time = Expr::add([Expr::symbol("x"), Expr::integer(2)]);
    let exp = Expr::apply("exp", [time.clone()]);
    let exp2 = Expr::apply("exp", [Expr::mul([Expr::integer(2), time.clone()])]);
    let solution = solve_linear_ode_system(
        &matrix([
            [2, 0, 0, 1, 0],
            [0, 0, 0, 0, -1],
            [0, 0, 1, 0, 0],
            [0, 0, 1, 1, 0],
            [0, 1, 0, 0, 0],
        ]),
        &Symbol::new("x"),
        &integer(-2),
        &[integer(4), integer(1), integer(1), integer(0), integer(0)],
    )
    .unwrap();
    assert_certified(
        &solution,
        &[
            Expr::add([
                Expr::mul([Expr::integer(5), exp2]),
                Expr::mul([Expr::integer(-1), exp.clone()]),
                Expr::mul([Expr::integer(-1), time.clone(), exp.clone()]),
            ]),
            Expr::apply("cos", [time.clone()]),
            exp.clone(),
            Expr::mul([time.clone(), exp]),
            Expr::apply("sin", [time]),
        ],
    );
}

#[test]
fn handles_bounded_nilpotent_chain_with_repeated_eigenvalue() {
    let n = MAX_LINEAR_ODE_SYSTEM_DIMENSION;
    let t = Expr::symbol("x");
    let mut system = vec![vec![integer(0); n]; n];
    for (row, entries) in system.iter_mut().enumerate().skip(1) {
        entries[row - 1] = integer(1);
    }
    let mut y0 = vec![integer(0); n];
    y0[0] = integer(1);
    let solution = solve_linear_ode_system(&system, &Symbol::new("x"), &integer(0), &y0).unwrap();
    let mut expected = vec![Expr::integer(1)];
    let mut factorial = integer(1);
    for degree in 1..n {
        factorial *= BigRational::from_integer(degree.into());
        expected.push(Expr::mul([
            Expr::from_normalized_rational(factorial.recip()),
            Expr::pow(t.clone(), degree).unwrap(),
        ]));
    }
    assert_certified(&solution, &expected);
}

#[test]
fn raw_rational_input_is_normalized_and_rejects_zero_denominators() {
    let x = Symbol::new("x");
    let two = BigRational::new_raw((-4).into(), (-2).into());
    let half = BigRational::new_raw((-3).into(), (-6).into());
    let invalid = BigRational::new_raw(1.into(), 0.into());
    let valid_matrix = [vec![two]];
    let solution =
        solve_linear_ode_system(&valid_matrix, &x, &half, std::slice::from_ref(&half)).unwrap();
    assert_certified(
        &solution,
        &[Expr::mul([
            Expr::from_normalized_rational(ratio(1, 2)),
            Expr::apply(
                "exp",
                [Expr::mul([
                    Expr::integer(2),
                    Expr::add([
                        Expr::symbol("x"),
                        Expr::from_normalized_rational(ratio(-1, 2)),
                    ]),
                ])],
            ),
        ])],
    );
    assert_eq!(
        solve_linear_ode_system(
            &[vec![invalid.clone()]],
            &x,
            &half,
            std::slice::from_ref(&half)
        ),
        Err(LinearOdeSystemError::InvalidRational),
    );
    assert_eq!(
        solve_linear_ode_system(&valid_matrix, &x, &invalid, std::slice::from_ref(&half)),
        Err(LinearOdeSystemError::InvalidRational),
    );
    assert_eq!(
        solve_linear_ode_system(&valid_matrix, &x, &half, &[invalid]),
        Err(LinearOdeSystemError::InvalidRational),
    );
}

#[test]
fn rejects_invalid_dimensions_and_unsupported_coupling() {
    let x = Symbol::new("x");
    let point = integer(0);
    for (a, y) in [
        (vec![], vec![]),
        (vec![vec![integer(0), integer(0)]], vec![integer(1)]),
        (matrix([[1]]), vec![]),
    ] {
        assert_eq!(
            solve_linear_ode_system(&a, &x, &point, &y),
            Err(LinearOdeSystemError::InvalidDimensions),
        );
    }
    let maximum = MAX_LINEAR_ODE_SYSTEM_DIMENSION;
    let dimension = maximum + 1;
    assert_eq!(
        solve_linear_ode_system(&vec![vec![]; dimension], &x, &point, &[]),
        Err(LinearOdeSystemError::DimensionLimit { dimension, maximum }),
    );
    assert_eq!(
        solve_linear_ode_system(
            &matrix([[0, 1, 0], [0, 0, 1], [1, 1, 0]]),
            &x,
            &point,
            &[integer(1), integer(2), integer(3)],
        ),
        Err(LinearOdeSystemError::UnsupportedCoupledBlock { size: 3 }),
    );
}

#[test]
fn certifies_dense_rational_spectrum_and_nonreal_cyclic_spectrum() {
    let x = Symbol::new("x");
    let initial = [integer(1), integer(2), integer(3)];
    let point = ratio(7, 4);
    let time = Expr::add([Expr::symbol("x"), Expr::from_normalized_rational(-&point)]);
    let exp = Expr::apply("exp", [time.clone()]);
    let exp4 = Expr::apply("exp", [Expr::mul([Expr::integer(4), time.clone()])]);
    let dense = solve_linear_ode_system(
        &matrix([[2, 1, 1], [1, 2, 1], [1, 1, 2]]),
        &x,
        &point,
        &initial,
    )
    .unwrap();
    let common = Expr::mul([Expr::integer(2), exp4]);
    assert_certified(
        &dense,
        &[
            Expr::add([common.clone(), Expr::mul([Expr::integer(-1), exp.clone()])]),
            common.clone(),
            Expr::add([common, exp]),
        ],
    );

    let cyclic = solve_linear_ode_system(
        &matrix([[0, 1, 0], [0, 0, 1], [1, 0, 0]]),
        &x,
        &point,
        &initial,
    )
    .unwrap();
    let frequency = Expr::pow_rational(Expr::rational(3, 4).unwrap(), ratio(1, 2)).unwrap();
    let angle = Expr::mul([frequency.clone(), time.clone()]);
    let damp = Expr::apply(
        "exp",
        [Expr::mul([Expr::rational(-1, 2).unwrap(), time.clone()])],
    );
    let cosine = Expr::mul([damp.clone(), Expr::apply("cos", [angle.clone()])]);
    let sine = Expr::mul([
        Expr::rational(2, 3).unwrap(),
        frequency,
        damp,
        Expr::apply("sin", [angle]),
    ]);
    let common = Expr::mul([Expr::integer(2), Expr::apply("exp", [time])]);
    assert_certified(
        &cyclic,
        &[
            Expr::add([
                common.clone(),
                Expr::mul([Expr::integer(-1), cosine.clone()]),
                Expr::mul([Expr::integer(-1), sine.clone()]),
            ]),
            Expr::add([common.clone(), Expr::mul([Expr::integer(2), sine.clone()])]),
            Expr::add([common, cosine, Expr::mul([Expr::integer(-1), sine])]),
        ],
    );
}

#[test]
fn certifies_a_dense_jordan_chain_with_three_repeated_rational_poles() {
    let x = Symbol::new("x");
    let t = Expr::symbol("x");
    let growth = Expr::apply("exp", [Expr::mul([Expr::integer(2), t.clone()])]);
    let squared = Expr::mul([
        Expr::rational(1, 2).unwrap(),
        Expr::pow(t.clone(), 2).unwrap(),
        growth.clone(),
    ]);
    let result = solve_linear_ode_system(
        &matrix([[0, 3, -1], [-1, 3, 0], [0, -1, 3]]),
        &x,
        &integer(0),
        &[integer(1), integer(0), integer(0)],
    )
    .unwrap();
    assert_certified(
        &result,
        &[
            Expr::add([
                growth.clone(),
                Expr::mul([Expr::integer(-2), t.clone(), growth.clone()]),
                squared.clone(),
            ]),
            Expr::add([Expr::mul([Expr::integer(-1), t, growth]), squared.clone()]),
            squared,
        ],
    );
}
