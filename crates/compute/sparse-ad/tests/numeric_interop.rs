use std::collections::BTreeMap;

use symrs_core::{Expr, Symbol};
use symrs_sparse_ad::ad::sparse_jacobian;
use symrs_sparse_ad::kkt::NlpProblem;
use symrs_sparse_ad::nlp::NlpError;

#[test]
fn hs71_sparse_callbacks_match_finite_differences() {
    let problem = hs71();
    let compiled = problem.compile_numeric(&BTreeMap::new()).unwrap();
    let x = [1.2, 4.4, 3.3, 1.7];
    let lagrange = [0.6, -1.7];
    let factor = 0.75;
    let [h, g] = constraints(x);
    near(compiled.objective(&x).unwrap(), objective(x), 1e-12);
    let actual_constraints = compiled.constraints(&x).unwrap();
    near(actual_constraints[0], h, 1e-12);
    near(actual_constraints[1], g, 1e-12);
    let grad = compiled.gradient(&x).unwrap();
    let step = 1e-5;
    for (column, entry) in grad.into_iter().enumerate() {
        let plus = shift(x, column, step);
        let minus = shift(x, column, -step);
        near(
            entry,
            (objective(plus) - objective(minus)) / (2.0 * step),
            1e-8,
        );
    }

    let (values, rows, cols, shape) = compiled.jacobian_coo(&x).unwrap();
    assert_eq!(shape, (2, 4));
    assert_eq!(rows, [0, 0, 0, 0, 1, 1, 1, 1]);
    assert_eq!(cols, [0, 1, 2, 3, 0, 1, 2, 3]);
    for ((&value, &row), &col) in values.iter().zip(&rows).zip(&cols) {
        let plus = constraints(shift(x, col, step));
        let minus = constraints(shift(x, col, -step));
        near(value, (plus[row] - minus[row]) / (2.0 * step), 1e-8);
    }
    assert_eq!(
        compiled.jacobian_csr(&x).unwrap(),
        (values, cols, vec![0, 4, 8], shape)
    );

    let lagrangian = |x| {
        let [h, g] = constraints(x);
        factor * objective(x) + lagrange[0] * h + lagrange[1] * g
    };
    let (values, rows, cols, shape) = compiled.hessian_coo(&x, &lagrange, factor).unwrap();
    assert_eq!(shape, (4, 4));
    assert_eq!(compiled.hessian_structure(), (rows.clone(), cols.clone()));
    assert_eq!(values.len(), 10);
    let step = 2e-4;
    for ((value, row), col) in values.into_iter().zip(rows).zip(cols) {
        assert!(col <= row);
        let first = shift(x, row, step);
        let second = shift(x, row, -step);
        let expected = (lagrangian(shift(first, col, step))
            - lagrangian(shift(first, col, -step))
            - lagrangian(shift(second, col, step))
            + lagrangian(shift(second, col, -step)))
            / (4.0 * step * step);
        near(value, expected, 4e-6);
    }
}

#[test]
fn compiled_sparse_matrix_keeps_structural_zeros_and_empty_rows() {
    let variables = [Symbol::new("x"), Symbol::new("y"), Symbol::new("z")];
    let p = Symbol::new("p");
    let matrix = sparse_jacobian(
        &[
            Expr::mul([Expr::symbol("x"), Expr::symbol("z")]),
            0.into(),
            Expr::mul([Expr::symbol("p"), Expr::symbol("y")]),
        ],
        &variables,
    )
    .unwrap();
    assert!(
        matches!(matrix.compile_numeric(&variables, &BTreeMap::new()), Err(NlpError::MissingParameter(symbol)) if symbol == p)
    );
    let compiled = matrix
        .compile_numeric(&variables, &BTreeMap::from([(p, 5.0)]))
        .unwrap();
    assert_eq!(
        compiled.evaluate_csr(&[0.0, 7.0, 2.0]).unwrap(),
        (vec![2.0, 0.0, 5.0], vec![0, 2, 1], vec![0, 2, 2, 3], (3, 3))
    );
    assert!(matches!(
        compiled.values(&[0.0, f64::NAN, 2.0]),
        Err(NlpError::NonfiniteInput { index: 1, .. })
    ));
}

#[test]
fn unconstrained_linear_program_has_empty_sparse_derivatives() {
    let problem =
        NlpProblem::new(vec![Symbol::new("x")], Expr::symbol("x"), vec![], vec![]).unwrap();
    let compiled = problem.compile_numeric(&BTreeMap::new()).unwrap();
    assert_eq!(compiled.gradient(&[2.0]).unwrap(), [1.0]);
    assert_eq!(
        compiled.jacobian_csr(&[2.0]).unwrap(),
        (vec![], vec![], vec![0], (0, 1))
    );
    assert_eq!(
        compiled.hessian_coo(&[2.0], &[], 1.0).unwrap(),
        (vec![], vec![], vec![], (1, 1))
    );
    assert!(matches!(
        compiled.hessian_values(&[2.0], &[1.0], 1.0),
        Err(NlpError::EvaluationShape {
            expected: 0,
            actual: 1,
            ..
        })
    ));
}

#[test]
fn callback_domains_are_checked_per_output() {
    let x = Expr::symbol("x");
    let reciprocal = Expr::pow(x.clone(), -1).unwrap();
    let problem = NlpProblem::new(vec![Symbol::new("x")], reciprocal, vec![x], vec![]).unwrap();
    let compiled = problem.compile_numeric(&BTreeMap::new()).unwrap();
    assert_eq!(compiled.constraints(&[0.0]).unwrap(), [0.0]);
    assert!(matches!(
        compiled.objective(&[0.0]),
        Err(NlpError::EvaluationDomain("objective"))
    ));
    assert_eq!(compiled.objective(&[2.0]).unwrap(), 0.5);
}

fn hs71() -> NlpProblem {
    let names = ["a", "b", "c", "d"];
    let [a, b, c, d] = names.map(Expr::symbol);
    let objective = Expr::add([
        Expr::mul([
            a.clone(),
            d.clone(),
            Expr::add([a.clone(), b.clone(), c.clone()]),
        ]),
        c.clone(),
    ]);
    let equality = Expr::add(
        [a.clone(), b.clone(), c.clone(), d.clone()]
            .map(|v| Expr::pow(v, 2).unwrap())
            .into_iter()
            .chain([(-40).into()]),
    );
    let inequality = Expr::add([25.into(), Expr::mul([(-1).into(), a, b, c, d])]);
    NlpProblem::new(
        names.map(Symbol::new).to_vec(),
        objective,
        vec![equality],
        vec![inequality],
    )
    .unwrap()
}

fn objective([a, b, c, d]: [f64; 4]) -> f64 {
    a * d * (a + b + c) + c
}

fn constraints(x: [f64; 4]) -> [f64; 2] {
    [
        x.iter().map(|v| v * v).sum::<f64>() - 40.0,
        25.0 - x.iter().product::<f64>(),
    ]
}

fn shift(mut x: [f64; 4], i: usize, delta: f64) -> [f64; 4] {
    x[i] += delta;
    x
}

fn near(actual: f64, expected: f64, tolerance: f64) {
    assert!(
        (actual - expected).abs() <= tolerance,
        "{actual} differs from {expected}"
    );
}
