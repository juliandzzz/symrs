use super::*;
use crate::scalar::is_zero;
use crate::{Chart, Signature};

#[test]
fn linear_f_r_recovers_schwarzschild_vacuum() {
    let metric = MetricTensor::schwarzschild(Expr::symbol("M")).unwrap();
    let lhs = f_r(&metric, &Expr::symbol("R"), &Symbol::new("R")).unwrap();

    assert_eq!(lhs.variance(), (0, 2));
    assert!(lhs.is_zero(), "metric lhs: {lhs:?}");
}

#[test]
fn cosmological_constant_matches_equivalent_curvature_lagrangian() {
    let metric = flat_flrw();
    let lambda = Expr::symbol("Lambda");
    let f = Expr::add([Expr::symbol("R"), scale(lambda.clone(), -2, 1)]);
    let lhs = einstein_hilbert(&metric, &lambda).unwrap();
    let alternative = f_r(&metric, &f, &Symbol::new("R")).unwrap();

    assert_expr(&at_time(lhs.component(&[0, 0]).unwrap(), 0), negate(lambda));
    for mu in 0..metric.dimension() {
        for nu in 0..metric.dimension() {
            assert_expr(
                lhs.component(&[mu, nu]).unwrap(),
                alternative.component(&[mu, nu]).unwrap().clone(),
            );
        }
    }
    assert!(covariant_divergence(&metric, &lhs).unwrap().is_zero());
}

#[test]
fn quadratic_f_r_is_conserved_at_nonconstant_curvature() {
    let metric = flat_flrw();
    let formal_r = Expr::symbol("R");
    let alpha = Expr::symbol("alpha");
    let f = Expr::add([
        formal_r.clone(),
        Expr::mul([alpha.clone(), Expr::pow(formal_r, 2).unwrap()]),
    ]);
    let lhs = f_r(&metric, &f, &Symbol::new("R")).unwrap();

    let ricci_scalar = metric.ricci_scalar().unwrap();
    assert!(!is_zero(
        &partial(&ricci_scalar, &Symbol::new("t")).unwrap()
    ));
    let correction = scale(alpha, -72, 1);
    assert_expr(
        &at_time(lhs.component(&[0, 0]).unwrap(), 0),
        correction.clone(),
    );
    assert_expr(
        &at_time(lhs.component(&[1, 1]).unwrap(), 0),
        Expr::add([Expr::integer(-4), correction]),
    );
    let divergence = covariant_divergence(&metric, &lhs).unwrap();
    assert!(divergence.is_zero(), "metric divergence: {divergence:?}");
}

#[test]
fn brans_dicke_metric_is_not_conserved_off_shell_but_satisfies_noether_identity() {
    let metric = flat_flrw();
    let phi = scale_factor();
    let omega = Expr::symbol("omega");
    let beta = Expr::symbol("beta");
    let potential = Expr::mul([beta.clone(), Expr::pow(Expr::symbol("Phi"), 2).unwrap()]);
    let equations = brans_dicke(&metric, &phi, &omega, &potential, &Symbol::new("Phi")).unwrap();

    assert_expr(
        &at_time(equations.metric_lhs().component(&[0, 0]).unwrap(), 1),
        Expr::add([
            Expr::integer(12),
            negate(omega.clone()),
            scale(beta.clone(), -2, 1),
        ]),
    );
    let scalar_at_one = Expr::add([Expr::integer(12), scale(omega, -7, 1), scale(beta, -4, 1)]);
    assert_expr(&at_time(equations.scalar_lhs(), 1), scalar_at_one.clone());
    let divergence = equations.metric_divergence().unwrap();
    assert!(!divergence.is_zero());
    assert_expr(
        &at_time(divergence.component(&[0]).unwrap(), 1),
        negate(scalar_at_one),
    );
    let noether = equations.noether_residual().unwrap();
    assert!(noether.is_zero(), "Noether residual: {noether:?}");
}

#[test]
fn divergence_contracts_the_derivative_and_first_tensor_slot_in_a_null_basis() {
    let chart = Chart::new(["x", "y"].into_iter().map(Symbol::new).collect()).unwrap();
    let (x, y) = (Expr::symbol("x"), Expr::symbol("y"));
    let (zero, one) = (Expr::integer(0), Expr::integer(1));
    let metric = MetricTensor::new(
        chart.clone(),
        vec![vec![zero.clone(), one.clone()], vec![one, zero.clone()]],
    )
    .unwrap();
    let tensor = CoordinateTensor::from_components(
        chart,
        0,
        2,
        vec![
            zero.clone(),
            Expr::pow(y.clone(), 2).unwrap(),
            Expr::pow(x.clone(), 3).unwrap(),
            zero,
        ],
    )
    .unwrap();

    let divergence = covariant_divergence(&metric, &tensor).unwrap();
    assert_eq!(divergence.variance(), (0, 1));
    assert_expr(
        divergence.component(&[0]).unwrap(),
        scale(Expr::pow(x, 2).unwrap(), 3, 1),
    );
    assert_expr(divergence.component(&[1]).unwrap(), scale(y, 2, 1));
    assert!(matches!(
        covariant_divergence(&metric, &divergence),
        Err(GeometryError::Variance { .. })
    ));
    assert!(matches!(
        covariant_divergence(&MetricTensor::minkowski(2).unwrap(), &tensor),
        Err(GeometryError::ChartMismatch)
    ));
}

#[test]
fn vacuum_actions_reject_explicit_chart_dependence() {
    let metric = MetricTensor::minkowski(2).unwrap();
    let time = Expr::symbol("t");
    let one = Expr::integer(1);
    let zero = Expr::integer(0);
    let r = Symbol::new("R");
    let field = Symbol::new("Phi");

    assert!(matches!(
        einstein_hilbert(&metric, &time),
        Err(GeometryError::CoordinateDependentParameter {
            parameter: "lambda",
            ..
        })
    ));
    assert!(matches!(
        f_r(&metric, &time, &r),
        Err(GeometryError::CoordinateDependentParameter {
            parameter: "f(R)",
            ..
        })
    ));
    assert!(matches!(
        brans_dicke(&metric, &one, &time, &zero, &field),
        Err(GeometryError::CoordinateDependentParameter {
            parameter: "omega",
            ..
        })
    ));
    assert!(matches!(
        brans_dicke(&metric, &one, &zero, &time, &field),
        Err(GeometryError::CoordinateDependentParameter {
            parameter: "V(phi)",
            ..
        })
    ));
}

fn flat_flrw() -> MetricTensor {
    let chart = Chart::new(["t", "x", "y", "z"].into_iter().map(Symbol::new).collect()).unwrap();
    let scale_squared = Expr::pow(scale_factor(), 2).unwrap();
    let mut rows = vec![vec![Expr::integer(0); 4]; 4];
    rows[0][0] = Expr::integer(-1);
    for (i, row) in rows.iter_mut().enumerate().skip(1) {
        row[i] = scale_squared.clone();
    }
    MetricTensor::with_signature(chart, rows, Signature::new(3, 1)).unwrap()
}

fn scale_factor() -> Expr {
    Expr::add([Expr::integer(1), Expr::pow(Expr::symbol("t"), 2).unwrap()])
}

fn at_time(expr: &Expr, time: i64) -> Expr {
    substitute(expr, &substitution(&Symbol::new("t"), &Expr::integer(time))).unwrap()
}

fn assert_expr(actual: &Expr, expected: Expr) {
    let difference = normalize(Expr::add([actual.clone(), negate(expected.clone())])).unwrap();
    assert!(
        is_zero(&difference),
        "actual: {actual}; expected: {expected}"
    );
}
