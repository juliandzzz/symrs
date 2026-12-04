use symrs::{DifferentiationError, DomainCondition, Expr, Symbol};

use super::{
    KillingConservedQuantityError, geodesic_equations, is_conformal_killing_vector,
    is_killing_vector, killing_conserved_quantity, killing_equations,
};
use crate::scalar::{is_zero, negate, normalize, partial, scale};
use crate::{Chart, CoordinateTensor, GeometryError, MetricTensor};

#[test]
fn schwarzschild_time_translation_and_axial_rotation_give_first_integrals() {
    let mass = Expr::symbol("M");
    let metric = MetricTensor::schwarzschild(mass.clone()).unwrap();
    let parameter = Symbol::new("s");
    let s = Expr::symbol("s");
    let radius = Expr::add([s.clone(), Expr::integer(3)]);
    let coords = [
        Expr::pow(s.clone(), 2).unwrap(),
        radius.clone(),
        s.clone(),
        Expr::pow(s.clone(), 3).unwrap(),
    ];
    let one_minus_rs_over_r = Expr::add([
        Expr::integer(1),
        Expr::mul([
            Expr::integer(-2),
            mass,
            Expr::pow(radius.clone(), -1).unwrap(),
        ]),
    ]);
    let time_integral = Expr::mul([Expr::integer(-2), s.clone(), one_minus_rs_over_r]);
    let angular_integral = Expr::mul([
        Expr::integer(3),
        Expr::pow(s.clone(), 2).unwrap(),
        Expr::pow(radius, 2).unwrap(),
        Expr::pow(Expr::apply("sin", [s]), 2).unwrap(),
    ]);
    for (axis, expected) in [(0, time_integral), (3, angular_integral)] {
        let field = vector(
            &metric,
            (0..4)
                .map(|i| Expr::integer(i64::from(i == axis)))
                .collect(),
        );
        let equations = killing_equations(&metric, &field).unwrap();
        assert_eq!(equations.variance(), (0, 2));
        assert!(equations.is_zero());
        assert!(is_killing_vector(&metric, &field).unwrap());
        assert!(is_zero(
            &is_conformal_killing_vector(&metric, &field)
                .unwrap()
                .unwrap()
        ));
        let integral = killing_conserved_quantity(&metric, &field, &parameter, &coords).unwrap();
        assert_expr(&integral, expected);
        assert!(
            integral
                .free_symbols_iter()
                .all(|symbol| matches!(symbol.name(), "M" | "s"))
        );
    }
}

#[test]
fn killing_contraction_includes_off_diagonal_metric_entries() {
    let chart = Chart::new(vec![Symbol::new("x"), Symbol::new("y")]).unwrap();
    let metric = MetricTensor::new(
        chart,
        vec![
            vec![Expr::integer(2), Expr::integer(1)],
            vec![Expr::integer(1), Expr::integer(1)],
        ],
    )
    .unwrap();
    let field = vector(&metric, vec![Expr::integer(1), Expr::integer(0)]);
    let s = Expr::symbol("s");
    let quadratic = Expr::pow(s.clone(), 2).unwrap();
    let cubic = Expr::pow(s.clone(), 3).unwrap();
    let integral = killing_conserved_quantity(
        &metric,
        &field,
        &Symbol::new("s"),
        &[quadratic.clone(), cubic],
    )
    .unwrap();
    assert_expr(
        &integral,
        Expr::add([scale(s, 4, 1), scale(quadratic, 3, 1)]),
    );
}

#[test]
fn conformal_factor_uses_the_full_metric_trace() {
    let x = Expr::symbol("x");
    let y = Expr::symbol("y");
    let chart = Chart::new(vec![Symbol::new("x"), Symbol::new("y")]).unwrap();
    let metric = MetricTensor::new(
        chart,
        vec![
            vec![Expr::integer(2), Expr::integer(1)],
            vec![Expr::integer(1), Expr::integer(1)],
        ],
    )
    .unwrap();
    // X = x, Y = x+y gives g = dX²+dY². The vector in (X,Y) is (X²−Y², 2XY).
    let sum = Expr::add([x.clone(), y]);
    let first = Expr::add([
        Expr::pow(x.clone(), 2).unwrap(),
        negate(Expr::pow(sum.clone(), 2).unwrap()),
    ]);
    let second = Expr::add([
        scale(Expr::mul([x.clone(), sum]), 2, 1),
        negate(first.clone()),
    ]);
    let field = vector(&metric, vec![first, second]);
    assert!(!is_killing_vector(&metric, &field).unwrap());
    let psi = is_conformal_killing_vector(&metric, &field)
        .unwrap()
        .unwrap();
    assert_expr(&psi, scale(x, 2, 1));
}

#[test]
fn trace_free_shear_is_neither_killing_nor_conformal() {
    let metric = MetricTensor::minkowski(2).unwrap();
    let x = Expr::symbol(metric.chart().coordinates()[1].name());
    let field = vector(&metric, vec![x, Expr::integer(0)]);
    let equations = killing_equations(&metric, &field).unwrap();
    for axis in 0..2 {
        assert!(is_zero(equations.component(&[axis, axis]).unwrap()));
    }
    assert_expr(equations.component(&[0, 1]).unwrap(), Expr::integer(-1));
    assert!(!is_killing_vector(&metric, &field).unwrap());
    assert!(
        is_conformal_killing_vector(&metric, &field)
            .unwrap()
            .is_none()
    );
    assert!(matches!(
        killing_conserved_quantity(
            &metric,
            &field,
            &Symbol::new("s"),
            &[Expr::integer(0), Expr::integer(1)],
        ),
        Err(KillingConservedQuantityError::NotKilling)
    ));
}

#[test]
fn geodesic_residuals_differentiate_curve_and_substitute_only_the_connection() {
    let metric = MetricTensor::new(
        Chart::new(vec![Symbol::new("r"), Symbol::new("theta")]).unwrap(),
        vec![
            vec![Expr::integer(1), Expr::integer(0)],
            vec![Expr::integer(0), Expr::pow(Expr::symbol("r"), 2).unwrap()],
        ],
    )
    .unwrap();
    // The affine parameter deliberately has the same spelling as a chart symbol.
    let parameter = Symbol::new("r");
    let s = Expr::symbol("r");
    let radius = Expr::add([s.clone(), Expr::integer(1)]);
    let squared_parameter = Expr::pow(s.clone(), 2).unwrap();
    let residuals = geodesic_equations(
        &metric.connection().unwrap(),
        &parameter,
        &[radius.clone(), squared_parameter.clone()],
    )
    .unwrap();
    assert_expr(
        &residuals[0],
        scale(Expr::mul([radius.clone(), squared_parameter]), -4, 1),
    );
    assert_expr(
        &residuals[1],
        Expr::add([
            Expr::integer(2),
            Expr::mul([Expr::integer(4), s, Expr::pow(radius, -1).unwrap()]),
        ]),
    );
}

#[test]
fn nonlinear_affine_geodesic_has_constant_killing_contraction() {
    let chart = Chart::new(vec![Symbol::new("u")]).unwrap();
    let u = Expr::symbol("u");
    let metric = MetricTensor::new(chart, vec![vec![Expr::pow(u.clone(), -4).unwrap()]]).unwrap();
    let field = vector(&metric, vec![Expr::pow(u, 2).unwrap()]);
    let parameter = Symbol::new("s");
    let s = Expr::symbol("s");
    let coord_funcs = [Expr::pow(s.clone(), -1).unwrap()];
    let residuals =
        geodesic_equations(&metric.connection().unwrap(), &parameter, &coord_funcs).unwrap();
    assert!(residuals.iter().all(is_zero));

    let first_integral =
        killing_conserved_quantity(&metric, &field, &parameter, &coord_funcs).unwrap();
    assert_expr(&first_integral, Expr::integer(-1));
    assert!(is_zero(&partial(&first_integral, &parameter).unwrap()));
    assert!(
        first_integral
            .domain_conditions()
            .contains(&DomainCondition::NonZero(s))
    );
}

#[test]
fn formal_coordinate_function_retains_its_own_derivative_family() {
    let chart = Chart::new(vec![Symbol::new("x")]).unwrap();
    let metric =
        MetricTensor::new(chart, vec![vec![Expr::pow(Expr::symbol("x"), 2).unwrap()]]).unwrap();
    let parameter = Symbol::new("s");
    let jet = |order| {
        Expr::apply(
            "Derivative",
            [Expr::integer(order), Expr::symbol("q"), Expr::symbol("s")],
        )
    };
    let residuals =
        geodesic_equations(&metric.connection().unwrap(), &parameter, &[jet(0)]).unwrap();
    assert_expr(
        &residuals[0],
        Expr::add([
            jet(2),
            Expr::mul([
                Expr::pow(jet(0), -1).unwrap(),
                Expr::pow(jet(1), 2).unwrap(),
            ]),
        ]),
    );
}

#[test]
fn curve_inputs_report_shape_and_differentiation_errors() {
    let metric = MetricTensor::minkowski(2).unwrap();
    let connection = metric.connection().unwrap();
    let parameter = Symbol::new("s");
    assert!(matches!(
        geodesic_equations(&connection, &parameter, &[]),
        Err(GeometryError::Shape {
            expected: 2,
            actual: 0
        })
    ));
    let unsupported = Expr::apply("unregistered_curve", [Expr::symbol("s")]);
    assert!(matches!(
        geodesic_equations(&connection, &parameter, &[unsupported, Expr::integer(0)]),
        Err(GeometryError::Differentiation(
            DifferentiationError::UnsupportedFunction { .. }
        ))
    ));
}

fn vector(metric: &MetricTensor, components: Vec<Expr>) -> CoordinateTensor {
    CoordinateTensor::vector(metric.chart().clone(), components).unwrap()
}

fn assert_expr(actual: &Expr, expected: Expr) {
    let difference = normalize(Expr::add([actual.clone(), negate(expected.clone())])).unwrap();
    assert!(
        is_zero(&difference),
        "expected {expected}, got {actual}; difference: {difference}"
    );
}
