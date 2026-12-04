use super::*;

#[test]
fn null_coordinates_and_general_inverse_are_exact() {
    let chart = Chart::new(["u", "v", "x"].into_iter().map(Symbol::new).collect()).unwrap();
    let h = Expr::symbol("h");
    let zero = Expr::integer(0);
    let one = Expr::integer(1);
    let matrix = vec![
        vec![zero.clone(), one.clone(), one.clone()],
        vec![one.clone(), zero.clone(), zero.clone()],
        vec![one.clone(), zero, h],
    ];
    let metric = MetricTensor::new(chart, matrix).unwrap();
    for i in 0..3 {
        for j in 0..3 {
            let multiply = Expr::add((0..3).map(|k| {
                Expr::mul([
                    metric.component(i, k).unwrap(),
                    metric.inverse_component(k, j).unwrap(),
                ])
            }));
            assert!(is_zero(
                &normalize(Expr::add([multiply, Expr::integer(-i64::from(i == j))])).unwrap()
            ));
        }
    }
}

#[test]
fn validates_symmetry_nondegeneracy_and_signature_at_exact_points() {
    let chart = Chart::new(vec![Symbol::new("x"), Symbol::new("y")]).unwrap();
    let x = Expr::symbol("x");
    let zero = Expr::integer(0);
    let one = Expr::integer(1);
    let negative = Expr::integer(-1);
    let matrix = |a| vec![vec![a, zero.clone()], vec![zero.clone(), one.clone()]];
    let metric = MetricTensor::new(chart.clone(), matrix(x)).unwrap();
    assert!(matches!(
        metric.signature(),
        Err(GeometryError::UndeterminedSignature)
    ));
    assert_eq!(
        metric
            .signature_at(&[negative.clone(), zero.clone()])
            .unwrap(),
        Signature::new(1, 1)
    );
    assert!(matches!(
        metric.signature_at(&[zero.clone(), zero.clone()]),
        Err(GeometryError::SingularMetric)
    ));
    assert!(matches!(
        MetricTensor::with_signature(chart.clone(), matrix(negative), Signature::new(2, 0)),
        Err(GeometryError::InvalidSignature)
    ));
    assert!(matches!(
        MetricTensor::new(
            chart,
            vec![vec![one.clone(), zero.clone()], vec![one.clone(), one]]
        ),
        Err(GeometryError::AsymmetricMetric { row: 0, column: 1 })
    ));
    assert!(matches!(
        Chart::new(vec![Symbol::new("x"), Symbol::new("x")]),
        Err(GeometryError::DuplicateCoordinate(_))
    ));
}

#[test]
fn named_metrics_construct_with_expected_signatures() {
    let m = Expr::symbol("M");
    let a = Expr::symbol("a");
    let ell = Expr::integer(3);
    for metric in [
        MetricTensor::minkowski(4),
        MetricTensor::schwarzschild(m.clone()),
        MetricTensor::reissner_nordstrom(m.clone(), Expr::symbol("Q")),
        MetricTensor::kerr(m, a),
        MetricTensor::anti_de_sitter(ell.clone()),
        MetricTensor::de_sitter(ell.clone()),
        MetricTensor::godel(ell),
        MetricTensor::pp_wave(Expr::symbol("u")),
    ] {
        assert_eq!(metric.unwrap().signature().unwrap(), Signature::new(3, 1));
    }
    assert_eq!(
        MetricTensor::sphere3(Expr::integer(1))
            .unwrap()
            .signature()
            .unwrap(),
        Signature::new(3, 0)
    );
}

#[test]
fn null_pivot_and_domain_guards_do_not_require_a_signature_declaration() {
    let chart = Chart::new(vec![Symbol::new("x"), Symbol::new("y")]).unwrap();
    let x = Expr::symbol("x");
    let zero = Expr::integer(0);
    let one = Expr::integer(1);
    let null = MetricTensor::new(
        chart.clone(),
        vec![
            vec![x.clone(), one.clone()],
            vec![one.clone(), zero.clone()],
        ],
    )
    .unwrap();
    assert_eq!(null.signature().unwrap(), Signature::new(1, 1));
    assert_eq!(
        null.volume_density().unwrap().as_rational().unwrap(),
        &BigRational::from_integer(1.into())
    );
    let guard = DomainCondition::NonZero(x);
    let guarded = MetricTensor::new(
        chart,
        vec![
            vec![one.with_domain_condition(guard), zero.clone()],
            vec![zero.clone(), one],
        ],
    )
    .unwrap();
    assert!(matches!(
        guarded.signature_at(&[zero.clone(), zero]),
        Err(GeometryError::OutsideMetricDomain)
    ));
}
