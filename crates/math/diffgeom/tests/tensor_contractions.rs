use symrs::{DomainCondition, Expr, RationalFunction, Symbol};
use symrs_diffgeom::{Chart, CoordinateTensor, GeometryError, MetricTensor};

fn matrix(chart: &Chart, values: [i64; 4]) -> CoordinateTensor {
    CoordinateTensor::from_components(chart.clone(), 1, 1, values.map(Expr::integer).into())
        .unwrap()
}

#[test]
fn trace_and_pair_contractions_include_rank_zero() {
    let chart = Chart::new(vec![Symbol::new("x"), Symbol::new("y")]).unwrap();
    let a = matrix(&chart, [1, 2, 3, 4]);
    let b = matrix(&chart, [5, 6, 7, 8]);
    let trace = a.contract(1, 0).unwrap();
    assert_eq!(trace.variance(), (0, 0));
    assert_eq!(trace.component(&[]).unwrap(), &Expr::integer(5));
    assert_eq!(
        a.contract_with(&b, &[(1, 0)]).unwrap(),
        matrix(&chart, [19, 22, 43, 50])
    );
    let full = a.contract_with(&b, &[(1, 0), (0, 1)]).unwrap();
    assert_eq!(full.variance(), (0, 0));
    assert_eq!(full.component(&[]).unwrap(), &Expr::integer(69));
    assert_eq!(
        trace
            .contract_with(&full, &[])
            .unwrap()
            .component(&[])
            .unwrap(),
        &Expr::integer(345)
    );
    let product = a.contract_with(&b, &[]).unwrap();
    assert_eq!(product.variance(), (2, 2));
    assert_eq!(product.component(&[0, 1, 0, 1]).unwrap(), &Expr::integer(8));
    assert_eq!(
        product.contract(2, 1).unwrap().contract(0, 1).unwrap(),
        full
    );
}

#[test]
fn index_changes_preserve_free_order_and_use_the_full_metric() {
    let chart = Chart::new(vec![Symbol::new("x"), Symbol::new("y")]).unwrap();
    let metric = MetricTensor::new(
        chart.clone(),
        vec![
            vec![Expr::integer(0), Expr::integer(2)],
            vec![Expr::integer(2), Expr::integer(0)],
        ],
    )
    .unwrap();
    let tensor = CoordinateTensor::from_fn(chart, 1, 2, |i| {
        Expr::integer((100 * i[0] + 10 * i[1] + i[2] + 1) as i64)
    })
    .unwrap();
    let raised = tensor.raise_index(2, &metric).unwrap();
    assert_eq!(raised.variance(), (2, 1));
    assert_eq!(raised.component(&[1, 0, 1]).unwrap(), &Expr::integer(56));
    let lowered = raised.lower_index(0, &metric).unwrap();
    assert_eq!(lowered.variance(), (1, 2));
    assert_eq!(lowered.component(&[0, 1, 1]).unwrap(), &Expr::integer(12));
    assert_eq!(
        tensor
            .raise_index(1, &metric)
            .unwrap()
            .lower_index(1, &metric)
            .unwrap(),
        tensor
    );
}

#[test]
fn schwarzschild_angular_riemann_cancels_the_metric_factors() {
    let mass = Expr::symbol("M");
    let metric = MetricTensor::schwarzschild(mass.clone()).unwrap();
    let curvature = metric.curvature().unwrap();
    let riemann = curvature.riemann();
    assert!(riemann.contract(0, 2).unwrap().is_zero());
    let raised = riemann.raise_index(1, &metric).unwrap();
    let scale = Expr::mul([mass, Expr::pow(Expr::symbol("r"), -3).unwrap()]);
    for (indices, coefficient) in [([2, 3, 2, 3], 2), ([0, 3, 0, 3], -1)] {
        let angular = raised.component(&indices).unwrap();
        // The algebraic parser rejects any remaining trigonometric factor.
        let expected = Expr::mul([Expr::integer(coefficient), scale.clone()]);
        assert_eq!(
            RationalFunction::from_expr_algebraic(angular).unwrap(),
            RationalFunction::from_expr_algebraic(&expected).unwrap()
        );
        assert!(!angular.domain_conditions().is_empty());
    }
    let mixed = metric
        .covariant_tensor()
        .unwrap()
        .raise_index(0, &metric)
        .unwrap();
    let trace = mixed.contract(0, 1).unwrap();
    assert_eq!(
        trace.component(&[]).unwrap().without_conditions(),
        Expr::integer(4)
    );
}

#[test]
fn cancelled_scalar_retains_the_original_denominator_guard() {
    let chart = Chart::new(vec![Symbol::new("x")]).unwrap();
    let x = Expr::symbol("x");
    let v = CoordinateTensor::vector(chart.clone(), vec![x.clone()]).unwrap();
    let w = CoordinateTensor::from_components(chart, 0, 1, vec![Expr::pow(x.clone(), -1).unwrap()])
        .unwrap();
    let pair = v.contract_with(&w, &[(0, 0)]).unwrap();
    let result = pair.component(&[]).unwrap();
    assert_eq!(result.without_conditions(), Expr::integer(1));
    assert!(
        result
            .domain_conditions()
            .contains(&DomainCondition::NonZero(x))
    );
}

#[test]
fn skipped_zero_products_retain_only_their_own_free_slots_guards() {
    let chart = MetricTensor::minkowski(2).unwrap().chart().clone();
    let guarded = |n, name| {
        Expr::integer(n).with_domain_condition(DomainCondition::NonZero(Expr::symbol(name)))
    };
    let left = CoordinateTensor::from_components(
        chart.clone(),
        1,
        1,
        vec![
            guarded(0, "x"),
            guarded(3, "y"),
            Expr::integer(0),
            Expr::integer(0),
        ],
    )
    .unwrap();
    let right = CoordinateTensor::from_components(
        chart,
        1,
        1,
        vec![
            guarded(5, "z"),
            Expr::integer(0),
            guarded(0, "t"),
            Expr::integer(2),
        ],
    )
    .unwrap();
    let product = left.contract_with(&right, &[(1, 0)]).unwrap();
    for i in 0..2 {
        for j in 0..2 {
            let expected = Expr::add((0..2).map(|k| {
                Expr::mul([
                    left.component(&[i, k]).unwrap().clone(),
                    right.component(&[k, j]).unwrap().clone(),
                ])
            }));
            assert_eq!(product.component(&[i, j]).unwrap(), &expected);
        }
    }
    let trace = left.contract(1, 0).unwrap();
    assert_eq!(trace.component(&[]).unwrap(), &guarded(0, "x"));
}

#[test]
fn crossed_pairs_preserve_free_slots_of_both_variances() {
    let chart = MetricTensor::minkowski(3).unwrap().chart().clone();
    let left = CoordinateTensor::from_fn(chart.clone(), 2, 2, |i| {
        if i[0] == i[3] {
            Expr::integer((1 + 3 * i[1] + i[2]) as i64)
        } else {
            Expr::integer(0)
        }
    })
    .unwrap();
    let right = CoordinateTensor::from_fn(chart.clone(), 2, 2, |i| {
        Expr::integer((27 * i[0] + 9 * i[1] + 3 * i[2] + i[3]) as i64)
    })
    .unwrap();
    let expected = CoordinateTensor::from_fn(chart, 2, 2, |free| {
        let (a, b, c, d) = (free[0], free[1], free[2], free[3]);
        Expr::add((0..3).map(|k| {
            Expr::mul([
                left.component(&[c, a, k, c]).unwrap().clone(),
                right.component(&[b, k, d, c]).unwrap().clone(),
            ])
        }))
    })
    .unwrap();
    for pairs in [[(0, 3), (2, 1)], [(2, 1), (0, 3)]] {
        assert_eq!(left.contract_with(&right, &pairs).unwrap(), expected);
    }
}

#[test]
fn invalid_slots_variances_and_charts_are_rejected() {
    let metric = MetricTensor::minkowski(2).unwrap();
    let g = metric.covariant_tensor().unwrap();
    let inverse = g
        .raise_index(0, &metric)
        .unwrap()
        .raise_index(1, &metric)
        .unwrap();
    assert!(matches!(
        g.contract(0, 0),
        Err(GeometryError::RepeatedSlot(0))
    ));
    assert!(matches!(g.contract(0, 1), Err(GeometryError::SlotVariance)));
    assert!(matches!(
        g.contract(usize::MAX, 1),
        Err(GeometryError::TensorSlot { .. })
    ));
    assert!(matches!(
        g.contract_with(&g, &[(0, 1)]),
        Err(GeometryError::SlotVariance)
    ));
    for pairs in [[(0, 0), (0, 1)], [(1, 0), (0, 0)]] {
        assert!(matches!(
            g.contract_with(&inverse, &pairs),
            Err(GeometryError::RepeatedSlot(0))
        ));
    }
    assert!(matches!(
        inverse.raise_index(1, &metric),
        Err(GeometryError::SlotVariance)
    ));
    assert!(matches!(
        g.lower_index(1, &metric),
        Err(GeometryError::SlotVariance)
    ));
    assert!(matches!(
        g.raise_index(2, &metric),
        Err(GeometryError::TensorSlot { .. })
    ));
    let sphere = MetricTensor::sphere2(Expr::integer(1)).unwrap();
    assert!(matches!(
        g.raise_index(0, &sphere),
        Err(GeometryError::ChartMismatch)
    ));
    assert!(matches!(
        g.contract_with(&sphere.covariant_tensor().unwrap(), &[]),
        Err(GeometryError::ChartMismatch)
    ));
}

#[test]
fn full_contraction_avoids_materializing_the_outer_product() {
    let chart = MetricTensor::minkowski(3).unwrap().chart().clone();
    let left = CoordinateTensor::from_fn(chart.clone(), 9, 0, |_| Expr::integer(1)).unwrap();
    let right = CoordinateTensor::from_fn(chart, 0, 9, |_| Expr::integer(1)).unwrap();
    let pairs: Vec<_> = (0..9).map(|i| (i, i)).collect();
    let scalar = left.contract_with(&right, &pairs).unwrap();
    assert_eq!(scalar.component(&[]).unwrap(), &Expr::integer(19_683));
}

#[test]
fn tensor_products_grow_past_old_component_and_rank_limits() {
    let chart = MetricTensor::minkowski(2).unwrap().chart().clone();
    for rank in [6, 8, 9] {
        let left = CoordinateTensor::from_fn(chart.clone(), rank, 0, |_| Expr::integer(2)).unwrap();
        let right =
            CoordinateTensor::from_fn(chart.clone(), 0, rank, |_| Expr::integer(3)).unwrap();
        let product = left.contract_with(&right, &[]).unwrap();
        assert_eq!(
            product.component(&vec![1; 2 * rank]).unwrap(),
            &Expr::integer(6)
        );
    }
}

#[test]
fn storage_overflow_is_rejected_before_computing_components() {
    assert!(matches!(
        MetricTensor::minkowski(0),
        Err(GeometryError::EmptyChart)
    ));
    assert!(matches!(
        MetricTensor::minkowski(usize::MAX),
        Err(GeometryError::Allocation(_))
    ));
    let chart = MetricTensor::minkowski(2).unwrap().chart().clone();
    for rank in [usize::BITS as usize - 1, usize::BITS as usize, usize::MAX] {
        assert!(matches!(
            CoordinateTensor::from_fn(chart.clone(), rank, 0, |_| unreachable!()),
            Err(GeometryError::SizeOverflow)
        ));
    }
    assert!(matches!(
        CoordinateTensor::from_fn(chart, usize::MAX, 1, |_| unreachable!()),
        Err(GeometryError::SizeOverflow)
    ));
}

#[test]
fn tensor_workers_observe_the_callers_cancellation_token() {
    let chart = MetricTensor::minkowski(2).unwrap().chart().clone();
    let token = symrs::CancellationToken::new();
    let result = symrs::with_cancellation(&token, || {
        CoordinateTensor::from_fn(chart, 6, 6, |_| {
            token.cancel();
            Expr::integer(1)
        })
    });
    assert!(matches!(result, Err(GeometryError::Cancelled(_))));
}
