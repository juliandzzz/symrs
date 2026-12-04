use std::collections::HashMap;

use symrs::{exact_equal, substitute};

use super::*;
use crate::Chart;

#[test]
fn schwarzschild_exterior_is_time_symmetric_vacuum() {
    let mass = Expr::symbol("M");
    let metric = MetricTensor::schwarzschild(mass.clone()).unwrap();
    let adm = AdmDecomposition::new(&metric, 0).unwrap();
    assert_eq!(adm.spatial_indices(), &[1, 2, 3]);
    assert_eq!(
        adm.spatial_metric().signature().unwrap(),
        Signature::new(3, 0)
    );
    assert!(adm.shift().is_zero());
    assert!(adm.extrinsic_curvature().is_zero());
    let hamiltonian = adm.hamiltonian_constraint().unwrap();
    assert!(crate::scalar::is_zero(&hamiltonian));
    let momentum = adm.momentum_constraint().unwrap();
    assert!(momentum.is_zero());

    let r = Expr::symbol("r");
    let symrs::ExprView::RationalPow { base, exponent } = adm.lapse().view() else {
        panic!("expected a principal square root for the exterior lapse");
    };
    assert_eq!(exponent, &BigRational::new(1.into(), 2.into()));
    assert_exact(
        base.clone(),
        Expr::add([
            Expr::integer(1),
            scale(
                Expr::mul([mass.clone(), Expr::pow(r.clone(), -1).unwrap()]),
                -2,
                1,
            ),
        ]),
    );
    let sample = |value: &Expr, radius: i64| {
        substitute(
            value,
            &HashMap::from([
                (mass.clone(), Expr::integer(3)),
                (r.clone(), Expr::integer(radius)),
            ]),
        )
        .unwrap()
    };
    // At r=8 and M=3 the analytic lapse is 1/2.
    assert_exact(sample(adm.lapse(), 8), Expr::rational(1, 2).unwrap());
    let (guard, squared) = adm
        .domain_conditions()
        .iter()
        .find_map(|condition| match condition {
            DomainCondition::Predicate { name, args }
                if name.as_ref() == REAL_POSITIVE_DOMAIN_PREDICATE =>
            {
                Some((condition, &args[0]))
            }
            _ => None,
        })
        .expect("symbolic spacelikeness requires exterior lapse positivity");
    assert_eq!(
        is_exact_positive(&sample(squared, 8)),
        PredicateDecision::True
    );
    assert_eq!(
        is_exact_positive(&sample(squared, 1)),
        PredicateDecision::False
    );
    assert!(hamiltonian.domain_conditions().contains(guard));
    assert!(
        momentum
            .component(&[0])
            .unwrap()
            .domain_conditions()
            .contains(guard)
    );
}

#[test]
fn nonconstant_shift_in_either_signature_drives_extrinsic_curvature_and_momentum() {
    let chart = chart(&["x", "t", "y"]);
    let x = Expr::symbol("x");
    let y = Expr::symbol("y");
    let beta = Expr::mul([x.clone(), y.clone()]);
    let g_tt = Expr::add([Expr::integer(-1), Expr::pow(beta.clone(), 2).unwrap()]);
    let rows = [
        [Expr::integer(1), beta.clone(), Expr::integer(0)],
        [beta.clone(), g_tt, Expr::integer(0)],
        [Expr::integer(0), Expr::integer(0), Expr::integer(1)],
    ];
    for sign in [1, -1] {
        let rows = rows
            .iter()
            .map(|row| {
                row.iter()
                    .map(|value| scale(value.clone(), sign, 1))
                    .collect()
            })
            .collect();
        let metric = MetricTensor::new(chart.clone(), rows).unwrap();
        let adm = AdmDecomposition::new(&metric, 1).unwrap();
        assert_eq!(adm.time_index(), 1);
        assert_eq!(adm.spatial_indices(), &[0, 2]);
        assert_eq!(
            adm.spatial_metric().chart().coordinates(),
            &[Symbol::new("x"), Symbol::new("y")]
        );
        assert_eq!(
            adm.spatial_metric().signature().unwrap(),
            Signature::new(2, 0)
        );
        assert_eq!(adm.shift().variance(), (1, 0));
        assert_exact(adm.lapse().clone(), Expr::integer(1));
        assert_exact(adm.shift().component(&[0]).unwrap().clone(), beta.clone());
        assert_exact(
            adm.shift().component(&[1]).unwrap().clone(),
            Expr::integer(0),
        );
        let k = adm.extrinsic_curvature();
        assert_eq!(k.variance(), (0, 2));
        assert_exact(k.component(&[0, 0]).unwrap().clone(), y.clone());
        assert_exact(
            k.component(&[0, 1]).unwrap().clone(),
            scale(x.clone(), 1, 2),
        );
        assert_exact(
            k.component(&[1, 0]).unwrap().clone(),
            scale(x.clone(), 1, 2),
        );
        assert_exact(k.component(&[1, 1]).unwrap().clone(), Expr::integer(0));
        assert_exact(
            adm.hamiltonian_constraint().unwrap(),
            scale(Expr::pow(x.clone(), 2).unwrap(), -1, 2),
        );
        let momentum = adm.momentum_constraint().unwrap();
        assert_eq!(momentum.variance(), (0, 1));
        assert_exact(momentum.component(&[0]).unwrap().clone(), Expr::integer(0));
        assert_exact(
            momentum.component(&[1]).unwrap().clone(),
            Expr::rational(-1, 2).unwrap(),
        );
    }
}

#[test]
fn moving_flrw_chart_preserves_the_expanding_slice() {
    // Flat FLRW with a(t)=t, in a Cartesian chart shifting x by +t/2.
    let chart = chart(&["t", "x", "y", "z"]);
    let t = Expr::symbol("t");
    let a2 = Expr::pow(t.clone(), 2).unwrap();
    let g_tx = scale(a2.clone(), -1, 2);
    let g_tt = Expr::add([Expr::integer(-1), scale(a2.clone(), 1, 4)]);
    let zero = Expr::integer(0);
    let metric = MetricTensor::with_signature(
        chart,
        vec![
            vec![g_tt, g_tx.clone(), zero.clone(), zero.clone()],
            vec![g_tx, a2.clone(), zero.clone(), zero.clone()],
            vec![zero.clone(), zero.clone(), a2.clone(), zero.clone()],
            vec![zero.clone(), zero.clone(), zero, a2],
        ],
        Signature::new(3, 1),
    )
    .unwrap();
    let adm = AdmDecomposition::new(&metric, 0).unwrap();
    assert_exact(adm.lapse().clone(), Expr::integer(1));
    assert_exact(
        adm.shift().component(&[0]).unwrap().clone(),
        Expr::rational(-1, 2).unwrap(),
    );
    for i in 0..3 {
        assert_exact(
            adm.extrinsic_curvature()
                .component(&[i, i])
                .unwrap()
                .clone(),
            negate(t.clone()),
        );
    }
    assert_exact(
        adm.hamiltonian_constraint().unwrap(),
        scale(Expr::pow(t, -2).unwrap(), 6, 1),
    );
    assert!(adm.momentum_constraint().unwrap().is_zero());
}

#[test]
fn momentum_includes_spatial_connection_and_inverse_metric() {
    // In polar coordinates γ = diag(1, x²), with β = y ∂ₓ and unit lapse.
    let x = Expr::symbol("x");
    let y = Expr::symbol("y");
    let x_squared = Expr::pow(x.clone(), 2).unwrap();
    let g_tt = Expr::add([Expr::pow(y.clone(), 2).unwrap(), Expr::integer(-1)]);
    let z = Expr::integer(0);
    let metric = MetricTensor::with_signature(
        chart(&["t", "x", "y"]),
        vec![
            vec![g_tt, y.clone(), z.clone()],
            vec![y, Expr::integer(1), z.clone()],
            vec![z.clone(), z, x_squared],
        ],
        Signature::new(2, 1),
    )
    .unwrap();
    let adm = AdmDecomposition::new(&metric, 0).unwrap();
    let momentum = adm.momentum_constraint().unwrap();
    assert_exact(momentum.component(&[0]).unwrap().clone(), Expr::integer(0));
    assert_exact(
        momentum.component(&[1]).unwrap().clone(),
        scale(Expr::pow(x, -1).unwrap(), 1, 2),
    );
}

#[test]
fn rejects_non_lorentzian_null_and_timelike_slices() {
    let integer_rows = |rows: [[i64; 2]; 2]| {
        rows.into_iter()
            .map(|row| row.into_iter().map(Expr::integer).collect())
            .collect()
    };
    let coordinates = chart(&["t", "x"]);
    let euclidean = MetricTensor::new(coordinates.clone(), integer_rows([[1, 0], [0, 1]])).unwrap();
    assert!(matches!(
        AdmDecomposition::new(&euclidean, 0),
        Err(AdmError::NonLorentzian {
            positive: 2,
            negative: 0
        })
    ));
    let null = MetricTensor::new(coordinates, integer_rows([[0, -1], [-1, 0]])).unwrap();
    assert!(matches!(
        AdmDecomposition::new(&null, 0),
        Err(AdmError::NonSpacelikeSlice)
    ));
    let minkowski = MetricTensor::minkowski(2).unwrap();
    let adm = AdmDecomposition::new(&minkowski, 0).unwrap();
    assert_eq!(adm.spatial_indices(), &[1]);
    assert!(adm.extrinsic_curvature().is_zero());
    assert!(adm.momentum_constraint().unwrap().is_zero());
    assert!(matches!(
        AdmDecomposition::new(&minkowski, 1),
        Err(AdmError::NonSpacelikeSlice)
    ));
    assert!(matches!(
        AdmDecomposition::new(&minkowski, 2),
        Err(AdmError::Geometry(GeometryError::Index {
            index: 2,
            dimension: 2
        }))
    ));
    let line = MetricTensor::new(chart(&["t"]), vec![vec![Expr::integer(-1)]]).unwrap();
    assert!(matches!(
        AdmDecomposition::new(&line, 0),
        Err(AdmError::NoSpatialCoordinates)
    ));
}

#[test]
fn rejects_known_bad_spatial_direction_even_when_other_signs_are_symbolic() {
    let a = Expr::symbol("a");
    let b = Expr::symbol("b");
    let zero = Expr::integer(0);
    let metric = MetricTensor::with_signature(
        chart(&["t", "x", "y"]),
        vec![
            vec![a, zero.clone(), zero.clone()],
            vec![zero.clone(), b, zero.clone()],
            vec![zero.clone(), zero, Expr::integer(-1)],
        ],
        Signature::new(2, 1),
    )
    .unwrap();
    assert!(matches!(
        AdmDecomposition::new(&metric, 0),
        Err(AdmError::NonSpacelikeSlice)
    ));
}

fn chart(names: &[&str]) -> Chart {
    Chart::new(names.iter().map(|name| Symbol::new(*name)).collect()).unwrap()
}

fn assert_exact(value: Expr, expected: Expr) {
    let difference = normalize(Expr::add([value.clone(), negate(expected.clone())])).unwrap();
    assert_eq!(
        exact_equal(&difference, &Expr::integer(0)),
        PredicateDecision::True,
        "{value} != {expected}"
    );
}
