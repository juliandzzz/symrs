use super::*;

#[test]
fn round_sphere_satisfies_the_exact_radial_solution() {
    let sphere =
        BoundaryCurvature::new(4, diagonal(&[1, 1, 1, 1]), diagonal(&[3, 3, 3, 3])).unwrap();
    let g2 = sphere.second_order().unwrap();
    assert_eq!(
        g2,
        diagonal(&[1, 1, 1, 1])
            .into_iter()
            .map(|x| -x / q(2))
            .collect::<Vec<_>>()
    );
    // The exact filling has g(rho) = (1 - rho/4)^2 g0.
    let g4 = parallel_ricci_data(&sphere);
    assert_eq!(*g4.trace(), q(1) / q(4));
    assert_eq!(
        g4.divergence(),
        &std::array::from_fn::<_, 4, _>(|_| Q::zero())
    );
    assert!(g4.logarithmic_obstruction().iter().all(Zero::is_zero));
    assert_eq!(*g4.stress_trace(), -q(3) / q(4));
    let t: Vec<_> = sphere.metric.iter().map(|g| -q(3) * g / q(16)).collect();
    let recovered = g4
        .normalizable_coefficient(&t, &vec![Q::zero(); 64])
        .unwrap();
    assert_eq!(
        recovered,
        sphere.metric.iter().map(|g| g / q(16)).collect::<Vec<_>>()
    );
    let mut with_tt = t.clone();
    with_tt[0] += q(1);
    with_tt[5] -= q(1);
    assert_ne!(
        g4.normalizable_coefficient(&with_tt, &vec![Q::zero(); 64])
            .unwrap(),
        recovered
    );
    with_tt[0] += q(1);
    assert_eq!(
        g4.normalizable_coefficient(&with_tt, &vec![Q::zero(); 64]),
        Err(HolographyError::StressConstraint)
    );
}

#[test]
fn unequal_product_spheres_have_nonzero_log_obstruction() {
    let product =
        BoundaryCurvature::new(4, diagonal(&[1, 1, 1, 1]), diagonal(&[2, 2, 1, 1])).unwrap();
    let data = parallel_ricci_data(&product);
    assert_eq!(*data.trace(), q(1) / q(8));
    assert_eq!(
        data.logarithmic_obstruction(),
        diagonal(&[1, 1, -1, -1])
            .into_iter()
            .map(|x| x / q(16))
            .collect::<Vec<_>>()
    );
    assert!(data.divergence().iter().all(Zero::is_zero));
}

#[test]
fn standard_anomaly_normalization_on_sphere_and_product_spheres() {
    let anomaly = EinsteinAnomaly::new(&q(1), &q(1)).unwrap();
    assert_eq!(*anomaly.brown_henneaux(), q(3) / q(2));
    assert_eq!(*anomaly.a_equals_c_over_pi(), q(1) / q(8));
    let sphere2 = BoundaryCurvature::new(2, diagonal(&[1, 1]), diagonal(&[1, 1])).unwrap();
    assert_eq!(sphere2.second_order_trace(), -q(1));
    assert_eq!(
        sphere2.second_order(),
        Err(HolographyError::CriticalSecondOrder)
    );
    assert_eq!(
        anomaly.two_dimensional_trace_times_pi(&sphere2.scalar_curvature()),
        q(1) / q(8)
    );
    for (ricci, riemann_square, known) in [
        ([3, 3, 3, 3], q(24), -q(3) / q(16)),
        ([1, 1, 1, 1], q(8), -q(1) / q(48)),
    ] {
        let boundary =
            BoundaryCurvature::new(4, diagonal(&[1, 1, 1, 1]), diagonal(&ricci)).unwrap();
        let r = boundary.scalar_curvature();
        let ric2 = boundary.ricci_square();
        let w2 = &riemann_square - q(2) * &ric2 + r.pow(2) / q(3);
        let e4 = &riemann_square - q(4) * &ric2 + r.pow(2);
        let trace = anomaly.four_dimensional_trace_times_pi(&ric2, &r);
        assert_eq!(trace, known);
        assert_eq!(trace, anomaly.a_equals_c_over_pi() * (w2 - e4) / q(16));
        assert_eq!(trace, parallel_ricci_data(&boundary).stress_trace() / q(4));
    }
}

#[test]
fn conformally_flat_curvature_jets_fix_divergence_without_obstruction() {
    // g0 = exp(2 sigma) delta, with sigma(x) = a x0²/2 + b x0³/6 + c x0⁴/24.
    let (a, b, c) = (2_i32, 3_i32, 5_i32);
    let curvature =
        BoundaryCurvature::new(4, diagonal(&[1, 1, 1, 1]), diagonal(&[-3 * a, -a, -a, -a]))
            .unwrap();
    let mut gradient = vec![Q::zero(); 64];
    gradient[..16].clone_from_slice(&diagonal(&[-3 * b, -b, -b, -b]));
    let mut hessian = vec![Q::zero(); 256];
    hessian[..16].clone_from_slice(&diagonal(&[
        -3 * c + 6 * a * a,
        -c - 2 * a * a,
        -c - 2 * a * a,
        -c - 2 * a * a,
    ]));
    for k in 1..4 {
        hessian[k * 16 + k] = q(-2 * a * a);
        hessian[k * 16 + 4 * k] = q(-2 * a * a);
    }
    let data = curvature.fourth_order(&gradient, &hessian).unwrap();
    assert!(data.logarithmic_obstruction().iter().all(Zero::is_zero));
    assert_eq!(data.divergence(), [q(a * b) / q(2), q(0), q(0), q(0)]);
    assert_eq!(
        data.stress_shift(),
        diagonal(&[a * a, 0, 0, 0])
            .into_iter()
            .map(|x| x / q(4))
            .collect::<Vec<_>>()
    );
}

fn parallel_ricci_data(curvature: &BoundaryCurvature) -> FourthOrderData {
    curvature
        .fourth_order(&vec![Q::zero(); 64], &vec![Q::zero(); 256])
        .unwrap()
}

fn diagonal(values: &[i32]) -> Vec<Q> {
    let n = values.len();
    let mut matrix = vec![Q::zero(); n * n];
    for (i, &v) in values.iter().enumerate() {
        matrix[i * n + i] = q(v);
    }
    matrix
}
