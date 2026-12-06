//! Independent classical-RK4 reference on the stiff Van der Pol equation.

use symrs_core::{Expr, Symbol};
use symrs_sparse_ad::integrator::{GaussLegendre4, NewtonOptions};

#[test]
fn stiff_van_der_pol_matches_refined_rk4_after_fast_transient() {
    let [x, v] = ["x", "v"].map(Expr::symbol);
    let rhs = [
        v.clone(),
        Expr::add([
            Expr::mul([
                Expr::integer(1000),
                Expr::add([
                    Expr::integer(1),
                    Expr::mul([Expr::integer(-1), Expr::pow(x.clone(), 2).unwrap()]),
                ]),
                v,
            ]),
            Expr::mul([Expr::integer(-1), x]),
        ]),
    ];
    let model = GaussLegendre4::compile(&["x", "v"].map(Symbol::new), None, &rhs).unwrap();
    let initial = [2.0, 0.1];
    let step = 0.01;
    let options = NewtonOptions::new(1e-13, 1e-13, 16).unwrap();
    // At the initial point the fast Jacobian eigenvalue is about -3000:
    // z ≈ -30 for IRK, versus -0.3 and -0.15 inside the classical RK4 stability interval.
    let mut y = initial.to_vec();
    for k in 1..=100 {
        y = model
            .step(f64::from(k - 1) * step, &y, step, options)
            .unwrap();
        assert!(y[1].abs() < initial[1]);
        if k % 50 == 0 {
            let coarse_oracle = van_der_pol_rk4(initial, 1e-4, k * 100);
            let refined_oracle = van_der_pol_rk4(initial, 5e-5, k * 200);
            let oracle_delta = max_error(&coarse_oracle, &refined_oracle);
            let error = max_error(&y, &refined_oracle);
            println!(
                "Van der Pol at t={}: RK4 refinement delta {oracle_delta:e}, IRK error {error:e}",
                f64::from(k) * step
            );
            assert!(oracle_delta < 2e-12);
            assert!(error < 5e-9);
        }
    }
}

fn van_der_pol_rk4(mut y: [f64; 2], step: f64, steps: i32) -> [f64; 2] {
    let rhs = |[x, v]: [f64; 2]| [v, 1000.0 * (1.0 - x * x) * v - x];
    for _ in 0..steps {
        let k1 = rhs(y);
        let k2 = rhs([y[0] + step * k1[0] / 2.0, y[1] + step * k1[1] / 2.0]);
        let k3 = rhs([y[0] + step * k2[0] / 2.0, y[1] + step * k2[1] / 2.0]);
        let k4 = rhs([y[0] + step * k3[0], y[1] + step * k3[1]]);
        for i in 0..2 {
            y[i] += step / 6.0 * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]);
        }
    }
    y
}

fn max_error(actual: &[f64], expected: &[f64]) -> f64 {
    actual
        .iter()
        .zip(expected)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f64::max)
}
