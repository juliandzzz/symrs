//! Numerical regressions for fixed-step integrators and their public APIs.

use symrs_core::{Expr, Symbol};
use symrs_sparse_ad::integrator::{
    GaussLegendre4, IntegratorError, NewtonOptions, SeparableHamiltonian, SymplecticMethod,
};

#[test]
fn canonical_kick_drift_preserves_pair_order_and_reverses() {
    let q = ["q_b", "q_a"].map(Symbol::new);
    let p = ["p_b", "p_a"].map(Symbol::new);
    let [qb, qa, pb, pa] = ["q_b", "q_a", "p_b", "p_a"].map(Expr::symbol);
    let kinetic = Expr::mul([pb, pa]);
    let potential = Expr::add([Expr::mul([ratio(1, 2), pow(qb, 2)]), pow(qa, 2)]);
    let model = SeparableHamiltonian::compile(&q, &p, &kinetic, &potential).unwrap();
    let (q0, p0) = ([1.0, 2.0], [3.0, 4.0]);
    let method = SymplecticMethod::StormerVerlet;
    assert_eq!(model.dimension(), 2);
    assert!((model.energy(&q0, &p0).unwrap() - 16.5).abs() < 1e-14);
    let (q1, p1) = model.step(method, &q0, &p0, 0.2).unwrap();
    assert!(max_error(&q1, &[1.72, 2.58]) < 1e-14);
    assert!(max_error(&p1, &[2.728, 3.084]) < 1e-14);

    for method in [method, SymplecticMethod::Yoshida4] {
        let (q1, p1) = model.step(method, &q0, &p0, 0.2).unwrap();
        let (q2, p2) = model.step(method, &q1, &p1, -0.2).unwrap();
        assert!(max_error(&q2, &q0) < 1e-14);
        assert!(max_error(&p2, &p0) < 1e-14);
    }
}

#[test]
fn quartic_oscillator_peak_energy_drift_for_10000_steps() {
    let q = Expr::symbol("q");
    let potential = Expr::add([
        Expr::mul([ratio(1, 2), pow(q.clone(), 2)]),
        Expr::mul([ratio(1, 4), pow(q, 4)]),
    ]);
    let model = oscillator(potential);
    for (method, step) in [
        (SymplecticMethod::StormerVerlet, 0.0005),
        (SymplecticMethod::Yoshida4, 0.02),
    ] {
        let (mut q, mut p) = (vec![1.0], vec![0.25]);
        let initial_energy = model.energy(&q, &p).unwrap();
        let mut peak: f64 = 0.0;
        for _ in 0..10_000 {
            (q, p) = model.step(method, &q, &p, step).unwrap();
            peak = peak.max((model.energy(&q, &p).unwrap() - initial_energy).abs());
        }
        println!("{method:?}, h={step}: peak absolute energy drift {peak:e}");
        assert!(peak < 1e-7, "{method:?}, h={step}, peak drift={peak:e}");
    }
}

#[test]
fn symplectic_schemes_converge_at_second_and_fourth_order() {
    let model = oscillator(Expr::mul([ratio(1, 2), pow(Expr::symbol("q"), 2)]));
    let (q0, p0) = (0.4, -1.2);
    let (sin_t, cos_t) = 2.0_f64.sin_cos();
    let exact = [q0 * cos_t + p0 * sin_t, p0 * cos_t - q0 * sin_t];
    for (method, ratios) in [
        (SymplecticMethod::StormerVerlet, 3.9..4.1),
        (SymplecticMethod::Yoshida4, 15.5..16.5),
    ] {
        let errors = [10, 20, 40].map(|steps| {
            let (mut q, mut p) = (vec![q0], vec![p0]);
            for _ in 0..steps {
                (q, p) = model.step(method, &q, &p, 2.0 / f64::from(steps)).unwrap();
            }
            max_error(&[q[0], p[0]], &exact)
        });
        println!("{method:?}, phase-space errors at t=2: {errors:?}");
        assert!(
            errors
                .windows(2)
                .all(|pair| ratios.contains(&(pair[0] / pair[1]))),
            "{errors:?}"
        );
    }
}

#[test]
fn gauss_legendre_converges_at_fourth_order_on_time_varying_ode() {
    let rhs = Expr::mul([Expr::symbol("t"), Expr::symbol("y")]);
    let model =
        GaussLegendre4::compile(&[Symbol::new("y")], Some(&Symbol::new("t")), &[rhs]).unwrap();
    let options = NewtonOptions::new(1e-14, 1e-14, 8).unwrap();
    assert_eq!(model.evaluate(0.25, &[2.0]).unwrap(), vec![0.5]);
    // The exact solution of dy/dt = t y with y(0)=1 is exp(t²/2).
    let exact = 0.5_f64.exp();
    let errors = [4, 8, 16].map(|steps| {
        let mut y = vec![1.0];
        let h = 1.0 / f64::from(steps);
        for i in 0..steps {
            y = model.step(f64::from(i) * h, &y, h, options).unwrap();
        }
        (y[0] - exact).abs()
    });
    println!("Gauss–Legendre, endpoint errors at t=1: {errors:?}");
    assert!(
        errors
            .windows(2)
            .all(|pair| (15.5..16.5).contains(&(pair[0] / pair[1]))),
        "{errors:?}"
    );
}

#[test]
fn gauss_legendre_integrates_cubic_time_forcing_backwards_without_a_state_jacobian() {
    let rhs = pow(Expr::symbol("t"), 3);
    let model =
        GaussLegendre4::compile(&[Symbol::new("y")], Some(&Symbol::new("t")), &[rhs]).unwrap();
    let y = model
        .step(
            2.0,
            &[4.0],
            -1.0,
            NewtonOptions::new(1e-13, 0.0, 1).unwrap(),
        )
        .unwrap();
    assert!((y[0] - 0.25).abs() < 1e-14);
}

#[test]
fn stiff_linear_gauss_legendre_matches_pade_amplification_in_one_newton_correction() {
    let rhs = Expr::mul([Expr::integer(-3000), Expr::symbol("y")]);
    let model = GaussLegendre4::compile(&[Symbol::new("y")], None, &[rhs]).unwrap();
    // At z = h λ = -30, [2/2] Padé gives 61/91, whereas classical RK4 amplifies by 29671.
    let options = NewtonOptions::new(1e-13, 0.0, 1).unwrap();
    let y = model.step(0.0, &[1.0], 0.01, options).unwrap();
    assert!((y[0] - 61.0 / 91.0).abs() < 2e-14);
}

#[test]
fn compilation_rejects_nonseparable_undeclared_and_guarded_expressions() {
    let [q, p] = ["q", "p"].map(Symbol::new);
    let [qe, pe] = ["q", "p"].map(Expr::symbol);
    assert!(matches!(
        SeparableHamiltonian::compile(&[q], &[p], &qe, &pe),
        Err(IntegratorError::Compilation(_))
    ));
    let y = Symbol::new("y");
    assert!(matches!(
        GaussLegendre4::compile(std::slice::from_ref(&y), Some(&y), &[Expr::integer(1)]),
        Err(IntegratorError::Compilation(_))
    ));
    assert!(matches!(
        GaussLegendre4::compile(&[y], None, &[pow(Expr::symbol("y"), -1)]),
        Err(IntegratorError::Compilation(_))
    ));
}

#[test]
fn compiled_models_bound_external_dimensions() {
    let q = vec![Symbol::new("q"); 1025];
    let p = vec![Symbol::new("p"); 1025];
    let zero = Expr::integer(0);
    assert!(matches!(
        SeparableHamiltonian::compile(&q, &p, &zero, &zero),
        Err(IntegratorError::HamiltonianDimension { maximum: 1024, .. })
    ));
    assert!(matches!(
        GaussLegendre4::compile(&q[..257], None, &[]),
        Err(IntegratorError::OdeDimension { maximum: 256, .. })
    ));
}

#[test]
fn invalid_inputs_and_unsolved_newton_stages_are_errors() {
    let model =
        GaussLegendre4::compile(&[Symbol::new("y")], None, &[pow(Expr::symbol("y"), 2)]).unwrap();
    let options = NewtonOptions::new(1e-14, 0.0, 1).unwrap();
    assert!(matches!(
        NewtonOptions::new(0.0, 1e-12, 4),
        Err(IntegratorError::InvalidNewtonOptions)
    ));
    assert!(matches!(
        model.evaluate(0.0, &[]),
        Err(IntegratorError::StateDimension { .. })
    ));
    assert!(matches!(
        model.evaluate(0.0, &[f64::NAN]),
        Err(IntegratorError::NonFiniteInput(_))
    ));
    assert!(matches!(
        model.evaluate(0.0, &[f64::MAX]),
        Err(IntegratorError::NonFiniteResult)
    ));
    assert!(matches!(
        model.step(0.0, &[1.0], 0.0, options),
        Err(IntegratorError::InvalidStep)
    ));
    assert!(matches!(
        model.step(0.0, &[1.0], 0.2, options),
        Err(IntegratorError::NewtonDidNotConverge { iterations: 1 })
    ));
}

fn oscillator(potential: Expr) -> SeparableHamiltonian {
    let kinetic = Expr::mul([ratio(1, 2), pow(Expr::symbol("p"), 2)]);
    SeparableHamiltonian::compile(
        &[Symbol::new("q")],
        &[Symbol::new("p")],
        &kinetic,
        &potential,
    )
    .unwrap()
}

fn max_error(actual: &[f64], expected: &[f64]) -> f64 {
    actual
        .iter()
        .zip(expected)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f64::max)
}

fn pow(base: Expr, exponent: i32) -> Expr {
    Expr::pow(base, exponent).unwrap()
}

fn ratio(numerator: i64, denominator: i64) -> Expr {
    Expr::rational(numerator, denominator).unwrap()
}
