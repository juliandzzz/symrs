use symrs::{DomainCondition, Expr, Symbol, sin};
use symrs_control::hopf::{HopfCriticality, HopfDerivatives, HopfError};
use symrs_control::nonlinear::{FeedbackLinearizationError, feedback_linearize, lie_derivative};

#[test]
fn feedback_linearization_cancels_the_second_output_derivative_exactly() {
    let states = [Symbol::new("x"), Symbol::new("y")];
    let command = Symbol::new("v");
    let (x, y) = (Expr::symbol("x"), Expr::symbol("y"));
    let drift_y = Expr::add([Expr::mul([x.clone(), y.clone()]), power(&y, 2)]);
    let gain = Expr::add([x.clone(), power(&x, 3)]);
    let f = [y.clone(), drift_y.clone()];
    let g = [n(0), gain.clone()];

    let feedback = feedback_linearize(&states, &f, &g, &x, &command).unwrap();

    assert_eq!(feedback.relative_degree(), 2);
    assert_eq!(feedback.drift_lie_derivatives(), &[x.clone(), y, drift_y]);
    assert!(lie_derivative(&x, &g, &states).unwrap().is_zero());
    assert_eq!(feedback.decoupling_coefficient(), &gain);
    let residual = feedback
        .closed_loop_residual(feedback.control_law())
        .unwrap();
    assert!(residual.is_zero());
    assert!(
        residual
            .domain_conditions()
            .contains(&DomainCondition::NonZero(gain.clone()))
    );
    let biased = Expr::add([feedback.control_law().clone(), n(1)]);
    let biased_residual = feedback.closed_loop_residual(&biased).unwrap();
    assert_eq!(biased_residual.without_conditions(), gain);

    let closed_loop = [
        f[0].clone(),
        Expr::add([
            f[1].clone(),
            Expr::mul([g[1].clone(), feedback.control_law().clone()]),
        ]),
    ];
    let first = lie_derivative(&x, &closed_loop, &states).unwrap();
    let second = lie_derivative(&first, &closed_loop, &states).unwrap();
    assert_eq!(second.without_conditions(), Expr::symbol(command.name()));
}

#[test]
fn exact_feedback_allows_a_transcendental_drift_but_fails_closed_on_unknown_degree() {
    let states = [Symbol::new("x"), Symbol::new("y")];
    let command = Symbol::new("v");
    let (x, y) = (Expr::symbol("x"), Expr::symbol("y"));
    let f = [y, sin(x.clone())];
    let feedback = feedback_linearize(&states, &f, &[n(0), n(2)], &x, &command).unwrap();
    assert_eq!(feedback.relative_degree(), 2);
    assert_eq!(feedback.drift_lie_derivatives()[2], f[1]);
    assert!(
        feedback
            .closed_loop_residual(feedback.control_law())
            .unwrap()
            .is_zero()
    );

    assert!(matches!(
        feedback_linearize(&states, &f, &[n(0), n(0)], &x, &command),
        Err(FeedbackLinearizationError::NoRelativeDegree),
    ));
    assert!(matches!(
        feedback_linearize(&states, &f, &[n(0), sin(x.clone())], &x, &command),
        Err(FeedbackLinearizationError::UndecidableRelativeDegree(2)),
    ));
    assert!(matches!(
        feedback_linearize(&states, &f, &[n(0), n(2)], &x, &states[0]),
        Err(FeedbackLinearizationError::CommandConflict(_)),
    ));
}

#[test]
fn stuart_landau_coefficient_is_the_exact_cubic_amplitude_coefficient() {
    let states = [Symbol::new("x"), Symbol::new("y")];
    let (x, y) = (Expr::symbol("x"), Expr::symbol("y"));
    let radius_squared = Expr::add([power(&x, 2), power(&y, 2)]);
    let (e_x, e_y) = ([n(1), n(0)], [n(0), n(1)]);
    let q = [[rat(1, 2), n(0)], [n(0), rat(-1, 2)]];

    for (coefficient, criticality) in [
        (-1, HopfCriticality::Supercritical),
        (1, HopfCriticality::Subcritical),
    ] {
        let radial = Expr::mul([n(coefficient), radius_squared.clone()]);
        let f = [
            Expr::add([
                Expr::mul([n(-1), y.clone()]),
                Expr::mul([x.clone(), radial.clone()]),
            ]),
            Expr::add([x.clone(), Expr::mul([y.clone(), radial])]),
        ];
        let jet = HopfDerivatives::new(&states, &f, &[n(0), n(0)]).unwrap();
        assert_eq!(jet.bilinear(&e_x, &e_y).unwrap(), [n(0), n(0)]);
        assert_eq!(
            jet.trilinear(&e_x, &e_y, &e_y).unwrap(),
            [n(2 * coefficient), n(0)]
        );
        let result = jet.first_lyapunov_coefficient(&n(1), &q).unwrap();
        assert_eq!(result.coefficient(), &n(coefficient));
        assert_eq!(result.criticality(), criticality);
        assert!(matches!(
            jet.first_lyapunov_coefficient(&n(2), &q),
            Err(HopfError::InvalidMode)
        ));
    }
}

#[test]
fn brusselator_retains_both_quadratic_normal_form_corrections() {
    let states = [Symbol::new("x"), Symbol::new("y")];
    let (x, y) = (Expr::symbol("x"), Expr::symbol("y"));
    // A=2 and B=1+A²=5, so x*=2, y*=5/2, ω=2.
    let reaction = Expr::mul([power(&x, 2), y]);
    let f = [
        Expr::add([n(2), Expr::mul([n(-6), x.clone()]), reaction.clone()]),
        Expr::add([Expr::mul([n(5), x]), Expr::mul([n(-1), reaction])]),
    ];
    let jet = HopfDerivatives::new(&states, &f, &[n(2), rat(5, 2)]).unwrap();
    let (e_x, e_y) = ([n(1), n(0)], [n(0), n(1)]);
    assert_eq!(jet.bilinear(&e_x, &e_x).unwrap(), [n(5), n(-5)]);
    assert_eq!(jet.bilinear(&e_x, &e_y).unwrap(), [n(4), n(-4)]);
    assert_eq!(jet.bilinear(&e_y, &e_x).unwrap(), [n(4), n(-4)]);
    assert_eq!(jet.trilinear(&e_x, &e_y, &e_x).unwrap(), [n(2), n(-2)]);
    let q = [[rat(1, 2), n(0)], [rat(-1, 2), rat(1, 4)]];
    let result = jet.first_lyapunov_coefficient(&n(2), &q).unwrap();
    assert_eq!(result.coefficient(), &rat(-3, 32));
    assert_eq!(result.criticality(), HopfCriticality::Supercritical);
}

#[test]
fn brusselator_coefficient_tracks_the_explicit_amplitude_normalization() {
    let states = [Symbol::new("x"), Symbol::new("y")];
    let [x, y] = ["x", "y"].map(Expr::symbol);
    // A=1/2 and B=5/4 give ω=1/2. For q_x=1/2 the analytic coefficient is
    // −(A²+2)/(8A³)=−9/4. Scaling q by 2/3 gives the unit cubic coefficient.
    let reaction = Expr::mul([power(&x, 2), y]);
    let f = [
        Expr::add([
            rat(1, 2),
            Expr::mul([rat(-9, 4), x.clone()]),
            reaction.clone(),
        ]),
        Expr::add([Expr::mul([rat(5, 4), x]), Expr::mul([n(-1), reaction])]),
    ];
    let jet = HopfDerivatives::new(&states, &f, &[rat(1, 2), rat(5, 2)]).unwrap();
    for (qx, qy_imaginary, expected) in
        [(rat(1, 2), n(1), rat(-9, 4)), (rat(1, 3), rat(2, 3), n(-1))]
    {
        let q = [[qx.clone(), n(0)], [Expr::mul([n(-1), qx]), qy_imaginary]];
        let result = jet.first_lyapunov_coefficient(&rat(1, 2), &q).unwrap();
        assert_eq!(result.coefficient(), &expected);
        assert_eq!(result.criticality(), HopfCriticality::Supercritical);
    }
}

#[test]
fn a_stable_mode_contributes_to_the_effective_cubic_term() {
    let states = [Symbol::new("x"), Symbol::new("y"), Symbol::new("z")];
    let [x, y, z] = ["x", "y", "z"].map(Expr::symbol);
    // z′ = −z − (x²+y²), so the center manifold is z = −(x²+y²) + O(‖(x,y)‖⁴).
    let f = [
        Expr::add([
            Expr::mul([n(-1), y.clone()]),
            Expr::mul([x.clone(), z.clone()]),
        ]),
        Expr::add([x.clone(), Expr::mul([y.clone(), z.clone()])]),
        Expr::mul([n(-1), Expr::add([z, power(&x, 2), power(&y, 2)])]),
    ];
    let jet = HopfDerivatives::new(&states, &f, &[n(0), n(0), n(0)]).unwrap();
    let q = [[rat(1, 2), n(0)], [n(0), rat(-1, 2)], [n(0), n(0)]];
    let result = jet.first_lyapunov_coefficient(&n(1), &q).unwrap();
    assert_eq!(result.coefficient(), &n(-1));
    assert_eq!(result.criticality(), HopfCriticality::Supercritical);
}

#[test]
fn van_der_pol_is_degenerate_when_its_nonlinear_damping_vanishes() {
    let states = [Symbol::new("x"), Symbol::new("y")];
    let (x, y) = (Expr::symbol("x"), Expr::symbol("y"));
    // At μ=0, the standard damping term μ(1−x²)y is identically zero.
    let f = [
        y.clone(),
        Expr::add([
            Expr::mul([n(-1), x.clone()]),
            Expr::mul([n(0), Expr::add([n(1), Expr::mul([n(-1), power(&x, 2)])]), y]),
        ]),
    ];
    let jet = HopfDerivatives::new(&states, &f, &[n(0), n(0)]).unwrap();
    let q = [[rat(1, 2), n(0)], [n(0), rat(1, 2)]];
    let result = jet.first_lyapunov_coefficient(&n(1), &q).unwrap();
    assert_eq!(result.coefficient(), &n(0));
    assert_eq!(result.criticality(), HopfCriticality::Degenerate);
}

fn n(value: i32) -> Expr {
    Expr::integer(value)
}

fn rat(numerator: i32, denominator: i32) -> Expr {
    Expr::rational(numerator, denominator).unwrap()
}

fn power(expression: &Expr, degree: i32) -> Expr {
    Expr::pow(expression.clone(), degree).unwrap()
}
