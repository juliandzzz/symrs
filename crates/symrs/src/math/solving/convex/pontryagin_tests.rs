use super::*;
use crate::{DomainCondition, Polynomial};

#[test]
fn lqr_solves_coupled_controls_and_free_endpoint() {
    let [x, u, w, p, time] = ["x", "u", "w", "p", "t"].map(Symbol::new);
    let [x_expr, u_expr, w_expr, p_expr, t_expr] = [&x, &u, &w, &p, &time].map(Expr::from);
    let square = |e| Expr::pow(e, 2).unwrap();
    let dynamics = [Expr::add([
        x_expr.clone(),
        u_expr.clone(),
        Expr::mul([2.into(), w_expr.clone()]),
    ])];
    let running_cost = Expr::add([
        square(x_expr.clone()),
        square(u_expr.clone()),
        Expr::mul([u_expr.clone(), w_expr.clone()]),
        square(w_expr.clone()),
    ]);
    let terminal_cost = Expr::add([square(x_expr.clone()), t_expr]);
    let conditions = PontryaginProblem {
        state: &[x],
        control: &[u, w],
        costate: &[p],
        time: &time,
        dynamics: &dynamics,
        running_cost: &running_cost,
        terminal_cost: Some(&terminal_cost),
        free_terminal_state: &[true],
        free_terminal_time: true,
    }
    .derive(PontryaginLimits::default())
    .unwrap();
    assert_eq!(
        conditions.costate_rhs,
        [neg(Expr::add([
            Expr::mul([2.into(), x_expr.clone()]),
            p_expr.clone()
        ]))]
    );
    assert_eq!(
        conditions.terminal_costate,
        [Some(Expr::mul([2.into(), x_expr]))]
    );
    assert_eq!(
        conditions.terminal_time_residual,
        Some(Expr::add([conditions.hamiltonian.clone(), 1.into()]))
    );
    assert_eq!(
        conditions.stationarity,
        [
            Expr::add([
                Expr::mul([2.into(), u_expr.clone()]),
                w_expr.clone(),
                p_expr.clone()
            ]),
            Expr::add([
                u_expr,
                Expr::mul([2.into(), w_expr]),
                Expr::mul([2.into(), p_expr.clone()])
            ]),
        ]
    );
    let ControlCondition::Stationary(solution) = conditions.control else {
        panic!("expected a unique interior control");
    };
    assert_eq!(
        [&solution[(0, 0)], &solution[(1, 0)]],
        [&Expr::integer(0), &neg(p_expr)]
    );
    assert!(solution.domain_conditions().is_empty());
}

#[test]
fn double_integrator_minimum_energy_and_minimum_time() {
    let state = ["position", "velocity"].map(Symbol::new);
    let control = [Symbol::new("u")];
    let costate = ["p_position", "p_velocity"].map(Symbol::new);
    let time = Symbol::new("t");
    let [v, u, px, pv, t] =
        [&state[1], &control[0], &costate[0], &costate[1], &time].map(Expr::from);
    let dynamics = [v.clone(), u.clone()];
    let energy = Expr::mul([
        Expr::rational(1, 2).unwrap(),
        Expr::pow(u.clone(), 2).unwrap(),
    ]);
    let problem = PontryaginProblem {
        state: &state,
        control: &control,
        costate: &costate,
        time: &time,
        dynamics: &dynamics,
        running_cost: &energy,
        terminal_cost: None,
        free_terminal_state: &[false, false],
        free_terminal_time: false,
    };
    let conditions = problem.derive(PontryaginLimits::default()).unwrap();
    assert_eq!(
        conditions.hamiltonian,
        Expr::add([
            energy.clone(),
            Expr::mul([px.clone(), v.clone()]),
            Expr::mul([pv.clone(), u.clone()])
        ])
    );
    assert_eq!(conditions.costate_rhs, [0.into(), neg(px.clone())]);
    assert_eq!(conditions.terminal_costate, [None, None]);
    let ControlCondition::Stationary(solution) = conditions.control else {
        panic!("expected the minimum-energy interior law u = -p_velocity");
    };
    assert_eq!(solution[(0, 0)], neg(pv.clone()));
    let position = Expr::add([
        Expr::mul([3.into(), Expr::pow(t.clone(), 2).unwrap()]),
        Expr::mul([(-2).into(), Expr::pow(t.clone(), 3).unwrap()]),
    ]);
    let velocity = differentiate(&position, &time).unwrap();
    for (state_component, target) in [(&position, 1), (&velocity, 0)] {
        assert_eq!(specialize(state_component, [(&time, 0.into())]), 0.into());
        assert_eq!(
            specialize(state_component, [(&time, 1.into())]),
            target.into()
        );
    }
    let pv_along_arc = Expr::add([Expr::mul([12.into(), t.clone()]), (-6).into()]);
    let u_along_arc = specialize(&solution[(0, 0)], [(&costate[1], pv_along_arc)]);
    let acceleration = differentiate(&velocity, &time).unwrap();
    assert!(
        Polynomial::from_expr(&Expr::add([acceleration, neg(u_along_arc)]))
            .unwrap()
            .is_zero()
    );

    let duration = Expr::integer(1);
    let conditions = PontryaginProblem {
        running_cost: &duration,
        free_terminal_time: true,
        ..problem
    }
    .derive(PontryaginLimits::default())
    .unwrap();
    assert_eq!(
        conditions.stationarity.as_slice(),
        std::slice::from_ref(&pv)
    );
    let ControlCondition::Switching {
        singular_derivatives,
    } = conditions.control
    else {
        panic!("expected the minimum-time switching function p_velocity");
    };
    assert_eq!(singular_derivatives, [vec![neg(px.clone()), 0.into()]]);
    let switching = Expr::add([t.clone(), (-1).into()]);
    let residual = conditions.terminal_time_residual.unwrap();
    for (velocity, input, sample, endpoint) in [
        (
            t.clone(),
            1,
            Expr::rational(1, 2).unwrap(),
            ControlEndpoint::Upper,
        ),
        (
            Expr::add([2.into(), neg(t)]),
            -1,
            Expr::rational(3, 2).unwrap(),
            ControlEndpoint::Lower,
        ),
    ] {
        let signed_value = specialize(&switching, [(&time, sample)]);
        let sign = signed_value.as_rational().unwrap().cmp(&Default::default());
        assert_eq!(ControlEndpoint::minimizing_for(sign), Some(endpoint));
        let value = specialize(
            &residual,
            [
                (&state[1], velocity),
                (&control[0], input.into()),
                (&costate[0], (-1).into()),
                (&costate[1], switching.clone()),
            ],
        );
        assert!(
            Polynomial::from_expr(&value).unwrap().is_zero(),
            "minimum-time rest-to-rest arc must have H = 0: {value}"
        );
    }
    assert_eq!(ControlEndpoint::minimizing_for(Ordering::Equal), None);
}

#[test]
fn singular_derivatives_stop_when_control_appears_and_budget_is_enforced() {
    let state = [Symbol::new("x")];
    let control = [Symbol::new("u")];
    let costate = [Symbol::new("p")];
    let time = Symbol::new("t");
    let [x, u, p] = [&state[0], &control[0], &costate[0]].map(Expr::from);
    let dynamics = [u.clone()];
    let running_cost = Expr::pow(x.clone(), 2).unwrap();
    let problem = PontryaginProblem {
        state: &state,
        control: &control,
        costate: &costate,
        time: &time,
        dynamics: &dynamics,
        running_cost: &running_cost,
        terminal_cost: None,
        free_terminal_state: &[true],
        free_terminal_time: false,
    };
    let limits = PontryaginLimits::default();
    for (limits, expected) in [
        (
            limits,
            vec![x.clone(), u]
                .into_iter()
                .map(|e| Expr::mul([(-2).into(), e]))
                .collect(),
        ),
        (
            limits.with_max_singular_derivatives(1),
            vec![Expr::mul([(-2).into(), x])],
        ),
    ] {
        let conditions = problem.derive(limits).unwrap();
        assert_eq!(conditions.terminal_costate, [Some(0.into())]);
        assert_eq!(conditions.stationarity.as_slice(), std::slice::from_ref(&p));
        assert_eq!(
            conditions.control,
            ControlCondition::Switching {
                singular_derivatives: vec![expected]
            }
        );
    }
    assert_eq!(
        problem.derive(limits.with_max_symbolic_work(0)),
        Err(PontryaginError::WorkLimit(0))
    );
    assert_eq!(
        problem.derive(limits.with_max_expression_nodes(1)),
        Err(PontryaginError::ExpressionLimit(1))
    );
    assert_eq!(
        PontryaginProblem {
            free_terminal_state: &[],
            ..problem
        }
        .derive(limits),
        Err(PontryaginError::Dimensions)
    );
    assert_eq!(
        PontryaginProblem {
            costate: &control,
            ..problem
        }
        .derive(limits),
        Err(PontryaginError::InvalidSymbol(control[0].clone()))
    );
    assert_eq!(
        PontryaginProblem {
            terminal_cost: Some(&dynamics[0]),
            ..problem
        }
        .derive(limits),
        Err(PontryaginError::InvalidSymbol(control[0].clone()))
    );
}

#[test]
fn affine_stationary_control_retains_a_symbolic_pivot_condition() {
    let [x, u, p, gain, time] = ["x", "u", "p", "r", "t"].map(Symbol::new);
    let [u_expr, r_expr] = [&u, &gain].map(Expr::from);
    let running_cost = Expr::mul([
        Expr::rational(1, 2).unwrap(),
        r_expr.clone(),
        Expr::pow(u_expr.clone(), 2).unwrap(),
    ]);
    let result = PontryaginProblem {
        state: &[x],
        control: &[u],
        costate: std::slice::from_ref(&p),
        time: &time,
        dynamics: &[u_expr],
        running_cost: &running_cost,
        terminal_cost: None,
        free_terminal_state: &[false],
        free_terminal_time: false,
    }
    .derive(PontryaginLimits::default())
    .unwrap();
    let ControlCondition::Stationary(solution) = result.control else {
        panic!("expected a unique stationary control when r ≠ 0");
    };
    assert_eq!(
        solution[(0, 0)].without_conditions(),
        Expr::mul([
            (-1).into(),
            p.into(),
            Expr::pow(r_expr.clone(), -1).unwrap()
        ])
        .without_conditions()
    );
    assert_eq!(
        solution.domain_conditions(),
        [DomainCondition::NonZero(r_expr)]
    );
}

#[test]
fn stationarity_distinguishes_rank_deficiency_and_control_domains() {
    let [x, u, w, p, time] = ["x", "u", "w", "p", "t"].map(Symbol::new);
    let square = Expr::pow(Expr::from(&u), 2).unwrap();
    let linear = Expr::add([square.clone(), Expr::from(&w)]);
    let restricted = square.with_domain_condition(DomainCondition::NonZero(Expr::from(&u)));
    let quartic = Expr::pow(Expr::from(&u), 4).unwrap();
    let state = [x];
    let control = [u, w];
    let costate = [p];
    for (running_cost, expected) in [
        (&square, ControlCondition::Underdetermined),
        (&linear, ControlCondition::Inconsistent),
        (&quartic, ControlCondition::General),
        (&restricted, ControlCondition::General),
    ] {
        let result = PontryaginProblem {
            state: &state,
            control: &control,
            costate: &costate,
            time: &time,
            dynamics: &[0.into()],
            running_cost,
            terminal_cost: None,
            free_terminal_state: &[false],
            free_terminal_time: false,
        }
        .derive(PontryaginLimits::default())
        .unwrap();
        assert_eq!(result.control, expected);
    }
}

fn specialize<const N: usize>(expr: &Expr, values: [(&Symbol, Expr); N]) -> Expr {
    let values = values
        .into_iter()
        .map(|(symbol, value)| (symbol.clone(), value))
        .collect();
    substitute_symbols(expr, &values, |name, args| Ok(Expr::apply(name, args))).unwrap()
}
