use super::*;

#[test]
fn schedule_builds_exact_trajectory_constraints_and_sparse_kkt() {
    let schedule = adaptive_schedule();
    let problem = schedule.nlp(&window()).unwrap();
    assert_eq!(
        problem.variables(),
        symbols(["c0", "d0", "c1", "d1", "dt", "c2", "gain"])
    );
    let c0 = e("c0");
    let d0 = e("d0");
    let c1 = e("c1");
    let d1 = e("d1");
    let dt = e("dt");
    let c2 = e("c2");
    let gain = e("gain");
    assert_eq!(
        problem.equalities(),
        &[
            &c0 - 1,
            &c1 - (&c0 + &d0) * exp(Expr::integer(-1)),
            &c2 - (&c1 + &d1) * exp(-&dt),
            &d1 - &gain * &c1,
        ]
    );
    assert_eq!(
        problem.inequalities(),
        &[
            -&d0,
            &c0 + &d0 - 2,
            Expr::integer(1) - &c1,
            -&d1,
            &c1 + &d1 - 2,
            Expr::integer(1) - &c2,
            Expr::integer(1) - &dt,
        ]
    );
    let lambda = symbols(["l0", "l1", "l2", "l3"]);
    let mu = symbols(["m0", "m1", "m2", "m3", "m4", "m5", "m6"]);
    let kkt = problem.kkt(&lambda, &mu).unwrap();
    assert_eq!(
        kkt.residual()[1],
        &d0 * 2 - e("l1") * exp(Expr::integer(-1)) - e("m0") + e("m1")
    );
    assert_eq!(kkt.residual()[6], -&c1 * e("l3"));
    assert_eq!(&kkt.residual()[7..11], problem.equalities());
    assert_eq!(kkt.residual()[17], e("m6") * (Expr::integer(1) - &dt));
    assert_eq!(kkt.inequality_multipliers(), &mu);
    let jacobian = kkt.jacobian().unwrap();
    assert_eq!(jacobian.pattern().rows(), 18);
    assert!(jacobian.values().len() < 18 * 18 / 2);
    let constraint = kkt.constraint_jacobian().unwrap();
    let rows = constraint.pattern().row_offsets();
    assert_eq!(
        &constraint.pattern().column_indices()[rows[3]..rows[4]],
        &[2, 3, 6]
    );
    assert_eq!(
        &constraint.values()[rows[3]..rows[4]],
        &[-gain, Expr::integer(1), -c1]
    );
}

#[test]
fn schedule_rejects_noncausal_feedback_invalid_time_and_parameter_capture() {
    let mut schedule = adaptive_schedule();
    schedule.stages[0].feedback = Some(e("c2"));
    assert!(matches!(
        schedule.nlp(&window()),
        Err(ScheduleError::Kkt(KktError::NonlocalSymbol {
            quantity: "feedback rule",
            ..
        }))
    ));
    schedule.stages[0].feedback = None;
    schedule.stages[1].interval = BolusInterval::Decision {
        time: Symbol::new("dt"),
        minimum: rational(0),
    };
    assert!(matches!(
        schedule.nlp(&window()),
        Err(ScheduleError::InvalidParameter("minimum decision interval"))
    ));
    schedule.stages[1].interval = BolusInterval::Fixed(Expr::integer(1));
    schedule.volume = e("gain");
    assert!(matches!(
        schedule.nlp(&window()),
        Err(ScheduleError::Kkt(KktError::NonlocalSymbol {
            quantity: "volume",
            ..
        }))
    ));
}

#[test]
fn symbolic_physical_parameters_retain_their_guards() {
    let mut schedule = adaptive_schedule();
    schedule.volume = e("v");
    schedule.elimination_rate = e("k");
    schedule.fixed_parameters = symbols(["v", "k"]);
    let problem = schedule.nlp(&window()).unwrap();
    let defect = &problem.equalities()[1];
    for parameter in ["v", "k"] {
        let condition = symrs::DomainCondition::predicate(
            symrs::math::REAL_POSITIVE_DOMAIN_PREDICATE,
            [e(parameter)],
        );
        assert!(defect.domain_conditions().contains(&condition));
    }
}

fn adaptive_schedule() -> BolusSchedule {
    BolusSchedule {
        initial_trough: Symbol::new("c0"),
        initial_concentration: Expr::integer(1),
        volume: Expr::integer(1),
        elimination_rate: Expr::integer(1),
        fixed_parameters: Vec::new(),
        policy_parameters: symbols(["gain"]),
        stages: vec![
            BolusStage {
                dose: Symbol::new("d0"),
                interval: BolusInterval::Fixed(Expr::integer(1)),
                next_trough: Symbol::new("c1"),
                cost: Expr::pow(e("d0"), 2).unwrap(),
                feedback: None,
            },
            BolusStage {
                dose: Symbol::new("d1"),
                interval: BolusInterval::Decision {
                    time: Symbol::new("dt"),
                    minimum: rational(1),
                },
                next_trough: Symbol::new("c2"),
                cost: Expr::pow(e("d1"), 2).unwrap(),
                feedback: Some(e("gain") * e("c1")),
            },
        ],
        terminal_cost: Expr::integer(0),
    }
}

fn window() -> TherapeuticWindow {
    TherapeuticWindow::new(rational(1), rational(2)).unwrap()
}

fn rational(value: i64) -> BigRational {
    BigRational::from_integer(value.into())
}

#[test]
fn decision_interval_rejects_malformed_ratios_and_normalizes_valid_raw_values() {
    let mut schedule = adaptive_schedule();
    for minimum in [
        BigRational::new_raw(1.into(), 0.into()),
        BigRational::new_raw(1.into(), (-2).into()),
    ] {
        schedule.stages[1].interval = BolusInterval::Decision {
            time: Symbol::new("dt"),
            minimum,
        };
        assert!(matches!(
            schedule.nlp(&window()),
            Err(ScheduleError::InvalidParameter("minimum decision interval"))
        ));
    }
    schedule.stages[1].interval = BolusInterval::Decision {
        time: Symbol::new("dt"),
        minimum: BigRational::new_raw((-2).into(), (-2).into()),
    };
    assert_eq!(
        schedule.nlp(&window()).unwrap().inequalities()[6],
        Expr::integer(1) - e("dt")
    );
}

fn e(name: &str) -> Expr {
    Expr::symbol(name)
}

fn symbols<const N: usize>(names: [&str; N]) -> Vec<Symbol> {
    names.into_iter().map(Symbol::new).collect()
}
