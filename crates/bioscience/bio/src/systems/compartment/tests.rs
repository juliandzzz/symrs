use std::collections::HashMap;

use symrs::{DomainCondition, RationalFunction, Symbol};

use super::*;

#[test]
fn one_compartment_and_effect_transfers_match_laplace_equations() {
    let [elimination, gain, effect] = ["k", "g", "e"].map(Expr::symbol);
    let variable = Symbol::new("s");
    let s = field(&Expr::symbol("s"));
    let central = field(&gain)
        .div(&s.add(&field(&elimination)).unwrap())
        .unwrap();
    let effect_output = central
        .mul(&field(&effect))
        .unwrap()
        .div(&s.add(&field(&effect)).unwrap())
        .unwrap();

    let direct = one_compartment(elimination.clone(), gain.clone()).unwrap();
    assert_eq!(direct.dimensions(), (1, 1, 1));
    let direct_transfer = direct.transfer_matrix(&variable).unwrap();
    assert_eq!(field(&direct_transfer.entry(0, 0).unwrap()), central);

    let lagged = one_compartment_with_effect(elimination, gain, effect).unwrap();
    assert_eq!(lagged.dimensions(), (2, 1, 2));
    let lagged_transfer = lagged.transfer_matrix(&variable).unwrap();
    assert_eq!(field(&lagged_transfer.entry(0, 0).unwrap()), central);
    assert_eq!(field(&lagged_transfer.entry(1, 0).unwrap()), effect_output);
}

#[test]
fn symbolic_two_compartment_transfer_matches_expanded_resolvent() {
    let [a, b, c, d, g] = ["a", "b", "c", "d", "g"].map(Expr::symbol);
    let transfer = central_transfer(TwoCompartment {
        central_loss: a.clone(),
        peripheral_loss: d.clone(),
        central_to_peripheral: b.clone(),
        peripheral_to_central: c.clone(),
        gain: g.clone(),
    });
    let s = Expr::symbol("s");
    let numerator = Expr::mul([g, Expr::add([s.clone(), c.clone(), d.clone()])]);
    let denominator = Expr::add([
        Expr::pow(s.clone(), 2).unwrap(),
        Expr::mul([s, Expr::add([a.clone(), b.clone(), c.clone(), d.clone()])]),
        Expr::mul([a.clone(), c]),
        Expr::mul([a, d.clone()]),
        Expr::mul([b, d]),
    ]);
    assert_eq!(
        field(&transfer.entry(0, 0).unwrap()),
        field(&numerator).div(&field(&denominator)).unwrap(),
    );
}

#[test]
fn independent_monic_coefficients_recover_distinct_fiber_points() {
    let fiber = observed_fiber();
    assert_eq!(
        fiber.forward_exchange_bounds(),
        (&ratio(6, 5), &ratio(6, 1))
    );
    let examples = [
        (ratio(2, 1), Expr::integer(4), 2, 3),
        (ratio(3, 1), Expr::integer(3), 3, 2),
        (
            BigRational::new_raw((-6).into(), (-4).into()),
            exact(9, 2),
            1,
            4,
        ),
    ];
    let expected_transfer = observed_transfer();
    for (forward, central, peripheral, backward) in examples {
        let model = fiber.at(forward.clone()).unwrap();
        assert_eq!(model.central_loss, central);
        assert_eq!(model.peripheral_loss, Expr::integer(peripheral));
        assert_eq!(
            model.central_to_peripheral,
            Expr::from_rational(forward).unwrap()
        );
        assert_eq!(model.peripheral_to_central, Expr::integer(backward));
        assert_eq!(model.gain, exact(7, 3));
        let transfer = central_transfer(model);
        assert_eq!(field(&transfer.entry(0, 0).unwrap()), expected_transfer);
        assert!(!has_resolvent_hole(&transfer, -5));
    }
}

#[test]
fn zero_peripheral_loss_is_the_unique_lower_endpoint() {
    let fiber = observed_fiber();
    let model = fiber.without_peripheral_loss();
    assert_eq!(
        model,
        TwoCompartment {
            central_loss: exact(24, 5),
            peripheral_loss: Expr::integer(0),
            central_to_peripheral: exact(6, 5),
            peripheral_to_central: Expr::integer(5),
            gain: exact(7, 3),
        },
    );
    assert_eq!(
        field(&central_transfer(model).entry(0, 0).unwrap()),
        observed_transfer(),
    );
    for rate in [ratio(1, 1), ratio(6, 5), ratio(6, 1), ratio(7, 1)] {
        assert_eq!(
            fiber.at(rate).unwrap_err(),
            FiberError::ExchangeOutsideFiber
        );
    }
}

#[test]
fn incompatible_coefficients_and_malformed_ratios_are_rejected() {
    for (numerator, tail) in [
        ([0, 0], [11, 24]),
        ([1, 0], [11, 24]),
        ([1, 5], [5, 24]),
        ([1, 5], [11, 0]),
        ([1, 5], [11, 30]),
        ([1, 5], [11, 31]),
    ] {
        assert_eq!(
            PositiveTwoCompartmentFiber::from_monic_coefficients(
                numerator.map(|n| ratio(n, 1)),
                tail.map(|n| ratio(n, 1)),
            )
            .unwrap_err(),
            FiberError::NoPositiveRealization,
        );
    }
    let invalid = BigRational::new_raw(1.into(), 0.into());
    assert_eq!(
        PositiveTwoCompartmentFiber::from_monic_coefficients(
            [ratio(1, 1), ratio(5, 1)],
            [ratio(11, 1), invalid.clone()],
        )
        .unwrap_err(),
        FiberError::InvalidRational,
    );
    assert_eq!(
        observed_fiber().at(invalid).unwrap_err(),
        FiberError::InvalidRational
    );
}

#[test]
fn zero_return_exchange_hides_peripheral_loss_but_keeps_resolvent_hole() {
    let s = field(&Expr::symbol("s"));
    let expected = field(&Expr::integer(2))
        .div(&s.add(&field(&Expr::integer(7))).unwrap())
        .unwrap();
    for peripheral_loss in [3_i64, 5] {
        let transfer = central_transfer(TwoCompartment {
            central_loss: Expr::integer(3),
            peripheral_loss: Expr::integer(peripheral_loss),
            central_to_peripheral: Expr::integer(4),
            peripheral_to_central: Expr::integer(0),
            gain: Expr::integer(2),
        });
        assert_eq!(field(&transfer.entry(0, 0).unwrap()), expected);
        assert!(has_resolvent_hole(&transfer, -peripheral_loss));
        assert!(!has_resolvent_hole(&transfer, -4));
    }
}

#[test]
fn lossless_exchange_retains_the_zero_mode_and_zero_gain_hides_it() {
    let model = TwoCompartment {
        central_loss: Expr::integer(0),
        peripheral_loss: Expr::integer(0),
        central_to_peripheral: Expr::integer(2),
        peripheral_to_central: Expr::integer(3),
        gain: Expr::integer(1),
    };
    let s = field(&Expr::symbol("s"));
    let transfer = central_transfer(model.clone());
    let expected = s
        .add(&field(&Expr::integer(3)))
        .unwrap()
        .div(&s.mul(&s.add(&field(&Expr::integer(5))).unwrap()).unwrap())
        .unwrap();
    assert_eq!(field(&transfer.entry(0, 0).unwrap()), expected);
    assert!(has_resolvent_hole(&transfer, 0));

    let hidden = central_transfer(TwoCompartment {
        gain: Expr::integer(0),
        ..model
    });
    assert!(hidden.entry(0, 0).unwrap().is_zero());
    assert!(has_resolvent_hole(&hidden, 0));
    assert!(has_resolvent_hole(&hidden, -5));
}

#[test]
fn symbolic_gain_preserves_source_guard_after_cancellation() {
    let parameter = Expr::symbol("g");
    let gain = Expr::mul([parameter.clone(), Expr::pow(parameter.clone(), -1).unwrap()]);
    let transfer = one_compartment(Expr::integer(3), gain)
        .unwrap()
        .transfer_matrix(&Symbol::new("s"))
        .unwrap();
    let expected = field(&Expr::symbol("s"))
        .add(&field(&Expr::integer(3)))
        .unwrap();
    assert_eq!(
        field(&transfer.entry(0, 0).unwrap()),
        expected.reciprocal().unwrap()
    );
    assert!(
        transfer
            .domain_conditions()
            .contains(&DomainCondition::NonZero(parameter))
    );
}

#[test]
fn one_compartment_impulse_area_and_mode_half_life_are_exact() {
    let input_response = one_compartment(exact(3, 2), Expr::integer(4))
        .unwrap()
        .transfer_matrix(&Symbol::new("s"))
        .unwrap();
    let result = metrics(field(&input_response.entry(0, 0).unwrap()));
    // The response is 4 exp(-3 t/2).
    assert_eq!(result.auc(), &ratio(8, 3));
    assert_eq!(result.terminal_half_life(), Some(log2_times(exact(2, 3))));
}

#[test]
fn two_compartment_metrics_match_distinct_exponential_modes() {
    let transfer = central_transfer(TwoCompartment {
        central_loss: Expr::integer(2),
        peripheral_loss: Expr::integer(2),
        central_to_peripheral: Expr::integer(2),
        peripheral_to_central: Expr::integer(2),
        gain: Expr::integer(3),
    });
    let result = metrics(field(&transfer.entry(0, 0).unwrap()));
    // The response is 3/2 (exp(-2t) + exp(-6t)).
    assert_eq!(result.auc(), &ratio(1, 1));
    assert_eq!(result.terminal_half_life(), Some(log2_times(exact(1, 2))));
}

#[test]
fn terminal_half_life_keeps_an_irrational_decay_rate_exact() {
    let transfer = central_transfer(TwoCompartment {
        central_loss: Expr::integer(3),
        peripheral_loss: Expr::integer(1),
        central_to_peripheral: Expr::integer(1),
        peripheral_to_central: Expr::integer(1),
        gain: Expr::integer(2),
    });
    let result = metrics(field(&transfer.entry(0, 0).unwrap()));
    // The characteristic equation is (s + 3)^2 = 2.
    let sqrt_two = Expr::pow_rational(Expr::integer(2), ratio(1, 2)).unwrap();
    let reciprocal_rate = Expr::mul([exact(1, 7), Expr::add([Expr::integer(3), sqrt_two])]);
    assert_eq!(result.auc(), &ratio(4, 7));
    assert_eq!(
        result.terminal_half_life(),
        Some(log2_times(reciprocal_rate))
    );
}

#[test]
fn repeated_effect_pole_keeps_its_exponential_decay_rate() {
    let transfer = one_compartment_with_effect(Expr::integer(3), exact(2, 3), Expr::integer(3))
        .unwrap()
        .transfer_matrix(&Symbol::new("s"))
        .unwrap();
    let result = metrics(field(&transfer.entry(1, 0).unwrap()));
    // The effect response is 2 t exp(-3t), not a pure exponential.
    assert_eq!(result.auc(), &ratio(2, 9));
    assert_eq!(result.terminal_half_life(), Some(log2_times(exact(1, 3))));
}

#[test]
fn complex_mode_half_life_describes_the_envelope() {
    let s = field(&Expr::symbol("s"));
    let shifted = s.add(&RationalFunction::one()).unwrap();
    let transfer = shifted
        .pow(2)
        .unwrap()
        .add(&RationalFunction::from_rational(ratio(4, 1)))
        .unwrap()
        .reciprocal()
        .unwrap();
    let result = metrics(transfer);
    // The response has envelope exp(-t)/2 and angular frequency 2.
    assert_eq!(result.auc(), &ratio(1, 5));
    assert_eq!(result.terminal_half_life(), Some(ln(Expr::integer(2))));
}

#[test]
fn canceled_zero_mode_does_not_make_the_visible_impulse_area_diverge() {
    let transfer = central_transfer(TwoCompartment {
        central_loss: Expr::integer(3),
        peripheral_loss: Expr::integer(0),
        central_to_peripheral: Expr::integer(4),
        peripheral_to_central: Expr::integer(0),
        gain: Expr::integer(2),
    });
    assert!(has_resolvent_hole(&transfer, 0));
    let result = metrics(field(&transfer.entry(0, 0).unwrap()));
    assert_eq!(result.auc(), &ratio(2, 7));
    assert_eq!(result.terminal_half_life(), Some(log2_times(exact(1, 7))));
}

#[test]
fn impulse_metrics_distinguish_zero_output_from_nonintegrable_modes() {
    let zero = metrics(RationalFunction::zero());
    assert!(zero.auc().is_zero());
    assert!(zero.terminal_half_life().is_none());

    let variable = Symbol::new("s");
    let s = field(&Expr::symbol("s"));
    let minus_one = RationalFunction::from_rational(ratio(-1, 1));
    for transfer in [
        s.reciprocal().unwrap(),
        s.add(&minus_one).unwrap().reciprocal().unwrap(),
    ] {
        assert!(matches!(
            CentralImpulseMetrics::from_transfer(&transfer, &variable),
            Err(ImpulseMetricsError::NonDecayingMode),
        ));
    }
    assert!(matches!(
        CentralImpulseMetrics::from_transfer(&RationalFunction::one(), &variable),
        Err(ImpulseMetricsError::UnsupportedTransfer),
    ));
    let parameterized = s
        .add(&field(&Expr::symbol("rate")))
        .unwrap()
        .reciprocal()
        .unwrap();
    assert!(matches!(
        CentralImpulseMetrics::from_transfer(&parameterized, &variable),
        Err(ImpulseMetricsError::NonSpecializedTransfer),
    ));
}

fn metrics(transfer: RationalFunction) -> CentralImpulseMetrics {
    CentralImpulseMetrics::from_transfer(&transfer, &Symbol::new("s")).unwrap()
}

fn log2_times(scale: Expr) -> Expr {
    Expr::mul([scale, ln(Expr::integer(2))])
}

fn observed_fiber() -> PositiveTwoCompartmentFiber {
    PositiveTwoCompartmentFiber::from_monic_coefficients(
        [
            BigRational::new_raw((-14).into(), (-6).into()),
            ratio(35, 3),
        ],
        [ratio(11, 1), ratio(24, 1)],
    )
    .unwrap()
}

fn observed_transfer() -> RationalFunction {
    let s = field(&Expr::symbol("s"));
    let numerator = field(&exact(7, 3))
        .mul(&s)
        .unwrap()
        .add(&field(&exact(35, 3)))
        .unwrap();
    let denominator = s
        .mul(&s.add(&field(&Expr::integer(11))).unwrap())
        .unwrap()
        .add(&field(&Expr::integer(24)))
        .unwrap();
    numerator.div(&denominator).unwrap()
}

fn central_transfer(model: TwoCompartment) -> SymbolicExprMatrix {
    model
        .realization()
        .unwrap()
        .transfer_matrix(&Symbol::new("s"))
        .unwrap()
}

fn has_resolvent_hole(transfer: &SymbolicExprMatrix, s: i64) -> bool {
    let point = HashMap::from([(Symbol::new("s"), ratio(s, 1))]);
    transfer.domain_conditions().iter().any(|condition| {
        let DomainCondition::NonZero(operand) = condition else {
            panic!("a constant-coefficient model has no opaque guards");
        };
        field(operand).evaluate(&point).unwrap().is_zero()
    })
}

fn field(expression: &Expr) -> RationalFunction {
    RationalFunction::from_expr_algebraic(expression).unwrap()
}

fn exact(numerator: i64, denominator: i64) -> Expr {
    Expr::rational(numerator, denominator).unwrap()
}

fn ratio(numerator: i64, denominator: i64) -> BigRational {
    BigRational::new(numerator.into(), denominator.into())
}
