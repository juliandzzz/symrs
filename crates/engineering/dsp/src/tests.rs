use std::collections::HashMap;

use num_rational::BigRational;
use symrs_algebra::RationalFunction;
use symrs_core::{DomainCondition, ExactConstant, Expr, FunctionSymbol, Symbol, substitute};

use super::filter::{DigitalFilter, DigitalFilterError};
use super::{
    CausalRational, CausalSequence, RationalZError, RegionOfConvergence, ZTransformError,
    inverse_z_transform, z_transform,
};

fn int(value: i64) -> Expr {
    Expr::integer(value)
}

fn q(n: i64, d: i64) -> BigRational {
    BigRational::new(n.into(), d.into())
}

fn rational(n: i64, d: i64) -> Expr {
    Expr::from_normalized_rational(q(n, d))
}

fn pow(base: Expr, exponent: i32) -> Expr {
    Expr::pow(base, exponent).unwrap()
}

fn pi() -> Expr {
    Expr::exact_constant(ExactConstant::Pi)
}

fn exact(expr: &Expr) -> RationalFunction {
    RationalFunction::from_expr_algebraic(expr).unwrap()
}

#[test]
fn z_transform_causal_primitives_and_polynomial_geometric() {
    let z = Symbol::new("z");
    let ze = Expr::symbol(z.name());
    let delta0 = CausalSequence::Delta(0).z_transform(z.clone()).unwrap();
    assert_eq!(delta0.expression(), &int(1));
    assert_eq!(delta0.roc(), &RegionOfConvergence::EntirePlane);
    let delta3 = z_transform(z.clone(), CausalSequence::Delta(3)).unwrap();
    assert_eq!(delta3.expression(), &pow(ze.clone(), -3));
    assert_eq!(delta3.roc(), &RegionOfConvergence::Exterior(int(0)));
    let step = z_transform(z.clone(), CausalSequence::Step).unwrap();
    let ramp = z_transform(z.clone(), CausalSequence::Ramp).unwrap();
    let difference = Expr::add([ze.clone(), int(-1)]);
    assert_eq!(
        exact(step.expression()),
        exact(&Expr::mul([ze.clone(), pow(difference.clone(), -1)]))
    );
    assert_eq!(
        exact(ramp.expression()),
        exact(&Expr::mul([ze.clone(), pow(difference, -2)]))
    );
    let sequence = CausalSequence::PowerGeometric {
        power: 3,
        ratio: rational(-1, 2),
    };
    let power = sequence.z_transform(z.clone()).unwrap();
    assert_eq!(power, z_transform(z.clone(), sequence).unwrap());
    let causal = CausalRational::new(&exact(power.expression()), &z).unwrap();
    let expected: Vec<_> = (0_i64..7)
        .map(|k| q(k.pow(3) * (-1_i64).pow(k as u32), 2_i64.pow(k as u32)))
        .collect();
    assert_eq!(causal.impulse_series(7).unwrap(), expected);
    assert_eq!(power.roc(), &RegionOfConvergence::Exterior(rational(1, 2)));
    assert_eq!(
        z_transform(z.clone(), CausalSequence::Geometric(int(0)))
            .unwrap()
            .expression(),
        &int(1)
    );
    assert_eq!(
        z_transform(
            z.clone(),
            CausalSequence::PowerGeometric {
                power: 2,
                ratio: int(0)
            }
        )
        .unwrap()
        .expression(),
        &int(0)
    );
    assert!(matches!(
        z_transform(
            z.clone(),
            CausalSequence::PowerGeometric {
                power: 65,
                ratio: int(1)
            }
        ),
        Err(ZTransformError::PowerLimit(65))
    ));
    assert!(matches!(
        z_transform(z, CausalSequence::Geometric(ze)),
        Err(ZTransformError::VariableDependentParameter)
    ));
}

#[test]
fn z_transform_linearity_shifts_and_exponential_scaling() {
    let z = Symbol::new("z");
    let geometric = z_transform(z.clone(), CausalSequence::Geometric(rational(1, 2))).unwrap();
    let shifted = geometric.delay(2).unwrap();
    let restored = shifted.advance(&[int(0), int(0)]).unwrap();
    assert_eq!(exact(restored.expression()), exact(geometric.expression()));
    let advanced = geometric.advance(&[int(1)]).unwrap();
    assert_eq!(
        exact(advanced.expression()),
        exact(geometric.scale(rational(1, 2)).unwrap().expression())
    );
    let scaled = geometric.exponential_scale(int(-3), int(1)).unwrap();
    let expected = z_transform(z.clone(), CausalSequence::Geometric(rational(-3, 2))).unwrap();
    assert_eq!(exact(scaled.expression()), exact(expected.expression()));
    assert_eq!(scaled.roc(), &RegionOfConvergence::Exterior(rational(3, 2)));
    assert_eq!(
        geometric
            .exponential_scale(int(0), int(1))
            .unwrap()
            .expression(),
        &int(1)
    );
    let sum = geometric.add(&scaled).unwrap();
    assert_eq!(sum.roc(), &RegionOfConvergence::Exterior(rational(3, 2)));
    assert_eq!(
        exact(sum.expression()),
        exact(geometric.expression())
            .add(&exact(scaled.expression()))
            .unwrap()
    );
    assert!(matches!(
        geometric.add(&z_transform(Symbol::new("w"), CausalSequence::Step).unwrap()),
        Err(ZTransformError::VariableMismatch)
    ));
}

#[test]
fn z_transform_damped_sinusoids_have_expected_impulse_and_roc() {
    let z = Symbol::new("z");
    let theta = Expr::symbol("theta");
    let sine = z_transform(
        z.clone(),
        CausalSequence::DampedSine {
            ratio: rational(1, 2),
            omega: theta.clone(),
        },
    )
    .unwrap();
    let cosine = z_transform(
        z.clone(),
        CausalSequence::DampedCosine {
            ratio: rational(1, 2),
            omega: theta,
        },
    )
    .unwrap();
    assert_eq!(sine.roc(), &RegionOfConvergence::Exterior(rational(1, 2)));
    assert_eq!(cosine.roc(), sine.roc());
    assert_eq!(
        z_transform(
            z.clone(),
            CausalSequence::DampedSine {
                ratio: int(2),
                omega: int(0)
            }
        )
        .unwrap()
        .expression(),
        &int(0)
    );
    let dc = z_transform(
        z.clone(),
        CausalSequence::DampedCosine {
            ratio: rational(1, 2),
            omega: int(0),
        },
    )
    .unwrap();
    assert_eq!(
        exact(dc.expression()),
        exact(
            z_transform(z, CausalSequence::Geometric(rational(1, 2)))
                .unwrap()
                .expression()
        )
    );
}

#[test]
fn z_transform_roundtrips_repeated_and_zero_poles_exactly() {
    let z = Symbol::new("z");
    let ze = Expr::symbol(z.name());
    let root = rational(1, 2);
    let pole = Expr::add([ze.clone(), rational(-1, 2)]);
    let expr = Expr::add([
        int(4),
        Expr::mul([int(3), pow(pole.clone(), -2)]),
        Expr::mul([int(2), pow(pole, -1)]),
        pow(ze.clone(), -1),
    ]);
    let transfer = exact(&expr);
    let causal = CausalRational::new(&transfer, &z).unwrap();
    let inverse = inverse_z_transform(&transfer, &z).unwrap();
    assert_eq!(exact(&inverse.partial_fractions(&z)), transfer);
    assert_eq!(inverse.roc(), RegionOfConvergence::Exterior(root.clone()));
    assert!(
        causal
            .poles()
            .unwrap()
            .iter()
            .any(|pole| pole.location() == &root && pole.multiplicity() == 2)
    );
    let expected = vec![q(4, 1), q(3, 1), q(4, 1), q(7, 2), q(5, 2)];
    assert_eq!(causal.impulse_series(expected.len()).unwrap(), expected);
    for (n, q) in expected.iter().enumerate() {
        assert_eq!(inverse.sample(n).unwrap().as_rational(), Some(q));
    }
    assert!(matches!(
        CausalRational::new(&exact(&ze), &z),
        Err(RationalZError::NonCausal)
    ));
    assert!(matches!(
        causal.impulse_series(4097),
        Err(RationalZError::SampleLimit(4097))
    ));
}

#[test]
fn z_transform_exact_complex_poles_for_irreducible_rational_denominator() {
    let z = Symbol::new("z");
    let expr = pow(
        Expr::add([pow(Expr::symbol(z.name()), 2), rational(1, 4)]),
        -2,
    );
    let causal = CausalRational::new(&exact(&expr), &z).unwrap();
    let poles = causal.poles().unwrap();
    assert_eq!(poles.len(), 2);
    assert_eq!(poles[0].multiplicity(), 2);
    assert_eq!(poles[1].multiplicity(), 2);
    assert_ne!(poles[0].location(), poles[1].location());
    let inverse = inverse_z_transform(&exact(&expr), &z).unwrap();
    assert_eq!(inverse.sample(0).unwrap(), int(0));
    assert_eq!(
        causal.impulse_series(7).unwrap(),
        vec![
            q(0, 1),
            q(0, 1),
            q(0, 1),
            q(0, 1),
            q(1, 1),
            q(0, 1),
            q(-1, 2)
        ]
    );
}

#[test]
fn z_transform_second_order_iir_impulse_jury_and_frequency_response() {
    let z = Symbol::new("z");
    let stable = DigitalFilter::from_coefficients(
        z.clone(),
        &[int(1)],
        &[int(1), rational(-3, 4), rational(1, 8)],
    )
    .unwrap();
    assert!(stable.is_strictly_stable().unwrap());
    assert_eq!(
        stable.impulse_series(5).unwrap(),
        vec![q(1, 1), q(3, 4), q(7, 16), q(15, 64), q(31, 256)]
    );
    assert_eq!(
        stable.frequency_response(&int(0)).unwrap().as_rational(),
        Some(&q(8, 3))
    );
    assert_eq!(stable.poles().unwrap().len(), 2);
    let origin = stable.zeros().unwrap();
    assert_eq!(origin.len(), 1);
    assert_eq!(origin[0].location(), &int(0));
    assert_eq!(origin[0].multiplicity(), 2);
    let unstable =
        DigitalFilter::from_coefficients(z.clone(), &[int(1)], &[int(1), int(-2), rational(1, 2)])
            .unwrap();
    assert!(!unstable.is_strictly_stable().unwrap());
    let marginal =
        DigitalFilter::from_coefficients(z.clone(), &[int(1)], &[int(1), int(0), int(1)]).unwrap();
    assert!(!marginal.is_strictly_stable().unwrap());
    let canceled =
        DigitalFilter::from_coefficients(z, &[int(1), int(-2)], &[int(1), int(-2)]).unwrap();
    assert!(!canceled.is_strictly_stable().unwrap());
    assert_eq!(canceled.transfer().unwrap(), RationalFunction::one());
}

#[test]
fn z_transform_symbolic_filter_has_exact_jury_conditions_and_recurrence() {
    let z = Symbol::new("z");
    let a = Expr::symbol("a");
    let b = Expr::symbol("b");
    let filter =
        DigitalFilter::from_coefficients(z.clone(), std::slice::from_ref(&b), &[int(1), a.clone()])
            .unwrap();
    let expected = Expr::add([int(1), Expr::mul([int(-1), pow(a.clone(), 2)])]);
    assert_eq!(filter.jury_margins().unwrap(), vec![expected]);
    assert!(matches!(
        filter.is_strictly_stable(),
        Err(DigitalFilterError::SymbolicJuryDecision)
    ));
    assert!(matches!(
        filter.poles(),
        Err(DigitalFilterError::RationalZ(
            RationalZError::NonRationalCoefficient
        ))
    ));
    let n = Expr::symbol("n");
    let expected = Expr::add([
        Expr::mul([b.clone(), Expr::apply("x", [n.clone()])]),
        Expr::mul([
            int(-1),
            a,
            Expr::apply("y", [Expr::add([n.clone(), int(-1)])]),
        ]),
    ]);
    assert_eq!(
        filter
            .recurrence(&n, &FunctionSymbol::new("x"), &FunctionSymbol::new("y"))
            .unwrap(),
        expected
    );
    let with_leading =
        DigitalFilter::from_coefficients(z, &[int(1)], &[b.clone(), int(1)]).unwrap();
    assert!(
        with_leading
            .coefficient_domain()
            .contains(&DomainCondition::NonZero(b))
    );
}

#[test]
fn z_transform_tustin_roundtrip_preserves_symbolic_rational_transfer() {
    let s = Symbol::new("s");
    let z = Symbol::new("z");
    let a = Symbol::new("a");
    let analog = exact(&pow(
        Expr::add([Expr::symbol(s.name()), Expr::symbol(a.name())]),
        -1,
    ));
    let filter = DigitalFilter::from_analog(&analog, &s, z.clone(), &q(1, 1)).unwrap();
    assert_eq!(filter.to_analog(s.clone(), &q(1, 1)).unwrap(), analog);
    let discrete = filter.transfer().unwrap();
    let values = HashMap::from([(z.clone(), q(1, 1)), (a, q(3, 1))]);
    assert_eq!(discrete.evaluate(&values).unwrap(), q(1, 3));
    assert!(matches!(
        DigitalFilter::from_analog(&analog, &s, z, &q(0, 1)),
        Err(DigitalFilterError::InvalidSamplePeriod)
    ));
}

#[test]
fn z_transform_exact_quarter_turn_and_resonant_frequency() {
    let z = Symbol::new("z");
    let angle = Expr::mul([rational(-1, 2), pi()]);
    let sine = z_transform(
        z.clone(),
        CausalSequence::DampedSine {
            ratio: rational(1, 2),
            omega: angle.clone(),
        },
    )
    .unwrap();
    let causal = CausalRational::new(&exact(sine.expression()), &z).unwrap();
    assert_eq!(
        causal.impulse_series(6).unwrap(),
        vec![q(0, 1), q(-1, 2), q(0, 1), q(1, 8), q(0, 1), q(-1, 32)]
    );
    assert_eq!(
        z_transform(
            z.clone(),
            CausalSequence::DampedSine {
                ratio: rational(1, 2),
                omega: pi()
            }
        )
        .unwrap()
        .roc(),
        &RegionOfConvergence::EntirePlane
    );
    let resonant =
        DigitalFilter::from_coefficients(z, &[int(1)], &[int(1), int(0), int(1)]).unwrap();
    assert!(matches!(
        resonant.frequency_response(&angle),
        Err(DigitalFilterError::Expression(_))
    ));
}

#[test]
fn z_transform_symbolic_second_order_jury_matches_rational_specialization() {
    let z = Symbol::new("z");
    let a = Expr::symbol("a");
    let b = Expr::symbol("b");
    let symbolic =
        DigitalFilter::from_coefficients(z.clone(), &[int(1)], &[int(1), a.clone(), b.clone()])
            .unwrap();
    let margins = symbolic.jury_margins().unwrap();
    assert_eq!(margins.len(), 2);
    for (a_value, b_value, stable) in [
        (rational(-3, 4), rational(1, 8), true),
        (int(-2), rational(1, 2), false),
        (int(0), int(1), false),
    ] {
        let signs_agree = margins.iter().all(|margin| {
            let margin = substitute(
                margin,
                &HashMap::from([(a.clone(), a_value.clone()), (b.clone(), b_value.clone())]),
            )
            .unwrap();
            margin.as_rational().unwrap() > &q(0, 1)
        });
        assert_eq!(signs_agree, stable);
        let rational_filter =
            DigitalFilter::from_coefficients(z.clone(), &[int(1)], &[int(1), a_value, b_value])
                .unwrap();
        assert_eq!(rational_filter.is_strictly_stable().unwrap(), stable);
    }
}

#[test]
fn z_transform_rejects_invalid_feedback_and_coefficient_aliases() {
    let z = Symbol::new("z");
    assert!(matches!(
        DigitalFilter::from_coefficients(z.clone(), &[int(1)], &[int(0), int(1)]),
        Err(DigitalFilterError::MissingLeadingFeedback)
    ));
    assert!(matches!(
        DigitalFilter::from_coefficients(z.clone(), &[Expr::symbol(z.name())], &[int(1)]),
        Err(DigitalFilterError::VariableDependentCoefficient(_))
    ));
    let coefficient = pow(Expr::symbol("a"), -1);
    let guarded_zero = Expr::add([coefficient.clone(), Expr::mul([int(-1), coefficient])]);
    let guarded_delta = z_transform(z, CausalSequence::Geometric(guarded_zero)).unwrap();
    assert_eq!(guarded_delta.expression().as_rational(), Some(&q(1, 1)));
    assert_eq!(
        guarded_delta.expression().domain_conditions(),
        &[DomainCondition::NonZero(Expr::symbol("a"))]
    );
}
