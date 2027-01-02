use super::{ModularForm::*, QSeries, QSeriesError, Sl2zGenerator::*, Sl2zTransformation};
use num_rational::BigRational;

#[test]
fn construction_and_truncation_distinguish_zeros_from_unknown_coefficients() {
    let series = exact(6, [(-3, 5), (1, 2), (-3, -5), (3, 0), (1, 4)]);
    assert_eq!(series.valuation(), Some(1));
    assert_eq!(series.terms().collect::<Vec<_>>(), vec![(1, &integer(6))]);
    assert_eq!(series.coefficient(-3), Some(integer(0)));
    assert_eq!(series.coefficient(5), Some(integer(0)));
    assert_eq!(series.coefficient(6), None);
    assert_eq!(series.truncate(1), Ok(QSeries::zero(1)));
    assert_eq!(
        series.truncate(7),
        Err(QSeriesError::InsufficientPrecision {
            available: 6,
            requested: 7
        }),
    );
    assert_eq!(
        QSeries::from_terms(6, [(6, integer(1))]),
        Err(QSeriesError::TermOutsidePrecision {
            index: 6,
            cutoff: 6
        }),
    );
}

#[test]
fn addition_and_subtraction_never_assume_the_shorter_tail_is_zero() {
    let a = exact(10, [(-2, 1), (3, 7), (9, 8)]);
    let b = exact(7, [(-2, -1), (3, 3)]);
    assert_eq!(a.add(&b), exact(7, [(3, 10)]));
    assert_eq!(a.subtract(&b), exact(7, [(-2, 2), (3, 4)]));
    assert_eq!(a.scale(&integer(0)), QSeries::zero(10));
}

#[test]
fn products_lose_precision_at_poles_and_gain_it_at_zeros() -> Result<(), QSeriesError> {
    let a = exact(10, [(-2, 1), (1, 3), (6, 1)]);
    let b = exact(12, [(4, 2), (7, -6)]);
    assert_eq!(a.multiply(&b)?, exact(10, [(2, 2), (8, -18)]));
    assert_eq!(a.multiply(&QSeries::zero(4))?, QSeries::zero(2));
    assert_eq!(QSeries::zero(4).multiply(&b)?, QSeries::zero(8));
    assert_eq!(
        QSeries::zero(4).multiply(&QSeries::zero(5))?,
        QSeries::zero(9)
    );
    assert_eq!(a.pow(3)?, a.multiply(&a)?.multiply(&a)?);
    assert_eq!(QSeries::zero(-4).pow(0)?, exact(1, [(0, 1)]));
    Ok(())
}

#[test]
fn sparse_product_discards_out_of_range_terms_above_the_cutoff() -> Result<(), QSeriesError> {
    let a = exact(i64::MAX, [(0, 2), (i64::MAX - 1, 3)]);
    let b = exact(10, [(2, 4)]);
    assert_eq!(a.multiply(&b)?, exact(10, [(2, 8)]));
    let token = symrs_core::CancellationToken::new();
    token.cancel();
    assert!(matches!(
        symrs_core::with_cancellation(&token, || a.multiply(&b)),
        Err(QSeriesError::Laurent(
            symrs_algebra::polynomial::LaurentError::Cancelled(_)
        ))
    ));
    Ok(())
}

#[test]
fn division_uses_both_precisions_and_recovers_the_known_dividend() -> Result<(), QSeriesError> {
    let numerator = exact(6, [(-7, 3), (0, 5)]);
    let denominator = exact(14, [(4, 2), (7, 1)]);
    let quotient = numerator.divide(&denominator)?;
    let expected = QSeries::from_terms(
        -1,
        [
            (-11, 3, 2),
            (-8, -3, 4),
            (-5, 3, 8),
            (-4, 5, 2),
            (-2, -3, 16),
        ]
        .map(|(index, n, d)| (index, rational(n, d))),
    )?;
    assert_eq!(quotient, expected);
    assert_eq!(quotient.multiply(&denominator)?, numerator.truncate(3)?);
    assert_eq!(numerator.divide(&exact(20, [(4, 2), (7, 1)]))?.cutoff(), 2);
    assert_eq!(QSeries::zero(6).divide(&denominator)?, QSeries::zero(2));
    assert_eq!(
        denominator.multiply(&denominator.reciprocal()?)?,
        exact(10, [(0, 1)])
    );
    assert_eq!(
        numerator.divide(&QSeries::zero(14)),
        Err(QSeriesError::UnknownDivisorValuation)
    );
    Ok(())
}

#[test]
fn sparse_division_cancels_the_divisor_without_expanding_an_unbounded_tail()
-> Result<(), QSeriesError> {
    let cutoff = 1_000_000_000;
    let numerator = exact(cutoff, [(-3, 6), (-2, -6)]);
    let denominator = exact(cutoff, [(0, 2), (1, -2)]);
    assert_eq!(
        numerator.divide(&denominator)?,
        exact(cutoff - 3, [(-3, 3)])
    );
    Ok(())
}

#[test]
fn cancelled_fourier_division_is_not_an_unknown_valuation() {
    let unit = exact(12, [(0, 1), (2, -1)]);
    let token = symrs_core::CancellationToken::new();
    token.cancel();
    assert!(matches!(
        symrs_core::with_cancellation(&token, || unit.divide(&unit)),
        Err(QSeriesError::Laurent(
            symrs_algebra::polynomial::LaurentError::Cancelled(_)
        ))
    ));
}

#[test]
fn checked_index_arithmetic_does_not_wrap_or_reject_nonlimiting_bounds() -> Result<(), QSeriesError>
{
    let near_min = exact(i64::MIN + 1, [(i64::MIN, 1)]);
    let below_min = i128::from(i64::MIN) - 1;
    assert_eq!(
        near_min.shift(-1),
        Err(QSeriesError::ExponentOverflow(below_min))
    );
    assert_eq!(
        near_min.multiply(&exact(1, [(-1, 1)])),
        Err(QSeriesError::ExponentOverflow(below_min))
    );
    assert_eq!(near_min.divide(&near_min)?, exact(1, [(0, 1)]));
    assert_eq!(
        exact(i64::MAX, [(0, 5)]).multiply(&exact(6, [(1, 2)]))?,
        exact(6, [(1, 10)])
    );
    Ok(())
}

#[test]
fn dq_uses_fractional_and_negative_exponents_and_obeys_leibniz() -> Result<(), QSeriesError> {
    let a = exact(13, [(-3, 2), (0, 3), (1, 4)]);
    let b = exact(11, [(1, 6), (6, 2)]);
    let derivative = QSeries::from_terms(13, [(-3, rational(-1, 4)), (1, rational(1, 6))])?;
    assert_eq!(a.dq(), derivative);
    assert_eq!(
        a.multiply(&b)?.dq(),
        a.dq().multiply(&b)?.add(&a.multiply(&b.dq())?)
    );
    assert_eq!(QSeries::zero(0).dq(), QSeries::zero(1));
    Ok(())
}

#[test]
fn eisenstein_divisor_sums_have_the_normalized_fourier_coefficients() -> Result<(), QSeriesError> {
    for (form, coefficients) in [
        (E2, [1, -24, -72, -96]),
        (E4, [1, 240, 2160, 6720]),
        (E6, [1, -504, -16632, -122976]),
        (E8, [1, 480, 61920, 1050240]),
        (E10, [1, -264, -135432, -5196576]),
    ] {
        let terms = [0, 24, 48, 72].into_iter().zip(coefficients);
        assert_eq!(form.q_series(73)?, exact(73, terms), "{form:?}");
        assert_eq!(form.q_series(0)?, QSeries::zero(0));
    }
    Ok(())
}

#[test]
fn eta_delta_j_and_theta_have_their_standard_fourier_normalizations() -> Result<(), QSeriesError> {
    assert_eq!(
        Eta.q_series(170)?,
        exact(170, [(1, 1), (25, -1), (49, -1), (121, 1), (169, 1)])
    );
    assert_eq!(
        Delta.q_series(145)?,
        exact(
            145,
            [
                (24, 1),
                (48, -24),
                (72, 252),
                (96, -1472),
                (120, 4830),
                (144, -6048)
            ]
        )
    );
    assert_eq!(
        J.q_series(73)?,
        exact(
            73,
            [
                (-24, 1),
                (0, 744),
                (24, 196884),
                (48, 21493760),
                (72, 864299970)
            ]
        )
    );
    assert_eq!(
        Theta2.q_series(148)?,
        exact(148, [(3, 2), (27, 2), (75, 2), (147, 2)])
    );
    assert_eq!(
        Theta3.q_series(109)?,
        exact(109, [(0, 1), (12, 2), (48, 2), (108, 2)])
    );
    assert_eq!(
        Theta4.q_series(109)?,
        exact(109, [(0, 1), (12, -2), (48, 2), (108, -2)])
    );
    Ok(())
}

#[test]
fn direct_expansions_commute_with_truncation_at_laurent_and_fractional_boundaries()
-> Result<(), QSeriesError> {
    for form in [E2, E4, E6, E8, E10, Eta, Delta, J, Theta2, Theta3, Theta4] {
        let deep = form.q_series(171)?;
        for cutoff in [-25, -24, -23, 0, 1, 2, 3, 4, 24, 25, 26, 48, 169, 170] {
            assert_eq!(
                form.q_series(cutoff)?,
                deep.truncate(cutoff)?,
                "{form:?} at {cutoff}"
            );
        }
    }
    Ok(())
}

#[test]
fn independently_generated_eisenstein_and_cusp_forms_obey_ring_relations()
-> Result<(), QSeriesError> {
    let cutoff = 289;
    let e4 = E4.q_series(cutoff)?;
    let e6 = E6.q_series(cutoff)?;
    let delta = Delta.q_series(cutoff)?;
    assert_eq!(e4.pow(2)?, E8.q_series(cutoff)?);
    assert_eq!(e4.multiply(&e6)?, E10.q_series(cutoff)?);
    assert_eq!(
        e4.pow(3)?.subtract(&e6.pow(2)?),
        delta.scale(&integer(1728))
    );
    assert_eq!(
        J.q_series(cutoff - 24)?
            .multiply(&Delta.q_series(cutoff + 24)?)?,
        e4.pow(3)?
    );
    Ok(())
}

#[test]
fn eta_and_theta_satisfy_jacobis_quartic_and_product_identities() -> Result<(), QSeriesError> {
    let cutoff = 297;
    let theta2 = Theta2.q_series(cutoff)?;
    let theta3 = Theta3.q_series(cutoff)?;
    let theta4 = Theta4.q_series(cutoff)?;
    assert_eq!(theta3.pow(4)?, theta2.pow(4)?.add(&theta4.pow(4)?));
    assert_eq!(
        theta2.multiply(&theta3)?.multiply(&theta4)?,
        Eta.q_series(cutoff - 2)?.pow(3)?.scale(&integer(2)),
    );
    Ok(())
}

#[test]
fn eisenstein_series_satisfy_ramanujans_three_differential_identities() -> Result<(), QSeriesError>
{
    let e2 = E2.q_series(301)?;
    let e4 = E4.q_series(301)?;
    let e6 = E6.q_series(301)?;
    assert_eq!(e2.dq(), e2.pow(2)?.subtract(&e4).scale(&rational(1, 12)));
    assert_eq!(
        e4.dq(),
        e2.multiply(&e4)?.subtract(&e6).scale(&rational(1, 3))
    );
    assert_eq!(
        e6.dq(),
        e2.multiply(&e6)?
            .subtract(&e4.pow(2)?)
            .scale(&rational(1, 2))
    );
    Ok(())
}

#[test]
fn translation_metadata_matches_every_nonzero_fourier_phase() -> Result<(), QSeriesError> {
    for form in [E2, E4, E6, E8, E10, Eta, Delta, J, Theta2, Theta3, Theta4] {
        let law = form.transformation(T);
        assert_eq!((law.twice_tau_power, law.anomaly_tau_coefficient), (0, 0));
        let source = form.q_series(241)?;
        let target = law.target.q_series(241)?;
        assert_eq!(source.terms().count(), target.terms().count());
        for (index, coefficient) in source.terms() {
            let sign = match (index - i64::from(law.zeta24_power)).rem_euclid(24) {
                0 => 1,
                12 => -1,
                phase => panic!("unexpected phase {phase} of {form:?} at index {index}"),
            };
            assert_eq!(target.coefficient(index), Some(coefficient * integer(sign)));
        }
    }
    Ok(())
}

#[test]
fn inversion_records_the_e2_anomaly_and_half_weight_multipliers() {
    assert_eq!(
        E2.transformation(S),
        Sl2zTransformation {
            target: E2,
            zeta24_power: 0,
            twice_tau_power: 4,
            anomaly_tau_coefficient: 12
        },
    );
    for (form, twice_tau_power) in [(E4, 8), (E6, 12), (E8, 16), (E10, 20), (Delta, 24), (J, 0)] {
        assert_eq!(
            form.transformation(S),
            Sl2zTransformation {
                target: form,
                zeta24_power: 0,
                twice_tau_power,
                anomaly_tau_coefficient: 0,
            },
        );
    }
    for (form, target) in [
        (Eta, Eta),
        (Theta2, Theta4),
        (Theta3, Theta3),
        (Theta4, Theta2),
    ] {
        let law = form.transformation(S);
        assert_eq!(law.target, target);
        assert_eq!(
            (
                law.twice_tau_power,
                law.zeta24_power,
                law.anomaly_tau_coefficient
            ),
            (1, -3, 0)
        );

        for (word, tau_root_phase) in [
            ([S, S].as_slice(), 3_i16),
            ([S, T, S, T, S, T].as_slice(), 2),
        ] {
            // Use the respective fixed points i and exp(2πi/3); the inversion
            // argument at each S is i or exp(πi/3), respectively.
            let (target, total_phase) =
                word.iter().fold((form, 0), |(source, phase), &generator| {
                    let law = source.transformation(generator);
                    (
                        law.target,
                        phase
                            + i16::from(law.zeta24_power)
                            + tau_root_phase * i16::from(law.twice_tau_power),
                    )
                });
            assert_eq!((target, total_phase.rem_euclid(24)), (form, 0));
        }
    }
}

fn exact(cutoff: i64, terms: impl IntoIterator<Item = (i64, i64)>) -> QSeries {
    QSeries::from_terms(cutoff, terms.into_iter().map(|(i, c)| (i, integer(c))))
        .expect("test fixture is within its stated cutoff")
}

fn integer(n: i64) -> BigRational {
    BigRational::from_integer(n.into())
}

fn rational(numerator: i64, denominator: i64) -> BigRational {
    BigRational::new(numerator.into(), denominator.into())
}
