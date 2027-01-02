//! Exact local anomaly polynomials and Green–Schwarz identities in six and ten dimensions.
//!
//! Gauge traces use `iF/(2π)` and tangent Pontryagin classes use the corresponding
//! oriented real-bundle roots. See [`GaugeFactor`] for the reference traces.
//! Polynomial identities here are local statements, not global cancellation proofs.

mod gauge;
mod polynomial;
mod six_dimensional;
mod ten_dimensional;

use num_bigint::BigInt;
use num_rational::BigRational;
use symrs_algebra::linear::exact_field::FieldError;
use thiserror::Error;

pub use gauge::{GaugeAlgebra, GaugeFactor};
pub use polynomial::{
    CharacteristicPolynomial, EulerRank, Invariant, TracePower, a_hat, ch, curvature_trace, l_genus,
};
pub use six_dimensional::{
    GreenSchwarz6d, Hypermultiplet, anomaly_polynomial_6d, certify_green_schwarz_6d,
    gravitational_count_defect_6d,
};
pub use ten_dimensional::{
    GreenSchwarz10d, TypeIibAnomaly, anomaly_polynomial_10d, certify_green_schwarz_10d,
    type_iib_anomaly,
};

/// Invalid local anomaly inputs or failed exact Green–Schwarz identities.
#[derive(Clone, Debug, Eq, Error, PartialEq)]
pub enum AnomalyError {
    #[error("invalid classical gauge factor at index {index}")]
    InvalidGaugeFactor { index: usize },
    #[error("expected at most six curvature traces, found {supplied}")]
    TooManyTraces { supplied: usize },
    #[error("expected homogeneous form degree {expected}")]
    WrongFormDegree { expected: u8 },
    #[error(
        "ten-dimensional Green–Schwarz factorization requires gauge dimension 496, found {dimension}"
    )]
    WrongGaugeDimension { dimension: BigInt },
    #[error("ten-dimensional anomaly does not factor as X₄ X₈")]
    NonFactorizing10d,
    #[error("hypermultiplet at index {index} uses an invalid gauge invariant")]
    InvalidMatterInvariant { index: usize },
    #[error("six-dimensional irreducible gravitational anomaly: H − V + 29 T − 273 = {defect}")]
    IrreducibleGravity6d { defect: BigRational },
    #[error("expected {expected} four-forms and a square tensor pairing of that size")]
    WrongTensorShape { expected: u64 },
    #[error("tensor four-form at index {index} uses an invalid gauge invariant")]
    InvalidFourFormInvariant { index: usize },
    #[error("tensor pairing is not symmetric")]
    NonSymmetricTensorPairing,
    #[error("tensor pairing does not have signature (1, {tensors})")]
    WrongTensorSignature { tensors: u32 },
    #[error("six-dimensional anomaly does not equal the supplied tensor form")]
    NonFactorizing6d,
    #[error(transparent)]
    LinearAlgebra(#[from] FieldError<std::convert::Infallible>),
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroU32;

    use num_rational::BigRational;
    use num_traits::Zero;

    use super::polynomial::q;
    use super::{
        AnomalyError, CharacteristicPolynomial as Poly, GaugeAlgebra, GaugeFactor, Hypermultiplet,
        Invariant, TracePower, a_hat, anomaly_polynomial_6d, anomaly_polynomial_10d,
        certify_green_schwarz_6d, certify_green_schwarz_10d, ch, curvature_trace,
        gravitational_count_defect_6d, l_genus, type_iib_anomaly,
    };
    use Invariant::{GaugeTrace, P1, P2, P3};
    use TracePower::{Four, One as First, Six, Three, Two};

    #[test]
    fn characteristic_normalization_and_polynomial_grading() {
        let ahat = a_hat();
        let l = l_genus();
        assert_eq!(ahat.coefficient(&[]), q(1, 1));
        assert_eq!(ahat.coefficient(&[P1]), q(-1, 24));
        assert_eq!(ahat.coefficient(&[P1, P1]), q(7, 5760));
        assert_eq!(ahat.coefficient(&[P2]), q(-4, 5760));
        assert_eq!(ahat.coefficient(&[P1, P1, P1]), q(-31, 967_680));
        assert_eq!(ahat.coefficient(&[P2, P1]), q(44, 967_680));
        assert_eq!(ahat.coefficient(&[P3]), q(-16, 967_680));
        assert_eq!(l.coefficient(&[P1]), q(1, 3));
        assert_eq!(l.coefficient(&[P2]), q(7, 45));
        assert_eq!(l.coefficient(&[P1, P1]), q(-1, 45));
        assert_eq!(l.coefficient(&[P1, P1, P1]), q(2, 945));
        assert_eq!(l.coefficient(&[P2, P1]), q(-13, 945));
        assert_eq!(l.coefficient(&[P3]), q(62, 945));
        assert!(curvature_trace(Three).is_zero());
        assert_eq!(curvature_trace(Two).coefficient(&[P1]), q(2, 1));
        assert_eq!(curvature_trace(Four).coefficient(&[P2]), q(-4, 1));
        assert_eq!(curvature_trace(Six).coefficient(&[P1, P1, P1]), q(2, 1));
        assert_eq!(curvature_trace(Six).coefficient(&[P1, P2]), q(-6, 1));
        assert_eq!(curvature_trace(Six).coefficient(&[P3]), q(6, 1));

        let powers = [First, Two, Three, Four, TracePower::Five, Six];
        let traces = powers.map(|power| Poly::invariant(gauge_trace(0, power)));
        let character = ch(&11.into(), &traces).unwrap();
        assert_eq!(character.coefficient(&[]), q(11, 1));
        for (power, factorial) in powers.into_iter().zip([1, 2, 6, 24, 120, 720]) {
            assert_eq!(
                character.coefficient(&[gauge_trace(0, power)]),
                q(1, factorial)
            );
        }
        assert_eq!(
            ch(&0.into(), &traces[1..]),
            Err(AnomalyError::WrongFormDegree { expected: 2 })
        );
        assert_eq!(
            ch(
                &0.into(),
                &std::array::from_fn::<_, 7, _>(|_| Poly::default())
            ),
            Err(AnomalyError::TooManyTraces { supplied: 7 })
        );
        assert!((&traces[5] * &traces[0]).is_zero());
        assert!((&character - &character).is_zero());
    }

    #[test]
    fn classical_adjoint_formulas_include_the_odd_unitary_invariant() {
        let t2 = gauge_trace(0, Two);
        let t3 = gauge_trace(0, Three);
        let t4 = gauge_trace(0, Four);
        let t6 = gauge_trace(0, Six);
        for (factor, a2, a4, a6, cross6, cubic_sq) in [
            (GaugeFactor::So(32), 30, 24, 0, 15, 0),
            (GaugeFactor::So(30), 28, 22, -2, 15, 0),
            (GaugeFactor::Su(6), 12, 12, 12, 30, -20),
            (GaugeFactor::Sp(3), 8, 14, 38, 15, 0),
        ] {
            let gauge = GaugeAlgebra::new([factor]).unwrap();
            assert_eq!(gauge.adjoint_trace(Two).coefficient(&[t2]), q(a2, 1));
            assert_eq!(gauge.adjoint_trace(Four).coefficient(&[t4]), q(a4, 1));
            assert_eq!(
                gauge.adjoint_trace(Four).coefficient(&[t2, t2]),
                q(if cubic_sq == 0 { 3 } else { 6 }, 1)
            );
            let sextic = gauge.adjoint_trace(Six);
            assert_eq!(sextic.coefficient(&[t6]), q(a6, 1));
            assert_eq!(sextic.coefficient(&[t2, t4]), q(cross6, 1));
            assert_eq!(sextic.coefficient(&[t3, t3]), q(cubic_sq, 1));
            assert!(gauge.adjoint_trace(Three).is_zero());
        }
    }

    #[test]
    fn low_rank_newton_reductions_match_cartan_eigenvalues() {
        // SO(5): vector weights ±1, ±2, 0; adjoint nonzero weights ±1 twice, ±2, ±3.
        // Sp(2): vector weights ±1, ±2; the adjoint adds ±2, ±4, ±3, ±1.
        // SU(5): vector (−4,−2,1,2,3) and adjoint all pairwise differences.
        let su_weights = [-4i64, -2, 1, 2, 3];
        let su_adjoint: Vec<_> = su_weights
            .iter()
            .flat_map(|x| su_weights.iter().map(move |y| x - y))
            .collect();
        for (factor, vector, adjoint) in [
            (
                GaugeFactor::So(5),
                &[1, -1, 2, -2, 0][..],
                &[1, -1, 1, -1, 2, -2, 3, -3][..],
            ),
            (
                GaugeFactor::Sp(2),
                &[1, -1, 2, -2][..],
                &[2, -2, 4, -4, 3, -3, 1, -1][..],
            ),
            (GaugeFactor::Su(5), &su_weights[..], &su_adjoint[..]),
        ] {
            let gauge = GaugeAlgebra::new([factor]).unwrap();
            let reference =
                |power: TracePower| vector.iter().map(|x| x.pow(power as u32)).sum::<i64>();
            for power in [Two, Four, Six] {
                let trace = gauge.adjoint_trace(power);
                assert!(
                    trace
                        .terms()
                        .all(|(m, _)| !m.contains(&gauge_trace(0, Six)))
                );
                let expected: i64 = adjoint.iter().map(|x| x.pow(power as u32)).sum();
                assert_eq!(evaluate_reference_traces(&trace, reference), q(expected, 1));
            }
        }
        let su3 = GaugeAlgebra::new([GaugeFactor::Su(3)]).unwrap();
        assert_eq!(
            su3.adjoint_trace(Six)
                .coefficient(&[gauge_trace(0, Three); 2]),
            q(-18, 1)
        );
        assert!(matches!(
            GaugeAlgebra::new([GaugeFactor::So(2)]),
            Err(AnomalyError::InvalidGaugeFactor { index: 0 })
        ));
    }

    #[test]
    fn orthogonal_euler_generators_replace_redundant_traces() {
        use super::EulerRank;
        let so4 = GaugeAlgebra::new([GaugeFactor::So(4)]).unwrap();
        let e2 = Invariant::GaugeEuler {
            factor: 0,
            rank: EulerRank::Two,
        };
        let t2 = gauge_trace(0, Two);
        let t4 = gauge_trace(0, Four);
        let adj4 = so4.adjoint_trace(Four);
        assert_eq!(adj4.coefficient(&[t4]), q(0, 1));
        assert_eq!(adj4.coefficient(&[e2, e2]), q(16, 1));
        // Cartan parameters (1,2): t2=10, e2=2, adjoint roots ±1, ±3.
        assert_eq!(
            adj4.coefficient(&[t2, t2]) * q(100, 1) + adj4.coefficient(&[e2, e2]) * q(4, 1),
            q(2 * (1 + 3_i64.pow(4)), 1)
        );
        let invalid = hyper(4, 2, Poly::invariant(t2), Poly::invariant(t4));
        assert_eq!(
            anomaly_polynomial_6d(&so4, 0, &[invalid]),
            Err(AnomalyError::InvalidMatterInvariant { index: 0 })
        );
        // The chiral spinor of Spin(4) has eigenvalues ±(x₁+x₂)/2.
        let spinor_trace2 = &Poly::invariant(t2).scale(&q(1, 4)) + &Poly::invariant(e2);
        let spinor_trace4 = (&spinor_trace2 * &spinor_trace2).scale(&q(1, 2));
        let valid = hyper(2, 2, spinor_trace2, spinor_trace4);
        assert!(anomaly_polynomial_6d(&so4, 0, &[valid]).is_ok());
        let so6 = GaugeAlgebra::new([GaugeFactor::So(6)]).unwrap();
        let e3 = Invariant::GaugeEuler {
            factor: 0,
            rank: EulerRank::Three,
        };
        let adj6 = so6.adjoint_trace(Six);
        assert_eq!(adj6.coefficient(&[gauge_trace(0, Six)]), q(0, 1));
        assert_eq!(adj6.coefficient(&[e3, e3]), q(-156, 1));
        // Cartan parameters (1,2,3): roots are ±(xᵢ±xⱼ) for each i<j.
        assert_eq!(
            adj6.coefficient(&[t2, t2, t2]) * q(28_i64.pow(3), 1)
                + adj6.coefficient(&[t2, t4]) * q(28 * 196, 1)
                + adj6.coefficient(&[e3, e3]) * q(36, 1),
            q(41_032, 1)
        );
    }

    #[test]
    fn exceptional_traces_match_two_cartan_directions() {
        // H_A is the coroot in the SU(2) branching. H_B is the U(1) in the
        // Spin(10) / E6 branching, or a root coordinate in Spin(16) for E8.
        for (factor, reference, adjoint) in [
            (GaugeFactor::E6, [12, 12, 12], [48, 72, 168]),
            (GaugeFactor::E6, [72, 432, 4752], [288, 2592, 23328]),
            (GaugeFactor::E7, [24, 24, 24], [72, 96, 192]),
            (GaugeFactor::E7, [72, 216, 1512], [216, 864, 3456]),
            (GaugeFactor::E8, [120, 144, 240], [120, 144, 240]),
            (GaugeFactor::E8, [240, 576, 1920], [240, 576, 1920]),
        ] {
            let gauge = GaugeAlgebra::new([factor]).unwrap();
            for (power, expected) in [Two, Four, Six].into_iter().zip(adjoint) {
                let trace = gauge.adjoint_trace(power);
                assert!(
                    trace
                        .terms()
                        .all(|(m, _)| !m.contains(&gauge_trace(0, Four)))
                );
                if power == Six && factor != GaugeFactor::E8 {
                    assert!(!trace.coefficient(&[gauge_trace(0, Six)]).is_zero());
                }
                assert_eq!(
                    evaluate_reference_traces(&trace, |p| reference[p as usize / 2 - 1]),
                    q(expected, 1)
                );
            }
        }
        let e8 = GaugeAlgebra::new([GaugeFactor::E8]).unwrap();
        assert_eq!(
            e8.adjoint_trace(Four)
                .coefficient(&[gauge_trace(0, Two); 2]),
            q(1, 100)
        );
        assert_eq!(
            e8.adjoint_trace(Six).coefficient(&[gauge_trace(0, Two); 3]),
            q(1, 7200)
        );
    }

    #[test]
    fn ten_dimensional_certificates_preserve_independent_factors() {
        use GaugeFactor::{E8, So, U1};
        for (factors, first_t2, second_t2) in [
            (vec![So(32)], q(-1, 2), q(0, 1)),
            (vec![E8, E8], q(-1, 60), q(-1, 60)),
            (vec![U1; 496], q(0, 1), q(0, 1)),
            ([vec![E8], vec![U1; 248]].concat(), q(-1, 60), q(0, 1)),
        ] {
            let gauge = GaugeAlgebra::new(factors).unwrap();
            let cert = certify_green_schwarz_10d(&gauge).unwrap();
            let anomaly = anomaly_polynomial_10d(&gauge);
            assert_eq!(cert.x4() * cert.x8(), anomaly);
            assert!(!anomaly.is_zero());
            assert_eq!(anomaly.coefficient(&[P3]), q(0, 1));
            assert_eq!(cert.x4().coefficient(&[P1]), q(1, 1));
            assert_eq!(cert.x4().coefficient(&[gauge_trace(0, Two)]), first_t2);
            assert_eq!(cert.x4().coefficient(&[gauge_trace(1, Two)]), second_t2);
            assert_eq!(cert.x8().coefficient(&[P2]), q(1, 96));
        }
    }

    #[test]
    fn dimension_496_is_necessary_but_not_sufficient() {
        for (factors, dimension) in [
            (vec![GaugeFactor::So(30)], 435),
            (vec![GaugeFactor::E7; 2], 266),
        ] {
            let gauge = GaugeAlgebra::new(factors.clone()).unwrap();
            assert_eq!(
                anomaly_polynomial_10d(&gauge).coefficient(&[P3]),
                q(496 - dimension, 120_960)
            );
            assert_eq!(
                certify_green_schwarz_10d(&gauge),
                Err(AnomalyError::WrongGaugeDimension {
                    dimension: dimension.into()
                })
            );
            let padded = GaugeAlgebra::new(
                [factors, vec![GaugeFactor::U1; (496 - dimension) as usize]].concat(),
            )
            .unwrap();
            assert_eq!(anomaly_polynomial_10d(&padded).coefficient(&[P3]), q(0, 1));
            assert_eq!(
                certify_green_schwarz_10d(&padded),
                Err(AnomalyError::NonFactorizing10d)
            );
        }
    }

    #[test]
    fn type_iib_local_gravitational_anomaly_cancels() {
        let contributions = type_iib_anomaly();
        assert!(!contributions.gravitini.is_zero());
        assert_eq!(contributions.dilatini.coefficient(&[P3]), q(1, 60_480));
        assert_eq!(contributions.self_dual.coefficient(&[P3]), q(-31, 3780));
        assert!(contributions.total().is_zero());
    }

    #[test]
    fn six_dimensional_charged_spectrum_has_exact_tensor_certificates() {
        let gauge = GaugeAlgebra::new([GaugeFactor::Su(2)]).unwrap();
        let p1 = Poly::invariant(P1);
        let t2 = Poly::invariant(gauge_trace(0, Two));
        let doublets = hyper(2, 20, t2.clone(), (&t2 * &t2).scale(&q(1, 2)));
        let hypers = [doublets, hyper(1, 454, Poly::default(), Poly::default())];
        assert!(gravitational_count_defect_6d(&gauge, 1, &hypers).is_zero());
        let anomaly = anomaly_polynomial_6d(&gauge, 1, &hypers).unwrap();
        assert_eq!(anomaly.coefficient(&[P1, P1]), q(1, 4));
        assert_eq!(anomaly.coefficient(&[P2]), q(0, 1));
        assert_eq!(anomaly.coefficient(&[P1, gauge_trace(0, Two)]), q(-1, 8));
        assert_eq!(anomaly.coefficient(&[gauge_trace(0, Two); 2]), q(-1, 8));
        let x = p1.scale(&q(3, 4));
        let y = &p1.scale(&q(1, 4)) + &t2.scale(&q(1, 2));
        let forms = [x.clone(), y.clone()];
        let pairing = [vec![q(1, 1), q(0, 1)], vec![q(0, 1), q(-1, 1)]];
        let cert = certify_green_schwarz_6d(&gauge, 1, &hypers, &forms, &pairing).unwrap();
        assert_eq!(cert.four_forms(), forms);
        assert_eq!(cert.pairing(), pairing);

        let null_forms = [(&x + &y).scale(&q(1, 2)), &x - &y];
        let null_pairing = [vec![q(0, 1), q(1, 1)], vec![q(1, 1), q(0, 1)]];
        assert!(certify_green_schwarz_6d(&gauge, 1, &hypers, &null_forms, &null_pairing).is_ok());
    }

    #[test]
    fn six_dimensional_matter_preserves_mixed_abelian_and_nonabelian_traces() {
        // One full SU(3) fundamental of U(1) charge q=2. Tr(f+2u)^4 contains 8u tr(f^3).
        let gauge = GaugeAlgebra::new([GaugeFactor::Su(3), GaugeFactor::U1]).unwrap();
        let u = Poly::invariant(gauge_trace(1, First));
        let u_sq = &u * &u;
        let t2 = Poly::invariant(gauge_trace(0, Two));
        let t3 = Poly::invariant(gauge_trace(0, Three));
        let trace2 = &t2 + &u_sq.scale(&q(12, 1));
        let trace4 = &(&(&t2 * &t2).scale(&q(1, 2)) + &(&u * &t3).scale(&q(8, 1)))
            + &(&(&t2 * &u_sq).scale(&q(24, 1)) + &(&u_sq * &u_sq).scale(&q(48, 1)));
        let anomaly = anomaly_polynomial_6d(&gauge, 0, &[hyper(3, 2, trace2, trace4)]).unwrap();
        assert_eq!(
            anomaly.coefficient(&[gauge_trace(0, Three), gauge_trace(1, First)]),
            q(1, 3)
        );
        assert_eq!(anomaly.coefficient(&[gauge_trace(1, First); 4]), q(2, 1));
        assert_eq!(
            anomaly.coefficient(&[P1, gauge_trace(1, First), gauge_trace(1, First)]),
            q(-1, 4)
        );
    }

    #[test]
    fn six_dimensional_count_and_tensor_validation_fail_closed() {
        let gauge = GaugeAlgebra::new([]).unwrap();
        let p1 = Poly::invariant(P1);
        let forms = [p1.scale(&q(3, 4))];
        let pairing = [vec![q(1, 1)]];
        let invalid = [hyper(1, 545, Poly::default(), Poly::default())];
        let anomaly = anomaly_polynomial_6d(&gauge, 0, &invalid).unwrap();
        assert_eq!(anomaly.coefficient(&[P2]), q(1, 2880));
        assert_eq!(
            certify_green_schwarz_6d(&gauge, 0, &invalid, &forms, &pairing),
            Err(AnomalyError::IrreducibleGravity6d { defect: q(-1, 2) })
        );

        let hypers = [hyper(1, 546, Poly::default(), Poly::default())];
        assert!(certify_green_schwarz_6d(&gauge, 0, &hypers, &forms, &pairing).is_ok());
        assert_eq!(
            certify_green_schwarz_6d(&gauge, 0, &hypers, &forms, &[]),
            Err(AnomalyError::WrongTensorShape { expected: 1 })
        );
        assert_eq!(
            certify_green_schwarz_6d(&gauge, 0, &hypers, &[Poly::invariant(P2)], &pairing),
            Err(AnomalyError::WrongFormDegree { expected: 4 })
        );
        let bad_factor = Poly::invariant(gauge_trace(0, Two));
        assert_eq!(
            anomaly_polynomial_6d(
                &gauge,
                0,
                &[hyper(1, 546, bad_factor.clone(), Poly::default())]
            ),
            Err(AnomalyError::InvalidMatterInvariant { index: 0 })
        );
        assert_eq!(
            certify_green_schwarz_6d(&gauge, 0, &hypers, &[bad_factor], &pairing),
            Err(AnomalyError::InvalidFourFormInvariant { index: 0 })
        );
        assert_eq!(
            certify_green_schwarz_6d(&gauge, 0, &hypers, &forms, &[vec![q(0, 1)]]),
            Err(AnomalyError::WrongTensorSignature { tensors: 0 })
        );
        assert_eq!(
            certify_green_schwarz_6d(&gauge, 0, &hypers, &[p1], &pairing),
            Err(AnomalyError::NonFactorizing6d)
        );

        let hypers = [hyper(1, 488, Poly::default(), Poly::default())];
        let two_forms = [Poly::default(), Poly::default()];
        let asymmetric = [vec![q(1, 1), q(1, 1)], vec![q(0, 1), q(-1, 1)]];
        assert_eq!(
            certify_green_schwarz_6d(&gauge, 1, &hypers, &two_forms, &asymmetric),
            Err(AnomalyError::NonSymmetricTensorPairing)
        );
        let positive_definite = [vec![q(1, 1), q(0, 1)], vec![q(0, 1), q(1, 1)]];
        assert_eq!(
            certify_green_schwarz_6d(&gauge, 1, &hypers, &two_forms, &positive_definite),
            Err(AnomalyError::WrongTensorSignature { tensors: 1 })
        );
    }

    fn hyper(dimension: u32, half_hypers: u32, trace2: Poly, trace4: Poly) -> Hypermultiplet {
        Hypermultiplet::new(
            NonZeroU32::new(dimension).unwrap(),
            NonZeroU32::new(half_hypers).unwrap(),
            trace2,
            trace4,
        )
        .unwrap()
    }

    fn gauge_trace(factor: usize, power: TracePower) -> Invariant {
        GaugeTrace { factor, power }
    }

    fn evaluate_reference_traces(
        poly: &Poly,
        reference: impl Fn(TracePower) -> i64,
    ) -> BigRational {
        poly.terms()
            .map(|(monomial, coefficient)| {
                monomial
                    .iter()
                    .fold(coefficient.clone(), |product, invariant| match invariant {
                        GaugeTrace { factor: 0, power } => product * q(reference(*power), 1),
                        _ => panic!("expected a trace of factor zero, found {invariant:?}"),
                    })
            })
            .sum()
    }
}
