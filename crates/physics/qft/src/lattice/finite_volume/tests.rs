use std::collections::BTreeMap;
use std::f64::consts::PI;

use num_rational::BigRational;
use symrs::math::numeric::eval::evaluate_real_binary64;
use symrs::pi;
use symrs_core::Expr;

use super::*;

#[test]
fn normalized_rest_reference_and_centered_finite_part() {
    // Independent high-precision theta/Poisson evaluations of the scalar function.
    for (q_squared, expected) in [
        (-1.0, -5.557_262_180_838_142),
        (0.1, -4.843_207_867_396_134),
        (0.25, -2.288_851_175_079_215),
        (0.5, 0.312_058_047_452_111_9),
        (1.5, 1.375_191_534_853_846),
    ] {
        let actual = luscher_zeta(q_squared, [0; 3], 1.0, 0, 0, false, 1e-10).unwrap();
        assert!(
            (actual.value - expected).abs() < 5e-11,
            "{q_squared}: {actual:?}"
        );
        assert!(actual.absolute_error_estimate < 1e-9, "{actual:?}");
    }
    let finite = luscher_zeta(0.0, [0; 3], 1.0, 0, 0, true, 1e-10).unwrap();
    assert!(
        (finite.value - (-2.514_489_421_834_97)).abs() < 5e-11,
        "{finite:?}"
    );
    let near = luscher_zeta(1e-12, [0; 3], 1.0, 0, 0, true, 1e-10).unwrap();
    assert!((near.value - finite.value).abs() < 1e-10);
}

#[test]
fn tightening_the_tail_budget_stabilizes_a_moving_quadrupole() {
    let estimate = |tol| luscher_zeta(3.1, [1, 1, 1], 2.0, 2, 1, false, tol).unwrap();
    let loose = estimate(1e-4);
    let tight = estimate(1e-10);
    assert!(loose.direct_cutoff < tight.direct_cutoff);
    assert!(loose.reciprocal_cutoff <= tight.reciprocal_cutoff);
    assert!(loose.absolute_error_estimate > tight.absolute_error_estimate);
    assert!((loose.value - tight.value).abs() < 1e-4);
}

#[test]
fn free_shells_are_rejected_and_normalized_residues_have_the_expected_sign() {
    for shell in [0.0, 1.0, 2.0, 4.0] {
        assert_eq!(
            luscher_zeta(shell, [0; 3], 1.0, 0, 0, false, 1e-10),
            Err(FiniteVolumeError::FreeShell { shell }),
        );
    }
    for offset in [-1e-6, 1e-6] {
        let near = luscher_zeta(1.0 + offset, [0; 3], 1.0, 0, 0, false, 1e-10).unwrap();
        assert!((offset * near.value + 6.0 / (4.0 * PI).sqrt()).abs() < 1e-5);
        assert!(near.absolute_error_estimate > 1e-4);
    }
    assert!(matches!(
        luscher_zeta(0.16, [0, 0, 1], 1.25, 0, 0, false, 1e-10),
        Err(FiniteVolumeError::FreeShell { .. }),
    ));
}

#[test]
fn negative_q_squared_matches_independent_yukawa_image_formulas() {
    let gamma = 1.25;
    let kappa = 1.0;
    let (scalar, axial, _) = axial_yukawa_images(gamma, kappa, true);
    assert!(axial > 0.0 && scalar < 0.0);
    for (l, expected) in [(0, scalar), (2, axial)] {
        let zeta = |d| {
            luscher_zeta(-kappa * kappa, d, gamma, l, 0, false, 1e-10)
                .unwrap()
                .value
        };
        let value = zeta([0, 0, 1]);
        assert!(
            (value - expected).abs() < 5e-11,
            "l={l}: {value} vs {expected}"
        );
        assert!((value - zeta([0, 0, -1])).abs() < 5e-11);
        assert!((value - zeta([0, 0, 3])).abs() < 5e-11);
        let rotated = if l == 0 { value } else { -0.5 * value };
        assert!((rotated - zeta([1, 0, 0])).abs() < 5e-11);
    }
    for m in -2..=2 {
        let rest = luscher_zeta(-1.0, [0; 3], 1.0, 2, m, false, 1e-10).unwrap();
        assert!(rest.value.abs() < 5e-11);
    }
    let off_axis = |d| {
        luscher_zeta(-0.2, d, gamma, 2, 1, false, 1e-10)
            .unwrap()
            .value
    };
    let forward = off_axis([1, 0, 1]);
    assert!(forward.abs() > 0.05);
    assert!((forward + off_axis([-1, 0, 1])).abs() < 5e-11);
}

#[test]
fn quantization_threshold_and_chpt_keep_exact_normalization_and_signs() {
    let root_inverse = Expr::pow_rational(pi(), BigRational::new((-1).into(), 2.into()))
        .unwrap()
        .without_conditions();
    assert_eq!(
        luscher_kcot_delta(6.into(), 3.into(), 2.into()).unwrap(),
        Expr::mul([2.into(), root_inverse])
    );

    let leading = luscher_threshold_energy_shift(
        1.into(),
        2.into(),
        4.into(),
        Some(0.into()),
        Some(0.into()),
    )
    .unwrap();
    assert_eq!(leading, Expr::mul([Expr::rational(-1, 32).unwrap(), pi()]));
    let shift =
        luscher_threshold_energy_shift(pi(), 2.into(), 1.into(), Some((-2).into()), Some(5.into()))
            .unwrap();
    assert_eq!(shift, Expr::mul([4.into(), Expr::pow(pi(), 2).unwrap()]));

    let inverse_pi = Expr::pow(pi(), -1).unwrap().without_conditions();
    assert_eq!(
        chpt_pion_scattering_length(0, 2.into(), 3.into()).unwrap(),
        Expr::mul([Expr::rational(7, 144).unwrap(), inverse_pi.clone()])
    );
    assert_eq!(
        chpt_pion_scattering_length(2, 2.into(), 3.into()).unwrap(),
        Expr::mul([Expr::rational(-1, 72).unwrap(), inverse_pi])
    );
    assert_eq!(
        chpt_pion_scattering_length(1, 2.into(), 3.into()),
        Err(FiniteVolumeError::PionIsospin)
    );
}

#[test]
fn exact_constants_are_numeric_without_discarding_user_domain_guards() {
    let value = |x: &Expr| evaluate_real_binary64(x, &BTreeMap::new()).unwrap();
    let kcot = luscher_kcot_delta(6.into(), 3.into(), 2.into()).unwrap();
    assert!((value(&kcot) - 2.0 / PI.sqrt()).abs() < 1e-14);
    let a2 = chpt_pion_scattering_length(2, 2.into(), 3.into()).unwrap();
    assert!((value(&a2) + 1.0 / (72.0 * PI)).abs() < 1e-14);
    let shift = luscher_threshold_energy_shift(
        1.into(),
        2.into(),
        4.into(),
        Some((-9).into()),
        Some(16.into()),
    )
    .unwrap();
    let x = 1.0 / (4.0 * PI);
    let expected = -PI / 32.0 * (1.0 - 9.0 * x + 65.0 * x * x);
    assert!((value(&shift) - expected).abs() < 1e-14);
    let size = Expr::symbol("L");
    let symbolic = luscher_kcot_delta(6.into(), size.clone(), 2.into()).unwrap();
    assert_eq!(
        symbolic.domain_conditions(),
        &[symrs_core::DomainCondition::NonZero(size)]
    );
}

#[test]
fn invalid_ranges_are_rejected_at_the_boundary() {
    assert_eq!(
        luscher_zeta(f64::NAN, [0; 3], 1.0, 0, 0, false, 1e-10),
        Err(FiniteVolumeError::QSquared)
    );
    assert_eq!(
        luscher_zeta(-17.0, [0; 3], 1.0, 0, 0, false, 1e-10),
        Err(FiniteVolumeError::QSquared)
    );
    assert_eq!(
        luscher_zeta(-1.0, [0; 3], 1.1, 0, 0, false, 1e-10),
        Err(FiniteVolumeError::Boost)
    );
    assert_eq!(
        luscher_zeta(-1.0, [0; 3], 1.0, 2, 3, false, 1e-10),
        Err(FiniteVolumeError::Harmonic)
    );
    assert_eq!(
        luscher_zeta(-1.0, [0, 0, 1], 1.1, 0, 0, true, 1e-10),
        Err(FiniteVolumeError::ZeroModeSubtraction)
    );
    assert_eq!(
        luscher_zeta(-1.0, [0; 3], 1.0, 0, 0, false, 1e-16),
        Err(FiniteVolumeError::Tolerance)
    );
    assert_eq!(
        luscher_kcot_delta(1.into(), 0.into(), 1.into()),
        Err(FiniteVolumeError::NonPositive("box_length"))
    );
    assert_eq!(
        chpt_pion_scattering_length(2, 2.into(), (-1).into()),
        Err(FiniteVolumeError::NonPositive("pion_decay_constant"))
    );
}

#[test]
fn axial_rank_four_matches_rest_and_boosted_yukawa_images() {
    for (d, gamma, shifted) in [([0; 3], 1.0, false), ([0, 0, 1], 1.25, true)] {
        let (_, _, reference) = axial_yukawa_images(gamma, 1.0, shifted);
        let actual = luscher_zeta(-1.0, d, gamma, 4, 0, false, 1e-10).unwrap();
        assert!(
            (actual.value - reference).abs() < 5e-11,
            "{d:?}: {actual:?} vs {reference}"
        );
        assert!(reference > 0.01);
    }
    assert_eq!(
        luscher_zeta(-1.0, [0; 3], 1.0, 4, 1, false, 1e-10),
        Err(FiniteVolumeError::Harmonic),
    );
}

fn axial_yukawa_images(gamma: f64, kappa: f64, shifted: bool) -> (f64, f64, f64) {
    // On t=0..∞ the reciprocal heat kernel gives a Yukawa image sum.
    // Two or four derivatives with respect to a=π²|b|² give the angular kernels.
    let mut scalar = -gamma * PI.powf(1.5) * kappa;
    let mut axial = 0.0;
    let mut rank_four = 0.0;
    for i in -10_i32..=10 {
        for j in -10_i32..=10 {
            for k in -10_i32..=10 {
                if [i, j, k] == [0; 3] {
                    continue;
                }
                let longitudinal = gamma * f64::from(k);
                let transverse_squared = f64::from(i * i + j * j);
                let b = (transverse_squared + longitudinal * longitudinal).sqrt();
                let a = (PI * b).powi(2);
                let sign = if !shifted || k % 2 == 0 { 1.0 } else { -1.0 };
                let weight = sign * gamma * PI / b * (-2.0 * PI * kappa * b).exp();
                let solid = (5.0 / (16.0 * PI)).sqrt()
                    * (2.0 * longitudinal * longitudinal - transverse_squared);
                scalar += weight / (4.0 * PI).sqrt();
                axial -= weight
                    * PI
                    * PI
                    * solid
                    * (kappa * kappa / a + 1.5 * kappa / a.powf(1.5) + 0.75 / a.powi(2));
                let u = a.sqrt() * kappa;
                let p4 = ((((u + 5.0) * u + 11.25) * u + 13.125) * u + 6.5625) / a.powi(4);
                let cosine = longitudinal / b;
                let legendre = (35.0 * cosine.powi(4) - 30.0 * cosine.powi(2) + 3.0) / 8.0;
                let solid_four = 3.0 / (4.0 * PI).sqrt() * b.powi(4) * legendre;
                rank_four += weight * PI.powi(4) * solid_four * p4;
            }
        }
    }
    (scalar, axial, rank_four)
}
