use symrs_algebra::RationalFunction;
use symrs_core::{ExactConstant, Expr, Symbol, int, rat, sym};

use super::*;

#[test]
fn cubic_matches_direct_half_line_integrals() {
    let [k1, k2, k3] = [1, 2, 2].map(int);
    let conformal = conformal(3);
    let massless = massless(3, 2);
    // The integrands are 3 e^(−5z) and −24 z² e^(−5z), respectively.
    assert_eq!(conformal.psi3([&k1, &k2, &k3]), rat(3, 5));
    assert_eq!(massless.psi3([&k1, &k2, &k3]), rat(-48, 125));
}

#[test]
fn exchange_matches_ordered_integrals_and_has_finite_soft_internal_limit() {
    let [k1, k2, k3, k4] = [1, 2, 3, 4].map(int);
    let massless = massless(3, 2);
    let left = [&k1, &k2];
    let right = [&k3, &k4];
    // A=3, B=7, E=10, L=5, R=9. Splitting the bulk exponential on either
    // The undifferentiated conformal Dirichlet integral gives −g²/(E L R).
    assert_eq!(
        conformal(3).psi4_exchange_channel(left, right, &int(2)),
        rat(-1, 50)
    );
    // side of z=z′ gives Σ_x=5,9 [24/(E⁵x) + 12/(E⁴x²) + 4/(E³x³)].
    // The image gives 4/(5³·9³), and the jump gives 24/E⁵.
    assert_eq!(
        massless.psi4_exchange_channel(left, right, &int(2)),
        rat(79408, 140625),
    );
    // At s=0 the analytically continued nonlocal term vanishes, but not the jump.
    assert_eq!(
        massless.psi4_exchange_channel(left, right, &int(0)),
        rat(3888, 3125),
    );
}

#[test]
fn crossing_sum_is_invariant_under_the_same_relabeling_of_external_and_internal_legs() {
    let [k1, k2, k3, k4, s12, s13, s14] = [1, 2, 3, 4, 2, 3, 4].map(int);
    for model in [conformal(3), massless(3, 2)] {
        let original = model.psi4_exchange([&k1, &k2, &k3, &k4], [&s12, &s13, &s14]);
        let permuted = model.psi4_exchange([&k1, &k3, &k2, &k4], [&s13, &s12, &s14]);
        assert_eq!(original, permuted);
    }
}

#[test]
fn total_energy_algorithm_accounts_for_cancellation_and_removable_holes() {
    let symbol = Symbol::new("E");
    let energy = sym("E");
    let a = sym("A");
    let cubic = energy.pow_i64(3).unwrap();
    let first = int(1).div(&(&cubic * (&a + &energy))).unwrap();
    let second = int(1).div(&(&cubic * &a)).unwrap();
    let pole = leading_total_energy_pole(&(first - second), &symbol)
        .unwrap()
        .expect("a double pole remains after cancellation");
    assert_eq!(pole.order(), 2);
    assert_rational_equal(pole.coefficient(), &(-a.pow_i64(-2).unwrap()));
    let regular = (&energy * &a).div(&energy).unwrap();
    assert_eq!(leading_total_energy_pole(&regular, &symbol).unwrap(), None);
    assert_eq!(leading_total_energy_pole(&int(0), &symbol).unwrap(), None);
    assert!(leading_total_energy_pole(&Expr::log_abs(energy), &symbol).is_err());
}

#[test]
fn total_energy_poles_match_flat_space_exchange_in_both_models() {
    let [w1, w2, w3, s] = [1, 2, -2, 2].map(int);
    let energy = sym("E");
    let k4 = &energy - 1;
    let p = Symbol::new("E");
    for (model, order, amplitude, residue) in [
        (conformal(3), 1, rat(-9, 5).unwrap(), rat(9, 5).unwrap()),
        (
            massless(3, 2),
            5,
            rat(-324, 5).unwrap(),
            rat(31104, 5).unwrap(),
        ),
    ] {
        let wave = model
            .psi4_exchange_channel([&w1, &w2], [&w3, &k4], &s)
            .unwrap();
        let pole = leading_total_energy_pole(&wave, &p).unwrap().unwrap();
        assert_eq!(pole.order(), order);
        assert_eq!(pole.coefficient(), &residue);
        assert_eq!(
            model.flat_space_exchange_channel_amplitude([&w1, &w2, &w3], &s),
            Ok(amplitude)
        );
    }
}

#[test]
fn total_energy_poles_match_flat_space_cubics_in_both_models() {
    let [w1, w2] = [1, 2].map(int);
    let k3 = sym("E") - 3;
    let energy = Symbol::new("E");
    let imag = Expr::exact_constant(ExactConstant::ImaginaryUnit);
    for (model, order, amplitude, residue) in [
        (conformal(3), 1, int(-3), int(3)),
        (massless(3, 2), 3, 18 * imag, int(-108)),
    ] {
        let wave = model.psi3([&w1, &w2, &k3]).unwrap();
        let pole = leading_total_energy_pole(&wave, &energy).unwrap().unwrap();
        assert_eq!(pole.order(), order);
        assert_eq!(pole.coefficient(), &residue);
        assert_eq!(model.flat_space_cubic_amplitude([&w1, &w2]), amplitude);
    }
}

#[test]
fn derivative_exchange_has_an_image_subtracted_partial_energy_pole() {
    let [k1, k3, k4, s] = [1, 2, 3, 2].map(int);
    let k2 = sym("L") - 3;
    let wave = massless(3, 2)
        .psi4_exchange_channel([&k1, &k2], [&k3, &k4], &s)
        .unwrap();
    let pole = leading_total_energy_pole(&wave, &Symbol::new("L"))
        .unwrap()
        .unwrap();
    // At L=0, the L^(-3) part is −2s g²(k1 k2 k3 k4)² (E^(-3)−R^(-3)).
    let expected = int(-4 * 9 * 324) * (rat(1, 27).unwrap() - rat(1, 343).unwrap());
    assert_eq!(pole.order(), 3);
    assert_eq!(pole.coefficient(), &expected);
}

#[test]
fn curvature_templates_agree_at_equilateral_but_differ_on_a_squeezed_triangle() {
    let [one, thousand] = [1, 1000].map(int);
    // P(k) ∝ k⁻³, evaluated at (q,k,k) with q/k=1/10.
    for (template, squeezed) in [
        (BispectrumTemplate::Local, rat(12006, 5)),
        (BispectrumTemplate::Equilateral, rat(342, 5)),
        (BispectrumTemplate::Orthogonal, rat(-2574, 5)),
    ] {
        assert_eq!(template.evaluate(&one, [&one, &one, &one]), rat(18, 5));
        assert_eq!(template.evaluate(&one, [&thousand, &one, &one]), squeezed);
    }
}

#[test]
fn curvature_templates_include_all_six_mixed_monomials_on_a_scalene_triangle() {
    let [a, b, c] = [8, 27, 64].map(int);
    let f = int(1);
    for (model, expected) in [
        (BispectrumTemplate::Local, rat(14736, 5)),
        (BispectrumTemplate::Equilateral, Ok(int(1008))),
        (BispectrumTemplate::Orthogonal, rat(-5616, 5)),
    ] {
        assert_eq!(model.evaluate(&f, [&a, &b, &c]), expected);
        assert_eq!(model.evaluate(&f, [&c, &a, &b]), expected);
    }
}

#[test]
fn numeric_points_on_energy_and_flat_propagator_poles_are_rejected() {
    let [a, b, c, zero, s] = [1, 2, -3, 0, 3].map(int);
    for model in [conformal(3), massless(3, 2)] {
        assert!(model.psi3([&a, &b, &c]).is_err());
        assert!(
            model
                .psi4_exchange_channel([&a, &b], [&c, &zero], &s)
                .is_err()
        );
        assert!(
            model
                .flat_space_exchange_channel_amplitude([&a, &b, &c], &s)
                .is_err()
        );
    }
}

#[test]
fn squeezed_consistency_uses_curvature_normalization_and_vanishes_for_scale_invariance() {
    let [long, short] = [1000, 2].map(int);
    let tilt = rat(24, 25).unwrap();
    assert_eq!(maldacena_squeezed_bispectrum(&long, &short, &tilt), int(80));
    assert_eq!(maldacena_squeezed_local_f_nl(&tilt), rat(1, 60).unwrap());
    assert!(maldacena_squeezed_bispectrum(&long, &short, &int(1)).is_zero());
}

fn conformal(coupling: i64) -> ScalarInteraction {
    ScalarInteraction::ConformalRescaledCubic {
        coupling: int(coupling),
    }
}

fn massless(coupling: i64, hubble: i64) -> ScalarInteraction {
    ScalarInteraction::MasslessTimeDerivativeCubic {
        coupling: int(coupling),
        hubble: int(hubble),
    }
}

fn assert_rational_equal(lhs: &Expr, rhs: &Expr) {
    assert_eq!(
        RationalFunction::from_expr_algebraic(lhs).unwrap(),
        RationalFunction::from_expr_algebraic(rhs).unwrap(),
    );
}
