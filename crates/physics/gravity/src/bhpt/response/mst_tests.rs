//! Observable MST branch, row and matching identities.

use super::*;
use std::time::Duration;
use symrs::math::{PredicateDecision, exact_equal};
use symrs_core::{ExactConstant, int, with_timeout};

#[test]
fn exact_rows_annihilate_the_ingoing_weights_through_second_order() -> Result<(), ResponseError> {
    use crate::bhpt::spectrum::radial_separation_series;
    use std::collections::HashMap;
    use symrs_core::substitute;

    let mode = KerrMode::new(Spin::Gravitational, 4, 3, q(3) / q(5))?;
    let solution = mst_low_frequency(&mode)?;
    let e = Expr::symbol("epsilon");
    let nu = 4 + exact(solution.nu2().clone()) * &e * &e;
    let c = exact(q(3) / q(10)) * &e;
    let lambda = radial_separation_series(-2, 4, 3, 2)?
        .into_iter()
        .rev()
        .fold(int(0), |value, coefficient| value * &c + exact(coefficient));
    let mut weights = vec![int(0)];
    weights.extend(
        solution
            .weights()
            .map(|(_, [a, b, c])| a + &e * (b + &e * c)),
    );
    weights.push(int(0));
    let at_zero = HashMap::from([(e.clone(), int(0))]);
    for (n, triple) in (-2..=2).zip(weights.windows(3)) {
        let row = mode.mst_coefficients(n, &nu, &e, &lambda)?;
        let mut residual = row.residual(&triple[0], &triple[1], &triple[2]);
        for degree in 0..=2 {
            if degree != 0 {
                residual = symrs::diff(&residual, "epsilon").unwrap();
            }
            let value = substitute(&residual, &at_zero)?;
            for condition in value.domain_conditions() {
                assert_eq!(
                    symrs::Assumptions::new().decide_domain_condition(condition),
                    PredicateDecision::True
                );
            }
            assert_eq!(
                exact_equal(&value.without_conditions(), &int(0)),
                PredicateDecision::True,
                "row {n}, degree {degree}: {value}"
            );
        }
    }
    Ok(())
}

#[test]
fn resonant_and_regular_windows_agree_on_the_same_kerr_branch() -> Result<(), ResponseError> {
    let mode = KerrMode::new(Spin::Gravitational, 7, 6, q(2) / q(3))?;
    let regular = mst_nu_series(&mode, 6)?;
    let resonant = mst_nu_series(&mode, 16)?;
    assert_eq!(&resonant[..regular.len()], regular);
    assert!(verify_mst_nu_series(&mode, &resonant)?);
    Ok(())
}

#[test]
fn bilateral_row_has_the_mst_phase_and_negative_index_neighbor() -> Result<(), ResponseError> {
    let mode = KerrMode::new(Spin::Gravitational, 2, 2, q(3) / q(5))?;
    let nu = exact(q(5) / q(2));
    let epsilon = exact(q(1) / q(5));
    let row = mode.mst_coefficients(-1, &nu, &epsilon, &int(4))?;
    let i = Expr::exact_constant(ExactConstant::ImaginaryUnit);
    let alpha = exact(q(29) / q(7500)) * (1 + 2 * &i);
    let gamma = exact(q(1229) / q(1500)) * (1 - exact(q(6) / q(5)) * &i);
    let beta = exact(q(-241) / q(100) - q(404) / q(1875));
    for (a, b) in [
        (&row.alpha, &alpha),
        (&row.beta, &beta),
        (&row.gamma, &gamma),
    ] {
        assert_eq!(exact_equal(a, b), PredicateDecision::True, "{a} != {b}");
    }
    let current = (2 * &gamma - 3 * &alpha).div(&beta)?;
    let residual = row.residual(&int(-2), &current, &int(3));
    assert_eq!(exact_equal(&residual, &int(0)), PredicateDecision::True);
    assert!(
        mode.mst_coefficients(-2, &int(2), &epsilon, &int(4))
            .is_err()
    );
    let symbolic = KerrMode::from_spin_symbol(Spin::Scalar, 3, 1, Symbol::new("chi"))?;
    let row = symbolic.mst_coefficients(0, &nu, &epsilon, &int(4))?;
    assert!(!row.gamma.domain_conditions().is_empty());
    assert!(matches!(
        mst_nu_series(&symbolic, 2),
        Err(ResponseError::MstSymbolicSpin)
    ));
    Ok(())
}

#[test]
fn quadrupole_reproduces_schwarzschild_nu_through_sixth_order() -> Result<(), ResponseError> {
    let mode = KerrMode::schwarzschild(Spin::Gravitational, 2)?;
    let nu = mst_nu_series(&mode, 6)?;
    assert_eq!(
        nu,
        [
            q(2),
            q(0),
            q(-107) / q(210),
            q(0),
            q(-1695233) / q(9261000),
            q(0),
            q(-76720109901233i64) / q(480698687700000i64)
        ]
    );
    assert_eq!(&nu[2], mst_low_frequency(&mode)?.nu2());
    assert!(verify_mst_nu_series(&mode, &nu)?);
    Ok(())
}

#[test]
fn low_multipole_resonances_do_not_introduce_false_roots() -> Result<(), ResponseError> {
    for (spin, ell, m) in [
        (Spin::Scalar, 0, 0),
        (Spin::Scalar, 1, 1),
        (Spin::Electromagnetic, 1, 1),
    ] {
        let mode = KerrMode::new(spin, ell, m, q(1) / q(2))?;
        let mut nu = mst_nu_series(&mode, 4)?;
        assert!(verify_mst_nu_series(&mode, &nu)?, "{spin:?}, {ell}, {nu:?}");
        nu[4] += q(1);
        assert!(!verify_mst_nu_series(&mode, &nu)?);
        assert!(!verify_mst_nu_series(&mode, &[q(ell), q(0), q(0)])?);
    }
    Ok(())
}

#[test]
fn kerr_rotating_terms_reflect_under_azimuth_reversal() -> Result<(), ResponseError> {
    let mode = KerrMode::new(Spin::Gravitational, 2, 2, q(1) / q(3))?;
    let mut nu = mst_nu_series(&mode, 5)?;
    assert_ne!(nu[3], q(0));
    assert!(verify_mst_nu_series(&mode, &nu)?);
    let reversed = KerrMode::new(Spin::Gravitational, 2, -2, q(1) / q(3))?;
    assert!(!verify_mst_nu_series(&reversed, &nu)?);
    for coefficient in nu.iter_mut().skip(1).step_by(2) {
        *coefficient = -&*coefficient;
    }
    assert!(verify_mst_nu_series(&reversed, &nu)?);
    Ok(())
}

#[test]
fn high_multipoles_use_a_frequency_sized_matching_window() -> Result<(), ResponseError> {
    let mode = KerrMode::new(Spin::Electromagnetic, 1000, 999, q(3) / q(5))?;
    let mut nu = mst_nu_series(&mode, 10)?;
    assert_eq!(nu.len(), 11);
    assert!(verify_mst_nu_series(&mode, &nu)?);
    assert!(verify_mst_nu_series(&mode, &nu[..=2])?);
    nu[10] -= q(1);
    assert!(!verify_mst_nu_series(&mode, &nu)?);
    let maximal = KerrMode::new(Spin::Gravitational, u32::MAX, i32::MIN, q(1) / q(5))?;
    assert!(verify_mst_nu_series(
        &maximal,
        &mst_nu_series(&maximal, 3)?
    )?);
    Ok(())
}

#[test]
fn exceptional_order_cancellation_and_empty_proofs_are_explicit() -> Result<(), ResponseError> {
    let mode = KerrMode::schwarzschild(Spin::Scalar, 0)?;
    assert!(mst_nu_series(&mode, usize::MAX).is_err());
    assert!(matches!(
        with_timeout(Duration::ZERO, || mst_nu_series(&mode, 100)),
        Err(ResponseError::Cancelled(_))
    ));
    assert!(!verify_mst_nu_series(&mode, &[])?);
    let invalid = BigRational::new_raw(0.into(), 0.into());
    assert!(!verify_mst_nu_series(&mode, &[q(0), invalid])?);
    assert_eq!(mst_nu_series(&mode, 0)?, [q(0)]);
    assert_eq!(mst_nu_series(&mode, 1)?, [q(0), q(0)]);
    Ok(())
}
