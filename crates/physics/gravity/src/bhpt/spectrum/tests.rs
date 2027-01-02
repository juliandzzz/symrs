use num_rational::BigRational;
use num_traits::{Signed, Zero};
use symrs::math::{HighPrecisionComplex, HighPrecisionReal};
use symrs::simplification::{complex_im, complex_re};
use symrs_core::{ExactConstant, Expr, int, rat};

use super::*;

#[test]
fn angular_gravitational_coefficients_through_cubic_are_exact() {
    let series = spheroidal_eigenvalue_series(-2, 2, 2, 10).expect("valid mode");
    // First corrections from the single l'=3 intermediate channel:
    // X_22=2/3, X_33=1/3, |X_23|²=5/63, and E_2-E_3=-6.
    assert_eq!(
        series[..4],
        [q(4, 1), q(-8, 3), q(-139, 189), q(-100, 1701)]
    );
    verify_angular_continued_fraction(-2, 2, 2, &series);
}

#[test]
fn radial_separation_constant_keeps_the_spherical_value_and_shifts_two_orders() {
    let expected = [q(4, 1), q(-20, 3), q(50, 189), q(-100, 1701)];
    for order in 0..expected.len() {
        let result = radial_separation_series(-2, 2, 2, order).expect("valid mode");
        assert_eq!(result, expected[..=order]);
    }
}

#[test]
fn angular_series_obeys_an_independent_inverted_continued_fraction() {
    let series = spheroidal_eigenvalue_series(-2, 4, -1, 12).expect("valid mode");
    verify_angular_continued_fraction(-2, 4, -1, &series);
    let shorter = spheroidal_eigenvalue_series(-2, 4, -1, 5).expect("valid mode");
    assert_eq!(shorter, series[..6]);
}

#[test]
fn angular_scalar_monopole_has_only_even_powers() {
    let series = spheroidal_eigenvalue_series(0, 0, 0, 8).expect("valid mode");
    assert_eq!(
        series[..5],
        [q(0, 1), q(0, 1), q(-1, 3), q(0, 1), q(-2, 135)]
    );
    assert!(series.iter().skip(1).step_by(2).all(BigRational::is_zero));
    verify_angular_continued_fraction(0, 0, 0, &series);
}

#[test]
fn schwarzschild_static_row_has_exact_integer_coefficients() {
    let radial = schwarzschild_leaver_radial(-2, 2, &int(0)).expect("valid mode");
    for n in 0..5 {
        let row = radial.coefficients(n);
        let n = n as i64;
        assert_eq!(row.alpha, int((n + 1) * (n + 3)));
        assert_eq!(row.beta, int(-2 * n * (n + 1) - 3));
        assert_eq!(row.gamma, int(n * (n - 2)));
    }
}

#[test]
fn kerr_recurrence_matches_the_original_radial_ode() -> Result<(), Box<dyn std::error::Error>> {
    let i = Expr::exact_constant(ExactConstant::ImaginaryUnit);
    let w = rat(1, 3)? - &i * rat(1, 10)?;
    let chi = rat(3, 5)?;
    let angular_a = int(4) + &i * rat(1, 5)?;
    let s = -2i64;
    let m = 1i64;
    let radial = kerr_leaver_radial(-2, 1, &chi, &w, &angular_a)?;
    let r_plus = rat(9, 5)?;
    let r_minus = rat(1, 5)?;
    let horizon_gap = &r_plus - &r_minus;
    let c = &chi * &w;
    let lambda = angular_a + &c * &c - 2 * m * &c;
    let sigma_plus = (2 * &w * &r_plus - m * &chi).div(&horizon_gap)?;
    let q_horizon = -s - &i * &sigma_plus;
    let p_inner = -1 - s + 2 * &i * &w + &i * sigma_plus;

    // Substitute R = prefactor * z^j directly into the Teukolsky ODE,
    // divide out the prefactor, and evaluate away from either horizon.
    for radius in [2, 3] {
        let r = int(radius);
        let rp = &r - &r_plus;
        let rm = &r - &r_minus;
        let z = rp.div(&rm)?;
        let dz = horizon_gap.div(&rm.pow_i64(2)?)?;
        let ddz = (-2 * &dz).div(&rm)?;
        let delta = &rp * &rm;
        let d_delta = 2 * (&r - 1);
        let k = (&r * &r + &chi * &chi) * &w - m * &chi;
        let potential =
            (&k * &k - 2 * s * &i * (&r - 1) * &k).div(&delta)? + 4 * s * &i * &w * &r - &lambda;
        let log_derivative = &i * &w + p_inner.div(&rm)? + q_horizon.div(&rp)?;
        let log_second = -p_inner.div(&rm.pow_i64(2)?)? - q_horizon.div(&rp.pow_i64(2)?)?;
        for j in [0u64, 1, 3] {
            let power = i64::try_from(j)?;
            let z_j = z.pow_i64(power)?;
            let derivative_z = power * z.pow_i64(power - 1)?;
            let second_z = power * (power - 1) * z.pow_i64(power - 2)?;
            let first = &log_derivative * &z_j + &derivative_z * &dz;
            let second = (&log_derivative * &log_derivative + &log_second) * &z_j
                + (2 * &log_derivative * &dz + &ddz) * derivative_z
                + &dz * &dz * second_z;
            let from_ode = &delta * second + (s + 1) * &d_delta * first + &potential * &z_j;
            let mut from_recurrence =
                radial.coefficients(j).beta * &z_j + radial.coefficients(j + 1).gamma * &z * &z_j;
            if j > 0 {
                from_recurrence += radial.coefficients(j - 1).alpha * z.pow_i64(power - 1)?;
            }
            let difference = from_ode - from_recurrence;
            assert_eq!(
                complex_re(&difference, None),
                int(0),
                "real part at r={radius}, j={j}"
            );
            assert_eq!(
                complex_im(&difference, None),
                int(0),
                "imaginary part at r={radius}, j={j}"
            );
        }
    }
    Ok(())
}

#[test]
fn invalid_labels_and_extremal_spin_are_rejected() {
    assert!(matches!(
        spheroidal_eigenvalue_series(i32::MIN, 2, 0, 2),
        Err(SpectrumError::InvalidMode { .. })
    ));
    assert!(matches!(
        spheroidal_eigenvalue_series(0, 0, 0, usize::MAX),
        Err(SpectrumError::SeriesWorkspace(_))
    ));
    for chi in [-2, -1, 1, 2] {
        assert!(matches!(
            kerr_leaver_radial(-2, 2, &int(chi), &int(0), &int(4)),
            Err(SpectrumError::NotSubextremal)
        ));
    }
}

#[test]
fn fundamental_mode_agrees_with_published_frequency_and_deeper_fraction()
-> Result<(), Box<dyn std::error::Error>> {
    let root = schwarzschild_gravitational_fundamental()?;
    // Berti's s2l2.dat, n=0: positive 2M*Re(omega) and 2M*|Im(omega)|.
    // https://pages.jh.edu/~eberti2/ringdown/s2l2.dat
    let real = root.real().to_f64().expect("finite root");
    let imaginary = root.imaginary().to_f64().expect("finite root");
    assert!((2.0 * real - 0.747_343_368_836_083_8).abs() < 5e-14);
    assert!((2.0 * imaginary + 0.177_924_631_377_871_4).abs() < 5e-14);
    let residual = schwarzschild_leaver_residual(-2, 2, &root, 1536)?;
    assert!(residual.real().to_rational().abs() < q(1, 1 << 55));
    assert!(residual.imaginary().to_rational().abs() < q(1, 1 << 55));
    let offset = HighPrecisionReal::from_f64(0.001, root.precision())?;
    let off_root = root.checked_add(&HighPrecisionComplex::from_real(offset))?;
    let off_residual = schwarzschild_leaver_residual(-2, 2, &off_root, 1536)?;
    assert!(off_residual.real().to_rational().abs() > q(1, 1000));
    Ok(())
}

#[test]
fn seeded_scalar_root_agrees_with_independent_deep_fraction() -> Result<(), SpectrumError> {
    let precision = symrs::math::BinaryPrecision::new(160)?;
    let seed = |re, im| {
        HighPrecisionComplex::new(
            HighPrecisionReal::from_f64(re, precision)?,
            HighPrecisionReal::from_f64(im, precision)?,
        )
    };
    let first = seed(0.10, -0.09)?;
    let second = seed(0.12, -0.12)?;
    let root = schwarzschild_leaver_root(0, 0, first.clone(), second.clone(), 1024)?;
    assert!((root.real().to_f64().unwrap() - 0.110_454_939_080_42).abs() < 5e-14);
    assert!((root.imaginary().to_f64().unwrap() + 0.104_895_717_086_88).abs() < 5e-14);
    let residual = schwarzschild_leaver_residual(0, 0, &root, 1536)?;
    assert!(residual.real().to_rational().abs() < q(1, 1 << 55));
    assert!(residual.imaginary().to_rational().abs() < q(1, 1 << 55));
    assert!(matches!(
        schwarzschild_leaver_root(0, 0, first.clone(), second.clone(), 0),
        Err(SpectrumError::InvalidRootDepth(0))
    ));
    assert!(matches!(
        schwarzschild_leaver_root(-2, 0, first.clone(), second, 1024),
        Err(SpectrumError::InvalidMode { .. })
    ));
    assert!(matches!(
        schwarzschild_leaver_root(0, 0, first.clone(), first, 1024),
        Err(SpectrumError::RootNotConverged)
    ));
    Ok(())
}

fn verify_angular_continued_fraction(s: i64, ell: i64, m: i64, eigenvalue: &[BigRational]) {
    // Independent angular Frobenius expansion: Berti, Cardoso & Casals
    // (2006), Eqs. (2.8) and (2.12), https://arxiv.org/abs/gr-qc/0511111.
    let twice_k_minus = (m - s).abs();
    let k = m.abs().max(s.abs());
    let inversion = ell - k;
    let depth = inversion + i64::try_from(eigenvalue.len()).expect("small test");
    let beta = |n: i64| {
        let mut series: Vec<_> = eigenvalue.iter().map(|x| -x).collect();
        series[0] += q((n + k) * (n + k + 1) - s * (s + 1), 1);
        series[1] -= q(2 * (2 * n + twice_k_minus + s + 1), 1);
        series[2] -= q(1, 1);
        series
    };
    let link = |n: i64| -4 * (n + 1) * (n + twice_k_minus + 1) * (n + 1 + k + s);
    let mut right = beta(depth);
    for n in (inversion..depth).rev() {
        right = subtract_linear_fraction(beta(n), link(n), &right);
    }
    if inversion > 0 {
        let mut left = beta(0);
        for n in 1..inversion {
            left = subtract_linear_fraction(beta(n), link(n - 1), &left);
        }
        right = subtract_linear_fraction(right, link(inversion - 1), &left);
    }
    assert!(
        right.iter().all(BigRational::is_zero),
        "nonzero formal angular residual: {right:?}"
    );
}

fn subtract_linear_fraction(
    mut beta: Vec<BigRational>,
    coupling: i64,
    denominator: &[BigRational],
) -> Vec<BigRational> {
    let mut quotient = vec![q(0, 1); beta.len()];
    for n in 1..quotient.len() {
        let numerator = q(if n == 1 { coupling } else { 0 }, 1);
        let known: BigRational = (1..n).map(|p| &quotient[p] * &denominator[n - p]).sum();
        quotient[n] = (numerator - known) / &denominator[0];
        beta[n] -= &quotient[n];
    }
    beta
}

fn q(n: i64, d: i64) -> BigRational {
    BigRational::new(n.into(), d.into())
}
