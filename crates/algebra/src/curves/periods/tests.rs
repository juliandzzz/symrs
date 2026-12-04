use super::*;
use num_bigint::BigInt;
use num_rational::BigRational;

#[test]
fn elliptic_periods_match_complete_elliptic_integrals() {
    let p = from_roots(&[0, 1, 4]);
    let periods = hyperelliptic_periods(&p, PeriodLimits::default()).unwrap();
    assert_eq!(periods.genus(), 1);
    // For p=x(x-1)(x-4), A=-2K(1/4) and B=-2iK(3/4), with parameter m.
    close(periods.a()[0][0].re, -3.371_500_709_625_192);
    close(periods.a()[0][0].im, 0.0);
    close(periods.b()[0][0].re, 0.0);
    close(periods.b()[0][0].im, -4.313_031_294_999_286);
    close(periods.normalized()[0][0].im, 1.279_261_571_171_006_5);
}

#[test]
fn irrational_even_degree_roots_and_negative_leading_coefficient() {
    let p = polynomial(&[6, 0, -5, 0, 1]);
    let positive = hyperelliptic_periods(&p, PeriodLimits::default()).unwrap();
    let negative = hyperelliptic_periods(&p.scale(&q(-9)), PeriodLimits::default()).unwrap();
    assert_eq!(positive.genus(), 1);
    assert!(positive.a()[0][0].im > 0.0);
    assert!(positive.b()[0][0].re < 0.0);
    close(negative.a()[0][0].re, positive.a()[0][0].im / 3.0);
    close(negative.b()[0][0].im, -positive.b()[0][0].re / 3.0);
    close(
        negative.normalized()[0][0].im,
        positive.normalized()[0][0].im,
    );
}

#[test]
fn genus_two_odd_and_even_models_match_reference_periods() {
    // Independent high-precision Gauss–Legendre quadrature in
    // t=(x-left)^(1/2)/((x-left)^(1/2)+(right-x)^(1/2)).
    let fixtures: [(&[i64], [[f64; 2]; 2]); 2] = [
        (
            &[-3, -1, 0, 2, 4],
            [
                [1.186_439_970_224_095_3, 0.569_150_214_301_178],
                [0.569_150_214_301_178, 0.989_062_711_201_197_5],
            ],
        ),
        (
            &[-3, -1, 0, 2, 4, 7],
            [
                [1.512_632_225_467_315_3, 0.833_361_643_917_571_2],
                [0.833_361_643_917_571_2, 1.203_647_541_165_716],
            ],
        ),
    ];
    for (roots, expected) in fixtures {
        let periods = hyperelliptic_periods(&from_roots(roots), PeriodLimits::default()).unwrap();
        assert_eq!(periods.genus(), 2);
        let tau = periods.normalized();
        for (i, row) in tau.iter().enumerate() {
            for (j, entry) in row.iter().enumerate() {
                close(entry.re, 0.0);
                close(entry.im, expected[i][j]);
                let product_re: f64 = (0..2).map(|k| -periods.a()[i][k].im * tau[k][j].im).sum();
                let product_im: f64 = (0..2).map(|k| periods.a()[i][k].re * tau[k][j].im).sum();
                close(product_re, periods.b()[i][j].re);
                close(product_im, periods.b()[i][j].im);
            }
        }
        close(tau[0][1].im, tau[1][0].im);
        assert!(tau[0][0].im > 0.0);
        assert!(tau[0][0].im * tau[1][1].im - tau[0][1].im * tau[1][0].im > 0.0);
    }
}

#[test]
fn raw_monomial_periods_unscale_without_conditioning_normalization() {
    let roots = [-3, -1, 0, 2, 4];
    let translated = roots.map(|x| (1_i64 << 35) + 8 * x);
    let original = hyperelliptic_periods(&from_roots(&roots), PeriodLimits::default()).unwrap();
    let periods = hyperelliptic_periods(&from_roots(&translated), PeriodLimits::default()).unwrap();
    let scale = 8.0_f64.powf(-1.5);
    let shift = 2.0_f64.powi(35);
    for (i, row) in periods.normalized().iter().enumerate() {
        for (j, element) in row.iter().enumerate() {
            close(element.im, original.normalized()[i][j].im);
        }
    }
    for j in 0..2 {
        close(periods.a()[0][j].re, scale * original.a()[0][j].re);
        close(
            periods.a()[1][j].re,
            scale * (shift * original.a()[0][j].re + 8.0 * original.a()[1][j].re),
        );
    }
}

#[test]
fn rejects_nonreal_repeated_unresolved_and_over_budget_inputs() {
    let limits = PeriodLimits::default();
    let mixed = polynomial(&[0, -2, 0, -1, 0, 1]);
    assert!(matches!(
        hyperelliptic_periods(&mixed, limits),
        Err(CurveError::Unsupported(_))
    ));
    assert!(matches!(
        hyperelliptic_periods(&from_roots(&[0, 1, 1]), limits),
        Err(CurveError::InvalidInput(_))
    ));
    assert!(matches!(
        hyperelliptic_periods(&from_roots(&[0, 1, 1_i64 << 40]), limits),
        Err(CurveError::Arithmetic(_))
    ));
    let p = from_roots(&[0, 1, 4]);
    assert!(matches!(
        hyperelliptic_periods(&p, limits.with_max_panels(1)),
        Err(CurveError::LimitExceeded(_))
    ));
    assert!(matches!(
        hyperelliptic_periods(&p, limits.with_max_coefficient_bits(1)),
        Err(CurveError::LimitExceeded(_))
    ));
    assert!(matches!(
        hyperelliptic_periods(&p, limits.with_quadrature_tolerance(f64::NAN)),
        Err(CurveError::InvalidInput(_))
    ));
}

fn close(actual: f64, expected: f64) {
    assert!(
        (actual - expected).abs() <= 2e-13 * expected.abs().max(1.0),
        "expected {expected}, got {actual}"
    );
}

fn from_roots(roots: &[i64]) -> UniPolynomial {
    roots.iter().fold(UniPolynomial::one(), |p, &root| {
        p.mul(&polynomial(&[-root, 1]))
    })
}

fn polynomial(coefficients: &[i64]) -> UniPolynomial {
    UniPolynomial::from_coefficients(coefficients.iter().copied().map(q))
}

fn q(value: i64) -> BigRational {
    BigRational::from_integer(BigInt::from(value))
}
