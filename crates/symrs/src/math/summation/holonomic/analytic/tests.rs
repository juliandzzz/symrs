use super::*;
use num_bigint::BigInt;
use num_traits::One;
use symrs_algebra::ball::RealBall;

fn q(n: i64, d: i64) -> BigRational {
    BigRational::new(n.into(), d.into())
}
fn point(n: i64, d: i64) -> Point {
    Point::from(q(n, d))
}
fn p() -> BinaryPrecision {
    BinaryPrecision::new(288).unwrap()
}
fn real(n: i64, d: i64) -> ComplexBall {
    ComplexBall::from_real(RealBall::from_rational(&q(n, d), p()))
}
fn op(terms: &[(usize, usize, i64)]) -> DifferentialOreOperator {
    DifferentialOreOperator::from_terms(terms.iter().map(|&(i, j, c)| (i, j, q(c, 1)))).unwrap()
}

fn certified(value: &ComplexBall, reference: &ComplexBall) {
    let tolerance = BigRational::new(BigInt::one(), BigInt::from(10).pow(64));
    assert!(value.overlaps(reference), "{value:?} misses {reference:?}");
    for v in [value, reference] {
        assert!(
            v.real().width() + v.imaginary().width() < tolerance,
            "wide: {v:?}"
        );
    }
}

#[test]
fn bessel_j0_series_and_derivative_follow_complex_path() -> Result<()> {
    let bessel = op(&[(2, 2, 1), (1, 1, 1), (2, 0, 1)]);
    let path = [point(0, 1), point(1, 1), Point::new(q(3, 2), q(1, 3))];
    let y = continue_frobenius(&bessel, &path, &q(0, 1), &[real(1, 1), real(0, 1)], p())?;
    let x = ComplexBall::from_rationals(&path[2].re, &path[2].im, p());
    certified(&y[0], &x.bessel_j(&real(0, 1))?);
    certified(&y[1], &x.bessel_j(&real(1, 1))?.neg());
    Ok(())
}

#[test]
fn airy_ai_transition_agrees_with_independent_zero_f_one() -> Result<()> {
    let airy = op(&[(0, 2, 1), (1, 0, -1)]);
    let path = [point(0, 1), point(1, 2), point(1, 1)];
    let matrix = transition_matrix(&airy, &path, p())?;
    let cube_root = real(3, 1).ln()?.mul(&real(1, 3)).exp()?;
    let a = real(1, 1).div(&cube_root.square().mul(&real(2, 3).gamma()?))?;
    let b = real(-1, 1).div(&cube_root.mul(&real(1, 3).gamma()?))?;
    let f = real(1, 9).hypergeometric_pfq(&[], &[real(2, 3)])?;
    let g = real(1, 9).hypergeometric_pfq(&[], &[real(4, 3)])?;
    certified(&matrix[0][0], &f);
    certified(&matrix[0][1], &g);
    let ai = continue_solution(&airy, &path, &[a.clone(), b.clone()], p())?;
    certified(&ai[0], &a.mul(&f).add(&b.mul(&g)));
    certified(
        &matrix[0][0]
            .mul(&matrix[1][1])
            .sub(&matrix[0][1].mul(&matrix[1][0])),
        &real(1, 1),
    );
    Ok(())
}

#[test]
fn elliptic_period_and_logarithmic_connection_at_one() -> Result<()> {
    let gauss = op(&[(1, 2, 4), (2, 2, -4), (0, 1, 4), (1, 1, -8), (0, 0, -1)]);
    let y = continue_frobenius(
        &gauss,
        &[point(0, 1), point(1, 2)],
        &q(0, 1),
        &[real(1, 1), real(0, 1)],
        p(),
    )?;
    let half = real(1, 2);
    certified(
        &y[0],
        &half.hypergeometric_pfq(&[half.clone(), half.clone()], &[real(1, 1)])?,
    );
    let at_one = match_frobenius(&gauss, &[point(1, 2), point(1, 1)], &[q(0, 1)], &y, p())?;
    // F ~ (log 16 - log(1-z))/pi; log(z-1) has argument +pi here.
    let pi = ComplexBall::pi(p())?;
    certified(&at_one[1], &real(-1, 1).div(&pi)?);
    let i = ComplexBall::from_rationals(&q(0, 1), &q(1, 1), p());
    certified(&at_one[0], &real(16, 1).ln()?.div(&pi)?.add(&i));
    Ok(())
}

#[test]
fn mirror_quintic_picard_fuchs_fourth_order_period() -> Result<()> {
    // θ^4 - 5z (5θ+1)(5θ+2)(5θ+3)(5θ+4).
    let theta = op(&[(1, 1, 1)]);
    let mut lhs = DifferentialOreOperator::one();
    let mut rhs = op(&[(1, 0, -5)]);
    for k in 1..=4 {
        lhs = lhs.multiply(&theta).unwrap();
        rhs = rhs.multiply(&op(&[(1, 1, 5), (0, 0, k)])).unwrap();
    }
    let pf = lhs.add(&rhs).unwrap();
    let y = continue_frobenius(
        &pf,
        &[point(0, 1), point(1, 10000)],
        &q(0, 1),
        &[real(1, 1), real(0, 1), real(0, 1), real(0, 1)],
        p(),
    )?;
    let reference = real(5, 16).hypergeometric_pfq(
        &[real(1, 5), real(2, 5), real(3, 5), real(4, 5)],
        &[real(1, 1), real(1, 1), real(1, 1)],
    )?;
    certified(&y[0], &reference);
    Ok(())
}

#[test]
fn logarithmic_monodromy_distinguishes_upper_and_lower_detours() -> Result<()> {
    let log = op(&[(1, 2, 1), (0, 1, 1)]);
    for sign in [-1, 1] {
        let path = [point(1, 1), Point::new(q(0, 1), q(sign, 1)), point(-1, 1)];
        let m = transition_matrix(&log, &path, p())?;
        let i = ComplexBall::from_rationals(&q(0, 1), &q(sign, 1), p());
        certified(&m[0][1], &ComplexBall::pi(p())?.mul(&i));
        certified(&m[1][1], &real(-1, 1));
    }
    Ok(())
}

#[test]
fn distinct_fractional_classes_and_resonant_logarithms_match() -> Result<()> {
    let euler = op(&[(2, 2, 9), (1, 1, 9), (0, 0, -1)]);
    let path = [point(1, 8), point(0, 1)];
    let y = match_frobenius(
        &euler,
        &path,
        &[q(-1, 3), q(1, 3)],
        &[real(3, 1), real(-8, 3)],
        p(),
    )?;
    certified(&y[0], &real(1, 1));
    certified(&y[1], &real(2, 1));
    // x y'' + y = 0: a constant term forces -x log x at the next exponent.
    let resonant = op(&[(1, 2, 1), (0, 0, 1)]);
    let seed = [real(1, 1), real(3, 1)];
    let jet = continue_frobenius(&resonant, &[point(0, 1), point(1, 8)], &q(0, 1), &seed, p())?;
    let matched = match_frobenius(&resonant, &path, &[q(0, 1)], &jet, p())?;
    for (a, b) in matched.iter().zip(seed) {
        certified(a, &b);
    }
    Ok(())
}

#[test]
fn rejects_irrational_crossings_irregular_points_bad_jets_and_cancellation() {
    let singular = op(&[(2, 1, 1), (0, 1, -2), (0, 0, 1)]);
    assert!(matches!(
        transition_matrix(&singular, &[point(0, 1), point(2, 1)], p()),
        Err(Error::Domain(_))
    ));
    let irregular = op(&[(2, 1, 1), (0, 0, 1)]);
    assert!(matches!(
        continue_frobenius(
            &irregular,
            &[point(0, 1), point(1, 1)],
            &q(0, 1),
            &[real(1, 1)],
            p()
        ),
        Err(Error::Domain(_))
    ));
    assert_eq!(
        continue_solution(&singular, &[point(0, 1)], &[], p()),
        Err(Error::DimensionMismatch)
    );
    let token = crate::CancellationToken::new();
    token.cancel();
    crate::with_cancellation(&token, || {
        assert!(matches!(
            transition_matrix(&singular, &[point(0, 1), point(1, 1)], p()),
            Err(Error::Cancelled(_))
        ))
    });
}

#[test]
fn derivative_normalization_and_binary_precision_scale() -> Result<()> {
    let cubic = op(&[(0, 4, 1)]);
    let m = transition_matrix(&cubic, &[point(0, 1), point(2, 1)], p())?;
    certified(&m[0][3], &real(4, 3));
    certified(&m[1][3], &real(2, 1));
    let exp = op(&[(0, 1, 1), (0, 0, -1)]);
    for bits in [100, 256, 512] {
        let precision = BinaryPrecision::new(bits).unwrap();
        let value = transition_matrix(&exp, &[point(0, 1), point(1, 1)], precision)?;
        assert!(value[0][0].overlaps(&ComplexBall::e(precision)?));
        assert!(
            value[0][0].real().width() <= BigRational::new(BigInt::from(2), BigInt::one() << bits)
        );
    }
    Ok(())
}

#[test]
fn huge_common_monomial_needs_no_dense_expansion() -> Result<()> {
    let d = usize::MAX - 1;
    let exp = op(&[(d, 1, 1), (d, 0, -1)]);
    let value = transition_matrix(&exp, &[point(1, 1), point(2, 1)], p())?;
    certified(&value[0][0], &ComplexBall::e(p())?);
    assert!(matches!(
        transition_matrix(&exp, &[point(-1, 1), point(2, 1)], p()),
        Err(Error::Domain(_))
    ));
    Ok(())
}
