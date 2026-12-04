use super::*;
use symrs_core::expand;

#[test]
fn evaluates_full_real_modes_with_signed_cosine_and_sine_factors() {
    let r = Expr::symbol("r");
    let theta = Expr::symbol("theta");
    let cosine = ZernikeMode::new(1, 1).expect("horizontal tilt");
    let sine = ZernikeMode::new(1, -1).expect("vertical tilt");
    assert_eq!(cosine.to_expr(&r, &theta), &r * cos(&theta));
    assert_eq!(sine.to_expr(&r, &theta), &r * sin(&theta));
    assert_eq!(sine.azimuthal_order(), -1);
    assert_eq!(cosine.radial(), sine.radial());

    let quarter_pi = pi().div(&4.into()).expect("nonzero denominator");
    let oblique_astigmatism = ZernikeMode::new(2, -2).expect("valid astigmatism mode");
    let axial_astigmatism = ZernikeMode::new(2, 2).expect("valid astigmatism mode");
    assert_eq!(oblique_astigmatism.to_expr(&r, &quarter_pi), &r * &r);
    assert_eq!(axial_astigmatism.to_expr(&r, &quarter_pi), 0.into());
    let defocus = ZernikeMode::new(2, 0).expect("defocus");
    assert_eq!(defocus.to_expr(&r, &theta), 2 * &r * &r - 1);
}

#[test]
fn unit_disk_inner_product_certifies_angular_and_radial_orthogonality() {
    let piston = ZernikeMode::new(0, 0).expect("piston");
    let defocus = ZernikeMode::new(2, 0).expect("defocus");
    let cosine = ZernikeMode::new(2, 2).expect("axial astigmatism");
    let sine = ZernikeMode::new(2, -2).expect("oblique astigmatism");
    assert_eq!(piston.disk_inner_product(&defocus), 0.into());
    assert_eq!(defocus.disk_inner_product(&cosine), 0.into());
    assert_eq!(cosine.disk_inner_product(&sine), 0.into());
    assert_eq!(
        defocus.disk_inner_product(&defocus),
        pi().div(&3.into()).expect("nonzero norm denominator")
    );
    assert_eq!(
        sine.disk_inner_product(&sine),
        pi().div(&6.into()).expect("nonzero norm denominator")
    );
}

#[test]
fn radial_coefficients_match_defocus_spherical_and_coma() {
    for (n, m, expected) in [
        (2, 0, vec![(2, 2), (0, -1)]),
        (4, 0, vec![(4, 6), (2, -6), (0, 1)]),
        (3, -1, vec![(3, 3), (1, -2)]),
        (5, 5, vec![(5, 1)]),
    ] {
        let polynomial = ZernikeRadial::new(n, m).expect("valid Zernike indices");
        assert_eq!(
            (polynomial.degree(), polynomial.order()),
            (n, m.unsigned_abs())
        );
        assert_eq!(
            polynomial
                .coefficients()
                .map(|(power, c)| (power, c.clone()))
                .collect::<Vec<_>>(),
            expected
                .into_iter()
                .map(|(power, c)| (power, BigInt::from(c)))
                .collect::<Vec<_>>()
        );
        assert_eq!(polynomial.evaluate(&BigRational::one()), BigRational::one());
    }
    assert_eq!(ZernikeRadial::new(7, -3), ZernikeRadial::new(7, 3));
}

#[test]
fn evaluation_agrees_with_symbolic_polynomial() {
    let polynomial = ZernikeRadial::new(3, 1).expect("coma");
    let r = Expr::symbol("r");
    let expected = 3 * Expr::pow(r.clone(), 3).expect("positive power") - 2 * &r;
    assert_eq!(
        expand(&polynomial.to_expr(&r)).expect("polynomial expansion"),
        expected
    );
    assert_eq!(
        polynomial.evaluate(&BigRational::new(1.into(), 2.into())),
        BigRational::new((-5).into(), 8.into())
    );
    let constant = ZernikeRadial::new(0, 0).expect("piston");
    assert_eq!(constant.to_expr(&Expr::integer(0)), Expr::integer(1));
    assert_eq!(constant.evaluate(&BigRational::zero()), BigRational::one());
}

#[test]
fn integrates_exact_radial_orthogonality_and_norms() {
    for m in 0..4 {
        let modes: Vec<_> = (0..5)
            .map(|k| {
                ZernikeRadial::new(u32::try_from(m + 2 * k).expect("nonnegative degree"), m)
                    .expect("valid indices")
            })
            .collect();
        for a in &modes {
            for b in &modes {
                let expected = if a == b {
                    BigRational::new(1.into(), (2 * (u64::from(a.degree()) + 1)).into())
                } else {
                    BigRational::zero()
                };
                assert_eq!(a.inner_product(b), expected);
            }
        }
    }
    let piston = ZernikeRadial::new(0, 0).expect("piston");
    let tilt = ZernikeRadial::new(1, 1).expect("tilt");
    assert_eq!(
        piston.inner_product(&tilt),
        BigRational::new(1.into(), 3.into())
    );
}

#[test]
fn handles_the_minimum_signed_order_without_overflow() {
    let n = 1u32 << 31;
    let polynomial = ZernikeRadial::new(n, i32::MIN).expect("valid single-term mode");
    assert_eq!(
        polynomial.coefficients().collect::<Vec<_>>(),
        vec![(n, &BigInt::one())]
    );
    assert_eq!(polynomial.evaluate(&BigRational::one()), BigRational::one());
    assert_eq!(
        polynomial.inner_product(&polynomial),
        BigRational::new(1.into(), (2 * (u64::from(n) + 1)).into())
    );
}

#[test]
fn rejects_excess_and_wrong_parity_orders() {
    for (n, m) in [(0, 1), (2, 1), (1, -3), (1, i32::MIN)] {
        assert_eq!(ZernikeRadial::new(n, m), Err(ZernikeIndexError { n, m }));
    }
}
