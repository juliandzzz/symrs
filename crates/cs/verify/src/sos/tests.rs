use symrs_algebra::PolynomialError;

use super::*;

fn polynomial(source: &str) -> Polynomial {
    Polynomial::from_expr(&symrs::parse_expr(source).expect("test expression parses"))
        .unwrap_or_else(|e: PolynomialError| panic!("test expression is polynomial: {e}"))
}

#[test]
fn decomposes_a_bivariate_quartic_with_nontrivial_gram_freedom() {
    let p = polynomial("x^4 + 6*x^2*y^2 + y^4");
    let cert = decompose_sos(&p, SosOptions::default())
        .unwrap()
        .expect("exact SOS");
    assert_eq!(cert.basis_size(), 3);
    assert!(cert.verify(&p).unwrap());
    assert!(!cert.verify(&polynomial("x^4 + 5*x^2*y^2 + y^4")).unwrap());
    assert!(cert.weighted_squares().iter().all(|(w, _)| w.is_positive()));
}

#[test]
fn rounds_a_singular_quartic_to_an_exact_certificate() {
    let p = polynomial("(2/3)*(x^2 + x*y - y^2)^2");
    let cert = decompose_sos(&p, SosOptions::default())
        .unwrap()
        .expect("exact singular SOS");
    assert_eq!(cert.weighted_squares().len(), 1);
    assert_eq!(
        cert.weighted_squares()[0].0,
        BigRational::new(2.into(), 3.into())
    );
    assert!(cert.verify(&p).unwrap());
}

#[test]
fn uses_the_full_newton_hull_not_just_coordinate_and_degree_bounds() {
    let p = polynomial("1 + x^4*y^2");
    let cert = decompose_sos(&p, SosOptions::new(3, 80, 65_536))
        .unwrap()
        .expect("two-monomial Newton basis");
    assert_eq!(cert.basis_size(), 2);
    assert!(cert.verify(&p).unwrap());
}

#[test]
fn certifies_a_unit_disk_identity_using_both_multiplier_types() {
    let p = polynomial("1 - x^2 - y^2 + x*y");
    let g = [polynomial("1 - x^2 - y^2")];
    let h = [polynomial("y")];
    let cert = putinar_certificate(&p, &g, &h, 2, SosOptions::default())
        .unwrap()
        .expect("disk identity");
    assert_eq!(cert.degree_bound(), 2);
    assert!(
        !cert.inequality_multipliers()[0]
            .weighted_squares()
            .is_empty()
    );
    assert!(!cert.equality_multipliers()[0].is_zero());
    assert!(cert.verify(&p, &g, &h).unwrap());
    assert!(!cert.verify(&p, &g, &[]).unwrap());
    assert!(
        putinar_certificate(&p, &g, &h, 1, SosOptions::default())
            .unwrap()
            .is_none()
    );
}

#[test]
fn synthesizes_a_lyapunov_certificate_for_nonlinear_dynamics() {
    let variables = [Symbol::new("y"), Symbol::new("x")];
    let dynamics = [polynomial("-y - x*y"), polynomial("-x + y^2")];
    let epsilon = BigRational::new(1.into(), 2.into());
    let cert = synthesize_lyapunov(&variables, &dynamics, 2, &epsilon, SosOptions::default())
        .unwrap()
        .expect("global Lyapunov certificate");
    assert_eq!(polynomial_degree(cert.function()), 2);
    assert!(cert.verify(&variables, &dynamics, &epsilon).unwrap());
    let unstable = [polynomial("y"), polynomial("x")];
    assert!(!cert.verify(&variables, &unstable, &epsilon).unwrap());
}

#[test]
fn distinguishes_invalid_input_from_an_uncertified_polynomial() {
    let options = SosOptions::default();
    assert!(
        decompose_sos(&polynomial("-x^2"), options)
            .unwrap()
            .is_none()
    );
    assert!(
        decompose_sos(&polynomial("x^3"), options)
            .unwrap()
            .is_none()
    );
    let zero = Polynomial::zero();
    let cert = decompose_sos(&zero, options).unwrap().unwrap();
    assert!(cert.weighted_squares().is_empty());
    assert!(cert.verify(&zero).unwrap());
    assert!(matches!(
        decompose_sos(&zero, SosOptions::new(0, 80, 1)),
        Err(SosError::Options(_))
    ));
    assert!(matches!(
        synthesize_lyapunov(
            &[Symbol::new("x")],
            &[polynomial("1 - x")],
            2,
            &BigRational::one(),
            options
        ),
        Err(SosError::Input(_)),
    ));
}
