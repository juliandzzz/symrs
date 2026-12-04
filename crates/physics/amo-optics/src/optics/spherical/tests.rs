use super::*;
use VectorFamily::{Poloidal as S, Radial as R, Toroidal as T};

#[test]
fn exact_gram_matrix_including_monopole_and_distinct_orders() {
    let monopole = SphericalHarmonic::new(0, 0).unwrap();
    let harmonic = SphericalHarmonic::new(3, -2).unwrap();
    let other = SphericalHarmonic::new(3, 2).unwrap();
    for (family, norm) in [(R, 1), (S, 12), (T, 12)] {
        assert_eq!(harmonic.inner_product(family, harmonic, family), norm);
        assert_eq!(harmonic.inner_product(family, other, family), 0);
        assert_eq!(harmonic.inner_product(family, monopole, family), 0);
    }
    for (a, b) in [(R, S), (R, T), (S, T)] {
        assert_eq!(harmonic.inner_product(a, harmonic, b), 0);
    }
    assert_eq!(monopole.inner_product(R, monopole, R), 1);
    assert_eq!(monopole.inner_product(S, monopole, S), 0);
    assert!(matches!(
        SphericalHarmonic::new(3, i32::MIN),
        Err(SphericalError::InvalidOrder { .. })
    ));
    assert_eq!(
        SphericalHarmonic::new(257, 0),
        Err(SphericalError::DegreeLimit(257))
    );
}

#[test]
fn low_degree_rodrigues_and_condon_shortley_components() {
    let theta = Expr::symbol("θ");
    let phi = Expr::symbol("φ");
    let norm = |numerator, denominator| {
        Expr::pow_rational(
            Expr::mul([
                Expr::rational(numerator, denominator).unwrap(),
                Expr::pow(pi(), -1).unwrap(),
            ]),
            BigRational::new(1.into(), 2.into()),
        )
        .unwrap()
    };
    let quadrupole = SphericalHarmonic::new(2, 0).unwrap();
    let cos_sq = Expr::pow(cos(&theta), 2).unwrap();
    // The normalization guards involve only positive multiples of 1/π.
    assert_eq!(
        quadrupole
            .scalar(&theta, &phi)
            .unwrap()
            .without_conditions(),
        Expr::mul([
            norm(5, 4),
            Expr::add([
                Expr::rational(-1, 2).unwrap(),
                Expr::mul([Expr::rational(3, 2).unwrap(), cos_sq])
            ]),
        ])
        .without_conditions()
    );
    for (m, sign) in [(1, -1), (-1, 1)] {
        let dipole = SphericalHarmonic::new(1, m).unwrap();
        let i_m = Expr::mul([imaginary_unit(), Expr::integer(m)]);
        let phase = Expr::add([cos(&phi), Expr::mul([i_m.clone(), sin(&phi)])]);
        let scale = Expr::mul([Expr::integer(sign), norm(3, 8), phase]);
        let [r, polar, azimuth] = dipole.vector(S, &theta, &phi).unwrap();
        let [t_r, t_polar, t_azimuth] = dipole.vector(T, &theta, &phi).unwrap();
        assert_eq!(r, Expr::integer(0));
        assert_eq!(t_r, r);
        assert_eq!(t_polar, negate(azimuth.clone()));
        assert_eq!(t_azimuth, polar);
        assert_eq!(
            polar.without_conditions(),
            Expr::mul([scale.clone(), cos(&theta)]).without_conditions()
        );
        assert_eq!(
            azimuth.without_conditions(),
            Expr::mul([scale, i_m]).without_conditions()
        );
    }
}

#[test]
fn differential_identities_and_div_curl_zero() {
    let h = SphericalHarmonic::new(2, 1).unwrap();
    let r = Expr::symbol("r");
    let f = Expr::pow(r.clone(), 3).unwrap();
    let f_prime = symrs::diff(&f, "r").unwrap();
    let r_sq = Expr::pow(r.clone(), 2).unwrap();
    let zero = Expr::integer(0);
    let scale = |c| Expr::mul([Expr::integer(c), r_sq.clone()]);
    let values = |items: [Expr; 3]| items.map(|item| item.without_conditions());
    assert_eq!(
        h.divergence(R, &r, &f, &f_prime)
            .unwrap()
            .without_conditions(),
        scale(5)
    );
    assert_eq!(
        h.divergence(S, &r, &f, &f_prime)
            .unwrap()
            .without_conditions(),
        scale(-6)
    );
    assert_eq!(h.divergence(T, &r, &f, &f_prime).unwrap(), zero);
    assert_eq!(
        values(h.curl(R, &r, &f, &f_prime).unwrap()),
        [zero.clone(), zero.clone(), scale(-1)]
    );
    assert_eq!(
        values(h.curl(S, &r, &f, &f_prime).unwrap()),
        [zero.clone(), zero.clone(), scale(4)]
    );
    let [a, b, c] = h.curl(T, &r, &f, &f_prime).unwrap();
    assert_eq!(
        values([a.clone(), b.clone(), c]),
        [scale(-6), scale(-4), zero]
    );
    let a_prime = symrs::diff(&a, "r").unwrap();
    assert!(
        Expr::add([
            h.divergence(R, &r, &a, &a_prime).unwrap(),
            h.divergence(S, &r, &b, &Expr::integer(0)).unwrap(),
        ])
        .is_zero()
    );
}
