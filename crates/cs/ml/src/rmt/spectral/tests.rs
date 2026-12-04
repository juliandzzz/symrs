use super::*;
use symrs::{DomainCondition, Polynomial, Symbol, taylor_series};

#[test]
fn semicircle_reproduces_scaled_catalan_moments() {
    let law = SpectralLaw::semicircle(rat(3, 2)).unwrap();
    assert_moments(
        &law,
        &[(1, 1), (0, 1), (3, 2), (0, 1), (9, 2), (0, 1), (135, 8)],
    );
}

#[test]
fn marchenko_pastur_reproduces_narayana_moments_for_p_over_n() {
    let wide = SpectralLaw::marchenko_pastur(rat(1, 2)).unwrap();
    assert_moments(&wide, &[(1, 1), (1, 1), (3, 2), (11, 4), (45, 8)]);
    let tall = SpectralLaw::marchenko_pastur(rat(2, 1)).unwrap();
    assert_moments(&tall, &[(1, 1), (1, 1), (3, 1), (11, 1), (45, 1)]);
}

#[test]
fn free_poisson_moments_use_rate_times_jump_powers_as_cumulants() {
    let law = SpectralLaw::free_poisson(rat(3, 2), rat(2, 1)).unwrap();
    assert_moments(&law, &[(1, 1), (3, 1), (15, 1), (93, 1), (645, 1)]);
}

#[test]
fn ginibre_products_reproduce_fuss_catalan_moments() {
    let two = SpectralLaw::ginibre_product(2).unwrap();
    assert_moments(&two, &[(1, 1), (1, 1), (3, 1), (12, 1), (55, 1), (273, 1)]);
    let three = SpectralLaw::ginibre_product(3).unwrap();
    assert_moments(&three, &[(1, 1), (1, 1), (4, 1), (22, 1), (140, 1)]);
    assert_eq!(
        two.stieltjes_residual(&Expr::integer(0), &Expr::symbol("g")),
        Expr::integer(-1),
        "the polynomial must not have a spurious factor z"
    );
}

#[test]
fn equivalent_law_parameterizations_yield_equal_polynomials() {
    let z = Expr::symbol("z");
    let g = Expr::symbol("g");
    let residual =
        |law: SpectralLaw| Polynomial::from_expr(&law.stieltjes_residual(&z, &g)).unwrap();
    assert_eq!(
        residual(SpectralLaw::marchenko_pastur(rat(2, 1)).unwrap()),
        residual(SpectralLaw::free_poisson(rat(1, 2), rat(2, 1)).unwrap())
    );
    assert_eq!(
        residual(SpectralLaw::marchenko_pastur(rat(1, 1)).unwrap()),
        residual(SpectralLaw::ginibre_product(1).unwrap())
    );
}

#[test]
fn degenerate_laws_reduce_to_linear_point_mass_equations() {
    let zero = BigRational::zero();
    let z = Expr::symbol("z");
    let g = Expr::symbol("g");
    let zg_minus_one = Expr::add([Expr::mul([z.clone(), g.clone()]), Expr::integer(-1)]);
    for law in [
        SpectralLaw::semicircle(zero.clone()).unwrap(),
        SpectralLaw::free_poisson(zero.clone(), rat(3, 2)).unwrap(),
        SpectralLaw::free_poisson(rat(3, 2), zero.clone()).unwrap(),
    ] {
        assert_eq!(law.stieltjes_residual(&z, &g), zg_minus_one);
    }
    let delta_one = Expr::add([zg_minus_one, Expr::mul([Expr::integer(-1), g.clone()])]);
    for law in [
        SpectralLaw::marchenko_pastur(zero).unwrap(),
        SpectralLaw::ginibre_product(0).unwrap(),
    ] {
        assert_eq!(law.stieltjes_residual(&z, &g), delta_one);
    }
}

#[test]
fn raw_rationals_are_normalized_and_invalid_parameters_rejected() {
    let malformed = || BigRational::new_raw(1.into(), 0.into());
    let negative = || BigRational::new_raw(1.into(), (-2).into());
    for bad in [negative(), malformed()] {
        assert_eq!(
            SpectralLaw::semicircle(bad.clone()).unwrap_err(),
            SpectralLawError::InvalidVariance
        );
        assert_eq!(
            SpectralLaw::marchenko_pastur(bad.clone()).unwrap_err(),
            SpectralLawError::InvalidAspectRatio
        );
        assert_eq!(
            SpectralLaw::free_poisson(bad.clone(), BigRational::zero()).unwrap_err(),
            SpectralLawError::InvalidRate
        );
        assert_eq!(
            SpectralLaw::free_poisson(BigRational::zero(), bad).unwrap_err(),
            SpectralLawError::InvalidJump
        );
    }
    let raw = BigRational::new_raw((-6).into(), (-4).into());
    let law = SpectralLaw::semicircle(raw).unwrap();
    assert_moments(&law, &[(1, 1), (0, 1), (3, 2)]);
}

#[test]
fn ginibre_factor_limit_bounds_exact_evaluation() {
    let law = SpectralLaw::ginibre_product(MAX_GINIBRE_FACTORS).unwrap();
    let expected = 1 - num_bigint::BigInt::from(2).pow(MAX_GINIBRE_FACTORS + 1);
    assert_eq!(
        law.stieltjes_residual(&Expr::integer(1), &Expr::integer(2)),
        Expr::integer(expected)
    );
    let requested = MAX_GINIBRE_FACTORS + 1;
    assert_eq!(
        SpectralLaw::ginibre_product(requested).unwrap_err(),
        SpectralLawError::TooManyGinibreFactors { requested }
    );
}

#[test]
fn exact_inputs_evaluate_without_losing_attached_conditions() {
    let law = SpectralLaw::marchenko_pastur(rat(2, 1)).unwrap();
    let z = Expr::rational(-3, 2).unwrap();
    let g = Expr::rational(-1, 2).unwrap();
    assert_eq!(law.stieltjes_residual(&z, &g), Expr::integer(0));
    let condition = DomainCondition::NonZero(Expr::symbol("x"));
    let guarded_g = g.with_domain_condition(condition.clone());
    assert_eq!(
        law.stieltjes_residual(&z, &guarded_g),
        Expr::integer(0).with_domain_condition(condition)
    );
}

fn assert_moments(law: &SpectralLaw, moments: &[(i64, i64)]) {
    assert_eq!(
        law.stieltjes_residual(&Expr::symbol("z"), &Expr::integer(0)),
        Expr::integer(-1),
        "the residual must not vanish identically"
    );
    let t = Expr::symbol("t");
    let z = Expr::pow(t.clone(), -1).unwrap();
    let g = Expr::mul([
        t.clone(),
        Expr::add(moments.iter().enumerate().map(|(degree, &(n, d))| {
            let coefficient = Expr::rational(n, d).unwrap();
            if degree == 0 {
                coefficient
            } else {
                Expr::mul([coefficient, Expr::pow(t.clone(), degree).unwrap()])
            }
        })),
    ]);
    let residual = law.stieltjes_residual(&z, &g);
    let series = taylor_series(&residual, &Symbol::new("t"), moments.len() - 1).unwrap();
    assert!(
        series.coefficients().iter().all(Zero::is_zero),
        "{law:?}: {:?}",
        series.coefficients()
    );
}

fn rat(n: i64, d: i64) -> BigRational {
    BigRational::new(n.into(), d.into())
}
