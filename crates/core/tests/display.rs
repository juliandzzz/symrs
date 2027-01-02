use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::One;
use symrs_core::{DomainCondition, ExactConstant, Expr, int, rat, sym};

#[test]
fn constants_and_applications_use_their_mathematical_names() {
    for (constant, name) in [
        (ExactConstant::EulerNumber, "E"),
        (ExactConstant::Pi, "Pi"),
        (ExactConstant::ImaginaryUnit, "I"),
    ] {
        assert_eq!(Expr::exact_constant(constant).to_string(), name);
    }
    assert_eq!(Expr::apply("f", [sym("x")]).to_string(), "f(x)");
}

#[test]
fn rational_coefficients_and_powers_use_reduced_fractions() {
    assert_eq!(rat(6, -8).unwrap().to_string(), "-3/4");
    assert_eq!((2 * sym("x") * sym("y")).to_string(), "2*x*y");
    let root = Expr::pow_rational(int(2), BigRational::new(1.into(), 2.into())).unwrap();
    assert_eq!(root.to_string(), "2^(1/2)");
    let power = Expr::pow_rational(sym("x"), BigRational::new_raw(2.into(), 6.into())).unwrap();
    assert_eq!(
        power.to_string(),
        "x^(1/3) where symrs::math::real_rational_power_domain(x, 1/3)"
    );
}

#[test]
fn guarded_integers_include_their_nonzero_restriction() {
    for n in [1, 7] {
        let value = int(n).with_domain_condition(DomainCondition::NonZero(sym("x")));
        assert_eq!(value.to_string(), format!("{n} where nonzero(x)"));
    }
}

#[test]
fn display_handles_signed_magnitudes_unit_coefficients_and_huge_exponents() {
    for n in [i64::MIN, -1025, 4097, i64::MAX] {
        assert_eq!(Expr::from_i64(n).to_string(), n.to_string());
    }
    let x = sym("x");
    assert_eq!((-&x).to_string(), "-x");
    assert_eq!((int(-1) - &x).to_string(), "-1 - x");
    assert_eq!((rat(-1, 3).unwrap() * (&x + 1)).to_string(), "-1/3*(1 + x)");
    assert_eq!(
        (sym("a") + rat(-7, 9).unwrap() * &x).to_string(),
        "a - 7/9*x"
    );
    assert_eq!((int(i64::MIN) * &x).to_string(), format!("{}*x", i64::MIN));
    let huge = BigInt::one() << 120usize;
    assert_eq!(
        Expr::pow(x, -&huge).unwrap().to_string(),
        format!("x^-{huge} where nonzero(x)")
    );
}
