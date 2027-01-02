//! End-to-end expressions, including guards on non-final arguments.

use super::*;

fn q(n: i32, d: i32) -> Expr {
    Expr::rational(n, d).unwrap()
}

#[test]
fn guarded_polylog_requires_the_entire_rectangle_inside_the_open_disk() -> Result<()> {
    let p = BinaryPrecision::new(256).unwrap();
    let guard =
        |z| DomainCondition::predicate("symrs::math::polylog_power_series_convergence_domain", [z]);
    let z = q(1, 3) + Expr::apply("I", []) * q(1, 5);
    let polylog = Expr::apply("PolyLog", [Expr::integer(2), z.clone()])
        .with_domain_condition(guard(z.clone()));
    let expected = evaluate_complex_expr(&z, p)?.polylog(2)?;
    assert!(evaluate_complex_expr(&polylog, p)?.overlaps(&expected));
    let unit = Expr::integer(1).with_domain_condition(guard(Expr::symbol("z")));
    let check = |re_hi: i32| {
        let re = RealBall::from_bounds(
            BigRational::zero(),
            BigRational::new(re_hi.into(), 5.into()),
            p,
        )?;
        let im = RealBall::from_rational(&BigRational::new(4.into(), 5.into()), p);
        let bindings = BTreeMap::from([(Symbol::new("z"), ComplexBall::new(re, im))]);
        evaluate_complex_expr_with_limits(&unit, p, &bindings, BallEvalLimits::default())
    };
    assert_eq!(check(2)?, ComplexBall::one(p));
    assert!(matches!(check(3), Err(Error::Domain(_))));
    assert!(matches!(check(4), Err(Error::Domain(_))));
    Ok(())
}

#[test]
fn complex_special_expressions_enclose_series_and_reflection_values() -> Result<()> {
    let p = BinaryPrecision::new(144).unwrap();
    let i = Expr::apply("I", []);
    let z = Expr::add([Expr::integer(1), i.clone()]);
    let w = Expr::add([q(1, 2), Expr::mul([q(1, 3), i])]);
    let scale = BigInt::from(10).pow(34);
    for (expr, re, im) in [
        (
            Expr::apply("PolyLog", [Expr::integer(2), w]),
            "5199080036188216996638007958075200",
            "4454059900688064095457747778229262",
        ),
        (
            Expr::apply("sin", [z.clone()]),
            "12984575814159772948260423658078156",
            "6349639147847361082550822029915097",
        ),
        (
            Expr::apply("erf", [z.clone()]),
            "13161512816979476448802710802436703",
            "1904534692378346862841088619691624",
        ),
    ] {
        let image = evaluate_complex_expr(&expr, p)?;
        for (coordinate, expected) in [(image.real(), re), (image.imaginary(), im)] {
            for endpoint in [coordinate.lower(), coordinate.upper()] {
                assert_eq!(
                    (endpoint * &scale).to_integer().to_string(),
                    expected,
                    "{expr}"
                );
            }
        }
    }
    let gamma = evaluate_complex_expr(&Expr::apply("Gamma", [z]), p)?;
    let pi = RealBall::pi(p)?;
    assert!(gamma.norm_squared().overlaps(&pi.div(&pi.sinh()?)?));
    assert!(gamma.imaginary().is_strictly_negative());
    Ok(())
}

#[test]
fn real_and_complex_hypergeometric_and_error_heads_agree() -> Result<()> {
    let p = BinaryPrecision::new(96).unwrap();
    let x = RealBall::one(p).div_int(2)?;
    for (name, value) in [("erf", x.erf()?), ("Erfc", x.erfc()?), ("Erfi", x.erfi()?)] {
        let expr = Expr::apply(name, [q(1, 2)]);
        assert_eq!(enclose_expr(&expr, p)?, value);
        assert_eq!(
            evaluate_complex_expr(&expr, p)?,
            ComplexBall::from_real(value)
        );
    }
    assert!(x.erf()?.add(&x.erfc()?).contains(&BigRational::one()));
    let a = [x.clone(), x.clone()];
    let expected = x.hypergeometric_pfq(&a, &[RealBall::one(p)])?;
    assert!(
        expected
            .mul(&RealBall::pi(p)?)
            .overlaps(&x.elliptic_k()?.mul_int(2))
    );
    let one = Expr::integer(1);
    let fixed = Expr::apply(
        "Hypergeometric2F1",
        [q(1, 2), q(1, 2), one.clone(), q(1, 2)],
    );
    let general = Expr::apply(
        "HypergeometricPFQ",
        [
            Expr::integer(2),
            one.clone(),
            q(1, 2),
            q(1, 2),
            one.clone(),
            q(1, 2),
        ],
    );
    for expr in [fixed, general] {
        assert_eq!(enclose_expr(&expr, p)?, expected);
        assert_eq!(
            evaluate_complex_expr(&expr, p)?,
            ComplexBall::from_real(expected.clone())
        );
    }
    let exp = Expr::apply("Hypergeometric1F1", [one.clone(), one, q(1, 2)]);
    assert!(enclose_expr(&exp, p)?.overlaps(&x.exp()?));
    let cosh = Expr::apply("Hypergeometric0F1", [q(1, 2), q(1, 4)]);
    assert!(enclose_expr(&cosh, p)?.overlaps(&RealBall::one(p).cosh()?));
    Ok(())
}

#[test]
fn complex_guards_powers_and_limits_cover_every_component() -> Result<()> {
    let p = BinaryPrecision::new(80).unwrap();
    let z = Expr::symbol("z");
    let i = ComplexBall::new(RealBall::zero(p), RealBall::one(p));
    let bindings = BTreeMap::from([(Symbol::new("z"), i.clone())]);
    let eval = |expr, limits| evaluate_complex_expr_with_limits(&expr, p, &bindings, limits);
    let limits = BallEvalLimits::unbounded();
    let reciprocal = Expr::pow(z.clone(), -1).unwrap();
    assert_eq!(eval(reciprocal, limits)?, i.neg());
    let root = Expr::apply("principal_power", [Expr::integer(-1), q(1, 2)]);
    assert_eq!(eval(root, limits)?, i);
    let power = Expr::pow(z.clone(), 4).unwrap();
    assert!(matches!(
        eval(power, limits.with_max_exponent(3)),
        Err(Error::Limit(_))
    ));
    let guarded = Expr::integer(1).with_domain_condition(DomainCondition::predicate(
        REAL_POSITIVE_DOMAIN_PREDICATE,
        [z.clone()],
    ));
    assert!(matches!(eval(guarded, limits), Err(Error::Domain(_))));
    let bad = Expr::integer(1).with_domain_condition(DomainCondition::NonZero(Expr::integer(0)));
    for expr in [
        Expr::integer(1).with_domain_condition(DomainCondition::predicate(
            "symrs::math::hypergeometric_lower_parameters_regular",
            [Expr::integer(1), Expr::integer(-2)],
        )),
        Expr::apply("Hypergeometric1F1", [bad, Expr::integer(1), z.clone()]),
        Expr::apply("Hypergeometric0F1", [Expr::integer(-1), z.clone()]),
        Expr::apply(
            "HypergeometricPFQ",
            [Expr::integer(2), Expr::integer(1), z.clone()],
        ),
        Expr::apply("Gamma", [Expr::integer(0)]),
    ] {
        assert!(matches!(eval(expr, limits), Err(Error::Domain(_))));
    }
    let expr = Expr::apply("PolyLog", [Expr::integer(2), Expr::mul([z, q(1, 2)])]);
    for budget in [
        limits.with_max_depth(1),
        limits.with_max_visits(4),
        limits.with_max_value_bits(1),
    ] {
        assert!(matches!(eval(expr.clone(), budget), Err(Error::Limit(_))));
    }
    let cancelled = symrs_core::with_timeout(std::time::Duration::ZERO, || eval(expr, limits));
    assert!(matches!(cancelled, Err(Error::Cancelled(_))));
    Ok(())
}
