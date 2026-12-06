use std::collections::BTreeMap;

use super::*;
use crate::{DomainCondition, Expr};

#[test]
fn ball_arithmetic_rounds_each_bound_outward_at_the_selected_grid() {
    let p = BinaryPrecision::new(4).unwrap();
    let a = RealBall::from_rational(&q(1, 3), p);
    let b = RealBall::from_rational(&q(-5, 7), p);
    for (enclosure, exact) in [
        (a.add(&b), q(1, 3) + q(-5, 7)),
        (a.sub(&b), q(1, 3) - q(-5, 7)),
        (a.mul(&b), q(1, 3) * q(-5, 7)),
        (a.div(&b).unwrap(), q(1, 3) / q(-5, 7)),
        (b.recip().unwrap(), q(-7, 5)),
        (b.pow_u32(5), q(-5, 7).pow(5)),
        (b.pow_i32(-4).unwrap(), q(-5, 7).pow(-4)),
    ] {
        assert!(enclosure.contains(&exact));
        assert!((enclosure.lower() * BigInt::from(16)).is_integer());
        assert!((enclosure.upper() * BigInt::from(16)).is_integer());
    }
    assert_eq!(a.add(&RealBall::zero(p)).width(), q(1, 16));
    let tiny = RealBall::from_rational(&q(1, 1_000), p);
    assert!(tiny.div(&tiny).unwrap().contains(&BigRational::one()));
    let x = ball(-2, 3, 5, p);
    assert!(x.recip().is_err());
    assert!(x.pow_i32(-2).is_err());
    assert!(x.pow_u32(2).contains(&q(9, 25)));
    assert_eq!(x.pow_u32(2).lower(), BigRational::zero());
    let terms = [a.clone(), b.clone()];
    assert!(RealBall::sum(terms.clone(), p).contains(&(q(1, 3) + q(-5, 7))));
    assert!(
        RealBall::dot(&terms, &terms, p)
            .unwrap()
            .contains(&(q(1, 9) + q(25, 49)))
    );
    assert!(RealBall::dot(&terms, &[], p).is_err());
}

#[test]
fn ball_interval_arithmetic_contains_all_rational_samples() {
    let p = BinaryPrecision::new(7).unwrap();
    let x = ball(-4, 3, 7, p);
    let y = ball(1, 5, 9, p);
    let sum = x.add(&y);
    let difference = x.sub(&y);
    let product = x.mul(&y);
    let ratio = x.div(&y).unwrap();
    let square = x.pow_u32(2);
    let cube = x.pow_u32(3);
    for i in -4..=3 {
        let a = q(i, 7);
        assert!(square.contains(&a.pow(2)));
        assert!(cube.contains(&a.pow(3)));
        for j in 1..=5 {
            let b = q(j, 9);
            assert!(sum.contains(&(&a + &b)));
            assert!(difference.contains(&(&a - &b)));
            assert!(product.contains(&(&a * &b)));
            assert!(ratio.contains(&(&a / &b)));
        }
    }
}

#[test]
fn ball_set_operations_preserve_exact_closed_boundaries() {
    let p = BinaryPrecision::new(2).unwrap();
    let a = ball(-3, 1, 7, p);
    let b = ball(1, 5, 7, p);
    assert!(a.contains_zero());
    assert!(b.is_strictly_positive());
    assert!(b.neg().is_strictly_negative());
    assert!(a.overlaps(&b));
    assert!(a.disjoint(&ball(2, 5, 7, p)));
    assert_eq!(a.intersect(&b), Some(RealBall::from_rational(&q(1, 7), p)));
    let hull = a.hull(&b);
    assert_eq!(hull, ball(-3, 5, 7, p));
    assert!(hull.encloses(&a));
    assert!(!hull.strictly_encloses(&a));
    assert_eq!(a.diameter(), q(4, 7));
    assert!(RealBall::from_midpoint_radius(q(0, 1), q(-1, 1), p).is_err());
    assert!(RealBall::from_bounds(q(1, 1), q(0, 1), p).is_err());
}

#[test]
fn ball_sqrt_and_high_precision_adapter_distinguish_exact_values_from_rounding() {
    let p = BinaryPrecision::new(128).unwrap();
    let root = RealBall::from_rational(&q(2, 1), p).sqrt().unwrap();
    assert_sqrt_two(&root);
    assert_eq!(
        root.width(),
        BigRational::new(1.into(), BigInt::one() << 128)
    );
    assert_eq!(
        RealBall::from_rational(&q(81, 64), p)
            .sqrt()
            .unwrap()
            .lower(),
        q(9, 8)
    );
    assert!(ball(-1, 4, 1, p).sqrt().is_err());
    let stored = HighPrecisionReal::from_rational(&q(1, 3), p).unwrap();
    let ball = RealBall::from(&stored);
    assert_eq!(ball.lower(), stored.to_rational());
    assert!(!ball.contains(&q(1, 3)));
}

#[test]
fn ball_newton_proves_sqrt_two_and_rejects_bad_boxes() {
    let p = BinaryPrecision::new(80).unwrap();
    let two = RealBall::from_rational(&q(2, 1), p);
    let f = |x: &RealBall| Ok(x.pow_u32(2).sub(&two));
    let jacobian = |x: &RealBall| Ok(two.mul(x));
    let enclosure = certify_unique_root_1d(&ball(14, 15, 10, p), f, jacobian).unwrap();
    assert_sqrt_two(&enclosure);
    assert!(enclosure.width() < q(1, 100));
    assert!(certify_unique_root_1d(&ball(3, 4, 1, p), f, jacobian).is_err());
    assert!(certify_unique_root_1d(&ball(-2, 2, 1, p), f, jacobian).is_err());
}

#[test]
fn ball_krawczyk_proves_coupled_algebraic_root_and_rejects_singular_preconditioner() {
    let p = BinaryPrecision::new(80).unwrap();
    let two = RealBall::from_rational(&q(2, 1), p);
    let three = RealBall::from_rational(&q(3, 1), p);
    let x = ball(14, 15, 10, p);
    let y = ball(15, 16, 10, p);
    let region = [x, y];
    let f = |x: &[RealBall]| Ok(vec![x[0].pow_u32(2).sub(&two), x[0].add(&x[1]).sub(&three)]);
    let jacobian = |x: &[RealBall]| {
        Ok(vec![
            vec![two.mul(&x[0]), RealBall::zero(p)],
            vec![RealBall::one(p); 2],
        ])
    };
    let c = [vec![q(10, 29), q(0, 1)], vec![q(-10, 29), q(1, 1)]];
    let result = certify_unique_root_nd(&region, &c, f, jacobian).unwrap();
    assert_sqrt_two(&result[0]);
    assert_sqrt_two(&three.sub(&result[1]));
    let singular = vec![vec![BigRational::zero(); 2]; 2];
    assert_eq!(
        certify_unique_root_nd(&region, &singular, f, jacobian),
        Err(Error::NoCertificate)
    );
    let wrong = [ball(2, 3, 1, p), ball(0, 1, 1, p)];
    assert_eq!(
        certify_unique_root_nd(&wrong, &c, f, jacobian),
        Err(Error::NoCertificate)
    );
}

#[test]
fn ball_evaluator_encloses_real_values_and_preserves_domain_restrictions() {
    let p = BinaryPrecision::new(80).unwrap();
    let x = Expr::symbol("x");
    let square = Expr::pow(x.clone(), 2).unwrap();
    let expression = Expr::add([square, Expr::apply("sqrt", [Expr::integer(2)])]);
    let name = Symbol::new("x");
    let mut bindings = BTreeMap::from([(name.clone(), ball(-1, 1, 3, p))]);
    let limits = BallEvalLimits::default();
    let result = evaluate_expr(&expression, p, &bindings, limits).unwrap();
    assert_sqrt_two(&result);
    assert!((result.upper() - q(1, 9)).pow(2) >= q(2, 1));
    let guarded_one = Expr::pow(x.clone(), 0).unwrap();
    assert!(matches!(
        evaluate_expr(&guarded_one, p, &bindings, limits),
        Err(Error::Domain(_))
    ));
    bindings.insert(name, ball(1, 2, 3, p));
    assert_eq!(
        evaluate_expr(&guarded_one, p, &bindings, limits).unwrap(),
        RealBall::one(p)
    );
    assert!(matches!(
        evaluate_expr(&expression, p, &bindings, limits.with_max_visits(1)),
        Err(Error::Limit(_))
    ));
    assert!(matches!(enclose_expr(&x, p), Err(Error::UnboundSymbol(_))));
    let guarded = Expr::integer(0).with_domain_condition(DomainCondition::predicate("opaque", []));
    assert!(matches!(
        enclose_expr(&guarded, p),
        Err(Error::UnsupportedExpression(_))
    ));
}

#[test]
fn ball_evaluator_encloses_the_real_odd_root_and_rejects_excessive_powers() {
    let p = BinaryPrecision::new(72).unwrap();
    let root = Expr::pow_rational(Expr::integer(-2), q(1, 3)).unwrap();
    let interval = enclose_expr(&root, p).unwrap();
    assert!(interval.is_strictly_negative());
    assert!(interval.lower().pow(3) <= q(-2, 1));
    assert!(interval.upper().pow(3) >= q(-2, 1));
    let x = Expr::symbol("x");
    let expression = Expr::pow(x, 5000).unwrap();
    let bindings = BTreeMap::from([(Symbol::new("x"), ball(3, 5, 2, p))]);
    assert!(matches!(
        evaluate_expr(&expression, p, &bindings, BallEvalLimits::default()),
        Err(Error::Limit("power exponent"))
    ));
}

#[test]
fn ball_evaluator_certifies_periodic_ratios_and_rejects_interior_poles() {
    let p = BinaryPrecision::new(72).unwrap();
    let quarter_pi = Expr::mul([
        Expr::from_normalized_rational(q(1, 4)),
        Expr::exact_constant(symrs_core::ExactConstant::Pi),
    ]);
    for head in ["tan", "cot"] {
        let result = enclose_expr(&Expr::apply(head, [quarter_pi.clone()]), p).unwrap();
        assert!(result.contains(&q(1, 1)));
        assert!(result.width() < q(1, 1_000));
    }
    for head in ["sec", "csc"] {
        let result = enclose_expr(&Expr::apply(head, [quarter_pi.clone()]), p).unwrap();
        assert_sqrt_two(&result);
    }
    let x = Expr::symbol("x");
    for (head, interval) in [
        ("tan", ball(1, 2, 1, p)),
        ("sec", ball(1, 2, 1, p)),
        ("cot", ball(-1, 1, 3, p)),
        ("csc", ball(-1, 1, 3, p)),
        ("coth", ball(-1, 1, 3, p)),
        ("csch", ball(-1, 1, 3, p)),
    ] {
        let expression = Expr::apply(head, [x.clone()]);
        let bindings = BTreeMap::from([(Symbol::new("x"), interval)]);
        assert!(
            matches!(
                evaluate_expr(&expression, p, &bindings, BallEvalLimits::default()),
                Err(Error::Domain(_))
            ),
            "{head}"
        );
    }
}

#[test]
fn ball_evaluator_certifies_inverse_hyperbolic_endpoints_and_inherited_guards() {
    let p = BinaryPrecision::new(72).unwrap();
    let log_two = Expr::apply("log", [Expr::integer(2)]);
    let values = [
        ("tanh", q(3, 5)),
        ("coth", q(5, 3)),
        ("sech", q(4, 5)),
        ("csch", q(4, 3)),
    ];
    for (head, expected) in &values {
        let result = enclose_expr(&Expr::apply(head, [log_two.clone()]), p).unwrap();
        assert!(result.contains(expected), "{head}");
        assert!(result.width() < q(1, 1_000), "{head}");
    }

    let reference = enclose_expr(&log_two, BinaryPrecision::new(112).unwrap()).unwrap();
    for (head, argument) in [
        ("ArcSinh", q(3, 4)),
        ("asinh", q(3, 4)),
        ("ArcCosh", q(5, 4)),
        ("acosh", q(5, 4)),
        ("ArcTanh", q(3, 5)),
        ("atanh", q(3, 5)),
        ("ArcCoth", q(5, 3)),
        ("acoth", q(5, 3)),
        ("ArcSech", q(4, 5)),
    ] {
        let expression = Expr::apply(head, [Expr::from_normalized_rational(argument)]);
        assert!(
            enclose_expr(&expression, p).unwrap().encloses(&reference),
            "{head}"
        );
    }
    let x = Expr::symbol("x");
    let negative_acoth = Expr::arccoth(x.clone());
    let bindings = BTreeMap::from([(Symbol::new("x"), ball(-7, -5, 3, p))]);
    let result = evaluate_expr(&negative_acoth, p, &bindings, BallEvalLimits::default()).unwrap();
    assert!(result.encloses(&reference.neg()));
    assert!(result.is_strictly_negative());

    for (value, interval) in [
        (Expr::arctanh(x.clone()), ball(0, 1, 1, p)),
        (Expr::arccoth(x.clone()), ball(-2, 2, 1, p)),
    ] {
        let bindings = BTreeMap::from([(Symbol::new("x"), interval)]);
        let erased_value = Expr::mul([Expr::integer(0), value]);
        assert!(matches!(
            evaluate_expr(&erased_value, p, &bindings, BallEvalLimits::default()),
            Err(Error::Domain(_))
        ));
    }
    assert!(matches!(ball(0, 2, 1, p).acosh(), Err(Error::Domain(_))));
    assert!(matches!(ball(-2, 0, 1, p).asech(), Err(Error::Domain(_))));
    assert_eq!(RealBall::one(p).acosh().unwrap(), RealBall::zero(p));
}

#[test]
fn ball_evaluator_certifies_principal_inverse_circular_values_at_boundaries() {
    let p = BinaryPrecision::new(72).unwrap();
    let proof = BinaryPrecision::new(112).unwrap();
    let pi = RealBall::pi(proof).unwrap();
    let half_pi = pi.mul(&RealBall::from_rational(&q(1, 2), proof));
    for (head, x, expected) in [
        ("ArcSin", 1, half_pi.clone()),
        ("ArcCos", -1, pi.clone()),
        ("ArcCot", 0, half_pi.clone()),
        ("ArcSec", -1, pi),
        ("ArcCsc", -1, half_pi.neg()),
    ] {
        let expression = Expr::apply(head, [Expr::integer(x)]);
        assert!(
            enclose_expr(&expression, p).unwrap().encloses(&expected),
            "{head}"
        );
    }
    assert!(matches!(ball(0, 2, 1, p).acos(), Err(Error::Domain(_))));
    assert!(matches!(ball(1, 3, 2, p).asec(), Err(Error::Domain(_))));
}

#[test]
fn ball_evaluator_certifies_product_log_brackets_on_the_principal_branch() {
    let p = BinaryPrecision::new(80).unwrap();
    let proof = BinaryPrecision::new(144).unwrap();
    for x in [
        q(-3_678_794_411_714_423, 10_000_000_000_000_000),
        q(-1, 4),
        q(2, 1),
    ] {
        let expression = Expr::apply("ProductLog", [Expr::from_normalized_rational(x.clone())]);
        let result = enclose_expr(&expression, p).unwrap();
        let lo = RealBall::from_rational(&result.lower(), proof);
        let hi = RealBall::from_rational(&result.upper(), proof);
        assert!(lo.lower() >= q(-1, 1));
        assert!(lo.mul(&lo.exp().unwrap()).upper() <= x, "{x}");
        assert!(hi.mul(&hi.exp().unwrap()).lower() >= x, "{x}");
        assert!(result.width() < q(1, 1_000_000), "{x}");
    }
    let crossing = Expr::apply("ProductLog", [Expr::symbol("x")]);
    let bindings = BTreeMap::from([(Symbol::new("x"), ball(-3, 0, 8, p))]);
    assert!(matches!(
        evaluate_expr(&crossing, p, &bindings, BallEvalLimits::default()),
        Err(Error::Domain(_))
    ));
    let branch = Expr::integer(0);
    let e = Expr::exact_constant(symrs_core::ExactConstant::EulerNumber);
    let expression = Expr::apply("ProductLog", [branch, e]);
    assert!(enclose_expr(&expression, p).unwrap().contains(&q(1, 1)));
    assert!(matches!(
        enclose_expr(
            &Expr::apply(
                "ProductLog",
                [Expr::integer(-1), Expr::from_normalized_rational(q(-1, 4))]
            ),
            p
        ),
        Err(Error::UnsupportedExpression(_))
    ));
    for (x, expected) in [(0, false), (1, true)] {
        let root = Expr::apply("LambertW", [Expr::integer(x)]);
        let nested = Expr::apply("sin", [root]);
        let guarded = Expr::integer(1).with_domain_condition(DomainCondition::NonZero(nested));
        assert_eq!(enclose_expr(&guarded, p).is_ok(), expected);
    }
}

#[test]
fn ball_evaluator_certifies_real_rational_power_and_sign_guards() {
    let p = BinaryPrecision::new(80).unwrap();
    let radical = Expr::pow_rational(Expr::integer(2), q(1, 2)).unwrap();
    let nested_cube_root = Expr::pow_rational(Expr::integer(1) + &radical, q(1, 3)).unwrap();
    let enclosure = enclose_expr(&nested_cube_root, p).unwrap();
    assert!(enclosure.is_strictly_positive());
    assert!(enclosure.lower().pow(3) <= q(3, 1));

    let x = Expr::symbol("x");
    let sqrt_x = Expr::pow_rational(x.clone(), q(1, 2)).unwrap();
    let pos = BTreeMap::from([(Symbol::new("x"), ball(1, 4, 1, p))]);
    let neg = BTreeMap::from([(Symbol::new("x"), ball(-1, 1, 1, p))]);
    assert!(evaluate_expr(&sqrt_x, p, &pos, BallEvalLimits::default()).is_ok());
    assert!(matches!(
        evaluate_expr(&sqrt_x, p, &neg, BallEvalLimits::default()),
        Err(Error::Domain(_))
    ));

    let inv_cbrt = Expr::pow_rational(x.clone(), q(-1, 3)).unwrap();
    let neg_nonzero = BTreeMap::from([(Symbol::new("x"), ball(-8, -1, 1, p))]);
    assert!(evaluate_expr(&inv_cbrt, p, &neg_nonzero, BallEvalLimits::default()).is_ok());
    assert!(matches!(
        evaluate_expr(&inv_cbrt, p, &neg, BallEvalLimits::default()),
        Err(Error::Domain(_))
    ));
}

fn q(n: i64, d: i64) -> BigRational {
    BigRational::new(n.into(), d.into())
}

fn ball(lo: i64, hi: i64, d: i64, p: BinaryPrecision) -> RealBall {
    RealBall::from_bounds(q(lo, d), q(hi, d), p).unwrap()
}

fn assert_sqrt_two(root: &RealBall) {
    assert!(root.is_strictly_positive());
    assert!(root.lower().pow(2) <= q(2, 1));
    assert!(root.upper().pow(2) >= q(2, 1));
}
