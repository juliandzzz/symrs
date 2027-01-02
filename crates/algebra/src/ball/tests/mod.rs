use std::collections::BTreeMap;

use super::*;
use crate::{DomainCondition, Expr, MAX_NUMERIC_RATIONAL_BITS};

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
fn binary_arithmetic_uses_the_finer_grid_without_shrinking_input_uncertainty() -> Result<()> {
    let p = BinaryPrecision::new(384).unwrap();
    let coarse = BinaryPrecision::new(53).unwrap();
    let third = RealBall::from_rational(&q(1, 3), p);
    let two = RealBall::from_integer(2, coarse);
    let unit = dyadic::unit(p);
    for (value, exact) in [
        (third.mul(&two), q(2, 3)),
        (two.mul(&third), q(2, 3)),
        (third.div(&two)?, q(1, 6)),
        (third.add(&two), q(7, 3)),
        (two.sub(&third), q(5, 3)),
    ] {
        assert_eq!(value.precision(), p);
        assert!(value.contains(&exact));
        assert_eq!(value.width(), unit);
    }
    let fine = third.rounded(p);
    let wide = ball(1, 2, 3, coarse);
    let product = wide.mul(&fine);
    assert_eq!(product.precision(), p);
    assert_eq!(product, fine.mul(&wide));
    assert!(product.contains(&(wide.lower() * fine.lower())));
    assert!(product.contains(&(wide.upper() * fine.upper())));
    assert!(product.width() < product.rounded(coarse).width());
    assert_eq!(
        RealBall::sum([two.clone(), fine.clone()], p),
        fine.add(&two)
    );
    assert_eq!(
        RealBall::dot(&[wide], std::slice::from_ref(&fine), p)?,
        product
    );

    let conv = RealBall::convolve_truncated(
        std::slice::from_ref(&two),
        std::slice::from_ref(&third),
        1,
        p,
    )?;
    let series = RealBall::exponential_sum_series([(two.clone(), third)], 2, p)?;
    for coefficient in [&conv[0], &series[1]] {
        assert_eq!(coefficient.precision(), p);
        assert!(coefficient.contains(&q(2, 3)));
        assert!(coefficient.width() <= &unit * BigInt::from(2));
    }

    let z = ComplexBall::new(fine.clone(), RealBall::from_rational(&q(1, 7), coarse));
    let factor = ComplexBall::from_real(two);
    let scaled = z.mul(&factor);
    assert_eq!(scaled.precision(), p);
    assert_eq!(scaled, factor.mul(&z));
    assert!(scaled.contains(&q(2, 3), &q(2, 7)));
    assert_eq!(scaled.real(), &fine.mul_int(2));
    assert_eq!(scaled.imaginary().width(), unit);
    assert!(scaled.div(&factor)?.encloses(&z));
    Ok(())
}

#[test]
fn direct_polynomial_evaluation_encloses_boxes_and_sparse_high_powers() {
    let p = BinaryPrecision::new(84).unwrap();
    let x = Expr::symbol("x");
    let y = Expr::symbol("y");
    let poly = crate::Polynomial::from_expr(
        &(Expr::rational(-2, 3).unwrap()
            * Expr::pow(x.clone(), 4).unwrap()
            * Expr::pow(y.clone(), 3).unwrap()
            + Expr::pow(x.clone(), 2).unwrap() * y
            + Expr::rational(7, 11).unwrap()),
    )
    .unwrap();
    let bindings = BTreeMap::from([
        (
            Symbol::new("x"),
            RealBall::from_bounds(q(-2, 3), q(4, 5), p).unwrap(),
        ),
        (
            Symbol::new("y"),
            RealBall::from_bounds(q(-7, 5), q(-1, 4), BinaryPrecision::new(48).unwrap()).unwrap(),
        ),
    ]);
    let image = evaluate_polynomial(&poly, p, &bindings, BallEvalLimits::default()).unwrap();
    assert_eq!(image.precision().bits(), 48);
    for a in [q(-2, 3), q(0, 1), q(4, 5)] {
        for b in [q(-7, 5), q(-2, 3), q(-1, 4)] {
            let exact = q(-2, 3) * a.pow(4) * b.pow(3) + a.pow(2) * b + q(7, 11);
            assert!(image.contains(&exact));
        }
    }
    let square = crate::Polynomial::from_expr(&Expr::pow(x.clone(), 2).unwrap()).unwrap();
    let image = evaluate_polynomial(&square, p, &bindings, BallEvalLimits::default()).unwrap();
    assert_eq!(image.lower(), BigRational::zero());
    assert!(image.contains(&q(16, 25)));
    let power = crate::Polynomial::from_expr(&Expr::pow(x, u32::MAX).unwrap()).unwrap();
    let point = BTreeMap::from([(Symbol::new("x"), RealBall::from_rational(&q(-1, 1), p))]);
    let image = evaluate_polynomial(&power, p, &point, BallEvalLimits::unbounded()).unwrap();
    assert_eq!(image, RealBall::from_rational(&q(-1, 1), p));
}

#[test]
fn polynomial_probes_observe_limits_and_cancellation() {
    let p = BinaryPrecision::new(64).unwrap();
    let poly = crate::Polynomial::from_expr(&Expr::pow(Expr::symbol("x"), 4096).unwrap()).unwrap();
    let bindings = BTreeMap::from([(Symbol::new("x"), RealBall::from_rational(&q(2, 1), p))]);
    let limits = BallEvalLimits::unbounded();
    for bounded in [
        limits.with_max_visits(1),
        limits.with_max_exponent(4095),
        limits.with_max_value_bits(64),
    ] {
        assert!(matches!(
            evaluate_polynomial(&poly, p, &bindings, bounded),
            Err(Error::Limit(_))
        ));
    }
    assert!(matches!(
        evaluate_polynomial(&poly, p, &BTreeMap::new(), limits),
        Err(Error::UnboundSymbol(_))
    ));
    let token = symrs_core::CancellationToken::new();
    token.cancel();
    let result =
        symrs_core::with_cancellation(&token, || evaluate_polynomial(&poly, p, &bindings, limits));
    assert!(matches!(result, Err(Error::Cancelled(_))));
}

#[test]
fn checked_ball_powers_limit_exponents_and_growing_intermediates() {
    let p = BinaryPrecision::new(32).unwrap();
    let large = BigRational::from_integer(BigInt::one() << 1024);
    let real = RealBall::from_rational(&large, p);
    let imaginary = ComplexBall::new(RealBall::zero(p), real.clone());
    let small = RealBall::from_rational(&large.recip(), p);
    let small_complex = ComplexBall::from_real(small.clone());
    let exponent = Error::Limit("power exponent");
    assert_eq!(real.pow_i32(i32::MAX), Err(exponent.clone()));
    assert_eq!(imaginary.pow_i32(i32::MAX), Err(exponent.clone()));
    assert_eq!(small.pow_i32(i32::MIN), Err(exponent.clone()));
    assert_eq!(small_complex.pow_i32(i32::MIN), Err(exponent.clone()));
    assert_eq!(real.checked_pow_u32(u32::MAX), Err(exponent.clone()));
    assert_eq!(imaginary.checked_pow_u32(u32::MAX), Err(exponent));

    let magnitude = Error::Limit("power magnitude");
    // 2^15360 fits, but 2^16384 needs one bit more than the limit.
    let boundary = BigRational::from_integer(BigInt::one() << 15360);
    assert_eq!(real.pow_i32(15), Ok(RealBall::from_rational(&boundary, p)));
    assert_eq!(real.pow_i32(16), Err(magnitude.clone()));
    assert_eq!(imaginary.pow_i32(16), Err(magnitude.clone()));
    assert_eq!(small.pow_i32(-16), Err(magnitude.clone()));
    assert_eq!(small_complex.pow_i32(-16), Err(magnitude.clone()));
    let wide = RealBall::from_bounds(q(0, 1), large, p).unwrap();
    assert_eq!(wide.pow_i32(16), Err(magnitude.clone()));

    // The accumulator can overflow even when all individual squares fit.
    let base = BigRational::from_integer(BigInt::one() << 1000);
    let axis = RealBall::from_rational(&base, p);
    let mixed = ComplexBall::new(axis.clone(), axis.clone());
    let expected = BigRational::from_integer(BigInt::one() << 16008);
    assert_eq!(
        mixed.checked_pow_u32(16),
        Ok(ComplexBall::from_rationals(&expected, &q(0, 1), p))
    );
    assert_eq!(axis.checked_pow_u32(17), Err(magnitude.clone()));
    assert_eq!(mixed.checked_pow_u32(17), Err(magnitude));
}

#[test]
fn checked_ball_powers_preserve_units_zero_and_negative_domains() {
    let p = BinaryPrecision::new(8).unwrap();
    let zero = RealBall::zero(p);
    let one = RealBall::one(p);
    assert_eq!(zero.checked_pow_u32(0), Ok(one.clone()));
    assert_eq!(zero.pow_u32(u32::MAX), zero);
    assert_eq!(one.neg().pow_i32(i32::MIN), Ok(one.clone()));
    assert_eq!(one.neg().pow_i32(i32::MAX), Ok(one.neg()));
    assert!(matches!(zero.pow_i32(i32::MIN), Err(Error::Domain(_))));
    let i = ComplexBall::new(zero, one);
    assert_eq!(i.checked_pow_u32(u32::MAX), Ok(i.neg()));
    assert_eq!(i.pow_i32(i32::MAX), Ok(i.neg()));
    let z = ComplexBall::new(RealBall::one(p), RealBall::one(p));
    assert_eq!(z.pow_i32(i32::MAX), Err(Error::Limit("power exponent")));
    assert_eq!(ComplexBall::zero(p).pow_u32(u32::MAX), ComplexBall::zero(p));
    assert!(matches!(
        ComplexBall::zero(p).pow_i32(i32::MIN),
        Err(Error::Domain(_))
    ));
}

#[test]
fn power_limits_apply_to_inputs_before_reciprocals_or_squaring() {
    let p = BinaryPrecision::new(8).unwrap();
    let huge = BigInt::one() << MAX_NUMERIC_RATIONAL_BITS;
    let tiny = BigRational::new(BigInt::one(), huge);
    let real = RealBall::from_rational(&tiny, p);
    let complex = ComplexBall::new(RealBall::one(p), real.clone());
    for exponent in [-1, 2] {
        assert_eq!(real.pow_i32(exponent), Err(Error::Limit("power magnitude")));
        assert_eq!(
            complex.pow_i32(exponent),
            Err(Error::Limit("power magnitude"))
        );
    }
    assert_eq!(real.pow_u32(0), RealBall::one(p));
    assert_eq!(complex.pow_u32(0), ComplexBall::one(p));
}

#[test]
#[should_panic(expected = "ball power exceeds resource limits")]
fn infallible_real_power_fails_fast_instead_of_allocating_unbounded_values() {
    let p = BinaryPrecision::new(8).unwrap();
    let _ = RealBall::from_rational(&q(2, 1), p).pow_u32(MAX_NUMERIC_POWER_EXPONENT + 1);
}

#[test]
#[should_panic(expected = "ball power exceeds resource limits")]
fn infallible_complex_power_fails_fast_on_bit_growth() {
    let p = BinaryPrecision::new(8).unwrap();
    let two = RealBall::from_rational(&q(2, 1), p);
    let _ = ComplexBall::from_real(two).pow_u32(16_384);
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
fn ball_biguint_powers_preserve_parity_and_magnitude_checks() {
    let p = BinaryPrecision::new(80).unwrap();
    let n = BigUint::one() << 130usize;
    let minus_one = RealBall::from_integer(-1, p);
    assert_eq!(minus_one.checked_pow_biguint(&n).unwrap(), RealBall::one(p));
    assert_eq!(
        minus_one.checked_pow_biguint(&(&n + 1u8)).unwrap(),
        minus_one
    );
    let base = RealBall::from_integer(2, p);
    assert!(matches!(base.checked_pow_biguint(&n), Err(Error::Limit(_))));
    assert_eq!(
        base.checked_pow_biguint(&BigUint::zero()).unwrap(),
        RealBall::one(p)
    );
}

#[test]
fn complex_large_powers_check_growth_and_preserve_gaussian_units() -> Result<()> {
    let p = BinaryPrecision::new(64).unwrap();
    let i = ComplexBall::new(RealBall::zero(p), RealBall::one(p));
    let n = BigUint::one() << 130usize;
    assert_eq!(i.checked_pow_biguint(&n)?, ComplexBall::one(p));
    assert_eq!(i.checked_pow_biguint(&(n.clone() + 3u8))?, i.neg());
    assert_eq!(i.checked_pow_usize(usize::MAX)?, i.neg());
    let two = ComplexBall::from_real(RealBall::from_integer(2, p));
    assert!(matches!(
        two.checked_pow_biguint(&n),
        Err(Error::Limit("power magnitude"))
    ));
    Ok(())
}

#[test]
fn complex_ratios_enclose_identities_and_reject_poles() -> Result<()> {
    let p = BinaryPrecision::new(80).unwrap();
    let z = ComplexBall::from_rationals(&q(2, 3), &q(-1, 5), p);
    let one = ComplexBall::one(p);
    for result in [
        z.tan()?.mul(&z.cot()?),
        z.sin()?.mul(&z.csc()?),
        z.cos()?.mul(&z.sec()?),
        z.tanh()?.mul(&z.coth()?),
        z.sinh()?.mul(&z.csch()?),
        z.cosh()?.mul(&z.sech()?),
    ] {
        assert!(result.encloses(&one));
        assert!(result.diameter().upper() < dyadic::unit(p) * BigInt::from(128));
    }
    let zero = ComplexBall::zero(p);
    let pole = RealBall::pi(p)?.div_int(2)?;
    let x = ComplexBall::from_real(pole.clone());
    let y = ComplexBall::new(RealBall::zero(p), pole);
    for result in [
        zero.cot(),
        zero.csc(),
        zero.coth(),
        zero.csch(),
        x.tan(),
        x.sec(),
        y.tanh(),
        y.sech(),
    ] {
        assert!(matches!(result, Err(Error::Domain(_))));
    }
    Ok(())
}

#[test]
fn ball_krawczyk_contract_excludes_disjoint_cells_without_claiming_existence() {
    let p = BinaryPrecision::new(80).unwrap();
    let zero = RealBall::zero(p);
    let one = RealBall::one(p);
    let original = [ball(-1, 1, 1, p), ball(-1, 1, 1, p)];
    let map = KrawczykBox::new(
        &original,
        &[zero.clone(), one.clone()],
        &[
            vec![one.clone(), zero.clone()],
            vec![zero.clone(), one.clone()],
        ],
        &[vec![q(1, 1), q(0, 1)], vec![q(0, 1), q(1, 1)]],
    )
    .unwrap();
    let mut candidate = original.clone();
    assert!(map.contract(&mut candidate).unwrap());
    assert_eq!(candidate, [zero, one.neg()]);
    let mut disjoint = [original[0].clone(), ball(0, 1, 1, p)];
    assert!(!map.contract(&mut disjoint).unwrap());
    assert_eq!(disjoint[0], original[0]);
    assert_eq!(
        map.contract(&mut disjoint[..1]),
        Err(Error::DimensionMismatch)
    );
    assert_eq!(map.certify(), Err(Error::NoCertificate));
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
fn caller_depth_is_exact_for_deep_balls_and_guard_operands() {
    let p = BinaryPrecision::new(32).unwrap();
    let mut expression = Expr::integer(-1);
    for depth in 1..=1024 {
        expression = Expr::apply("abs", [expression]);
        if !matches!(depth, 256 | 512 | 1024) {
            continue;
        }
        let evaluate = |expr: &Expr, max_depth| {
            evaluate_expr(
                expr,
                p,
                &BTreeMap::new(),
                BallEvalLimits::default().with_max_depth(max_depth),
            )
        };
        assert_eq!(evaluate(&expression, depth), Ok(RealBall::one(p)));
        assert_eq!(
            evaluate(&expression, depth - 1),
            Err(Error::Limit("expression depth"))
        );
        let guarded =
            Expr::integer(1).with_domain_condition(DomainCondition::NonZero(expression.clone()));
        assert_eq!(
            evaluate(&guarded, depth),
            Err(Error::Limit("expression depth"))
        );
        assert_eq!(evaluate(&guarded, depth + 1), Ok(RealBall::one(p)));
    }
}

#[test]
fn evaluator_certifies_dilogarithm_at_384_bits() -> Result<()> {
    let p = BinaryPrecision::new(384).unwrap();
    let expr = Expr::apply("PolyLog", [Expr::integer(2), Expr::rational(1, 3).unwrap()]);
    let li = enclose_expr(&expr, p)?;
    // First 128 decimal places of Σ 1/(3^k k²), truncated (not rounded).
    let digits = concat!(
        "3662132299770634876167462976642627638020634155896782205109153133",
        "4487850675214924856524934760907448269659874106313546957987090132",
    );
    let floor = digits.parse::<BigInt>().unwrap();
    let scale = BigInt::from(10).pow(128);
    assert_eq!(li.precision(), p);
    assert!(li.contains(&BigRational::new(floor.clone(), scale.clone())));
    assert!(li.contains(&BigRational::new(floor + 1, scale)));
    assert!(li.width() <= dyadic::unit(p) * BigInt::from(2));
    Ok(())
}

#[test]
fn evaluator_certifies_real_special_functions_and_aliases() -> Result<()> {
    let p = BinaryPrecision::new(80).unwrap();
    let unary = |name, n, d| enclose_expr(&Expr::apply(name, [Expr::rational(n, d).unwrap()]), p);
    let pi = RealBall::pi(p)?;
    for name in ["Gamma", "gamma"] {
        assert!(unary(name, -1, 2)?.overlaps(&pi.sqrt()?.mul_int(-2)));
    }
    for name in ["LogGamma", "ln_gamma", "lgamma"] {
        assert!(unary(name, 3, 1)?.overlaps(&RealBall::from_integer(2, p).ln()?));
    }
    for name in ["EllipticK", "elliptic_k", "EllipticE", "elliptic_e"] {
        assert!(unary(name, 0, 1)?.overlaps(&pi.div_int(2)?));
    }
    assert_eq!(unary("EllipticE", 1, 1)?, RealBall::one(p));
    for name in ["ArcCsch", "arccsch", "acsch"] {
        assert!(unary(name, -3, 1)?.sinh()?.contains(&q(-1, 3)));
    }
    for name in ["PolyLog", "polylog", "Li"] {
        let expr = Expr::apply(name, [Expr::integer(2), Expr::integer(1)]);
        assert!(enclose_expr(&expr, p)?.overlaps(&pi.pow_u32(2).div_int(6)?));
    }
    for name in ["BesselJ", "bessel_j"] {
        let expr = Expr::apply(name, [Expr::rational(1, 2).unwrap(), Expr::integer(2)]);
        let expected = RealBall::from_integer(2, p).sin()?.div(&pi.sqrt()?)?;
        let value = enclose_expr(&expr, p)?;
        assert!(value.overlaps(&expected));
        assert!(value.width() < dyadic::unit(p) * BigInt::from(16));
    }
    Ok(())
}

#[test]
fn special_functions_reject_poles_branch_cuts_and_uncertain_orders() -> Result<()> {
    let p = BinaryPrecision::new(64).unwrap();
    let zero = RealBall::zero(p);
    let one = RealBall::one(p);
    let half = one.div_int(2)?;
    let crossing = ball(-1, 1, 2, p);
    for result in [
        crossing.acsch(),
        ball(-3, -1, 2, p).gamma(),
        crossing.ln_gamma(),
        half.neg().ln_gamma(),
        ball(0, 1, 1, p).elliptic_k(),
        ball(1, 3, 2, p).elliptic_e(),
        ball(0, 2, 1, p).polylog(2),
        one.polylog(1),
        one.neg().bessel_j(&half),
        crossing.bessel_j(&half),
        zero.bessel_j(&half.neg()),
    ] {
        assert!(matches!(result, Err(Error::Domain(_))), "{result:?}");
    }
    assert_eq!(zero.bessel_j(&half)?, zero);
    assert!(
        one.neg()
            .bessel_j(&one)?
            .overlaps(&one.bessel_j(&one)?.neg())
    );
    let interval = ball(-2, 1, 1, p).polylog(2)?;
    assert!(interval.contains(&q(0, 1)));
    assert!(interval.encloses(&one.polylog(2)?));
    assert!(ComplexBall::new(one, crossing).into_real().is_err());
    Ok(())
}

#[test]
fn ordered_functions_evaluate_both_arguments_with_guards_and_limits() -> Result<()> {
    let p = BinaryPrecision::new(80).unwrap();
    let n = Expr::symbol("n");
    let x = Expr::symbol("x");
    let expr = Expr::apply("Li", [n.clone(), x.clone()]);
    let limits = BallEvalLimits::default();
    let mut bindings = BTreeMap::from([
        (
            Symbol::new("n"),
            RealBall::from_integer(2, BinaryPrecision::new(24).unwrap()),
        ),
        (Symbol::new("x"), RealBall::one(p)),
    ]);
    assert_eq!(evaluate_expr(&expr, p, &bindings, limits)?.precision(), p);
    assert!(matches!(
        evaluate_expr(&expr, p, &bindings, limits.with_max_visits(2)),
        Err(Error::Limit(_))
    ));
    bindings.insert(Symbol::new("n"), ball(1, 3, 1, p));
    assert!(matches!(
        evaluate_expr(&expr, p, &bindings, limits),
        Err(Error::Domain(_))
    ));
    let guarded = Expr::apply("gamma", [x.clone()]).with_domain_condition(
        DomainCondition::predicate("symrs::math::real_gamma_domain", [x.clone()]),
    );
    assert_eq!(
        evaluate_expr(&guarded, p, &bindings, limits)?,
        RealBall::one(p)
    );
    let gamma_guard = Expr::integer(1).with_domain_condition(DomainCondition::predicate(
        "symrs::math::real_gamma_domain",
        [Expr::integer(-2)],
    ));
    let li_guard = Expr::integer(1).with_domain_condition(DomainCondition::predicate(
        "symrs::math::real_polylog_order_one_convergence_domain",
        [x.clone()],
    ));
    for guarded in [gamma_guard, li_guard] {
        assert!(matches!(
            evaluate_expr(&guarded, p, &bindings, limits),
            Err(Error::Domain(_))
        ));
    }
    let n = n.with_domain_condition(DomainCondition::NonZero(Expr::integer(0)));
    let bessel = Expr::apply("BesselJ", [n, x]);
    assert!(matches!(
        evaluate_expr(&bessel, p, &bindings, limits),
        Err(Error::Domain(_))
    ));
    Ok(())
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
    let guarded_one = Expr::mul([x.clone(), Expr::pow(x.clone(), -1).unwrap()]);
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
fn ball_evaluator_encloses_the_real_odd_root_and_honors_power_budgets() {
    let p = BinaryPrecision::new(72).unwrap();
    let root = Expr::pow_rational(Expr::integer(-2), q(1, 3)).unwrap();
    let interval = enclose_expr(&root, p).unwrap();
    assert!(interval.is_strictly_negative());
    assert!(interval.lower().pow(3) <= q(-2, 1));
    assert!(interval.upper().pow(3) >= q(-2, 1));
    let x = Expr::symbol("x");
    let expression = Expr::pow(x, 5000).unwrap();
    let bindings = BTreeMap::from([(Symbol::new("x"), ball(3, 5, 2, p))]);
    let evaluate = |limits| evaluate_expr(&expression, p, &bindings, limits);
    let result = evaluate(BallEvalLimits::default()).unwrap();
    assert!(result.is_strictly_positive());
    assert_eq!(evaluate(BallEvalLimits::unbounded()), Ok(result));
    assert_eq!(
        evaluate(BallEvalLimits::unbounded().with_max_exponent(4999)),
        Err(Error::Limit("power exponent"))
    );
    assert_eq!(
        symrs_core::with_timeout(std::time::Duration::ZERO, || evaluate(
            BallEvalLimits::unbounded()
        )),
        Err(Error::Cancelled(symrs_core::Cancelled::timeout()))
    );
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

#[test]
fn subdivision_scales_axes_and_never_promotes_partial_covers() -> Result<()> {
    use super::subdivision::{Branch, Outcome, SubdivisionLimits, subdivide};
    let p = BinaryPrecision::new(8).unwrap();
    let axes = vec![ball(0, 1, 3, p), ball(0, 1000, 1, p)];
    let limits = SubdivisionLimits::unbounded();
    for cuts in [1, 2, 4] {
        let divisions = 1 << cuts;
        let accept = |x: &[RealBall]| -> Result<Branch<()>> {
            Ok(
                if x[0].width() <= q(1, 3 * divisions) && x[1].width() <= q(1000, divisions) {
                    Branch::Accept
                } else {
                    Branch::Split
                },
            )
        };
        let leaves = 1usize << (2 * cuts);
        assert_eq!(
            subdivide(axes.clone(), limits.with_max_depth(2 * cuts), accept)?,
            Outcome::Covered { leaves }
        );
        assert_eq!(
            subdivide(axes.clone(), limits.with_max_boxes(2 * leaves - 2), accept)?,
            Outcome::BoxLimit
        );
    }
    let outcome = subdivide(axes.clone(), limits.with_max_depth(1), |x| {
        Ok(if x[1].lower() == q(500, 1) {
            Branch::Witness(x[1].lower())
        } else {
            Branch::Split
        })
    })?;
    assert_eq!(outcome, Outcome::Witness(q(500, 1)));
    assert_eq!(
        subdivide(axes.clone(), limits.with_max_depth(0), |_| Ok(
            Branch::<()>::Split
        ))?,
        Outcome::Unresolved(axes.clone())
    );
    assert_eq!(
        subdivide(axes.clone(), limits.with_max_boxes(0), |_| Ok(
            Branch::<()>::Accept
        ))?,
        Outcome::BoxLimit
    );
    let token = symrs_core::CancellationToken::new();
    token.cancel();
    let cancelled = symrs_core::with_cancellation(&token, || {
        subdivide(axes, limits, |_| Ok(Branch::<()>::Accept))
    });
    assert!(matches!(cancelled, Err(Error::Cancelled(_))));
    Ok(())
}

#[test]
fn crossing_and_minimum_require_strict_separation() -> Result<()> {
    use super::subdivision::{increasing_crossing, strict_minimum};
    let p = BinaryPrecision::new(40).unwrap();
    let x = ball(-1, 2, 1, p);
    let derivative = RealBall::from_integer(3, p);
    let evaluate = |x: &RealBall| Ok(x.mul_int(3).sub(&RealBall::one(p)));
    let (root, ends) = increasing_crossing(&x, &derivative, evaluate)?.unwrap();
    assert!(root.contains(&q(1, 3)));
    assert!(x.strictly_encloses(&root));
    assert_eq!(strict_minimum(&ends)?, Some(0));
    assert_eq!(strict_minimum(&[x.clone(), ball(2, 4, 1, p)])?, None);
    assert_eq!(increasing_crossing(&x, &x, evaluate)?, None);
    Ok(())
}

#[test]
fn integer_scaling_large_logs_and_convolution_preserve_enclosures() -> Result<()> {
    let p = BinaryPrecision::new(80).unwrap();
    let x = ball(-2, 4, 3, p);
    assert!(x.mul_int(-7).div_int(-7)?.encloses(&x));
    assert!(x.div_int(0).is_err());
    assert_eq!(x.max(&RealBall::zero(p)), ball(0, 4, 3, p));
    assert_eq!(x.widen(&ball(-3, 1, 3, p)), ball(-5, 7, 3, p));
    let huge = RealBall::from_integer(BigInt::one() << 65535usize, p);
    assert!(
        huge.ln()?
            .overlaps(&RealBall::from_integer(2, p).ln()?.mul_int(65535))
    );
    let terms = [x, RealBall::from_integer(-2, p)];
    let product = RealBall::convolve_truncated(&terms, &terms, 4, p)?;
    assert!(product[0].encloses(&ball(-8, 16, 9, p)));
    assert!(product[1].encloses(&ball(-16, 8, 3, p)));
    assert_eq!(product[2], RealBall::from_integer(4, p));
    assert!(product[3].is_exact_zero());
    assert_eq!(
        RealBall::convolve_truncated(&terms, &terms, 1, p)?,
        product[..1]
    );
    Ok(())
}

#[test]
fn weighted_exponential_series_matches_exact_signed_coefficients() -> Result<()> {
    let p = BinaryPrecision::new(72).unwrap();
    let weight = RealBall::from_rational(&q(1, 3), p);
    let rate = RealBall::from_rational(&q(-3, 5), p);
    for len in [0, 1, 8, 64] {
        let terms = [(weight.clone(), rate.clone()), (weight.clone(), rate.neg())];
        let series = RealBall::exponential_sum_series(terms, len, p)?;
        assert_eq!(series.len(), len);
        let mut exact = q(2, 3);
        for (k, coefficient) in series.iter().enumerate() {
            if k % 2 == 0 {
                assert!(coefficient.contains(&exact));
            } else {
                assert!(coefficient.contains_zero());
            }
            exact = exact * q(3, 5) / BigInt::from(k + 1);
        }
    }
    Ok(())
}
