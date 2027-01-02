//! Public registry contracts and exact checks against independent value kernels.

use std::collections::HashMap;

use num_bigint::BigInt;
use num_rational::BigRational as Q;
use num_traits::{One, Zero};
use symrs_algebra::{UniPolynomial, high_precision::BinaryPrecision};

use crate::math::holonomic::analytic::{Point, continue_frobenius, continue_solution};
use crate::math::holonomic::{HolonomicFunction, HolonomicLimits};
use crate::math::special::{self, orthogonal_polynomials as orthogonal};
use crate::{CancellationToken, Symbol, substitute, with_cancellation};

use super::*;

fn x() -> Expr {
    Expr::symbol("x")
}
fn q(n: i64, d: i64) -> Q {
    Q::new(n.into(), d.into())
}
fn integer(n: i64) -> Expr {
    Expr::integer(n)
}
fn call(head: &str, parameters: &[Expr]) -> Expr {
    Expr::apply(head, parameters.iter().cloned().chain([x()]))
}

fn differential(head: &str, parameters: &[Expr]) -> DifferentialOreOperator {
    let result = FunctionRegistry::builtins()
        .annihilator(&call(head, parameters))
        .unwrap();
    let Some(OreOperator::Differential(op)) = result else {
        panic!("expected equation for {head}")
    };
    assert!(!op.is_zero());
    op
}

#[test]
fn custom_specs_are_scoped_and_preserve_guards_across_all_hooks() -> Result<()> {
    struct Product;
    impl CustomFunctionSpec for Product {
        fn head(&self) -> &str {
            "example::product"
        }
        fn arity(&self) -> RangeInclusive<usize> {
            2..=2
        }
        fn branch_guards(&self, args: &[Expr]) -> Result<Vec<DomainCondition>> {
            Ok(vec![DomainCondition::NonZero(args[0].clone())])
        }
        fn partial_derivative(&self, args: &[Expr], index: usize) -> Result<Option<Expr>> {
            Ok(Some(args[1 - index].clone()))
        }
        fn evaluate(&self, args: &[ComplexBall]) -> Result<Option<ComplexBall>> {
            Ok(Some(args[0].mul(&args[1])))
        }
        fn annihilator(&self, _: &[Expr]) -> Result<Option<OreOperator>> {
            Ok(Some(OreOperator::Differential(
                DifferentialOreOperator::from_terms([(0, 2, Q::one())])?,
            )))
        }
        fn leading_term(&self, args: &[Expr]) -> Result<Option<Expr>> {
            Ok(Some(Expr::mul(args.iter().cloned())))
        }
    }
    let mut registry = FunctionRegistry::builtins().clone();
    registry.register(Product)?;
    assert!(matches!(
        registry.register(Product),
        Err(FunctionError::Duplicate(_))
    ));
    let a = Expr::symbol("a");
    let source = DomainCondition::predicate("example::source", [x()]);
    let expr = call(Product.head(), std::slice::from_ref(&a)).with_domain_condition(source.clone());
    let guards = [DomainCondition::NonZero(a.clone()), source];
    assert!(FunctionRegistry::builtins().with_guards(&expr)?.is_none());
    assert_eq!(
        registry.with_guards(&expr)?,
        Some(expr.with_conditions(guards.clone()))
    );
    assert_eq!(
        registry.partial_derivative(&expr, 0)?,
        Some(x().with_conditions(guards.clone()))
    );
    assert_eq!(
        registry.partial_derivative(&expr, 1)?,
        Some(a.with_conditions(guards.clone()))
    );
    assert_eq!(
        registry.leading_term(&expr)?,
        Some(Expr::mul([a, x()]).with_conditions(guards))
    );
    assert!(matches!(
        registry.partial_derivative(&expr, 2),
        Err(FunctionError::ArgumentIndex { .. })
    ));
    assert!(matches!(
        registry.annihilator(&call(Product.head(), &[])),
        Err(FunctionError::Arity { .. })
    ));
    assert!(matches!(
        registry.annihilator(&expr)?,
        Some(OreOperator::Differential(_))
    ));
    let one = ComplexBall::one(BinaryPrecision::new(96).unwrap());
    assert_eq!(
        registry.evaluate(Product.head(), &[one.clone(), one.clone()])?,
        Some(one)
    );
    Ok(())
}

#[test]
fn orthogonal_equations_kill_independently_constructed_polynomials() {
    let symbol = Symbol::new("x");
    let n = 12;
    let a = Expr::rational(2, 3).unwrap();
    let b = Expr::rational(-5, 7).unwrap();
    let cases = [
        (
            "LegendreP",
            vec![],
            orthogonal::legendre_polynomial(n, &symbol),
        ),
        (
            "ChebyshevT",
            vec![],
            orthogonal::chebyshev_t_polynomial(n, &symbol),
        ),
        (
            "ChebyshevU",
            vec![],
            orthogonal::chebyshev_u_polynomial(n, &symbol),
        ),
        (
            "HermiteH",
            vec![],
            orthogonal::hermite_h_polynomial(n, &symbol),
        ),
        (
            "HermiteHe",
            vec![],
            orthogonal::hermite_he_polynomial(n, &symbol),
        ),
        (
            "LaguerreL",
            vec![],
            orthogonal::laguerre_l_polynomial(n, &symbol),
        ),
        (
            "LaguerreL",
            vec![a.clone()],
            orthogonal::associated_laguerre_polynomial(n, &a, &symbol),
        ),
        (
            "GegenbauerC",
            vec![a.clone()],
            orthogonal::gegenbauer_c(n, &a, &x()),
        ),
        (
            "JacobiP",
            vec![a.clone(), b.clone()],
            orthogonal::jacobi_p(n, &a, &b, &x()),
        ),
    ];
    for (name, mut extra, polynomial) in cases {
        extra.insert(0, Expr::integer(n));
        let op = differential(name, &extra);
        let p = UniPolynomial::from_expr(&polynomial.unwrap(), &symbol, n).unwrap();
        assert_eq!(p.degree(), Some(n));
        assert!(
            op.apply_to_polynomial(p.coefficients()).unwrap().is_empty(),
            "{name}"
        );
    }
}

#[test]
fn fixed_order_equations_stay_sparse_for_enormous_indices() {
    for bits in [128, 1024, 8192, 32768] {
        let n = BigInt::one() << bits as usize;
        for (head, count, value) in [
            ("BesselJ", 4, -(&n * &n)),
            ("LegendreP", 4, &n * (&n + 1)),
            ("HermiteH", 3, &n * 2),
        ] {
            let op = differential(head, &[Expr::integer(n.clone())]);
            assert_eq!(op.terms().count(), count);
            assert_eq!(
                op.terms().find(|&(i, j, _)| i + j == 0).unwrap().2,
                &Q::from_integer(value)
            );
        }
    }
}

#[test]
fn holonomic_closure_accepts_registered_equations_without_conversion() {
    let limits = HolonomicLimits::unbounded();
    let j = HolonomicFunction::new(
        differential("BesselJ", &[integer(0)]),
        vec![Q::one()],
        limits,
    )
    .unwrap();
    let e = HolonomicFunction::new(differential("erf", &[]), vec![Q::zero(), Q::one()], limits)
        .unwrap();
    let product = j.mul(&e).unwrap();
    assert_eq!(
        product.coefficients(6).unwrap(),
        [
            Q::zero(),
            Q::one(),
            Q::zero(),
            q(-7, 12),
            Q::zero(),
            q(191, 960)
        ]
    );
    assert_eq!(
        j.annihilator(),
        HolonomicFunction::bessel_j(0, limits)
            .unwrap()
            .annihilator()
    );
    assert_eq!(
        e.annihilator(),
        HolonomicFunction::erf(limits).unwrap().1.annihilator()
    );
}

#[test]
fn regular_and_singular_continuation_agree_with_certified_evaluators() -> Result<()> {
    let registry = FunctionRegistry::builtins();
    let p = BinaryPrecision::new(128).unwrap();
    let zero = ComplexBall::zero(p);
    let one = ComplexBall::one(p);
    let end = Point::new(q(1, 2), q(1, 4));
    let z = ComplexBall::from_rationals(&end.re, &end.im, p);
    let path = [Point::from(Q::zero()), end];
    let two = one.add(&one);
    let initial = [zero.clone(), two.div(&ComplexBall::pi(p)?.sqrt())?];
    let erf = continue_solution(&differential("Erf", &[]), &path, &initial, p)?;
    let half_pi = ComplexBall::pi(p)?.div(&two)?;
    let complete = special::elliptic::complete_elliptic_k(x())?;
    let op = differential("EllipticK", &[]);
    assert_eq!(
        registry.annihilator(&complete)?,
        Some(OreOperator::Differential(op.clone()))
    );
    let k = continue_frobenius(&op, &path, &Q::zero(), &[half_pi, zero.clone()], p)?;
    let j = continue_frobenius(
        &differential("BesselJ", &[integer(0)]),
        &path,
        &Q::zero(),
        &[one, zero.clone()],
        p,
    )?;
    for (value, reference) in [
        (&erf[0], registry.evaluate("erf", std::slice::from_ref(&z))?),
        (
            &k[0],
            registry.evaluate("EllipticK", std::slice::from_ref(&z))?,
        ),
        (&j[0], registry.evaluate("BesselJ", &[zero, z])?),
    ] {
        let reference = reference.unwrap();
        assert!(value.overlaps(&reference), "{value:?} misses {reference:?}");
        for ball in [value, &reference] {
            assert!(
                ball.real().width() + ball.imaginary().width()
                    < Q::new(1.into(), BigInt::one() << 90)
            );
        }
    }
    Ok(())
}

#[test]
fn integral_derivatives_continue_to_their_defining_integrands() -> Result<()> {
    let p = BinaryPrecision::new(96).unwrap();
    let one = ComplexBall::one(p);
    let zero = ComplexBall::zero(p);
    let z = ComplexBall::from_rationals(&q(5, 4), &Q::zero(), p);
    let path = [Point::from(Q::one()), Point::from(q(5, 4))];
    let sin = one.sin()?;
    let cos = one.cos()?;
    let exp = one.exp()?;
    // The value at 1 is immaterial: these operators kill constants.
    for (head, parameters, derivatives, numerator) in [
        ("Ei", vec![], vec![exp], z.exp()?),
        ("Si", vec![], vec![sin.clone(), cos.sub(&sin)], z.sin()?),
        (
            "Ci",
            vec![],
            vec![cos.clone(), sin.add(&cos).neg()],
            z.cos()?,
        ),
        (
            "Gamma",
            vec![integer(0)],
            vec![one.neg().exp()?.neg()],
            z.neg().exp()?.neg(),
        ),
        (
            "ExpIntegralE",
            vec![integer(1)],
            vec![one.neg().exp()?.neg()],
            z.neg().exp()?.neg(),
        ),
    ] {
        let mut initial = vec![zero.clone()];
        initial.extend(derivatives);
        let y = continue_solution(&differential(head, &parameters), &path, &initial, p)?;
        assert!(y[1].overlaps(&numerator.div(&z)?), "{head}");
        assert!(y[1].real().width() < Q::new(1.into(), BigInt::one() << 64));
    }
    Ok(())
}

#[test]
fn airy_germs_and_rational_hypergeometric_factors_have_exact_taylor_coefficients() {
    let limits = HolonomicLimits::unbounded();
    for head in ["AiryAi", "AiryBi"] {
        let germ =
            HolonomicFunction::new(differential(head, &[]), vec![Q::one(), Q::zero()], limits)
                .unwrap();
        let series = germ.coefficients(10).unwrap();
        assert_eq!(
            [&series[3], &series[6], &series[9]],
            [&q(1, 6), &q(1, 180), &q(1, 12960)]
        );
        let deriv = germ.differentiate().unwrap().coefficients(9).unwrap();
        let residual = differential(&format!("{head}Prime"), &[])
            .apply_to_polynomial(&deriv)
            .unwrap();
        assert!(residual.iter().take(8).all(Zero::is_zero));
    }
    let op = differential(
        "HypergeometricPFQ",
        &[
            integer(1),
            integer(2),
            Expr::rational(1, 2).unwrap(),
            Expr::rational(2, 3).unwrap(),
            Expr::rational(7, 4).unwrap(),
        ],
    );
    let germ = HolonomicFunction::new(op, vec![Q::one()], limits).unwrap();
    let series = germ.coefficients(20).unwrap();
    for (n, pair) in series.windows(2).enumerate() {
        let k = Q::from_integer(n.into());
        assert_eq!(
            &pair[1] * (&k + Q::one()) * (&k + q(2, 3)) * (&k + q(7, 4)),
            &pair[0] * (&k + q(1, 2))
        );
    }
}

#[test]
fn polylogarithm_equations_match_the_defining_series_at_both_signs() {
    let max = BigInt::from(usize::MAX);
    for n in [&max, &(-&max)] {
        let oversize = call("PolyLog", &[Expr::integer(n.clone())]);
        assert!(matches!(
            FunctionRegistry::builtins().annihilator(&oversize),
            Err(FunctionError::SizeOverflow)
        ));
    }
    for s in [-7i32, -2, -1, 0, 1, 2, 3, 7, 16] {
        let op = differential("PolyLog", &[Expr::integer(s)]);
        let mut coeffs = vec![Q::zero()];
        coeffs.extend((1..=40).map(|k| q(k, 1).pow(-s)));
        let residual = op.apply_to_polynomial(&coeffs).unwrap();
        assert!(
            residual.iter().take(38).all(Zero::is_zero),
            "Li_{s}: {residual:?}"
        );
    }
}

#[test]
fn hypergeometric_normal_order_matches_series_and_scales_past_small_ore_orders() {
    let half = Expr::rational(1, 2).unwrap();
    let a = [half.clone(), half, integer(1)];
    let k = differential("EllipticK", &[]);
    assert_eq!(differential("Hypergeometric2F1", &a), k);
    assert_eq!(
        differential(
            "HypergeometricPFQ",
            &[
                integer(2),
                integer(1),
                a[0].clone(),
                a[1].clone(),
                integer(1)
            ]
        ),
        k
    );
    for n in [8, 32, 128, 320] {
        // Equal numerator and denominator parameters give exp(x).
        let mut parameters = vec![Expr::integer(n), Expr::integer(n)];
        parameters.extend(std::iter::repeat_n(integer(3), 2 * n));
        let op = differential("HypergeometricPFQ", &parameters);
        assert_eq!(op.terms().count(), 2 * n + 2);
        assert_eq!(op.degree(), Some(2 * n + 1));
        let mut coefficients = vec![Q::one()];
        for j in 1..=10 {
            coefficients.push(&coefficients[j - 1] / BigInt::from(j));
        }
        let residual = op.apply_to_polynomial(&coefficients).unwrap();
        assert!(residual.iter().take(10).all(Zero::is_zero));
    }
}

#[test]
fn gamma_and_polygamma_shifts_replay_on_factorials_and_harmonic_sums() -> Result<()> {
    let registry = FunctionRegistry::builtins();
    for (head, args, m) in [
        ("Gamma", vec![], None),
        ("digamma", vec![], Some(0)),
        ("trigamma", vec![], Some(1)),
        ("PolyGamma", vec![integer(4)], Some(4)),
    ] {
        let Some(OreOperator::Shift { algebra, operator }) =
            registry.annihilator(&call(head, &args))?
        else {
            panic!("{head}")
        };
        assert_eq!(algebra.variables(), &[Symbol::new("x")]);
        assert_eq!(operator.terms().len(), if m.is_some() { 3 } else { 2 });
        for n in 1..=6 {
            let mut residual = Q::zero();
            for (shift, coefficient) in operator.terms() {
                let k = n + i64::from(shift[0]);
                let value = if let Some(m) = m {
                    (1..k).map(|i| q(1, i).pow(m + 1)).sum::<Q>()
                } else {
                    Q::from_integer((1..k).map(BigInt::from).product())
                };
                let at_n = substitute(
                    &coefficient.to_expr().unwrap(),
                    &HashMap::from([(x(), integer(n))]),
                )?;
                residual += at_n.as_rational().unwrap() * value;
            }
            assert!(residual.is_zero(), "{head}({n})");
        }
    }
    Ok(())
}

#[test]
fn guards_and_partial_slots_are_not_total_derivatives() -> Result<()> {
    let r = FunctionRegistry::builtins();
    let y = call("BesselY", &[integer(2)]);
    let guarded = special::bessel_y(2, x()).unwrap();
    assert_eq!(r.with_guards(&y)?, Some(guarded.clone()));
    assert_eq!(
        r.partial_derivative(&y, 1)?,
        Some(crate::math::differentiate(&guarded, &Symbol::new("x"))?)
    );
    assert!(r.partial_derivative(&y, 0)?.is_none());
    let e = call("ExpIntegralE", &[x()]);
    assert_eq!(
        r.partial_derivative(&e, 1)?.unwrap().without_conditions(),
        Expr::mul([
            integer(-1),
            call("ExpIntegralE", &[Expr::add([x(), integer(-1)])])
        ])
    );
    assert!(r.annihilator(&e)?.is_none());
    assert!(r.leading_term(&call("PolyLog", &[x()]))?.is_none());
    assert_eq!(r.leading_term(&call("Si", &[]))?, Some(x()));
    for head in [
        "Ei",
        "Ci",
        "Si",
        "Erfi",
        "Erfc",
        "AiryAi",
        "AiryBi",
        "EllipticE",
        "EllipticK",
    ] {
        let source = call(head, &[]);
        assert!(r.partial_derivative(&source, 0)?.is_some(), "{head}");
        assert!(r.leading_term(&source)?.is_some(), "{head}");
        assert!(matches!(
            r.annihilator(&source)?,
            Some(OreOperator::Differential(_))
        ));
    }
    Ok(())
}

#[test]
fn missing_rules_malformed_parameters_poles_and_cancellation_remain_distinct() {
    let r = FunctionRegistry::builtins();
    for expr in [
        call("LogGamma", &[]),
        call("ProductLog", &[]),
        call("Zeta", &[]),
        call("unknown", &[]),
        call("PolyLog", &[Expr::rational(1, 2).unwrap()]),
        Expr::apply("AiryAi", [Expr::pow(x(), 2).unwrap()]),
    ] {
        assert_eq!(r.annihilator(&expr).unwrap(), None);
    }
    for counts in [
        [integer(-1), integer(0)],
        [Expr::integer(usize::MAX), integer(2)],
        [integer(1), integer(2)],
    ] {
        assert!(matches!(
            r.annihilator(&call("HypergeometricPFQ", &counts)),
            Err(FunctionError::InvalidArgument(_))
        ));
    }
    assert!(matches!(
        r.annihilator(&call(
            "Hypergeometric2F1",
            &[integer(1), integer(1), integer(-1)]
        )),
        Err(FunctionError::Hypergeometric(_))
    ));
    let zero = ComplexBall::zero(BinaryPrecision::new(80).unwrap());
    assert!(matches!(
        r.evaluate("gamma", &[zero]),
        Err(FunctionError::Ball(_))
    ));
    let token = CancellationToken::new();
    token.cancel();
    with_cancellation(&token, || {
        assert!(matches!(
            r.annihilator(&call("PolyLog", &[integer(500)])),
            Err(FunctionError::Cancelled(_))
        ));
        assert!(matches!(
            r.partial_derivative(&call("erf", &[]), 0),
            Err(FunctionError::Cancelled(_))
        ));
    });
}
