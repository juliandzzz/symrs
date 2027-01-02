use std::error::Error;

use symrs::math::SeriesError;
use symrs::prelude::*;
use symrs::{DomainCondition, ExactConstant};

#[test]
fn symbols_can_be_owned_borrowed_or_named() -> Result<(), Box<dyn Error>> {
    let [x, y] = [sym("x"), sym("y")];
    let f = x.pow_i64(2)? + &y;
    let x_symbol = Symbol::new("x");
    assert_eq!(f.diff("x")?, 2 * &x);
    assert_eq!(f.diff(&x_symbol)?, 2 * &x);
    assert_eq!(symrs::diff(&f, x_symbol)?, 2 * &x);
    assert_eq!(symrs::diff(&f, String::from("y"))?, int(1));

    let f = &x + 2 * &y;
    let program = f.compile(["y", "x"])?;
    let variables = [Symbol::new("y"), Symbol::new("x")];
    assert_eq!(program.variables(), variables.as_slice());
    assert_eq!(
        program.eval_point_f64(&[5.0, 3.0])?.to_bits(),
        13.0_f64.to_bits()
    );
    assert_eq!(
        f.compile(variables.as_slice())?.variables(),
        variables.as_slice()
    );
    let names = [String::from("x"), String::from("y")];
    assert_eq!(
        symrs::compile(&f, names.as_slice())?.variables(),
        &[Symbol::new("x"), Symbol::new("y")]
    );
    Ok(())
}

#[test]
fn elementary_constructors_use_the_algorithm_heads() -> Result<(), Box<dyn Error>> {
    let x = sym("x");
    assert_eq!(sin(&x).diff("x")?, cos(&x));
    assert_eq!(exp(&x).diff("x")?, exp(&x));
    assert_eq!(ln(&x), Expr::apply("log", [x.clone()]));
    assert_eq!(sqrt(&x), Expr::apply("sqrt", [x.clone()]));
    assert_eq!(abs(&x), Expr::apply("abs", [x.clone()]));
    assert_eq!(
        (sin(&x).pow_i64(2)? + cos(&x).pow_i64(2)?).simplify_full(),
        int(1)
    );
    assert_eq!(sin(x.clone()), sin(&x));
    assert_eq!(pi(), Expr::exact_constant(ExactConstant::Pi));
    assert_ne!(pi(), sym("pi"));
    Ok(())
}

#[test]
fn exact_trig_simplification_understands_canonical_pi() -> Result<(), Box<dyn Error>> {
    let half_pi = rat(1, 2)? * pi();
    let cased_cos = Expr::apply("Cos", [pi()]);
    for (input, expected) in [
        (sin(int(0)), int(0)),
        (cos(int(0)), int(1)),
        (tan(int(0)), int(0)),
        (sin(pi()), int(0)),
        (cased_cos, int(-1)),
        (tan(pi()), int(0)),
        (sin(&half_pi), int(1)),
        (cos(&half_pi), int(0)),
        (sin(rat(-9, 2)? * pi()), int(-1)),
        (sin(rat(1, 6)? * pi()), rat(1, 2)?),
        (tan(rat(1, 4)? * pi()), int(1)),
    ] {
        assert_eq!(input.simplify()?, expected, "{input}");
        assert_eq!(input.simplify_full(), expected, "{input}");
    }

    let pole = tan(&half_pi);
    assert_eq!(pole.simplify()?, pole);
    assert_eq!(pole.simplify_full(), pole);
    let guard = DomainCondition::NonZero(sym("x"));
    let guarded = sin(pi().with_domain_condition(guard.clone()));
    assert_eq!(guarded.simplify_full(), int(0).with_domain_condition(guard));
    Ok(())
}

#[test]
fn substitutions_are_simultaneous_and_preserve_definedness() -> Result<(), Box<dyn Error>> {
    let [x, y] = [sym("x"), sym("y")];
    let f = 2 * &x + &y;
    assert_eq!(f.subs([(&x, &y), (&y, &x)])?, 2 * &y + &x);
    assert_eq!(f.subs([(&x, int(2))])?, &y + 4);
    assert_eq!(f.subs([(&x, 1), (&x, 2)])?, &y + 4);

    let guarded_zero = x.div(&x)? - 1;
    assert!(guarded_zero.is_zero());
    assert!(!x.is_zero());
    assert_eq!(guarded_zero.subs([(&x, &y)])?, y.div(&y)? - 1);
    assert_eq!(
        guarded_zero.domain_conditions(),
        &[DomainCondition::NonZero(x)]
    );
    assert_eq!(guarded_zero.without_conditions(), int(0));
    Ok(())
}

#[test]
fn factors_exact_polynomials_without_discarding_guards() -> Result<(), Box<dyn Error>> {
    let [x, y, z] = [sym("x"), sym("y"), sym("z")];
    let univariate = rat(-3, 2)? * (&x - 1).pow_i64(2)? * (&x + 2);
    assert_eq!(univariate.expand()?.factor()?, univariate);

    let guard = DomainCondition::NonZero(z);
    let f = x.pow_i64(2)? - y.pow_i64(2)?;
    let factored = f.with_domain_condition(guard.clone()).factor()?;
    assert_eq!(
        factored,
        ((&x - &y) * (&x + &y)).with_domain_condition(guard.clone())
    );
    assert_eq!(factored.expand()?, f.with_domain_condition(guard.clone()));
    let zero = int(0).with_domain_condition(guard);
    assert_eq!(zero.factor()?, zero);
    assert_eq!(rat(2, 3)?.factor()?, rat(2, 3)?);
    assert!(matches!(
        sin(&x).factor(),
        Err(FactorExprError::Polynomial(_))
    ));
    let moderate = x.pow_i64(257)? + &y;
    assert_eq!(moderate.factor()?, moderate);
    // Univariate factorization is unbounded by default; explicit caps reject via
    // FactorizationLimits, while multivariate factorization retains its image cap.
    let high_univariate = x.pow_i64(257)? + 1;
    assert_eq!(high_univariate.factor()?.expand()?, high_univariate);
    assert!(matches!(
        (x.pow_i64(65_537)? + y).factor(),
        Err(FactorExprError::MultivariateResource(_))
    ));
    Ok(())
}

#[test]
fn default_limit_and_taylor_series_use_exact_engines() -> Result<(), Box<dyn Error>> {
    let x = sym("x");
    let zero = int(0);
    let target = LimitTarget::AtRational {
        point: zero.as_rational().unwrap().clone(),
        direction: LimitDirection::Both,
    };
    let GeneralLimitOutcome::Certified(result) = sin(&x).div(&x)?.limit("x", target)? else {
        panic!("expected a certified limit");
    };
    assert_eq!(result.value, LimitValue::Finite(int(1)));

    let variable = Symbol::new("x");
    let at_zero = exp(&x).series(&variable, zero, 2)?;
    assert_eq!(at_zero, symrs::taylor_series(&exp(&x), &variable, 2)?);
    let point = int(2);
    let displacement = &x - 2;
    let f = exp(&displacement).with_domain_condition(DomainCondition::NonZero(x.clone()));
    let at_two = f.series("x", &point, 2)?;
    assert_eq!(at_two.center(), point.as_rational().unwrap());
    assert_eq!(at_two.coefficient(2), rat(1, 2)?.as_rational());
    assert_eq!(at_two.source_domain_conditions(), f.domain_conditions());
    assert_eq!(
        at_two.to_expr(),
        (1 + &displacement + rat(1, 2)? * displacement.pow_i64(2)?)
            .with_conditions(f.domain_conditions().iter().cloned())
    );
    assert!(matches!(
        exp(&x).series("x", pi(), 2),
        Err(SeriesAtPointError::InvalidCenter)
    ));
    assert!(matches!(
        exp(&x).series("x", point, 2),
        Err(SeriesAtPointError::Series(
            SeriesError::UnsupportedConstantTerm { .. }
        ))
    ));
    Ok(())
}

#[test]
fn integration_uses_the_checked_rational_and_native_backends() -> Result<(), Box<dyn Error>> {
    let x = sym("x");
    let rational = int(1).div(&x)?;
    assert_eq!(rational.integrate("x")?, Expr::log_abs(x.clone()));
    let source_guard = DomainCondition::NonZero(&x + 1);
    let guarded = rational.with_domain_condition(source_guard.clone());
    assert!(
        guarded
            .integrate("x")?
            .domain_conditions()
            .contains(&source_guard)
    );

    let integrand = &x * ln(&x);
    let variable = Symbol::new("x");
    let native = integrand.integrate(&variable)?;
    assert_eq!(
        native,
        symrs::math::integrate_native(&integrand, &variable)
            .into_outcome()?
            .into_expression()
    );
    assert!(!native.domain_conditions().is_empty());
    assert_eq!(
        Expr::apply("unknown", [x]).integrate(variable),
        Err(ObstructionWitness::Unsupported(
            symrs::math::risch::RischUnsupported::Expression
        ))
    );
    Ok(())
}
