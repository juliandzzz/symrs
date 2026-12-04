use super::*;
use crate::math::differentiate;
use crate::{DomainCondition, LAPLACE_TIME_DOMAIN_PREDICATE, RationalFunction, exp};

#[test]
fn fredholm_solution_and_resolvent_satisfy_rank_two_identities() {
    let (x, t, z) = (Symbol::new("x"), Symbol::new("t"), Symbol::new("z"));
    let (xe, te, ze) = (Expr::symbol("x"), Expr::symbol("t"), Expr::symbol("z"));
    let bounds = (q(0, 1), q(1, 1));
    let kernel = &xe + &te;
    let fredholm = FredholmKernel::new(
        x.clone(),
        t.clone(),
        bounds.clone(),
        vec![
            (xe.clone(), Expr::integer(1)),
            (Expr::integer(1), te.clone()),
        ],
    )
    .unwrap();
    let forcing = Expr::pow(xe.clone(), 2).unwrap();
    let coupling = expr(1, 2);
    let FredholmSolution::Unique(solution) = fredholm.solve(&forcing, &coupling).unwrap() else {
        panic!("expected a nonsingular finite-rank solve");
    };
    let u_at_t = replace_coordinate(&solution, &x, te.clone()).unwrap();
    let residual = &(&solution - &forcing)
        - &(&coupling * &integral(&(&kernel * &u_at_t), &t, &bounds).unwrap());
    assert_rational_zero(&residual);

    let resolvent = fredholm.resolvent(&coupling).unwrap();
    let left_kernel = &xe + &ze;
    let right_resolvent = replace_coordinate(&resolvent, &x, ze).unwrap();
    let composed = integral(&(&left_kernel * &right_resolvent), &z, &bounds).unwrap();
    assert_rational_zero(&(&(&resolvent - &kernel) - &(&coupling * &composed)));
    let weighted_forcing = &resolvent * &Expr::pow(te, 2).unwrap();
    let from_resolvent =
        &forcing + &(&coupling * &integral(&weighted_forcing, &t, &bounds).unwrap());
    assert_rational_zero(&(&solution - &from_resolvent));
}

#[test]
fn fredholm_alternative_uses_left_nullspace_and_keeps_right_nullspace() {
    let (x, t) = (Symbol::new("x"), Symbol::new("t"));
    let (xe, te) = (Expr::symbol("x"), Expr::symbol("t"));
    let one = Expr::integer(1);
    let inner = &(&Expr::integer(2) * &te) - &one;
    let bounds = (q(0, 1), q(1, 1));
    let fredholm = FredholmKernel::new(
        x.clone(),
        t.clone(),
        bounds.clone(),
        vec![(one.clone(), one.clone()), (xe.clone(), inner.clone())],
    )
    .unwrap();
    let forcing = &xe - &expr(3, 5);
    let FredholmSolution::Singular {
        particular,
        homogeneous_basis,
        compatibility,
    } = fredholm.solve(&forcing, &one).unwrap()
    else {
        panic!("expected a singular rank-two system");
    };
    assert_eq!(compatibility.len(), 1);
    assert_rational_zero(&compatibility[0]);
    assert_eq!(homogeneous_basis.len(), 1);
    assert!(
        !RationalFunction::from_expr_algebraic(&homogeneous_basis[0])
            .unwrap()
            .is_zero()
    );
    let kernel = &one + &(&xe * &inner);
    for (u, right) in [
        (&particular, &forcing),
        (&homogeneous_basis[0], &Expr::integer(0)),
    ] {
        let u_at_t = replace_coordinate(u, &x, te.clone()).unwrap();
        assert_rational_zero(
            &(&(u - right) - &integral(&(&kernel * &u_at_t), &t, &bounds).unwrap()),
        );
    }

    let FredholmSolution::Singular { compatibility, .. } = fredholm.solve(&one, &one).unwrap()
    else {
        panic!("incompatible forcing still has Fredholm alternative data");
    };
    assert!(
        !RationalFunction::from_expr_algebraic(&compatibility[0])
            .unwrap()
            .is_zero()
    );
    assert_eq!(
        fredholm.resolvent(&one),
        Err(IntegralEquationError::SingularFredholm)
    );
    let lambda = Symbol::new("lambda");
    let characteristic = fredholm.characteristic_polynomial(&lambda).unwrap();
    let characteristic_values = fredholm.characteristic_values(&lambda).unwrap();
    assert_eq!(characteristic_values.len(), 2);
    assert!(characteristic_values.contains(&(Expr::integer(1), 1)));
    assert!(characteristic_values.contains(&(Expr::integer(6), 1)));
    for (value, _) in characteristic_values {
        assert_rational_zero(&replace_coordinate(&characteristic, &lambda, value).unwrap());
    }
}

#[test]
fn fredholm_neumann_series_is_the_finite_geometric_expansion() {
    let (x, t) = (Symbol::new("x"), Symbol::new("t"));
    let (xe, te) = (Expr::symbol("x"), Expr::symbol("t"));
    let model =
        FredholmKernel::new(x, t, (q(0, 1), q(1, 1)), vec![(xe.clone(), te.clone())]).unwrap();
    let lambda = Expr::symbol("lambda");
    let reference = &(&Expr::integer(1) + &(&expr(1, 3) * &lambda))
        + &(&expr(1, 9) * &Expr::pow(lambda.clone(), 2).unwrap());
    let limit = NeumannLimits::default().with_max_terms(3);
    let resolvent = model.neumann_resolvent(&lambda, 3, limit).unwrap();
    assert_rational_zero(&(&resolvent - &(&(&xe * &te) * &reference)));
    let forcing = Expr::integer(1);
    let truncated = model.solve_neumann(&forcing, &lambda, 3, limit).unwrap();
    let expected = &forcing + &(&(&expr(1, 2) * &lambda) * &(&xe * &reference));
    assert_rational_zero(&(&truncated - &expected));
    assert_eq!(
        model.neumann_resolvent(&lambda, 4, limit),
        Err(IntegralEquationError::NeumannLimit {
            requested: 4,
            maximum: 3
        })
    );
    let exact = model.resolvent(&lambda).unwrap();
    assert!(!exact.domain_conditions().is_empty());
    assert!(replace_coordinate(&exact, &Symbol::new("lambda"), Expr::integer(3)).is_err());
}

#[test]
fn first_kind_polynomial_reduction_recovers_the_solution_and_initial_jet() {
    let x = Symbol::new("x");
    let kernel = polynomial(&x, &[q(1, 1), q(2, 1), q(1, 2)]);
    let forcing = polynomial(
        &x,
        &[q(0, 1), q(1, 1), q(3, 2), q(5, 6), q(5, 24), q(1, 60)],
    );
    let model = VolterraConvolution::new(x.clone(), Symbol::new("s"), &kernel).unwrap();
    let ode = model.reduce_to_ode(&forcing, &VolterraKind::First).unwrap();
    assert_eq!(ode.coefficients, [q(1, 1), q(2, 1), q(1, 1)]);
    assert_eq!(ode.initial_derivatives, [q(1, 1), q(1, 1)]);
    assert_rational_zero(&(&ode.forcing - &polynomial(&x, &[q(5, 1), q(5, 1), q(1, 1)])));
    let solution = model.solve_laplace(&forcing, &VolterraKind::First).unwrap();
    assert_rational_zero(&(&solution - &polynomial(&x, &[q(1, 1), q(1, 1), q(1, 1)])));
    assert_eq!(
        solution.domain_conditions(),
        [DomainCondition::predicate(
            LAPLACE_TIME_DOMAIN_PREDICATE,
            [Expr::symbol("x")]
        )]
    );

    let incompatible = &forcing + &Expr::integer(1);
    assert_eq!(
        model.solve_laplace(&incompatible, &VolterraKind::First),
        Err(IntegralEquationError::IncompatibleOrigin)
    );
    assert_eq!(
        model.reduce_to_ode(&incompatible, &VolterraKind::First),
        Err(IntegralEquationError::IncompatibleOrigin)
    );
}

#[test]
fn first_kind_kernel_vanishing_at_origin_requires_the_full_compatibility_jet() {
    let x = Symbol::new("x");
    let xe = Expr::symbol("x");
    let model = VolterraConvolution::new(x.clone(), Symbol::new("s"), &xe).unwrap();
    assert_eq!(
        model.reduce_to_ode(&xe, &VolterraKind::First),
        Err(IntegralEquationError::IncompatibleOrigin)
    );
    let forcing = polynomial(&x, &[q(0, 1), q(0, 1), q(1, 2)]);
    let reduction = model.reduce_to_ode(&forcing, &VolterraKind::First).unwrap();
    assert_eq!(reduction.coefficients, [q(1, 1)]);
    assert_eq!(reduction.forcing, Expr::integer(1));
    assert!(reduction.initial_derivatives.is_empty());
    let solution = model.solve_laplace(&forcing, &VolterraKind::First).unwrap();
    assert_eq!(solution.as_rational(), Some(&q(1, 1)));
}

#[test]
fn second_kind_exponential_odes_and_laplace_solves_agree() {
    let x = Symbol::new("x");
    let xe = Expr::symbol("x");
    let model =
        VolterraConvolution::new(x.clone(), Symbol::new("s"), &exp(&Expr::integer(2) * &xe))
            .unwrap();
    let forcing = Expr::integer(1);
    let kind = VolterraKind::Second { coupling: q(3, 1) };
    let ode = model.reduce_to_ode(&forcing, &kind).unwrap();
    assert_eq!(ode.coefficients, [q(-5, 1), q(1, 1)]);
    assert_eq!(ode.initial_derivatives, [q(1, 1)]);
    assert_eq!(ode.forcing, Expr::integer(-2));
    let solution = model.solve_laplace(&forcing, &kind).unwrap();
    let exponential = exp(&Expr::integer(5) * &xe);
    let expected = &expr(2, 5) + &(&expr(3, 5) * &exponential);
    let atom = HashMap::from([(exponential, Expr::symbol("exp5x"))]);
    let check = |value: &Expr| {
        assert_rational_zero(&substitute(&value.without_conditions(), &atom).unwrap());
    };
    check(&(&solution - &expected));
    let residual =
        &(&differentiate(&solution, &x).unwrap() - &(&Expr::integer(5) * &solution)) - &ode.forcing;
    check(&residual);
}

#[test]
fn volterra_neumann_resolvents_sum_iterates_in_both_representations() {
    let (x, t) = (Symbol::new("x"), Symbol::new("t"));
    let (xe, te) = (Expr::symbol("x"), Expr::symbol("t"));
    let coupling = Expr::integer(2);
    let limits = NeumannLimits::default().with_max_terms(3);
    let square_difference = &Expr::pow(xe.clone(), 2).unwrap() - &Expr::pow(te, 2).unwrap();
    let expected = &xe
        * &(&(&Expr::integer(1) + &square_difference)
            + &(&expr(1, 2) * &Expr::pow(square_difference.clone(), 2).unwrap()));
    let general = volterra_neumann_resolvent(&xe, &x, &t, &coupling, 3, limits).unwrap();
    assert_rational_zero(&(&general - &expected));
    let model = VolterraConvolution::new(x.clone(), Symbol::new("s"), &xe).unwrap();
    let difference = model.neumann_resolvent(&q(2, 1), 3, limits).unwrap();
    let expected = polynomial(&x, &[q(0, 1), q(1, 1), q(0, 1), q(1, 3), q(0, 1), q(1, 30)]);
    assert_rational_zero(&(&difference - &expected));
    assert_eq!(
        model.neumann_resolvent(&q(2, 1), 4, limits),
        Err(IntegralEquationError::NeumannLimit {
            requested: 4,
            maximum: 3
        })
    );
}

#[test]
fn second_kind_initial_jet_uses_kernel_boundary_terms() {
    let x = Symbol::new("x");
    let forcing = polynomial(&x, &[q(1, 1), q(1, 1)]);
    let model = VolterraConvolution::new(x, Symbol::new("s"), &forcing).unwrap();
    let ode = model
        .reduce_to_ode(&forcing, &VolterraKind::Second { coupling: q(2, 1) })
        .unwrap();
    assert_eq!(ode.coefficients, [q(-2, 1), q(-2, 1), q(1, 1)]);
    assert_eq!(ode.initial_derivatives, [q(1, 1), q(3, 1)]);
    assert_eq!(ode.forcing, Expr::integer(0));
}

#[test]
fn validates_coordinate_roles_and_degenerate_kernels() {
    let (x, t) = (Symbol::new("x"), Symbol::new("t"));
    let (xe, te) = (Expr::symbol("x"), Expr::symbol("t"));
    assert!(matches!(
        FredholmKernel::new(x.clone(), x.clone(), (q(0, 1), q(1, 1)), vec![]),
        Err(IntegralEquationError::RepeatedCoordinate)
    ));
    assert!(matches!(
        FredholmKernel::new(x.clone(), t.clone(), (q(1, 1), q(0, 1)), vec![]),
        Err(IntegralEquationError::InvalidInterval)
    ));
    assert!(matches!(
        FredholmKernel::new(
            x.clone(),
            t.clone(),
            (q(0, 1), q(1, 1)),
            vec![(te.clone(), xe.clone())]
        ),
        Err(IntegralEquationError::CoordinateConflict { .. })
    ));
    let zero = VolterraConvolution::new(x, t, &Expr::integer(0)).unwrap();
    assert_eq!(
        zero.solve_laplace(&xe, &VolterraKind::First),
        Err(IntegralEquationError::DegenerateConvolution)
    );
    assert!(matches!(
        zero.solve_laplace(&te, &VolterraKind::First),
        Err(IntegralEquationError::CoordinateConflict { .. })
    ));
}

fn q(n: i64, d: i64) -> BigRational {
    BigRational::new(n.into(), d.into())
}

fn expr(n: i64, d: i64) -> Expr {
    Expr::from_normalized_rational(q(n, d))
}

fn polynomial(variable: &Symbol, coefficients: &[BigRational]) -> Expr {
    crate::UniPolynomial::from_coefficients(coefficients.iter().cloned())
        .to_polynomial(variable)
        .to_expr()
}

fn assert_rational_zero(expression: &Expr) {
    assert!(
        RationalFunction::from_expr_algebraic(expression)
            .unwrap()
            .is_zero(),
        "nonzero residual: {expression}"
    );
}
