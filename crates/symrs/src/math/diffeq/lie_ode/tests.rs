use super::*;

#[test]
fn riccati_translation_yields_an_explicit_first_integral() {
    let [x, y] = variables();
    let z = difference(sym(&y), sym(&x));
    let omega = Expr::add([Expr::integer(1), Expr::pow(z.clone(), 2).unwrap()]);
    let result =
        solve_first_order_lie(&omega, &x, &y, &LieAnsatz::Polynomial { degree: 0 }).unwrap();
    let primitive = result.primitive().unwrap();
    assert_zero(difference(
        primitive.clone(),
        Expr::add([Expr::pow(z, -1).unwrap(), sym(&x)]),
    ));
    assert_first_integral(&omega, &result);
}

#[test]
fn nonseparable_nonhomogeneous_equation_has_an_exact_first_integral() {
    let [x, y] = variables();
    let z = difference(sym(&y), sym(&x));
    let omega = Expr::add([
        Expr::integer(1),
        quotient(
            z.clone(),
            Expr::add([Expr::integer(1), Expr::pow(z, 2).unwrap()]),
        )
        .unwrap(),
    ]);
    let result =
        solve_first_order_lie(&omega, &x, &y, &LieAnsatz::Polynomial { degree: 0 }).unwrap();
    assert!(result.primitive().is_ok(), "{:?}", result.primitive());
    assert_first_integral(&omega, &result);
}

#[test]
fn homogeneous_equation_is_certified_after_bounded_nullspace_search() {
    let [x, y] = variables();
    let omega = Expr::add([Expr::integer(1), quotient(sym(&y), sym(&x)).unwrap()]);
    let basis =
        first_order_point_symmetries(&omega, &x, &y, &LieAnsatz::Polynomial { degree: 1 }).unwrap();
    assert_eq!(basis.len(), 2);
    assert!(basis.contains(&PointSymmetry {
        xi: sym(&x),
        eta: sym(&y)
    }));
    assert!(basis.contains(&PointSymmetry {
        xi: Expr::integer(0),
        eta: sym(&x)
    }));
    let result =
        solve_first_order_lie(&omega, &x, &y, &LieAnsatz::Polynomial { degree: 1 }).unwrap();
    assert!(result.primitive().is_ok());
    assert_first_integral(&omega, &result);
}

#[test]
fn fixed_rational_denominator_recovers_a_symmetry_missing_from_constant_ansatz() {
    let [x, y] = variables();
    let omega = quotient(Expr::mul([Expr::integer(-1), sym(&x)]), sym(&y)).unwrap();
    assert!(
        first_order_point_symmetries(&omega, &x, &y, &LieAnsatz::Polynomial { degree: 0 })
            .unwrap()
            .is_empty()
    );
    let ansatz = LieAnsatz::Rational {
        degree: 0,
        denominator: sym(&y),
    };
    let basis = first_order_point_symmetries(&omega, &x, &y, &ansatz).unwrap();
    assert_eq!(basis.len(), 1);
    assert_zero(basis[0].xi.clone());
    assert_zero(difference(
        basis[0].eta.clone(),
        Expr::pow(sym(&y), -1).unwrap(),
    ));
    let result = solve_first_order_lie(&omega, &x, &y, &ansatz).unwrap();
    let primitive = result.primitive().unwrap();
    assert!(
        primitive
            .domain_conditions()
            .contains(&crate::DomainCondition::NonZero(sym(&y)))
    );
    assert_first_integral(&omega, &result);
}

#[test]
fn native_miss_retains_an_exact_closed_quadrature() {
    let [x, y] = variables();
    let z = difference(sym(&y), sym(&x));
    let omega = Expr::add([Expr::integer(2), Expr::pow(z.clone(), 5).unwrap(), z]);
    let symmetry = PointSymmetry {
        xi: Expr::integer(1),
        eta: Expr::integer(1),
    };
    let result = first_integral_from_symmetry(&omega, &x, &y, &symmetry).unwrap();
    assert!(result.primitive().is_err());
    assert_first_integral(&omega, &result);
}

#[test]
fn tangent_generator_does_not_define_an_integrating_factor() {
    let [x, y] = variables();
    let generator = PointSymmetry {
        xi: Expr::integer(1),
        eta: sym(&y),
    };
    assert!(matches!(
        first_integral_from_symmetry(&sym(&y), &x, &y, &generator),
        Err(LieOdeError::TangentSymmetry)
    ));
}

#[test]
fn searched_second_order_vertical_translation_gives_riccati_reduction() {
    let [x, y] = variables();
    let p = Symbol::new("p");
    let rhs = Expr::add([sym(&x), Expr::pow(sym(&p), 2).unwrap()]);
    let basis =
        second_order_point_symmetries(&rhs, &x, &y, &p, &LieAnsatz::Polynomial { degree: 0 })
            .unwrap();
    assert_eq!(
        basis,
        [PointSymmetry {
            xi: Expr::integer(0),
            eta: Expr::integer(1)
        }]
    );
    let result = reduce_second_order_lie(&rhs, &x, &y, &p, &basis[0], None).unwrap();
    let [r, _] = result.coordinates().variables();
    let expected = Expr::add([sym(r), Expr::pow(sym(result.velocity()), 2).unwrap()]);
    assert_zero(difference(result.right_hand_side().clone(), expected));
}

#[test]
fn nontranslation_chart_has_zero_pullback_residual() {
    let [x, y] = variables();
    let [p, r, s] = ["p", "r", "s"].map(Symbol::new);
    let x_sq = Expr::pow(sym(&x), 2).unwrap();
    let rhs = Expr::mul([
        Expr::integer(-1),
        Expr::add([
            quotient(Expr::mul([Expr::integer(2), sym(&p)]), sym(&x)).unwrap(),
            Expr::mul([x_sq.clone(), Expr::pow(sym(&p), 3).unwrap(), sym(&y)]),
        ]),
    ]);
    let generator = PointSymmetry {
        xi: x_sq.clone(),
        eta: Expr::integer(0),
    };
    let minus_inverse = |variable: &Symbol| quotient(Expr::integer(-1), sym(variable)).unwrap();
    let chart = CanonicalCoordinates::new(
        [r.clone(), s.clone()],
        [sym(&y), minus_inverse(&x)],
        [minus_inverse(&s), sym(&r)],
    );
    let result = reduce_second_order_lie(&rhs, &x, &y, &p, &generator, Some(&chart)).unwrap();
    assert_zero(difference(result.right_hand_side().clone(), sym(&r)));
    let velocity = Expr::pow(Expr::mul([x_sq, sym(&p)]), -1).unwrap();
    let original_jet = replace(
        result.right_hand_side(),
        [&r, result.velocity()],
        [&sym(&y), &velocity],
    )
    .unwrap();
    let derivative = derivative(
        &velocity,
        [(Expr::integer(1), &x), (sym(&p), &y), (rhs, &p)],
    )
    .unwrap();
    assert_zero(difference(derivative, Expr::mul([sym(&p), original_jet])));
    assert!(!result.domain_conditions().is_empty());
}

#[test]
fn denominator_clearing_also_applies_to_second_prolongation() {
    let [x, y] = variables();
    let p = Symbol::new("p");
    let rhs = quotient(
        Expr::mul([
            Expr::integer(-1),
            Expr::add([Expr::pow(sym(&p), 2).unwrap(), sym(&x)]),
        ]),
        sym(&y),
    )
    .unwrap();
    let basis = second_order_point_symmetries(
        &rhs,
        &x,
        &y,
        &p,
        &LieAnsatz::Rational {
            degree: 0,
            denominator: sym(&y),
        },
    )
    .unwrap();
    assert_eq!(basis.len(), 1);
    assert_zero(basis[0].xi.clone());
    assert_zero(difference(
        basis[0].eta.clone(),
        Expr::pow(sym(&y), -1).unwrap(),
    ));
}

#[test]
fn exponential_inverse_eliminates_s_and_preserves_chart_guards() {
    let [x, y] = variables();
    let [p, r, s] = ["p", "r", "s"].map(Symbol::new);
    let rhs = difference(
        quotient(sym(&y), Expr::pow(sym(&x), 2).unwrap()).unwrap(),
        quotient(sym(&p), sym(&x)).unwrap(),
    );
    let generator = PointSymmetry {
        xi: sym(&x),
        eta: Expr::integer(0),
    };
    let exp_s = Expr::apply("exp", [sym(&s)]);
    let chart = CanonicalCoordinates::new(
        [r.clone(), s],
        [sym(&y), Expr::apply("log", [sym(&x)])],
        [exp_s.clone(), sym(&r)],
    );
    let result = reduce_second_order_lie(&rhs, &x, &y, &p, &generator, Some(&chart)).unwrap();
    let expected = Expr::mul([
        Expr::integer(-1),
        sym(&r),
        Expr::pow(sym(result.velocity()), 3).unwrap(),
    ]);
    assert_zero(difference(result.right_hand_side().clone(), expected));
    assert!(
        result
            .domain_conditions()
            .contains(&crate::DomainCondition::predicate(
                crate::REAL_POSITIVE_DOMAIN_PREDICATE,
                [exp_s]
            ))
    );
}

#[test]
fn unverified_supplied_inverse_is_rejected() {
    let [x, y] = variables();
    let [p, r, s] = ["p", "r", "s"].map(Symbol::new);
    let generator = PointSymmetry {
        xi: Expr::integer(0),
        eta: Expr::integer(1),
    };
    let chart = CanonicalCoordinates::new(
        [r.clone(), s.clone()],
        [sym(&x), sym(&y)],
        [sym(&s), sym(&r)],
    );
    assert!(matches!(
        reduce_second_order_lie(&sym(&p), &x, &y, &p, &generator, Some(&chart)),
        Err(LieOdeError::VerificationFailed("inverse point chart"))
    ));
}

fn variables() -> [Symbol; 2] {
    ["x", "y"].map(Symbol::new)
}

fn assert_first_integral(omega: &Expr, solution: &LieFirstIntegral) {
    let [x, y] = solution.quadrature().variables();
    let [a, b] = solution.quadrature().coefficients();
    assert_zero(difference(
        differentiate(a, y).unwrap(),
        differentiate(b, x).unwrap(),
    ));
    assert_zero(Expr::add([
        a.clone(),
        Expr::mul([omega.clone(), b.clone()]),
    ]));
    if let Ok(primitive) = solution.primitive() {
        let dx = differentiate(primitive, x).unwrap();
        let dy = differentiate(primitive, y).unwrap();
        assert_zero(Expr::add([dx, Expr::mul([omega.clone(), dy])]));
    }
}

fn assert_zero(residual: Expr) {
    assert!(
        RationalFunction::from_expr_algebraic(&residual)
            .unwrap()
            .is_zero(),
        "{residual}"
    );
}
