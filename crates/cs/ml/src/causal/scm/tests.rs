use super::*;

fn symbols<const N: usize>(names: [&str; N]) -> [Symbol; N] {
    names.map(Symbol::new)
}

fn var(symbol: &Symbol) -> Expr {
    Expr::symbol(symbol.name())
}

fn rat(numerator: i64, denominator: i64) -> Expr {
    Expr::rational(numerator, denominator).unwrap()
}

fn square(value: Expr) -> Expr {
    Expr::pow(value, 2).unwrap()
}

fn assignment<const N: usize>(values: [(&Symbol, Expr); N]) -> Assignment {
    values
        .into_iter()
        .map(|(key, value)| (key.clone(), value))
        .collect()
}

#[test]
fn factual_hard_interventional_and_abduced_worlds_are_exact() {
    let [x, m, y, ux, um, uy] = symbols(["x", "m", "a_outcome", "ux", "um", "uy"]);
    let model = StructuralCausalModel::new(
        assignment([
            (&x, Expr::add([var(&ux), rat(1, 2)])),
            (&m, Expr::add([square(var(&x)), var(&um)])),
            (
                &y,
                Expr::add([Expr::mul([Expr::integer(2), var(&m)]), var(&x), var(&uy)]),
            ),
        ]),
        BTreeSet::from([ux.clone(), um.clone(), uy.clone()]),
        BTreeSet::new(),
    )
    .unwrap();
    let noise = assignment([(&ux, Expr::integer(1)), (&um, rat(-1, 4)), (&uy, rat(1, 3))]);
    let hard = assignment([(&x, rat(1, 2))]);
    let (factual, counterfactual) = model.counterfactual(&noise, &hard).unwrap();
    assert_eq!(
        factual,
        assignment([(&x, rat(3, 2)), (&m, Expr::integer(2)), (&y, rat(35, 6))])
    );
    assert_eq!(
        counterfactual,
        assignment([(&x, rat(1, 2)), (&m, Expr::integer(0)), (&y, rat(5, 6))])
    );
    assert_eq!(model.evaluate(&noise).unwrap(), factual);
    assert_eq!(model.abduce_additive(&factual).unwrap(), noise);
    assert_eq!(model.intervene(&noise, &hard).unwrap(), counterfactual);
    assert_eq!(
        model
            .intervene(&noise, &assignment([(&x, rat(1, 2)), (&m, rat(5, 4))]))
            .unwrap(),
        assignment([(&x, rat(1, 2)), (&m, rat(5, 4)), (&y, rat(10, 3))]),
    );
}

#[test]
fn simultaneous_edge_overrides_are_local_and_feed_unmodified_descendants() {
    let [x, m, t, y, u] = symbols(["x", "m", "t", "y", "u"]);
    let model = StructuralCausalModel::new(
        assignment([
            (&x, var(&u)),
            (&m, square(var(&x))),
            (&t, Expr::mul([Expr::integer(3), var(&x)])),
            (&y, Expr::add([Expr::mul([var(&m), var(&x)]), var(&t)])),
        ]),
        BTreeSet::from([u.clone()]),
        BTreeSet::new(),
    )
    .unwrap();
    let noise = assignment([(&u, rat(3, 2))]);
    assert_eq!(model.evaluate(&noise).unwrap()[&y], rat(63, 8));
    let mut edges = EdgeInterventions::from([
        ((x.clone(), m.clone()), rat(1, 2)),
        ((x.clone(), y.clone()), Expr::integer(2)),
    ]);
    assert_eq!(
        model.edge_intervene(&noise, &edges).unwrap(),
        assignment([
            (&x, rat(3, 2)),
            (&m, rat(1, 4)),
            (&t, rat(9, 2)),
            (&y, Expr::integer(5))
        ]),
    );
    edges.insert((m.clone(), y.clone()), rat(3, 4));
    assert_eq!(
        model.edge_intervene(&noise, &edges).unwrap()[&y],
        Expr::integer(6)
    );
    assert_eq!(
        model.edge_intervene(
            &noise,
            &EdgeInterventions::from([((m, t), Expr::integer(2))])
        ),
        Err(ScmError::MissingEdge {
            from: "m".into(),
            to: "t".into()
        }),
    );
}

#[test]
fn nonlinear_path_keeps_shortcut_parents_in_the_baseline_world() {
    let [x, m, y, u] = symbols(["x", "m", "y", "u"]);
    let model = StructuralCausalModel::new(
        assignment([
            (&x, var(&u)),
            (&m, square(var(&x))),
            (&y, var(&x) * var(&m) + 3 * var(&m) + 5 * var(&x) + var(&u)),
        ]),
        BTreeSet::from([u.clone()]),
        BTreeSet::new(),
    )
    .unwrap();
    let noise = assignment([(&u, rat(1, 2))]);
    let path = [x.clone(), m, y.clone()];
    let (baseline, isolated) = model
        .path_intervene(&noise, &path, &1.into(), &2.into())
        .unwrap();
    assert_eq!(baseline, rat(19, 2));
    assert_eq!(isolated, rat(43, 2));
    assert_eq!(
        model
            .intervene(&noise, &assignment([(&x, 2.into())]))
            .unwrap()[&y],
        rat(61, 2)
    );
}

#[test]
fn linear_path_is_one_exact_product_not_the_total_effect() {
    let [x, m, y, n, u, a] = symbols(["x", "m", "y", "n", "u", "a"]);
    let model = StructuralCausalModel::new(
        assignment([
            (&x, var(&u)),
            (
                &m,
                Expr::add([Expr::mul([rat(1, 2), var(&a), var(&x)]), square(var(&u))]),
            ),
            (
                &y,
                Expr::add([
                    Expr::mul([rat(-3, 5), var(&m)]),
                    Expr::mul([rat(7, 4), var(&x)]),
                ]),
            ),
            (&n, square(var(&x))),
        ]),
        BTreeSet::from([u]),
        BTreeSet::from([a.clone()]),
    )
    .unwrap();
    assert_eq!(
        model
            .linear_path_coefficient(&[x.clone(), m.clone(), y.clone()])
            .unwrap(),
        Expr::mul([rat(-3, 10), var(&a)]),
    );
    assert_eq!(
        model
            .linear_path_coefficient(&[x.clone(), y.clone()])
            .unwrap(),
        rat(7, 4)
    );
    assert_eq!(
        model.linear_path_coefficient(&[x.clone(), n]),
        Err(ScmError::NonAffine("n".into()))
    );
    assert_eq!(
        model.linear_path_coefficient(&[y, m]),
        Err(ScmError::MissingEdge {
            from: "y".into(),
            to: "m".into()
        }),
    );
    assert_eq!(
        model.linear_path_coefficient(&[x]),
        Err(ScmError::PathTooShort)
    );
}

#[test]
fn fixed_linear_products_exclude_noisy_slopes_and_parent_interactions() {
    let [x, y, z, u] = symbols(["x", "y", "z", "u"]);
    for mechanism in [Expr::mul([var(&u), var(&x)]), Expr::mul([var(&z), var(&x)])] {
        let model = StructuralCausalModel::new(
            assignment([(&x, var(&u)), (&z, Expr::integer(1)), (&y, mechanism)]),
            BTreeSet::from([u.clone()]),
            BTreeSet::new(),
        )
        .unwrap();
        assert_eq!(
            model.linear_path_coefficient(&[x.clone(), y.clone()]),
            Err(ScmError::NonAffine("y".into())),
        );
    }
}

#[test]
fn only_nonzero_polynomial_support_induces_endogenous_edges() {
    let [a, b, c] = symbols(["a", "b", "c"]);
    let cancellation = Expr::add([
        Expr::mul([Expr::add([var(&a), var(&b)]), var(&c)]),
        Expr::mul([Expr::integer(-1), var(&a), var(&c)]),
        Expr::mul([Expr::integer(-1), var(&b), var(&c)]),
        rat(1, 3),
    ]);
    let model = StructuralCausalModel::new(
        assignment([(&a, cancellation), (&b, Expr::integer(1)), (&c, var(&a))]),
        BTreeSet::new(),
        BTreeSet::new(),
    )
    .unwrap();
    assert_eq!(model.parents(&a), Some([].as_slice()));
    assert_eq!(model.parents(&c), Some(std::slice::from_ref(&a)));
    assert_eq!(model.evaluate(&Assignment::new()).unwrap()[&c], rat(1, 3));
    assert_eq!(
        model.linear_path_coefficient(&[b, a]),
        Err(ScmError::MissingEdge {
            from: "b".into(),
            to: "a".into()
        }),
    );
}

#[test]
fn construction_rejects_cycles_role_collisions_and_unknown_symbols() {
    let [x, y, u] = symbols(["x", "y", "u"]);
    for equations in [
        assignment([(&x, var(&x))]),
        assignment([(&x, var(&y)), (&y, var(&x))]),
    ] {
        assert!(matches!(
            StructuralCausalModel::new(equations, BTreeSet::new(), BTreeSet::new()),
            Err(ScmError::Cycle)
        ));
    }
    for (noises, coefficients) in [
        (BTreeSet::from([x.clone()]), BTreeSet::new()),
        (BTreeSet::new(), BTreeSet::from([x.clone()])),
        (BTreeSet::from([u.clone()]), BTreeSet::from([u.clone()])),
    ] {
        assert!(matches!(
            StructuralCausalModel::new(assignment([(&x, Expr::integer(0))]), noises, coefficients),
            Err(ScmError::RoleConflict(name)) if name == "x" || name == "u"
        ));
    }
    assert!(matches!(
        StructuralCausalModel::new(assignment([(&x, var(&u))]), BTreeSet::new(), BTreeSet::new()),
        Err(ScmError::UndeclaredSymbol { variable, symbol }) if variable == "x" && symbol == "u"
    ));
}

#[test]
fn polynomial_construction_cannot_discard_domain_restrictions() {
    let [x, u] = symbols(["x", "u"]);
    let guarded_one = Expr::mul([var(&u), Expr::pow(var(&u), -1).unwrap()]);
    assert!(!guarded_one.domain_conditions().is_empty());
    assert!(matches!(
        StructuralCausalModel::new(
            assignment([(&x, guarded_one)]),
            BTreeSet::from([u.clone()]),
            BTreeSet::new()
        ),
        Err(ScmError::InvalidEquation {
            source: PolynomialError::DomainRestricted,
            ..
        }),
    ));
    assert!(matches!(
        StructuralCausalModel::new(
            assignment([(&x, Expr::apply("sin", [var(&u)]))]),
            BTreeSet::from([u.clone()]),
            BTreeSet::new(),
        ),
        Err(ScmError::InvalidEquation {
            source: PolynomialError::UnsupportedExpression(_),
            ..
        }),
    ));
    assert!(matches!(
        StructuralCausalModel::new(
            assignment([(&x, Expr::pow(var(&u), u64::from(u32::MAX) + 1).unwrap())]),
            BTreeSet::from([u]),
            BTreeSet::new(),
        ),
        Err(ScmError::InvalidEquation {
            source: PolynomialError::ExponentOverflow,
            ..
        }),
    ));
}

#[test]
fn external_values_are_total_polynomials_in_fixed_parameters() {
    let [x, u, a, miss] = symbols(["x", "u", "a", "miss"]);
    let model = StructuralCausalModel::new(
        assignment([(&x, Expr::add([var(&u), var(&a)]))]),
        BTreeSet::from([u.clone()]),
        BTreeSet::from([a.clone()]),
    )
    .unwrap();
    let factual = assignment([(&x, Expr::mul([Expr::integer(2), var(&a)]))]);
    let noise = model.abduce_additive(&factual).unwrap();
    assert_eq!(noise, assignment([(&u, var(&a))]));
    assert_eq!(model.evaluate(&noise).unwrap(), factual);
    let large_power = Expr::pow(var(&a), u64::from(u32::MAX) + 1).unwrap();
    let hard = assignment([(&x, large_power)]);
    assert_eq!(
        model.counterfactual(&noise, &hard).unwrap(),
        (factual, hard)
    );
    assert_eq!(
        model.evaluate(&Assignment::new()),
        Err(ScmError::MissingExogenous("u".into()))
    );
    assert_eq!(
        model.evaluate(&assignment([(&miss, rat(1, 2))])),
        Err(ScmError::UnknownExogenous("miss".into()))
    );
    assert_eq!(
        model.intervene(&noise, &assignment([(&u, rat(1, 2))])),
        Err(ScmError::UnknownEndogenous("u".into()))
    );
    assert_eq!(
        model.evaluate(&assignment([(&u, var(&x))])),
        Err(ScmError::NonParameterValue {
            variable: "u".into(),
            symbol: "x".into()
        }),
    );
    for invalid in [Expr::pow(var(&a), -1).unwrap(), Expr::apply("f", [var(&a)])] {
        assert_eq!(
            model.intervene(&noise, &assignment([(&x, invalid)])),
            Err(ScmError::InvalidValue("x".into()))
        );
    }
}

#[test]
fn abduction_does_not_guess_missing_shared_scaled_or_unused_noise() {
    let [x, y, u, v] = symbols(["x", "y", "u", "v"]);
    let observed = assignment([(&x, Expr::integer(2)), (&y, Expr::integer(3))]);
    let shared = StructuralCausalModel::new(
        assignment([(&x, var(&u)), (&y, Expr::add([var(&x), var(&u)]))]),
        BTreeSet::from([u.clone()]),
        BTreeSet::new(),
    )
    .unwrap();
    assert_eq!(
        shared.abduce_additive(&observed),
        Err(ScmError::SharedNoise("u".into()))
    );
    assert_eq!(
        shared.abduce_additive(&assignment([(&x, Expr::integer(2))])),
        Err(ScmError::MissingObservation("y".into())),
    );
    for rhs in [
        Expr::integer(0),
        Expr::mul([Expr::integer(2), var(&u)]),
        Expr::add([var(&u), square(var(&u))]),
    ] {
        let non_unit = StructuralCausalModel::new(
            assignment([(&x, rhs)]),
            BTreeSet::from([u.clone()]),
            BTreeSet::new(),
        )
        .unwrap();
        assert_eq!(
            non_unit.abduce_additive(&assignment([(&x, rat(2, 3))])),
            Err(ScmError::NonAdditiveNoise("x".into())),
        );
    }
    let unused = StructuralCausalModel::new(
        assignment([(&x, var(&u))]),
        BTreeSet::from([u, v]),
        BTreeSet::new(),
    )
    .unwrap();
    assert_eq!(
        unused.abduce_additive(&assignment([(&x, rat(2, 3))])),
        Err(ScmError::UnusedNoise("v".into())),
    );
}
