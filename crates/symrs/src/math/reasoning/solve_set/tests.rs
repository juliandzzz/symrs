use super::*;
use crate::math::PredicateDecision;
use num_bigint::BigInt;
use num_rational::BigRational;

fn var(name: &str) -> Expr {
    Expr::symbol(name)
}
fn eq_zero(expression: Expr) -> Equation {
    Equation::equal(expression, Expr::integer(0))
}
fn pow(expression: Expr, exponent: i32) -> Expr {
    Expr::pow(expression, BigInt::from(exponent)).expect("integer power")
}
fn finite(result: SolveSet) -> Vec<FiniteRoot> {
    match result {
        SolveSet::Finite { roots, .. } => roots,
        other => panic!("expected finite roots, got {other:?}"),
    }
}

#[test]
fn parameterized_linear_equation_has_the_mandatory_three_branches() {
    let a = var("a");
    let b = var("b");
    let x = var("x");
    let result = solve_equation_set(
        &[Equation::equal(Expr::mul([a.clone(), x]), b.clone())],
        &[Symbol::new("x")],
    )
    .expect("linear trichotomy");
    let SolveSet::Parametric(solution) = result else {
        panic!("expected parameter solution");
    };
    assert_eq!(solution.branches().len(), 3);
    assert!(solution.branches().iter().any(|branch| matches!(branch.result(), ParametricBranchResult::Root(root) if root == &Expr::mul([b.clone(), pow(a.clone(), -1)]))));
    assert!(solution.branches().iter().any(|branch| matches!(branch.result(), ParametricBranchResult::Empty if branch.conditions().contains(&Predicate::equal(a.clone(), Expr::integer(0))) && branch.conditions().contains(&Predicate::not_equal(b.clone(), Expr::integer(0))))));
    assert!(solution.branches().iter().any(|branch| matches!(branch.result(), ParametricBranchResult::AllReals if branch.conditions().contains(&Predicate::equal(a.clone(), Expr::integer(0))) && branch.conditions().contains(&Predicate::equal(b.clone(), Expr::integer(0))))));
}

#[test]
fn parametric_results_retain_unknown_variable_assumptions() {
    let a = var("a");
    let b = var("b");
    let x = var("x");
    let root = Expr::mul([b, pow(a, -1)]);
    let mut assumptions = Assumptions::new();
    assumptions
        .assume(Predicate::positive(x.clone()), true)
        .expect("positive assumption");

    let result = solve_equation_set_with_assumptions(
        &[Equation::equal(Expr::mul([var("a"), x.clone()]), var("b"))],
        &[Symbol::new("x")],
        &assumptions,
    )
    .expect("assumption-aware parameter trichotomy");
    let SolveSet::Parametric(solution) = result else {
        panic!("expected parameter solution");
    };
    let root_branch = solution
        .branches()
        .iter()
        .find(|branch| matches!(branch.result(), ParametricBranchResult::Root(_)))
        .expect("nondegenerate branch");
    assert!(
        root_branch
            .conditions()
            .contains(&Predicate::positive(root.clone()))
    );
    let all_reals = solution
        .branches()
        .iter()
        .find(|branch| matches!(branch.result(), ParametricBranchResult::AllReals))
        .expect("identity branch");
    assert!(all_reals.conditions().contains(&Predicate::positive(x)));
}

#[test]
fn univariate_real_roots_are_certified_and_have_exact_multiplicity() {
    let x = var("x");
    let factor = Expr::add([x.clone(), Expr::integer(-1)]);
    let cubic = Expr::mul([factor.clone(), factor.clone(), factor]);
    let roots =
        finite(solve_equation_set(&[eq_zero(cubic)], &[Symbol::new("x")]).expect("exact cubic"));
    assert_eq!(roots.len(), 1);
    assert_eq!(roots[0].multiplicity(), RootMultiplicity::Exact(3));
    assert!(
        roots[0]
            .residual_certificates()
            .iter()
            .all(|certificate| certificate.residual().is_zero())
    );
    let quadratic = eq_zero(Expr::add([pow(x, 2), Expr::integer(-2)]));
    let roots =
        finite(solve_equation_set(&[quadratic], &[Symbol::new("x")]).expect("exact quadratic"));
    assert_eq!(roots.len(), 2);
    assert!(
        roots
            .iter()
            .all(|root| root.multiplicity() == RootMultiplicity::Exact(1))
    );
}

#[test]
fn multivariate_finite_points_reuse_a13_exact_certificates() {
    let x = var("x");
    let y = var("y");
    let equations = [
        eq_zero(Expr::add([pow(x.clone(), 2), Expr::integer(-2)])),
        eq_zero(Expr::add([
            y,
            Expr::mul([Expr::integer(-1), x]),
            Expr::integer(-1),
        ])),
    ];
    let roots = finite(
        solve_equation_set(&equations, &[Symbol::new("x"), Symbol::new("y")])
            .expect("bounded real system"),
    );
    assert_eq!(roots.len(), 2);
    assert!(
        roots
            .iter()
            .all(|root| root.multiplicity() == RootMultiplicity::DistinctPoint)
    );
    assert!(roots.iter().all(|root| {
        root.residual_certificates()
            .iter()
            .all(|certificate| certificate.residual().is_zero())
    }));
}

#[test]
fn rational_domain_holes_and_reciprocal_zeros_are_exact() {
    let x = var("x");
    let factor = Expr::add([x.clone(), Expr::integer(-1)]);
    let hole = Expr::mul([factor.clone(), pow(factor.clone(), -1), factor]);
    assert!(matches!(
        solve_equation_set(&[eq_zero(hole)], &[Symbol::new("x")]).expect("domain hole"),
        SolveSet::Empty
    ));
    assert!(matches!(
        solve_equation_set(&[eq_zero(pow(x, -1))], &[Symbol::new("x")]).expect("reciprocal"),
        SolveSet::Empty
    ));
}

#[test]
fn all_zero_rational_equation_reports_its_real_domain_complement() {
    let x = var("x");
    let result = solve_equation_set(
        &[eq_zero(Expr::mul([Expr::integer(0), pow(x, -1)]))],
        &[Symbol::new("x")],
    )
    .expect("rational identity");
    let SolveSet::PositiveDimensional(set) = result else {
        panic!("expected positive-dimensional set");
    };
    assert_eq!(set.dimension(), 1);
    assert_eq!(set.defined_when().len(), 1);
}

#[test]
fn resultant_preflight_proves_inconsistency_without_guessing() {
    let x = var("x");
    let equations = [
        eq_zero(x.clone()),
        eq_zero(Expr::add([x, Expr::integer(-1)])),
    ];
    assert!(matches!(
        solve_equation_set(&equations, &[Symbol::new("x"), Symbol::new("y")]).expect("resultant"),
        SolveSet::Empty
    ));
}

#[test]
fn inequalities_transcendentals_and_uncertain_real_loci_are_refused() {
    let x = var("x");
    assert!(matches!(
        solve_equation_set(
            &[Equation::new(
                x.clone(),
                EquationRelation::LessThan,
                Expr::integer(0)
            )],
            &[Symbol::new("x")]
        )
        .expect("inequality refusal"),
        SolveSet::Unsupported(SolveSetUnsupported::Inequality)
    ));
    assert!(matches!(
        solve_equation_set(&[eq_zero(Expr::apply("sin", [x]))], &[Symbol::new("x")])
            .expect("transcendental refusal"),
        SolveSet::Unsupported(SolveSetUnsupported::Transcendental)
    ));
    let circle = eq_zero(Expr::add([
        pow(var("x"), 2),
        pow(var("y"), 2),
        Expr::integer(1),
    ]));
    assert!(matches!(
        solve_equation_set(&[circle], &[Symbol::new("x"), Symbol::new("y")])
            .expect("real locus remains unknown"),
        SolveSet::Unsupported(SolveSetUnsupported::RealLocusUndetermined)
    ));
}

#[test]
fn rational_powers_are_refused_as_unsupported_not_as_degree_limits() {
    let x = var("x");
    let root = Expr::pow_rational(x, BigRational::new(1.into(), 2.into()))
        .expect("symbolic real square root");

    assert!(matches!(
        solve_equation_set(&[eq_zero(root)], &[Symbol::new("x")])
            .expect("unsupported rational-power equation"),
        SolveSet::Unsupported(SolveSetUnsupported::UnsupportedExpression)
    ));
}

#[test]
fn zero_variable_sets_and_resource_limits_are_typed() {
    assert!(
        matches!(solve_equation_set(&[eq_zero(Expr::integer(0))], &[]).expect("true equation"), SolveSet::Finite { roots, .. } if roots.len() == 1 && roots[0].coordinates().is_empty())
    );
    assert!(matches!(
        solve_equation_set(&[eq_zero(Expr::integer(1))], &[]).expect("false equation"),
        SolveSet::Empty
    ));
    let limits = SolveSetLimits {
        max_degree: 1,
        ..SolveSetLimits::default()
    };
    assert!(matches!(
        solve_equation_set_with_limits(&[eq_zero(pow(var("x"), 2))], &[Symbol::new("x")], limits)
            .expect("bounded request"),
        SolveSet::ResourceLimit(SolveSetResource::Degree { limit: 1 })
    ));
}

#[test]
fn rational_root_is_exact() {
    let x = var("x");
    let equation = eq_zero(Expr::add([
        x,
        Expr::mul([Expr::integer(-1), Expr::rational(1, 2).expect("half")]),
    ]));
    let roots =
        finite(solve_equation_set(&[equation], &[Symbol::new("x")]).expect("rational root"));
    let expected = RealAlgebraic::from_rational(BigRational::new(1.into(), 2.into()))
        .expect("rational algebraic");
    assert_eq!(roots.len(), 1);
    assert!(
        roots[0].coordinates()[0]
            .equals(&expected)
            .expect("exact equality")
    );
}

#[test]
fn assumptions_discharge_a_proven_source_domain_guard() {
    let x = var("x");
    let condition = DomainCondition::predicate("real.positive", [x.clone()]);
    let guarded_zero = Expr::integer(0).with_domain_condition(condition);
    let equation = eq_zero(guarded_zero);
    let mut assumptions = Assumptions::new();
    assumptions
        .assume(Predicate::positive(x), true)
        .expect("positive assumption");

    let result =
        solve_equation_set_with_assumptions(&[equation], &[Symbol::new("x")], &assumptions)
            .expect("guarded identity");
    let SolveSet::PositiveDimensional(set) = result else {
        panic!("expected positive-dimensional set");
    };
    assert!(set.domain_conditions().is_empty());
    assert_eq!(
        set.defined_when(),
        &[Predicate::positive(Expr::symbol("x"))]
    );
}

#[test]
fn empty_equation_set_retains_assumptions_as_solution_restrictions() {
    let x = var("x");
    let mut assumptions = Assumptions::new();
    assumptions
        .assume(Predicate::positive(x.clone()), true)
        .expect("positive assumption");

    let result = solve_equation_set_with_assumptions(&[], &[Symbol::new("x")], &assumptions)
        .expect("empty equation set");
    let SolveSet::PositiveDimensional(set) = result else {
        panic!("expected positive-dimensional set");
    };
    assert_eq!(set.defined_when(), &[Predicate::positive(x)]);
}

#[test]
fn assumptions_remove_exactly_the_roots_they_exclude() {
    let x = var("x");
    let equation = eq_zero(Expr::add([pow(x.clone(), 2), Expr::integer(-2)]));
    let mut assumptions = Assumptions::new();
    assumptions
        .assume(Predicate::positive(x), true)
        .expect("positive assumption");

    let roots = finite(
        solve_equation_set_with_assumptions(&[equation], &[Symbol::new("x")], &assumptions)
            .expect("assumption-filtered roots"),
    );
    assert_eq!(roots.len(), 1);
    assert!(
        roots[0].coordinates()[0]
            .compare(
                &RealAlgebraic::from_rational(BigRational::from_integer(0.into()))
                    .expect("zero algebraic"),
            )
            .expect("exact root sign")
            .is_gt()
    );
    assert!(roots[0].conditions().is_empty());
}

#[test]
fn insufficient_assumption_retains_a_conditional_domain_guard() {
    let x = var("x");
    let condition = DomainCondition::predicate("real.positive", [x.clone()]);
    let equation = eq_zero(Expr::integer(0).with_domain_condition(condition.clone()));
    let mut assumptions = Assumptions::new();
    assumptions
        .assume(Predicate::not_equal(x, Expr::integer(0)), true)
        .expect("nonzero assumption");

    let result =
        solve_equation_set_with_assumptions(&[equation], &[Symbol::new("x")], &assumptions)
            .expect("conditional identity");
    let SolveSet::PositiveDimensional(set) = result else {
        panic!("expected positive-dimensional set");
    };
    assert_eq!(set.domain_conditions(), &[condition]);
}

#[test]
fn unsupported_domain_predicate_stays_unknown_and_attached() {
    let x = var("x");
    let condition = DomainCondition::predicate("package.opaque_condition", [x.clone()]);
    let mut assumptions = Assumptions::new();
    assumptions
        .assume(Predicate::positive(x), true)
        .expect("positive assumption");
    assert_eq!(
        assumptions.decide_domain_condition(&condition),
        PredicateDecision::Unknown
    );
    let equation = eq_zero(Expr::integer(0).with_domain_condition(condition.clone()));

    let result =
        solve_equation_set_with_assumptions(&[equation], &[Symbol::new("x")], &assumptions)
            .expect("unknown guard remains conditional");
    let SolveSet::PositiveDimensional(set) = result else {
        panic!("expected positive-dimensional set");
    };
    assert_eq!(set.domain_conditions(), &[condition]);
}
