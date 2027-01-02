//! Public solver contract: exact point sets, guarded families and integral lattices.

use std::collections::{BTreeSet, HashMap};

use num_rational::BigRational;
use symrs::math::solving::equations::{
    Completeness, SolutionBranch, SolutionSet, SolutionValue, SolveDomain, SolveError,
    solve_in_domain,
};
use symrs::math::{AlgebraicExtension, Zp64};
use symrs::{
    DomainCondition, Expr, ParseOptions, RationalFunction, Symbol, parse_expr, parse_expr_with,
};

fn solve(input: &[&str], vars: &[&str], domain: SolveDomain) -> SolutionSet {
    let expressions = input
        .iter()
        .map(|s| parse_expr_with(s, ParseOptions::mathematica()).unwrap())
        .collect::<Vec<_>>();
    let variables = vars.iter().map(Symbol::new).collect::<Vec<_>>();
    let result = solve_in_domain(&expressions, &variables, domain).unwrap();
    assert_eq!(result.completeness, Completeness::Complete);
    assert!(
        result
            .branches
            .iter()
            .all(|b| b.completeness == Completeness::Complete)
    );
    result
}

fn sqrt_two() -> AlgebraicExtension {
    AlgebraicExtension::new(
        [-2, 0, 1].map(|n| BigRational::from_integer(n.into())),
        Expr::symbol("alpha"),
    )
    .unwrap()
}

#[test]
fn equations_zero_dimensional_across_six_domains() {
    use SolveDomain::*;
    for (domain, count) in [
        (Integers, 0),
        (Rationals, 0),
        (Reals, 2),
        (Complexes, 2),
        (FiniteField(Zp64::new(7).unwrap()), 2),
        (AlgebraicExtension(sqrt_two()), 2),
    ] {
        let result = solve(&["x^2-2", "y-x"], &["y", "x"], domain);
        assert_eq!(result.branches.len(), count, "{result:?}");
        if count > 0 {
            assert!(result.is_zero_dimensional());
            for branch in result.branches {
                assert_eq!(branch.assignments.len(), 2);
                assert!(branch.equations.is_empty() && branch.free_parameters.is_empty());
            }
        }
    }
    assert_eq!(solve(&["x^2+1"], &["x"], Reals).branches.len(), 0);
    assert_eq!(solve(&["x^2+1"], &["x"], Complexes).branches.len(), 2);
}

#[test]
fn equations_distinguished_extension_embedding() {
    let field = sqrt_two();
    let result = solve(
        &["x-alpha"],
        &["x"],
        SolveDomain::AlgebraicExtension(field.clone()),
    );
    assert_eq!(result.branches.len(), 1);
    assert!(
        matches!(result.branches[0].assignments.as_slice(), [(v, SolutionValue::Algebraic(c))] if v.name() == "x" && c == &field.generator())
    );
}

#[test]
fn equations_cancellation_does_not_restore_a_pole() {
    let expression = parse_expr("x^2-1")
        .unwrap()
        .with_domain_condition(DomainCondition::NonZero(parse_expr("x-1").unwrap()));
    for domain in [
        SolveDomain::Integers,
        SolveDomain::Rationals,
        SolveDomain::Reals,
        SolveDomain::Complexes,
        SolveDomain::FiniteField(Zp64::new(5).unwrap()),
        SolveDomain::AlgebraicExtension(sqrt_two()),
    ] {
        let set = solve_in_domain(
            std::slice::from_ref(&expression),
            &[Symbol::new("x")],
            domain,
        )
        .unwrap();
        assert_eq!(set.branches.len(), 1, "{set:?}");
    }
    assert!(
        solve(&["(x^2-1)/(x-1)", "x-1"], &["x"], SolveDomain::Rationals)
            .branches
            .is_empty()
    );
}

// Replay the conjunction defining a rational branch at an independently supplied point.
fn contains(branch: &SolutionBranch, point: &[(&str, i64)]) -> bool {
    let values = point
        .iter()
        .map(|(s, n)| (Symbol::new(s), BigRational::from_integer((*n).into())))
        .collect::<HashMap<_, _>>();
    let eval = |e: &Expr| {
        RationalFunction::from_expr_algebraic(e)
            .unwrap()
            .evaluate(&values)
            .unwrap()
    };
    branch
        .equations
        .iter()
        .all(|p| eval(&p.to_expr()) == BigRational::from_integer(0.into()))
        && branch.conditions.iter().all(|g| match g {
            DomainCondition::NonZero(e) => eval(e) != BigRational::from_integer(0.into()),
            _ => panic!("unexpected predicate {g:?}"),
        })
        && branch.assignments.iter().all(|(s, value)| {
            let SolutionValue::Expression(e) = value else {
                panic!("expected a rational expression")
            };
            values[s] == eval(e)
        })
}

#[test]
fn equations_nested_rank_drops_are_disjoint_and_exhaustive() {
    let set = solve(&["a*x-b", "x*y"], &["x", "y"], SolveDomain::Rationals);
    let mut visited = BTreeSet::new();
    for a in -1..=1 {
        for b in -1..=1 {
            for x in -2..=2 {
                for y in -1..=1 {
                    let point = [("a", a), ("b", b), ("x", x), ("y", y)];
                    let mut count = 0;
                    for (index, branch) in set.branches.iter().enumerate() {
                        if contains(branch, &point) {
                            visited.insert(index);
                            count += 1;
                        }
                    }
                    assert_eq!(
                        count,
                        usize::from(a * x == b && x * y == 0),
                        "{point:?}: {set:?}"
                    );
                }
            }
        }
    }
    assert_eq!(visited.len(), set.branches.len());
}

#[test]
fn equations_posdimensional_poles_and_mixed_dimensions() {
    let result = solve(&["x*y", "x*z"], &["x", "y", "z"], SolveDomain::Rationals);
    let dims: BTreeSet<_> = result.branches.iter().map(|b| b.dimension).collect();
    assert_eq!(dims, BTreeSet::from([1, 2]));
    let result = solve(&["(x*y)/y"], &["x", "y"], SolveDomain::Rationals);
    assert_eq!(result.dimension(), Some(1));
    for y in -2..=2 {
        assert_eq!(
            result
                .branches
                .iter()
                .any(|b| contains(b, &[("x", 0), ("y", y)])),
            y != 0
        );
    }
}

#[test]
fn equations_quadratic_ramification_is_not_a_pole_or_a_real_cut_in_c() {
    for domain in [SolveDomain::Reals, SolveDomain::Complexes] {
        let set = solve(&["x^2-a"], &["x"], domain);
        assert_eq!(set.branches.len(), 3, "{set:?}");
        let special = set
            .branches
            .iter()
            .filter(|b| !b.equations.is_empty())
            .collect::<Vec<_>>();
        assert_eq!(special.len(), 1);
        assert!(contains(special[0], &[("x", 0), ("a", 0)]));
        for branch in set.branches.iter().filter(|b| b.equations.is_empty()) {
            assert_eq!(branch.free_parameters, [Symbol::new("a")]);
            assert_eq!(branch.assignments.len(), 1);
            assert_eq!(
                branch
                    .conditions
                    .iter()
                    .any(|c| matches!(c, DomainCondition::Predicate { .. })),
                matches!(set.domain, SolveDomain::Reals)
            );
        }
    }
    assert!(
        solve(&["x^2+1"], &["x", "y"], SolveDomain::Reals)
            .branches
            .is_empty()
    );
    assert_eq!(
        solve(&["x^2+1"], &["x", "y"], SolveDomain::Complexes)
            .branches
            .len(),
        2
    );
}

#[test]
fn equations_integral_lattice_is_primitive_and_honors_divisibility() {
    let set = solve(
        &["(6*x+10*y-2)/3", "3*x+5*y-1"],
        &["x", "y"],
        SolveDomain::Integers,
    );
    assert_eq!(set.branches.len(), 1);
    let branch = &set.branches[0];
    assert_eq!(branch.dimension, 1);
    let parameter = &branch.free_parameters[0];
    let mut points = Vec::new();
    for t in [-1, 0, 1] {
        let values = HashMap::from([(parameter.clone(), BigRational::from_integer(t.into()))]);
        let coordinates = branch
            .assignments
            .iter()
            .map(|(_, v)| {
                let SolutionValue::Expression(e) = v else {
                    panic!()
                };
                let value = RationalFunction::from_expr_algebraic(e)
                    .unwrap()
                    .evaluate(&values)
                    .unwrap();
                assert!(value.is_integer());
                value.to_integer()
            })
            .collect::<Vec<_>>();
        assert_eq!(&coordinates[0] * 3 + &coordinates[1] * 5, 1.into());
        points.push(coordinates);
    }
    assert!(matches!(
        i64::try_from(&points[1][0] - &points[0][0]),
        Ok(5 | -5)
    ));
    assert!(
        solve(&["6*x+10*y-1"], &["x", "y"], SolveDomain::Integers)
            .branches
            .is_empty()
    );
    assert!(
        solve(&["2*x-1"], &["x"], SolveDomain::Integers)
            .branches
            .is_empty()
    );
}

#[test]
fn equations_invalid_ring_and_cancellation_are_not_empty_solutions() {
    let x = Symbol::new("x");
    assert!(solve_in_domain(&[], &[x.clone(), x], SolveDomain::Rationals).is_err());
    let token = symrs::CancellationToken::new();
    token.cancel();
    let result =
        symrs::with_cancellation(&token, || solve_in_domain(&[], &[], SolveDomain::Integers));
    assert!(matches!(result, Err(SolveError::Cancelled(_))));
}

#[test]
fn equations_affine_space_empty_system_and_inconsistent_fibers() {
    for domain in [
        SolveDomain::Integers,
        SolveDomain::Rationals,
        SolveDomain::Reals,
        SolveDomain::Complexes,
        SolveDomain::FiniteField(Zp64::new(7).unwrap()),
        SolveDomain::AlgebraicExtension(sqrt_two()),
    ] {
        let set = solve(&[], &["x", "y"], domain.clone());
        assert_eq!(set.dimension(), Some(2));
        assert_eq!(
            set.branches[0].free_parameters,
            [Symbol::new("x"), Symbol::new("y")]
        );
        assert!(solve(&["1"], &["x"], domain.clone()).branches.is_empty());
        assert!(
            solve(&["x^2-1", "x^2-2"], &["x"], domain)
                .branches
                .is_empty()
        );
    }
}

#[test]
fn equations_higher_degree_families_retain_their_defining_constraint() {
    let set = solve(&["a*x^5-b"], &["x"], SolveDomain::Rationals);
    for a in -1..=1 {
        for x in -2_i64..=2 {
            for b in [a * x.pow(5), 1 + a * x.pow(5)] {
                let point = [("a", a), ("b", b), ("x", x)];
                let count = set
                    .branches
                    .iter()
                    .filter(|branch| contains(branch, &point))
                    .count();
                assert_eq!(count, usize::from(a * x.pow(5) == b), "{point:?}: {set:?}");
            }
        }
    }
}
