//! Fraction-field regressions: keep t transcendental even on vertical GTZ branches.

use super::*;
use crate::{Expr, GroebnerLimits};

fn ideal(
    generators: impl IntoIterator<Item = Expr>,
    vars: &[&str],
    params: &[&str],
) -> ParametricIdeal {
    PolynomialIdeal::over_parameters(
        &generators.into_iter().collect::<Vec<_>>(),
        &vars
            .iter()
            .map(|name| Symbol::new(*name))
            .collect::<Vec<_>>(),
        &params
            .iter()
            .map(|name| Symbol::new(*name))
            .collect::<Vec<_>>(),
        GroebnerLimits::default(),
    )
    .unwrap()
}

fn pow(x: &Expr, degree: i32) -> Expr {
    Expr::pow(x.clone(), degree).unwrap()
}

fn check_radical(input: &ParametricIdeal, expected: &ParametricIdeal, exponent: i32) {
    let radical = input.radical().unwrap();
    assert!(radical.same_basis(expected));
    assert!(radical.radical().unwrap().same_basis(&radical));
    for g in input.generators().unwrap() {
        assert!(radical.normal_form(&g).unwrap().is_zero());
    }
    for g in radical.generators().unwrap() {
        assert!(input.normal_form(&pow(&g, exponent)).unwrap().is_zero());
    }
}

fn check_components(input: &ParametricIdeal, expected_primes: &[ParametricIdeal]) {
    let components = input.primary_decomposition().unwrap();
    assert_eq!(components.len(), expected_primes.len());
    let mut intersection = components[0].primary().clone();
    for component in &components {
        let prime = component.associated_prime();
        assert!(
            expected_primes
                .iter()
                .any(|expected| expected.same_basis(prime))
        );
        assert!(component.primary().radical().unwrap().same_basis(prime));
        assert!(prime.radical().unwrap().same_basis(prime));
        intersection = intersection.intersection(component.primary()).unwrap();
    }
    assert!(input.same_basis(&intersection));
}

#[test]
fn primitive_rows_do_not_replace_saturated_contraction() {
    let [t, u, x, y, z] = ["t", "u", "x", "y", "z"].map(Expr::symbol);
    // The primitive rows tx-z, ty-z also vanish at t=z=0, x != y.
    let input = ideal(
        [(&t * &x - &z) * (&t + &u), (&t * &y - &z) * pow(&u, -1)],
        &["x", "y", "z"],
        &["u", "t"],
    );
    let rows = input.primitive_generators().unwrap();
    let model = input.contraction().unwrap();
    let difference = Polynomial::from_expr(&(&x - &y)).unwrap();
    assert!(
        !PolynomialIdeal::new(rows, model.variables().iter().cloned())
            .unwrap()
            .contains(&difference)
            .unwrap()
    );
    assert!(model.contains(&difference).unwrap());
    assert!(
        model
            .saturate(&Polynomial::from_expr(&(&t * &u)).unwrap())
            .unwrap()
            .equals(&model)
            .unwrap()
    );
    assert!(input.localize(&model).unwrap().same_basis(&input));
    // Partially overlapping coefficient denominators require their LCM, not their product.
    let row = &x + &y * pow(&(&t * &u), -1) + &z * pow(&(&t * (&u + 1)), -1);
    let cleared = &t * &u * (&u + 1) * &x + (&u + 1) * &y + &u * &z;
    let mixed = ideal([row], &["x", "y", "z"], &["t", "u"]);
    assert_eq!(
        mixed.primitive_generators().unwrap(),
        [Polynomial::from_expr(&cleared).unwrap()]
    );
}

#[test]
fn finite_seidenberg_and_crt_preserve_multiplicities_and_denominators() {
    let [x, y, t, u] = ["x", "y", "t", "u"].map(Expr::symbol);
    let p = &t * &x - &u;
    let q = &x * &x - &t;
    let r = &y - &t * &t;
    let make = |g| ideal(g, &["x", "y"], &["t", "u"]);
    let input = make([pow(&p, 2) * pow(&q, 3), pow(&r, 2)]);
    let expected = make([&p * &q, r.clone()]);
    let radical = input.zero_dimensional_radical().unwrap();
    assert!(radical.same_basis(&expected));
    check_radical(&input, &expected, 3);
    let components = input.zero_dimensional_primary_decomposition().unwrap();
    assert_eq!(components.len(), 2);
    for (f, e) in [(p, 2), (q, 3)] {
        let primary = make([pow(&f, e), pow(&r, 2)]);
        let prime = make([f, r.clone()]);
        assert!(
            components.iter().any(
                |c| c.primary().same_basis(&primary) && c.associated_prime().same_basis(&prime)
            )
        );
    }
}

#[test]
fn separating_form_detects_joint_splitting_and_rejects_bad_choices() {
    let [x, y, t] = ["x", "y", "t"].map(Expr::symbol);
    let make = |g| ideal(g, &["x", "y"], &["t"]);
    let f = &x * &x - &t;
    let input = make([f.clone(), &y * &y - &t]);
    // Each coordinate polynomial is irreducible; x and x+y are both nonseparating.
    let limits = PrimaryDecompositionLimits::default().with_max_separator_attempts(2);
    assert!(matches!(
        input.primary_decomposition_with_limits(limits),
        Err(CommutativeAlgebraError::Limit {
            resource: "primary separator attempts",
            limit: 2
        })
    ));
    check_components(&input, &[make([f.clone(), &y - &x]), make([f, &y + &x])]);
}

#[test]
fn embedded_primary_and_minimal_primes_are_distinct() {
    let [x, y, t] = ["x", "y", "t"].map(Expr::symbol);
    let a = &x - &t;
    let b = &y - &t * &t;
    let make = |g| ideal(g, &["x", "y"], &["t"]);
    let input = make(vec![&a * &a, &a * &b]);
    let line = make(vec![a.clone()]);
    let point = make(vec![a, b]);
    check_radical(&input, &line, 2);
    check_components(&input, &[line.clone(), point]);
    assert_eq!(input.associated_primes().unwrap().len(), 2);
    let minimal = input.minimal_primes().unwrap();
    assert_eq!(minimal.len(), 1);
    assert!(minimal[0].same_basis(&line));
    assert!(matches!(
        input.zero_dimensional_radical(),
        Err(CommutativeAlgebraError::NotZeroDimensional)
    ));
    assert!(matches!(
        input.zero_dimensional_primary_decomposition(),
        Err(CommutativeAlgebraError::NotZeroDimensional)
    ));
}

#[test]
fn mixed_dimensions_and_nonmonic_vertical_splits() {
    let [x, y, z, t] = ["x", "y", "z", "t"].map(Expr::symbol);
    let make = |g| ideal(g, &["x", "y", "z"], &["t"]);
    let a = &y - &t;
    let b = &z - &t * &t;
    let input = make(vec![&x * &a, &x * &b]);
    check_components(&input, &[make(vec![x.clone()]), make(vec![a, b])]);
    assert_eq!(input.minimal_primes().unwrap().len(), 2);
    let h = &x - &t;
    let relation = &h * &y - &z;
    let input = make(vec![relation.clone(), &h * &z, &z * &z]);
    let limits = PrimaryDecompositionLimits::default().with_max_saturation_exponent(1);
    assert!(matches!(
        input.primary_decomposition_with_limits(limits),
        Err(CommutativeAlgebraError::Limit {
            resource: "primary saturation exponent",
            limit: 1
        })
    ));
    check_components(&input, &[make(vec![y, z.clone()]), make(vec![h, z])]);
}

#[test]
fn bethe_q_system_splits_singular_strings_and_physical_branch() {
    let [p, s, t, k] = ["p", "s", "t", "kappa"].map(Expr::symbol);
    // Two-site XXX chain, unit rapidity shift. For Q(z)=z²+sz+p and
    // D(z)=z(z-t), set both coefficients of the remainder of
    // D(z+1)Q(z-1) + kappa D(z)Q(z+1) modulo Q(z) to zero.
    for (t, k, parameter, count) in [
        (Expr::integer(0), k, "kappa", 2),
        (t, Expr::integer(2), "t", 3),
    ] {
        let make = |g| ideal(g, &["p", "s"], &[parameter]);
        let linear = (1 - &k) * (&s - &s * &s + 2 * &p + &t - &s * &t);
        let constant = &p * (3 - 2 * &t - &s) + (1 - &t) * (1 - &s) + &k * &p * (2 * &t + &s - 1);
        let input = make([linear, constant]);
        let components = input.primary_decomposition().unwrap();
        assert_eq!(components.len(), count);
        let physical = make([(&k - 1) * (&s + &t) + 2, 2 * &p - (&s - 1) * (&s + &t)]);
        // Singular strings {θ,θ−1} have Q(θ)=0, θ=0 or t.
        let exclude = &p * (&t * &t + &s * &t + &p);
        assert!(input.saturate(&exclude).unwrap().same_basis(&physical));
        assert!(components.iter().any(|c| c.primary().same_basis(&physical)));
        let singular = components
            .iter()
            .filter(|c| {
                c.associated_prime()
                    .normal_form(&exclude)
                    .unwrap()
                    .is_zero()
            })
            .count();
        assert_eq!(singular, count - 1);
        let reduced = input.zero_dimensional_radical().unwrap();
        assert_eq!(input.same_basis(&reduced), count == 3);
    }
}

#[test]
fn shape_fast_path_scales_without_auxiliary_variables_or_factorization() {
    let t = Expr::symbol("t");
    let z = Expr::symbol("z");
    for n in [4, 8, 16, 32] {
        let mut variables = (0..n)
            .map(|i| Symbol::new(format!("x{i}")))
            .collect::<Vec<_>>();
        let mut generators = variables
            .iter()
            .map(|v| Expr::from(v) - &t * &z)
            .collect::<Vec<_>>();
        variables.push(Symbol::new("z"));
        let relation = pow(&z, n) - &t;
        generators.push(pow(&relation, 2));
        let params = [Symbol::new("t")];
        let limits = GroebnerLimits::default().with_max_variables(variables.len() + 1);
        let input =
            PolynomialIdeal::over_parameters(&generators, &variables, &params, limits).unwrap();
        let radical = input.zero_dimensional_radical().unwrap();
        assert_eq!(
            radical.primitive_generators().unwrap().len(),
            variables.len()
        );
        assert!(radical.normal_form(&relation).unwrap().is_zero());
        assert!(!input.normal_form(&relation).unwrap().is_zero());
        assert_eq!(
            radical
                .hilbert_series_with_limits(super::super::HilbertLimits::default())
                .unwrap()
                .degree(),
            BigInt::from(n)
        );
    }
}

#[test]
fn finite_boundary_cases_and_explicit_limits() {
    let [x, t] = ["x", "t"].map(Expr::symbol);
    let make = |g| ideal(g, &["x"], &["t"]);
    let zero = make(vec![]);
    let unit = make(vec![t.clone()]);
    assert!(unit.zero_dimensional_radical().unwrap().is_unit_ideal());
    assert!(unit.primary_decomposition().unwrap().is_empty());
    assert!(zero.radical().unwrap().is_zero());
    assert!(
        zero.primary_decomposition().unwrap()[0]
            .associated_prime()
            .is_zero()
    );
    assert!(
        ideal([], &[], &["t"])
            .zero_dimensional_radical()
            .unwrap()
            .is_zero()
    );
    let input = make(vec![pow(&(&x - &t), 3)]);
    let bound = RadicalLimits::new(ModuleIdealLimits::default(), 2);
    assert!(matches!(
        input.zero_dimensional_radical_with_limits(bound),
        Err(CommutativeAlgebraError::Limit {
            resource: "radical eliminant degree",
            limit: 2
        })
    ));
    let input = make(vec![&x * &x - &t]);
    let limits = PrimaryDecompositionLimits::default().with_factorization_limits(
        MultivariateFactorizationLimits {
            max_input_terms: 0,
            ..Default::default()
        },
    );
    assert!(matches!(
        input.primary_decomposition_with_limits(limits),
        Err(CommutativeAlgebraError::Limit {
            resource: "primary factorization input terms",
            limit: 0
        })
    ));
}

#[test]
fn coordinate_crt_splits_product_fibers_without_shape_search() {
    let t = Expr::symbol("t");
    let names = ["a", "b", "c", "d"];
    for n in 2..=4 {
        let rows = names[..n].iter().map(|name| {
            let x = Expr::symbol(*name);
            &x * (&x - &t)
        });
        let input = ideal(rows, &names[..n], &["t"]);
        let limits = PrimaryDecompositionLimits::default().with_max_separator_attempts(0);
        let components = input.primary_decomposition_with_limits(limits).unwrap();
        assert_eq!(components.len(), 1 << n);
        for point in components {
            assert!(point.primary().same_basis(point.associated_prime()));
            for name in &names[..n] {
                let value = point.primary().normal_form(&Expr::symbol(*name)).unwrap();
                assert!(value.is_zero() || value == t);
            }
        }
        let tight = limits.with_max_components((1 << n) - 1);
        assert!(matches!(
            input.primary_decomposition_with_limits(tight),
            Err(CommutativeAlgebraError::Limit {
                resource: "primary components",
                ..
            })
        ));
    }
}

#[test]
fn separating_form_also_splits_nonreduced_joint_extensions() {
    let [x, y, t] = ["x", "y", "t"].map(Expr::symbol);
    let make = |g| ideal(g, &["x", "y"], &["t"]);
    let f = &x * &x - &t;
    let input = make([f.clone(), pow(&(&y * &y - &t), 2)]);
    let components = input.primary_decomposition().unwrap();
    assert_eq!(components.len(), 2);
    for g in [&y - &x, &y + &x] {
        let primary = make([f.clone(), pow(&g, 2)]);
        let prime = make([f.clone(), g]);
        assert!(
            components.iter().any(
                |c| c.primary().same_basis(&primary) && c.associated_prime().same_basis(&prime)
            )
        );
    }
}

#[test]
fn vertical_equations_do_not_create_parameter_specializations() {
    let [x, y, t] = ["x", "y", "t"].map(Expr::symbol);
    let make = |g| ideal([g], &["x", "y"], &["t"]);
    // Localizing in x gives h=x² and a vertical model (x²,tx). Its
    // embedded (x,t) component disappears on contracting over the base field.
    let hyperbola = &x * &y - &t;
    let input = make(&x * &hyperbola);
    check_components(&input, &[make(x), make(hyperbola)]);
}

#[test]
fn outer_degree_limits_do_not_charge_parameter_powers() {
    let [x, y, t] = ["x", "y", "t"].map(Expr::symbol);
    let f = &x * &y - pow(&t, 73);
    let make = |g| ideal([g], &["x", "y"], &["t"]);
    check_radical(&make(pow(&f, 2)), &make(f), 2);
}

#[test]
fn lex_projection_reorders_variables_without_renaming_caller_symbols() {
    let names = ["\0symrs::ideal::0", "z", "a"];
    let [x, z, a] = names.map(Expr::symbol);
    let t = Expr::symbol("t");
    let input = ParametricIdeal::compute(
        &[&x * &t - &z, &a * &a - &x],
        Some(&names.map(Symbol::new)),
        &[Symbol::new("t")],
        MonomialOrder::Grevlex,
        GroebnerLimits::default(),
    )
    .unwrap();
    let eliminated = input
        .eliminate(&[Symbol::new("a"), Symbol::new(names[0])])
        .unwrap();
    assert!(eliminated.is_zero());
    assert_eq!(eliminated.variables(), &[Symbol::new("z")]);
    let distinct = input.eliminate(&[Symbol::new(names[0])]).unwrap();
    assert!(
        distinct
            .normal_form(&(&a * &a * &t - &z))
            .unwrap()
            .is_zero()
    );
    assert_eq!(distinct.variables(), &[Symbol::new("z"), Symbol::new("a")]);
    assert_eq!(distinct.parameters(), &[Symbol::new("t")]);
}
