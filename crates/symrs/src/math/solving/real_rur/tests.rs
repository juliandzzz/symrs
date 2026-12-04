use super::*;
use crate::Expr;
use num_traits::{One, Zero};
use std::cmp::Ordering;
fn polynomial(expression: Expr) -> Polynomial {
    Polynomial::from_expr(&expression).expect("test expression is polynomial")
}
fn var(name: &str) -> Expr {
    Expr::symbol(name)
}
fn pow(name: &str, exponent: u32) -> Expr {
    Expr::pow(var(name), exponent).expect("nonnegative exponent")
}
fn sum(terms: impl IntoIterator<Item = Expr>) -> Expr {
    Expr::add(terms)
}
fn solve(generators: &[Polynomial], variables: &[&str]) -> Result<RurSolutionSet, RurError> {
    let variables = variables
        .iter()
        .copied()
        .map(Symbol::new)
        .collect::<Vec<_>>();
    solve_real_polynomial_system_rur(generators, &variables)
}

#[test]
fn solves_coupled_rational_and_irrational_systems_exactly() {
    let x = var("x");
    let y = var("y");
    let sum5 = polynomial(sum([pow("x", 2), pow("y", 2), Expr::integer(-5)]));
    let product2 = polynomial(sum([Expr::mul([x.clone(), y.clone()]), Expr::integer(-2)]));
    let rational = solve(&[sum5, product2], &["x", "y"]).expect("finite radical system");
    assert_eq!(rational.solutions().len(), 4);
    assert_eq!(rational.certificate().unwrap().quotient_dimension(), 4);
    assert_eq!(rational.certificate().unwrap().trace_pairing_rank(), 4);
    let sum3 = polynomial(sum([pow("x", 2), pow("y", 2), Expr::integer(-3)]));
    let product1 = polynomial(sum([Expr::mul([x, y]), Expr::integer(-1)]));
    let irrational = solve(&[sum3, product1], &["x", "y"]).expect("finite irrational system");
    assert_eq!(irrational.solutions().len(), 4);
    assert!(
        irrational
            .solutions()
            .iter()
            .flatten()
            .any(|v| v.defining_polynomial().terms().count() > 2)
    );
}

#[test]
fn finds_later_separator_and_preserves_declared_variable_order() {
    let generators = [
        polynomial(sum([pow("x", 2), Expr::integer(-1)])),
        polynomial(sum([pow("y", 2), Expr::integer(-1)])),
        polynomial(sum([
            var("z"),
            Expr::mul([Expr::integer(-1), var("x")]),
            Expr::mul([Expr::integer(-1), var("y")]),
        ])),
    ];
    let variables = [Symbol::new("z"), Symbol::new("x"), Symbol::new("y")];
    let result = solve_real_polynomial_system_rur(&generators, &variables).unwrap();
    assert_eq!(result.certificate().unwrap().separating_candidate(), 2);
    assert_eq!(result.variables(), variables);
    assert_eq!(result.solutions().len(), 4);
    let two = RealAlgebraic::from_rational(BigRational::from_integer(2.into())).unwrap();
    let minus_two = RealAlgebraic::from_rational(BigRational::from_integer((-2).into())).unwrap();
    let zero = RealAlgebraic::from_rational(BigRational::zero()).unwrap();
    for tuple in result.solutions() {
        assert!(
            tuple[0].equals(&two).unwrap()
                || tuple[0].equals(&minus_two).unwrap()
                || tuple[0].equals(&zero).unwrap()
        );
    }
}

#[test]
fn solves_the_quadratic_rational_linear_back_substitution_system() {
    let generators = [
        polynomial(sum([pow("x", 2), Expr::integer(-2)])),
        polynomial(sum([
            var("y"),
            Expr::mul([Expr::integer(-1), var("x")]),
            Expr::integer(-1),
        ])),
    ];
    let result = solve(&generators, &["x", "y"]).unwrap();
    assert_eq!(result.solutions().len(), 2);
    let one = RealAlgebraic::from_rational(BigRational::one()).unwrap();
    for tuple in result.solutions() {
        assert!(
            tuple[0]
                .multiply(&tuple[0])
                .unwrap()
                .equals(&RealAlgebraic::from_rational(BigRational::from_integer(2.into())).unwrap())
                .unwrap()
        );
        assert!(tuple[0].add(&one).unwrap().equals(&tuple[1]).unwrap());
    }
}

#[test]
fn classifies_nonradical_positive_dimensional_unit_and_complex_only_inputs() {
    let repeated = polynomial(sum([pow("x", 2)]));
    assert!(matches!(
        solve(&[repeated], &["x"]),
        Err(RurError::NonRadicalIdeal {
            quotient_dimension: 2,
            trace_pairing_rank: 1
        })
    ));
    let positive = polynomial(Expr::mul([var("x"), var("y")]));
    assert!(matches!(
        solve(&[positive], &["x", "y"]),
        Err(RurError::NonZeroDimensional)
    ));
    let no_real = polynomial(sum([pow("x", 2), Expr::integer(1)]));
    let empty = solve(&[no_real], &["x"]).unwrap();
    assert!(empty.solutions().is_empty());
    assert!(!empty.is_unit_ideal());
    let unit = solve(
        &[
            polynomial(var("x")),
            polynomial(sum([var("x"), Expr::integer(-1)])),
        ],
        &["x"],
    )
    .unwrap();
    assert!(unit.solutions().is_empty());
    assert!(unit.is_unit_ideal());
    let no_real_curve = polynomial(sum([pow("x", 2), pow("y", 2), Expr::integer(1)]));
    assert!(matches!(
        solve(&[no_real_curve], &["x", "y"]),
        Err(RurError::NonZeroDimensional)
    ));
}

#[test]
fn handles_rational_scaling_redundancy_and_generator_reordering() {
    let scaled = polynomial(sum([
        Expr::mul([Expr::rational(2, 3).unwrap(), pow("x", 2)]),
        Expr::rational(-4, 3).unwrap(),
    ]));
    let redundant = polynomial(sum([pow("x", 2), Expr::integer(-2)]));
    let first = solve(&[scaled.clone(), redundant.clone()], &["x"]).unwrap();
    let second = solve(&[redundant, scaled], &["x"]).unwrap();
    assert_eq!(first.solutions().len(), 2);
    for (left, right) in first.solutions().iter().zip(second.solutions()) {
        assert!(left[0].equals(&right[0]).unwrap());
    }
}

#[test]
fn finite_search_failure_is_resource_exhaustion_not_nonradicality() {
    let generators = [
        polynomial(sum([pow("x", 2), Expr::integer(-1)])),
        polynomial(sum([pow("y", 2), Expr::integer(-1)])),
        polynomial(sum([
            var("z"),
            Expr::mul([Expr::integer(-1), var("x")]),
            Expr::mul([Expr::integer(-1), var("y")]),
        ])),
    ];
    let variables = [Symbol::new("x"), Symbol::new("y"), Symbol::new("z")];
    let limits = RurLimits {
        max_separator_candidates: 1,
        ..RurLimits::default()
    };
    assert!(matches!(
        solve_real_polynomial_system_rur_with_limits(&generators, &variables, limits),
        Err(RurError::ResourceLimit {
            resource: RurResource::SeparatorCandidates,
            limit: 1
        })
    ));
}

#[test]
fn zero_variable_quotient_is_the_single_empty_tuple() {
    let result = solve_real_polynomial_system_rur(&[], &[]).unwrap();
    assert_eq!(result.solutions().len(), 1);
    assert!(result.solutions()[0].is_empty());
    assert_eq!(result.certificate().unwrap().quotient_dimension(), 1);
}

#[test]
fn coordinate_roots_are_ordered_by_parameter() {
    let system = polynomial(sum([pow("x", 2), Expr::integer(-2)]));
    let result = solve_real_polynomial_system_rur(&[system], &[Symbol::new("x")]).unwrap();
    assert_eq!(result.solutions().len(), 2);
    assert_eq!(
        result.solutions()[0][0]
            .compare(&result.solutions()[1][0])
            .unwrap(),
        Ordering::Less
    );
}
