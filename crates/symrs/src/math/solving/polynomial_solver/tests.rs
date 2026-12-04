use super::*;
use crate::Expr;
use num_bigint::BigInt;

fn polynomial(expression: Expr) -> Polynomial {
    Polynomial::from_expr(&expression).expect("test expression is a polynomial")
}

fn variable(name: &str) -> Expr {
    Expr::symbol(name)
}

fn power(name: &str, exponent: u32) -> Expr {
    Expr::pow(variable(name), exponent).expect("test power is nonnegative")
}

fn sum(terms: impl IntoIterator<Item = Expr>) -> Expr {
    Expr::add(terms)
}

fn product(factors: impl IntoIterator<Item = Expr>) -> Expr {
    Expr::mul(factors)
}

fn symbol(name: &str) -> Symbol {
    Symbol::new(name)
}

fn q(numerator: i64, denominator: i64) -> BigRational {
    BigRational::new(BigInt::from(numerator), BigInt::from(denominator))
}

fn rows(values: &[&[(i64, i64)]]) -> Vec<Vec<BigRational>> {
    values
        .iter()
        .map(|row| row.iter().map(|(n, d)| q(*n, *d)).collect())
        .collect()
}

#[test]
fn solves_linear_and_nonlinear_systems_exactly() {
    let f = polynomial(sum([variable("x"), variable("y"), Expr::integer(-3)]));
    let g = polynomial(sum([
        variable("x"),
        product([Expr::integer(-1), variable("y")]),
        Expr::integer(-1),
    ]));
    let linear = solve_polynomial_system(&[f, g], &[symbol("x"), symbol("y")])
        .expect("linear ideal is zero-dimensional");
    assert_eq!(linear.solutions(), rows(&[&[(2, 1), (1, 1)]]));
    assert!(!linear.is_unit_ideal());

    let circle = polynomial(sum([power("x", 2), power("y", 2), Expr::integer(-5)]));
    let line = polynomial(sum([
        variable("x"),
        product([Expr::integer(-1), variable("y")]),
        Expr::integer(-1),
    ]));
    let nonlinear = solve_polynomial_system(&[circle, line], &[symbol("x"), symbol("y")])
        .expect("nonlinear zero-dimensional ideal");
    assert_eq!(
        nonlinear.solutions(),
        rows(&[&[(-1, 1), (-2, 1)], &[(2, 1), (1, 1)]])
    );
}

#[test]
fn distinguishes_unit_ideals_from_proper_ideals_without_rational_points() {
    let irrational = polynomial(sum([power("x", 2), Expr::integer(-2)]));
    let no_rational_points = solve_polynomial_system(&[irrational], &[symbol("x")])
        .expect("x squared minus two is zero-dimensional");
    assert!(no_rational_points.solutions().is_empty());
    assert!(!no_rational_points.is_unit_ideal());

    let x = polynomial(variable("x"));
    let one_minus_x = polynomial(sum([
        Expr::integer(1),
        product([Expr::integer(-1), variable("x")]),
    ]));
    let unit = solve_polynomial_system(&[x, one_minus_x], &[symbol("x")])
        .expect("inconsistent equations generate the unit ideal");
    assert!(unit.solutions().is_empty());
    assert!(unit.is_unit_ideal());

    let no_rational_points = polynomial(sum([power("x", 2), Expr::integer(1)]));
    let proper = solve_polynomial_system(&[no_rational_points], &[symbol("x")])
        .expect("x squared plus one is proper and zero-dimensional");
    assert!(proper.solutions().is_empty());
    assert!(!proper.is_unit_ideal());
}

#[test]
fn handles_independent_roots_repeated_roots_and_mixed_algebraic_roots() {
    let x_roots = polynomial(sum([power("x", 2), Expr::integer(-1)]));
    let y_roots = polynomial(sum([power("y", 2), Expr::integer(-4)]));
    let independent = solve_polynomial_system(&[x_roots, y_roots], &[symbol("x"), symbol("y")])
        .expect("independent univariate factors");
    assert_eq!(
        independent.solutions(),
        rows(&[
            &[(-1, 1), (-2, 1)],
            &[(-1, 1), (2, 1)],
            &[(1, 1), (-2, 1)],
            &[(1, 1), (2, 1)],
        ])
    );

    let x_squared = polynomial(power("x", 2));
    let y_minus_x = polynomial(sum([
        variable("y"),
        product([Expr::integer(-1), variable("x")]),
    ]));
    let repeated = solve_polynomial_system(&[x_squared, y_minus_x], &[symbol("x"), symbol("y")])
        .expect("non-radical zero-dimensional ideal");
    assert_eq!(repeated.solutions(), rows(&[&[(0, 1), (0, 1)]]));

    let irrational_quadratic = sum([power("x", 2), Expr::integer(-2)]);
    let repeated_rational = Expr::pow(
        sum([
            product([Expr::integer(2), variable("x")]),
            Expr::integer(-1),
        ]),
        2,
    )
    .expect("square of a polynomial");
    let mixed = polynomial(product([irrational_quadratic, repeated_rational]));
    let mixed_roots = solve_polynomial_system(&[mixed], &[symbol("x")])
        .expect("rational and irrational roots coexist");
    assert_eq!(mixed_roots.solutions(), rows(&[&[(1, 2)]]));
}

#[test]
fn extracts_many_and_nonintegral_rational_roots_once() {
    let repeated_half = polynomial(sum([
        product([Expr::integer(4), power("x", 2)]),
        product([Expr::integer(-4), variable("x")]),
        Expr::integer(1),
    ]));
    let half = solve_polynomial_system(&[repeated_half], &[symbol("x")])
        .expect("nonintegral repeated rational root");
    assert_eq!(half.solutions(), rows(&[&[(1, 2)]]));

    let factors = [-4, -3, -2, -1, 1, 2, 3, 4]
        .into_iter()
        .map(|root| sum([variable("x"), Expr::integer(-root)]))
        .collect::<Vec<_>>();
    let many_roots = polynomial(product(factors));
    let many =
        solve_polynomial_system(&[many_roots], &[symbol("x")]).expect("all eight rational roots");
    let expected = [-4, -3, -2, -1, 1, 2, 3, 4]
        .into_iter()
        .map(|root| vec![q(root, 1)])
        .collect::<Vec<_>>();
    assert_eq!(many.solutions(), expected);
}

#[test]
fn specializes_exactly_and_returns_rows_in_declared_variable_order() {
    let f = polynomial(sum([variable("x"), variable("y"), Expr::integer(-3)]));
    let g = polynomial(sum([
        variable("x"),
        product([Expr::integer(-1), variable("y")]),
        Expr::integer(-1),
    ]));
    let redundant = f.add(&g);
    let ordered = solve_polynomial_system(
        &[f.clone(), g.clone(), redundant.clone(), f.clone()],
        &[symbol("y"), symbol("x")],
    )
    .expect("reordered, redundant generators and variables");
    assert_eq!(ordered.solutions(), rows(&[&[(1, 1), (2, 1)]]));
    assert_eq!(ordered.variables(), &[symbol("y"), symbol("x")]);

    let reordered = solve_polynomial_system(&[redundant, g, f], &[symbol("x"), symbol("y")])
        .expect("generator order does not change the point set");
    assert_eq!(reordered.solutions(), rows(&[&[(2, 1), (1, 1)]]));
}

#[test]
fn reports_positive_dimension_instead_of_claiming_a_finite_solution_set() {
    let xy = polynomial(product([variable("x"), variable("y")]));
    let error = solve_polynomial_system(&[xy], &[symbol("x"), symbol("y")])
        .expect_err("xy equals zero has positive dimension");
    assert_eq!(error, PolynomialSolveError::NonZeroDimensional);

    let sum_of_squares = polynomial(sum([power("x", 2), power("y", 2)]));
    let error = solve_polynomial_system(&[sum_of_squares], &[symbol("x"), symbol("y")])
        .expect_err("a positive-dimensional variety may have only finitely many Q-points");
    assert_eq!(error, PolynomialSolveError::NonZeroDimensional);
}

#[test]
fn handles_zero_generators_zero_variables_and_invalid_declarations() {
    let empty_ring = solve_polynomial_system(&[], &[]).expect("Q^0 has one point");
    assert_eq!(empty_ring.solutions(), &[Vec::<BigRational>::new()]);

    let zero_generator = Polynomial::zero();
    let constant_zero = solve_polynomial_system(std::slice::from_ref(&zero_generator), &[])
        .expect("zero equation over Q^0");
    assert_eq!(constant_zero.solutions(), &[Vec::<BigRational>::new()]);

    let unit = solve_polynomial_system(&[Polynomial::one()], &[])
        .expect("nonzero constant over Q^0 is inconsistent");
    assert!(unit.solutions().is_empty());
    assert!(unit.is_unit_ideal());

    let error = solve_polynomial_system(&[zero_generator], &[symbol("x")])
        .expect_err("zero ideal in Q[x] is not zero-dimensional");
    assert_eq!(error, PolynomialSolveError::NonZeroDimensional);

    let duplicate = solve_polynomial_system(&[], &[symbol("x"), symbol("x")])
        .expect_err("duplicate declarations are invalid");
    assert!(matches!(
        duplicate,
        PolynomialSolveError::DuplicateVariable(_)
    ));

    let undeclared = solve_polynomial_system(&[polynomial(variable("x"))], &[symbol("y")])
        .expect_err("generator variables must be declared");
    assert!(matches!(
        undeclared,
        PolynomialSolveError::UndeclaredVariable(_)
    ));
}

#[test]
fn resource_limits_report_errors_without_partial_solution_sets() {
    let composite_constant = polynomial(sum([power("x", 2), Expr::integer(-4)]));
    let limits = PolynomialSolverLimits {
        max_factorization_steps: 0,
        ..PolynomialSolverLimits::default()
    };
    let factor_error =
        solve_polynomial_system_with_limits(&[composite_constant], &[symbol("x")], limits)
            .expect_err("integer factorization must respect its work bound");
    assert!(matches!(
        factor_error,
        PolynomialSolveError::ResourceLimit {
            resource: PolynomialSolverResource::FactorizationSteps,
            ..
        }
    ));

    let roots = polynomial(sum([power("x", 2), Expr::integer(-1)]));
    let limits = PolynomialSolverLimits {
        max_rational_root_candidates: 1,
        ..PolynomialSolverLimits::default()
    };
    let candidate_error =
        solve_polynomial_system_with_limits(std::slice::from_ref(&roots), &[symbol("x")], limits)
            .expect_err("root enumeration must respect its candidate bound");
    assert!(matches!(
        candidate_error,
        PolynomialSolveError::ResourceLimit {
            resource: PolynomialSolverResource::RationalRootCandidates,
            ..
        }
    ));

    let limits = PolynomialSolverLimits {
        max_specialization_branches: 0,
        ..PolynomialSolverLimits::default()
    };
    let branch_error = solve_polynomial_system_with_limits(
        &[polynomial(sum([variable("x"), Expr::integer(-1)]))],
        &[symbol("x")],
        limits,
    )
    .expect_err("specialization must respect its branch bound");
    assert!(matches!(
        branch_error,
        PolynomialSolveError::ResourceLimit {
            resource: PolynomialSolverResource::SpecializationBranches,
            ..
        }
    ));

    let limits = PolynomialSolverLimits {
        max_solutions: 1,
        ..PolynomialSolverLimits::default()
    };
    let solution_error = solve_polynomial_system_with_limits(&[roots], &[symbol("x")], limits)
        .expect_err("solution enumeration must respect its output bound");
    assert!(matches!(
        solution_error,
        PolynomialSolveError::ResourceLimit {
            resource: PolynomialSolverResource::Solutions,
            ..
        }
    ));
}

#[test]
fn zero_variable_system_respects_solution_bound() {
    let limits = PolynomialSolverLimits {
        max_solutions: 0,
        ..PolynomialSolverLimits::default()
    };
    let error = solve_polynomial_system_with_limits(&[], &[], limits)
        .expect_err("the single empty tuple exceeds a zero solution bound");
    assert!(matches!(
        error,
        PolynomialSolveError::ResourceLimit {
            resource: PolynomialSolverResource::Solutions,
            ..
        }
    ));
}
