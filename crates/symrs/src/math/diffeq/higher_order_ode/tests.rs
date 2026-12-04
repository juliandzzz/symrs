#![allow(clippy::mutable_key_type)] // Expr keys are immutable apart from their derived hash cache.

use std::collections::HashMap;

use num_rational::BigRational;
use symrs_algebra::{Polynomial, RationalFunction};

use super::*;
use crate::math::differentiate;
use crate::traversal::substitute;

#[test]
fn repeated_roots_and_three_forcing_families_certify_exact_residuals() {
    let var = Symbol::new("x");
    let x = Expr::symbol("x");
    let exp = Expr::apply("exp", [x.clone()]);
    let angle = Expr::mul([Expr::integer(2), x.clone()]);
    let sine = Expr::apply("sin", [angle.clone()]);
    let cosine = Expr::apply("cos", [angle]);
    let forcing = Expr::add([
        Expr::mul([x.clone(), exp.clone()]),
        sine.clone(),
        power(&x, 2),
    ]);
    // The operator is (D-1)^2 * (D^2+4). Both nonpolynomial terms resonate.
    let operator = [4, -8, 5, -2, 1].map(Expr::integer);
    let solution =
        solve_nth_order_constant_ode(&operator, &forcing, &Symbol::new("C1"), &var).unwrap();
    assert_eq!(solution.homogeneous_basis().len(), 4);
    assert_eq!(solution.integration_constants()[0].name(), "C2");
    let freeze = HashMap::from([
        (exp, Expr::symbol("E0")),
        (sine, Expr::symbol("S0")),
        (cosine, Expr::symbol("K0")),
    ]);
    let actual = apply_operator(&operator, solution.particular_solution(), &var);
    let residual = Expr::add([actual, Expr::mul([Expr::integer(-1), forcing])]);
    assert_zero(&substitute(&residual, &freeze).unwrap());
    for basis in solution.homogeneous_basis() {
        assert_zero(&substitute(&apply_operator(&operator, basis, &var), &freeze).unwrap());
    }
}

#[test]
fn irreducible_cubic_roots_use_exact_indices_without_capturing_the_independent_variable() {
    let var = Symbol::new("t");
    let operator = [-2, 0, 0, 1].map(|i| BigRational::from_integer(i.into()));
    let roots = characteristic_roots(&operator, &var).unwrap();
    let [
        (CharacteristicRoot::Real(real), 1),
        (CharacteristicRoot::Pair { re, im }, 1),
    ] = roots.as_slice()
    else {
        panic!("expected one real root and one conjugate pair");
    };
    for coordinate in [real, re, im] {
        assert!(!coordinate.contains_symbol(&var));
    }
    assert!(
        matches!(real.view(), ExprView::Function { function, .. } if function.name() == "Root")
    );
    assert!(matches!(im.view(), ExprView::Function { function, .. } if function.name() == "Im"));
}

#[test]
fn airy_legendre_and_hermite_ordinary_series_have_normalized_initial_jets() {
    let var = Symbol::new("x");
    let x = Expr::symbol("x");
    let airy = [
        Expr::mul([Expr::integer(-1), x.clone()]),
        Expr::integer(0),
        Expr::integer(1),
    ];
    let legendre = [
        Expr::integer(6),
        Expr::mul([Expr::integer(-2), x.clone()]),
        Expr::add([
            Expr::integer(1),
            Expr::mul([Expr::integer(-1), power(&x, 2)]),
        ]),
    ];
    let hermite = [
        Expr::integer(6),
        Expr::mul([Expr::integer(-2), x.clone()]),
        Expr::integer(1),
    ];
    for operator in [airy, legendre, hermite] {
        let series = solve_ode_power_series(&operator, &var, &Expr::integer(0), 8).unwrap();
        assert_eq!(
            series.base_exponents(),
            &[Expr::integer(0), Expr::integer(1)]
        );
        for (index, basis) in series.basis().iter().enumerate() {
            assert!(basis.domain_conditions().is_empty());
            let polynomial = dense_polynomial(
                &Polynomial::from_expr(basis).unwrap(),
                &var,
                HigherOrderOdeError::InvalidSeriesInput,
            )
            .unwrap();
            assert_eq!(
                polynomial.coefficient(0),
                BigRational::from_integer((1 - index).into())
            );
            assert_eq!(
                polynomial.coefficient(1),
                BigRational::from_integer(index.into())
            );
            let residual = apply_operator(&operator, basis, &var);
            assert_valuation(&residual, &var, (6 + index) as i32);
        }
    }
}

#[test]
fn bessel_double_and_integer_separated_roots_have_certified_single_log_series() {
    let var = Symbol::new("x");
    let x = Expr::symbol("x");
    let ln = Expr::apply("log", [x.clone()]);
    let freeze = HashMap::from([(ln, Expr::symbol("L"))]);
    for nu in [0, 1, 2] {
        let operator = [
            Expr::add([power(&x, 2), Expr::integer(-nu * nu)]),
            x.clone(),
            power(&x, 2),
        ];
        let series = solve_ode_power_series(&operator, &var, &Expr::integer(0), 8).unwrap();
        assert_eq!(
            series.base_exponents(),
            &[Expr::integer(-nu), Expr::integer(nu)]
        );
        let logarithmic = usize::from(nu == 0);
        for (index, basis) in series.basis().iter().enumerate() {
            assert_eq!(basis.to_string().contains("log("), index == logarithmic);
            let residual = substitute(&apply_operator(&operator, basis, &var), &freeze).unwrap();
            let leading_exponent = if index == 0 { -nu } else { nu };
            assert_valuation(&residual, &var, 8 + leading_exponent);
        }
    }
}

#[test]
fn a_shifted_ordinary_point_preserves_rational_coefficient_domains() {
    let var = Symbol::new("x");
    let center = Expr::rational(1, 2).unwrap();
    let t = Expr::add([Expr::symbol("x"), Expr::rational(-1, 2).unwrap()]);
    let coefficient = Expr::pow(t.clone(), -1).unwrap();
    let series = solve_ode_power_series(
        &[Expr::integer(0), Expr::integer(0), coefficient.clone()],
        &var,
        &center,
        4,
    )
    .unwrap();
    for (basis, expected) in series.basis().iter().zip([Expr::integer(1), t]) {
        assert_eq!(
            basis,
            &expected.with_conditions(coefficient.domain_conditions().iter().cloned())
        );
    }
}

#[test]
fn irregular_points_and_nonlinear_arguments_are_rejected() {
    let x = Expr::symbol("x");
    let var = Symbol::new("x");
    let series = solve_ode_power_series(
        &[Expr::integer(0), Expr::integer(1), power(&x, 2)],
        &var,
        &Expr::integer(0),
        4,
    );
    assert_eq!(series, Err(HigherOrderOdeError::IrregularSingularPoint));
    let constant = solve_nth_order_constant_ode(
        &[Expr::integer(0), Expr::integer(1)],
        &Expr::apply("exp", [power(&x, 2)]),
        &Symbol::new("y"),
        &var,
    );
    assert_eq!(constant, Err(HigherOrderOdeError::UnsupportedForcing));
}

fn power(base: &Expr, degree: i32) -> Expr {
    Expr::pow(base.clone(), degree).unwrap()
}

fn apply_operator(operator: &[Expr], solution: &Expr, var: &Symbol) -> Expr {
    let mut derivative = solution.clone();
    let mut terms = Vec::new();
    for (order, coefficient) in operator.iter().enumerate() {
        if order != 0 {
            derivative = differentiate(&derivative, var).unwrap();
        }
        terms.push(Expr::mul([coefficient.clone(), derivative.clone()]));
    }
    Expr::add(terms)
}

fn assert_zero(residual: &Expr) {
    assert!(
        RationalFunction::from_expr_algebraic(residual)
            .unwrap()
            .numerator()
            .is_zero(),
        "{residual}"
    );
}

fn assert_valuation(residual: &Expr, var: &Symbol, minimum: i32) {
    let rational = RationalFunction::from_expr_algebraic(residual).unwrap();
    let valuation = |polynomial: &Polynomial| {
        let position = polynomial
            .variables()
            .iter()
            .position(|symbol| symbol == var);
        polynomial
            .terms()
            .map(|(monomial, _)| position.map_or(0, |i| monomial[i] as i32))
            .min()
    };
    if let Some(numerator) = valuation(rational.numerator()) {
        assert!(
            numerator - valuation(rational.denominator()).unwrap() >= minimum,
            "{residual}"
        );
    }
}
