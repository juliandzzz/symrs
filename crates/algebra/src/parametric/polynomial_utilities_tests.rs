use super::*;

fn x_expr() -> Expr {
    Expr::symbol("x")
}

fn y_expr() -> Expr {
    Expr::symbol("y")
}

fn poly_sum(terms: impl IntoIterator<Item = Expr>) -> Expr {
    Expr::add(terms)
}

fn term(coefficient: i64, powers: &[(&str, u32)]) -> Expr {
    if coefficient == 0 {
        return Expr::integer(0);
    }
    let mut factors = vec![Expr::integer(coefficient)];
    for (symbol, degree) in powers {
        if *degree == 0 {
            continue;
        } else if *degree == 1 {
            factors.push(Expr::symbol(symbol));
        } else {
            factors.push(
                Expr::pow(Expr::symbol(symbol), BigInt::from(*degree))
                    .expect("nonnegative symbol power"),
            );
        }
    }
    Expr::mul(factors)
}

fn expected_polynomial(coefficients: &[i64]) -> Polynomial {
    let expression = poly_sum(
        coefficients
            .iter()
            .enumerate()
            .filter(|(_, coefficient)| **coefficient != 0)
            .map(|(degree, coefficient)| term(*coefficient, &[("x", degree as u32)])),
    );
    Polynomial::from_expr(&expression).expect("rational polynomial")
}

#[test]
fn all_variable_and_selected_variable_queries_are_distinct() {
    let x = Symbol::new("x");
    let expression = poly_sum([Expr::apply("Sin", [y_expr()]), x_expr()]);
    assert_eq!(
        polynomial_in_variable(&expression, &x),
        PolynomialUtilityOutcome::Value(Some(1)),
    );
    assert_eq!(
        polynomial_q(&expression),
        PolynomialUtilityOutcome::Value(false),
    );
    assert_eq!(
        polynomial_q_in(&expression, &x),
        PolynomialUtilityOutcome::Value(true),
    );
    assert_eq!(
        polynomial_q_in_degree_at_most(&expression, &x, 0),
        PolynomialUtilityOutcome::Value(false),
    );
    assert_eq!(
        polynomial_q_in(&Expr::apply("Sin", [x_expr()]), &x),
        PolynomialUtilityOutcome::Value(false),
    );
}

#[test]
fn zero_constants_rational_coefficients_and_total_degree_are_exact() {
    let x = Symbol::new("x");
    assert_eq!(
        polynomial_in_all_variables(&Expr::integer(0)),
        PolynomialUtilityOutcome::Value(None),
    );
    assert_eq!(
        polynomial_q_in_degree_at_most(&Expr::integer(0), &x, 0),
        PolynomialUtilityOutcome::Value(true),
    );
    assert_eq!(
        polynomial_in_all_variables(&Expr::rational(1, 3).expect("rational")),
        PolynomialUtilityOutcome::Value(Some(0)),
    );
    let xy = Expr::mul([x_expr(), y_expr()]);
    assert_eq!(
        polynomial_in_all_variables(&poly_sum([xy, Expr::integer(1)])),
        PolynomialUtilityOutcome::Value(Some(2)),
    );
}

#[test]
fn coefficient_extraction_handles_multivariate_rational_and_missing_powers() {
    let x = Symbol::new("x");
    let expression = poly_sum([
        Expr::mul([
            Expr::rational(2, 3).expect("rational coefficient"),
            Expr::pow(x_expr(), 2).expect("square"),
            y_expr(),
        ]),
        Expr::mul([Expr::integer(3), x_expr(), y_expr()]),
        Expr::pow(y_expr(), 2).expect("square"),
    ]);
    assert_eq!(
        coefficient_in_variable(&expression, &x, 2),
        PolynomialUtilityOutcome::Value(Expr::mul([
            Expr::rational(2, 3).expect("rational"),
            y_expr()
        ]),),
    );
    assert_eq!(
        coefficient_in_variable(&expression, &x, 1),
        PolynomialUtilityOutcome::Value(Expr::mul([Expr::integer(3), y_expr()])),
    );
    assert_eq!(
        coefficient_in_variable(&expression, &x, 8),
        PolynomialUtilityOutcome::Value(Expr::integer(0)),
    );
    assert_eq!(
        leading_coefficient_in_variable(&expression, &x),
        PolynomialUtilityOutcome::Value(Expr::mul([
            Expr::rational(2, 3).expect("rational"),
            y_expr()
        ]),),
    );
}

#[test]
fn coefficient_extraction_is_truncated_for_large_powers() {
    let expression = Expr::pow(
        Expr::add([x_expr(), Expr::integer(1)]),
        BigInt::from(1_000_000),
    )
    .expect("positive power");
    assert_eq!(
        coefficient_in_variable(&expression, &Symbol::new("x"), 0),
        PolynomialUtilityOutcome::Value(Expr::integer(1)),
    );
    assert_eq!(
        coefficient_in_variable(&expression, &Symbol::new("x"), 1),
        PolynomialUtilityOutcome::Value(Expr::integer(1_000_000)),
    );
}

#[test]
fn rubi_coefficient_helper_extracts_symbolic_coefficient() {
    // Rubi's Coeff[expr_,form_] definition is cited at
    // IntegrationUtilityFunctions.m:1246 in the local inventory.
    let x = Expr::symbol("x");
    let a = Expr::symbol("a");
    let b = Expr::symbol("b");
    let expression = Expr::pow(Expr::add([a.clone(), Expr::mul([b.clone(), x.clone()])]), 3)
        .expect("positive power");
    assert_eq!(
        coefficient_of_form(&expression, &x),
        PolynomialUtilityOutcome::Value(Expr::mul([
            Expr::integer(3),
            Expr::pow(a, 2).expect("square"),
            b,
        ])),
    );
    assert_eq!(
        coefficient_of_form(&expression, &Expr::apply("Sin", [x])),
        PolynomialUtilityOutcome::Unsupported(PolynomialUtilityUnsupported::CoefficientForm,),
    );
}

#[test]
fn nonpolynomial_and_selected_variable_domain_conditions_are_explicit() {
    let x = Symbol::new("x");
    let inverse = Expr::pow(x_expr(), -1).expect("symbolic inverse");
    assert_eq!(
        polynomial_in_variable(&inverse, &x),
        PolynomialUtilityOutcome::NotPolynomial,
    );
    assert_eq!(
        coefficient_in_variable(&inverse, &x, 0),
        PolynomialUtilityOutcome::NotPolynomial,
    );
    let guarded_constant = Expr::pow(x_expr(), 0).expect("guarded identity");
    assert_eq!(
        polynomial_in_variable(&guarded_constant, &x),
        PolynomialUtilityOutcome::Unsupported(
            PolynomialUtilityUnsupported::DomainConditionDependsOnVariable,
        ),
    );
}

#[test]
fn exact_univariate_division_reconstructs_and_bounds_remainder() {
    let x = Symbol::new("x");
    let dividend = poly_sum([term(1, &[("x", 3)]), term(2, &[("x", 1)]), Expr::integer(3)]);
    let divisor = poly_sum([term(1, &[("x", 2)]), Expr::integer(1)]);
    let PolynomialUtilityOutcome::Value(division) =
        polynomial_quotient_remainder(&dividend, &divisor, &x).expect("division")
    else {
        panic!("expected complete polynomial division");
    };
    assert_eq!(
        Polynomial::from_expr(division.quotient()).expect("Q[x] quotient"),
        expected_polynomial(&[0, 1]),
    );
    assert_eq!(
        Polynomial::from_expr(division.remainder()).expect("Q[x] remainder"),
        expected_polynomial(&[3, 1]),
    );
    assert_eq!(
        polynomial_in_variable(division.remainder(), &x),
        PolynomialUtilityOutcome::Value(Some(1)),
    );
    let q = Polynomial::from_expr(division.quotient()).expect("quotient polynomial");
    let g = Polynomial::from_expr(&divisor).expect("divisor polynomial");
    let r = Polynomial::from_expr(division.remainder()).expect("remainder polynomial");
    let f = Polynomial::from_expr(&dividend).expect("dividend polynomial");
    assert_eq!(q.mul(&g).expect("product") + r, f);
    assert_eq!(
        polynomial_quotient(&dividend, &divisor, &x).expect("quotient operation"),
        PolynomialUtilityOutcome::Value(division.quotient().clone()),
    );
    assert_eq!(
        polynomial_remainder(&dividend, &divisor, &x).expect("remainder operation"),
        PolynomialUtilityOutcome::Value(division.remainder().clone()),
    );
}

#[test]
fn zero_and_constant_division_have_exact_remainders() {
    let x = Symbol::new("x");
    let zero_division = polynomial_quotient_remainder(&Expr::integer(0), &Expr::integer(2), &x)
        .expect("zero dividend division");
    let PolynomialUtilityOutcome::Value(zero_division) = zero_division else {
        panic!("expected zero polynomial division");
    };
    assert_eq!(zero_division.quotient(), &Expr::integer(0));
    assert_eq!(zero_division.remainder(), &Expr::integer(0));

    let dividend = Expr::add([x_expr(), Expr::integer(1)]);
    let division = polynomial_quotient_remainder(&dividend, &Expr::integer(2), &x)
        .expect("constant divisor division");
    let PolynomialUtilityOutcome::Value(division) = division else {
        panic!("expected constant divisor division");
    };
    assert_eq!(
        Polynomial::from_expr(division.quotient()).expect("rational quotient"),
        Polynomial::from_expr(&Expr::add([
            Expr::mul([Expr::rational(1, 2).expect("half"), x_expr()]),
            Expr::rational(1, 2).expect("half"),
        ]))
        .expect("expected rational quotient"),
    );
    assert_eq!(division.remainder(), &Expr::integer(0));
}

#[test]
fn multivariate_division_uses_rational_function_coefficients_and_guards() {
    let x = Symbol::new("x");
    let dividend = poly_sum([
        term(1, &[("x", 2)]),
        term(1, &[("x", 1), ("y", 1)]),
        Expr::integer(1),
    ]);
    let divisor = poly_sum([term(1, &[("x", 1), ("y", 1)]), Expr::integer(1)]);
    let PolynomialUtilityOutcome::Value(division) =
        polynomial_quotient_remainder(&dividend, &divisor, &x).expect("division")
    else {
        panic!("expected rational-function coefficient division");
    };
    let quotient = RationalFunction::from_expr_algebraic(division.quotient())
        .expect("rational-function quotient");
    let remainder = RationalFunction::from_expr_algebraic(division.remainder())
        .expect("rational-function remainder");
    let expected_q = RationalFunction::from_expr_algebraic(&poly_sum([
        Expr::mul([Expr::pow(y_expr(), -1).expect("inverse y"), x_expr()]),
        Expr::integer(1),
        Expr::mul([
            Expr::integer(-1),
            Expr::pow(y_expr(), -2).expect("inverse square"),
        ]),
    ]))
    .expect("expected quotient");
    let expected_r =
        RationalFunction::from_expr_algebraic(&Expr::pow(y_expr(), -2).expect("inverse square"))
            .expect("expected remainder");
    assert_eq!(quotient, expected_q);
    assert_eq!(remainder, expected_r);
    assert!(division.quotient().domain_conditions().iter().any(
        |condition| matches!(condition, DomainCondition::NonZero(value) if value == &y_expr())
    ));
    let quotient_times_divisor = quotient
        .mul(&RationalFunction::from_expr_algebraic(&divisor).expect("divisor field value"))
        .expect("multiply");
    assert_eq!(
        quotient_times_divisor
            .add(&remainder)
            .expect("add remainder"),
        RationalFunction::from_expr_algebraic(&dividend).expect("dividend field value"),
    );
    assert_eq!(
        polynomial_in_variable(division.remainder(), &x),
        PolynomialUtilityOutcome::Value(Some(0)),
    );
}

#[test]
fn division_rejects_zero_divisors_nonpolynomials_and_other_coefficient_fields() {
    let x = Symbol::new("x");
    assert_eq!(
        polynomial_quotient_remainder(&x_expr(), &Expr::integer(0), &x),
        Err(PolynomialUtilityError::DivisionByZero),
    );
    assert_eq!(
        polynomial_quotient_remainder(
            &Expr::pow(x_expr(), -1).expect("inverse"),
            &Expr::integer(1),
            &x,
        )
        .expect("non-polynomial outcome"),
        PolynomialUtilityOutcome::NotPolynomial,
    );
    let function_coefficient = Expr::mul([Expr::apply("Sin", [y_expr()]), x_expr()]);
    assert_eq!(
        polynomial_quotient_remainder(
            &function_coefficient,
            &Expr::add([x_expr(), Expr::integer(1)]),
            &x,
        )
        .expect("unsupported coefficient outcome"),
        PolynomialUtilityOutcome::Unsupported(PolynomialUtilityUnsupported::CoefficientDomain,),
    );
}

#[test]
fn rubi_polyq_and_binomial_quotient_remainder_cases_evaluate_exactly() {
    // The Rubi inventory cites PolyQ[P,x] in P(x)^p.m:13 and the
    // quotient/remainder form in 1.1.3.7 P(x) (a+b x^n)^p.m:13.
    // Instantiate P=x^3+2x+3, a=b=1, and n=2 (so the scale is 1).
    let x = Symbol::new("x");
    let polynomial = poly_sum([term(1, &[("x", 3)]), term(2, &[("x", 1)]), Expr::integer(3)]);
    assert_eq!(
        polynomial_q_in(&polynomial, &x),
        PolynomialUtilityOutcome::Value(true),
    );
    let binomial = poly_sum([term(1, &[("x", 2)]), Expr::integer(1)]);
    let PolynomialUtilityOutcome::Value(division) =
        polynomial_quotient_remainder(&polynomial, &binomial, &x).expect("Rubi division")
    else {
        panic!("expected Rubi polynomial quotient and remainder");
    };
    assert_eq!(
        Polynomial::from_expr(division.quotient()).expect("Rubi quotient"),
        expected_polynomial(&[0, 1]),
    );
    assert_eq!(
        Polynomial::from_expr(division.remainder()).expect("Rubi remainder"),
        expected_polynomial(&[3, 1]),
    );
    assert_eq!(
        polynomial_quotient(&polynomial, &binomial, &x).expect("Rubi quotient API"),
        PolynomialUtilityOutcome::Value(division.quotient().clone()),
    );
    assert_eq!(
        polynomial_remainder(&polynomial, &binomial, &x).expect("Rubi remainder API"),
        PolynomialUtilityOutcome::Value(division.remainder().clone()),
    );

    // The quadratic-rule inventory also cites PolynomialRemainder[Px,x,x].
    assert_eq!(
        polynomial_remainder(&polynomial, &x_expr(), &x).expect("remainder by x"),
        PolynomialUtilityOutcome::Value(Expr::integer(3)),
    );
}
