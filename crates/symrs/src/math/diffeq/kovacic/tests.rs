use super::*;

#[test]
fn case_one_solves_polynomial_and_irregular_principal_part() {
    let x = Expr::symbol("x");
    let harmonic = Expr::add([pow(&x, 2), Expr::integer(-3)]);
    let result = solve_reduced(harmonic, KovacicCase::RationalRiccati, 1);
    let w = Expr::add([x.clone(), Expr::mul([Expr::integer(-1), pow(&x, -1)])]);
    let coefficients = result.riccati_polynomial();
    assert_eq!(
        RationalFunction::from_expr_algebraic(&coefficients[0]).unwrap(),
        RationalFunction::from_expr_algebraic(&w).unwrap(),
    );

    let w = Expr::add([
        pow(&x, -2),
        Expr::mul([Expr::integer(3), pow(&x, -1)]),
        x.clone(),
    ]);
    let derivative = Expr::add([
        Expr::mul([Expr::integer(-2), pow(&x, -3)]),
        Expr::mul([Expr::integer(-3), pow(&x, -2)]),
        Expr::integer(1),
    ]);
    solve_reduced(
        Expr::add([derivative, pow(&w, 2)]),
        KovacicCase::RationalRiccati,
        1,
    );
}

#[test]
fn case_one_certifies_gauge_and_algebraic_constants() {
    let x = Symbol::new("x");
    let solution = solve_kovacic(&Expr::integer(2), &Expr::integer(-1), &x).unwrap();
    let KovacicOutcome::Liouvillian(solution) = solution else {
        panic!("expected a witness")
    };
    assert_eq!(solution.case(), KovacicCase::RationalRiccati);
    assert_eq!(solution.gauge_logarithmic_derivative(), Expr::integer(-1));
    assert!(solution.verify().unwrap());

    let x = Expr::symbol("x");
    let r = Expr::mul([
        Expr::add([Expr::integer(1), Expr::mul([Expr::integer(-2), x.clone()])]),
        pow(&Expr::add([pow(&x, 2), Expr::integer(1)]), -2),
    ]);
    solve_reduced(r, KovacicCase::RationalRiccati, 1);
}

#[test]
fn case_two_certifies_both_branches_at_an_odd_pole() {
    let x = Expr::symbol("x");
    for exponent in [-1, -3] {
        let r = Expr::add([pow(&x, exponent), Expr::mul([q(-3, 16), pow(&x, -2)])]);
        solve_reduced(r, KovacicCase::QuadraticRiccati, 2);
    }
}

#[test]
fn case_three_certifies_tetrahedral_octahedral_and_icosahedral_cases() {
    let x = Expr::symbol("x");
    let xm1 = Expr::add([x.clone(), Expr::integer(-1)]);
    // The three local exponent differences are 1/2, 1/3, and 1/k.
    for (k, n) in [(3, 4), (4, 6), (5, 12)] {
        let crossing = (ratio(1, k * k) + ratio(1, 1) - ratio(1, 4) - ratio(1, 9)) / ratio(4, 1);
        let r = Expr::add([
            Expr::mul([q(-3, 16), pow(&x, -2)]),
            Expr::mul([q(-2, 9), pow(&xm1, -2)]),
            Expr::mul([
                Expr::from_normalized_rational(crossing),
                pow(&x, -1),
                pow(&xm1, -1),
            ]),
        ]);
        solve_reduced(r, KovacicCase::FiniteGroup { symmetric_power: n }, n);
    }
}

#[test]
fn exhausts_all_cases_for_airy_and_bessel_of_order_one_third() {
    let x = Expr::symbol("x");
    let variable = Symbol::new("x");
    assert_eq!(
        solve_kovacic(
            &Expr::integer(0),
            &Expr::mul([Expr::integer(-1), x.clone()]),
            &variable
        )
        .unwrap(),
        KovacicOutcome::NonLiouvillian
    );
    let a = pow(&x, -1);
    let b = Expr::add([Expr::integer(1), Expr::mul([q(-1, 9), pow(&x, -2)])]);
    assert_eq!(
        solve_kovacic(&a, &b, &variable).unwrap(),
        KovacicOutcome::NonLiouvillian
    );
}

#[test]
fn failed_input_is_not_a_nonliouvillian_proof() {
    let variable = Symbol::new("x");
    assert_eq!(
        solve_kovacic(&Expr::integer(0), &Expr::symbol("parameter"), &variable),
        Err(KovacicError::NotUnivariate)
    );
}

fn solve_reduced(r: Expr, case: KovacicCase, degree: usize) -> KovacicSolution {
    let b = Expr::mul([Expr::integer(-1), r]);
    let result = solve_kovacic(&Expr::integer(0), &b, &Symbol::new("x")).unwrap();
    let KovacicOutcome::Liouvillian(solution) = result else {
        panic!("expected {case:?}")
    };
    assert_eq!(solution.case(), case);
    assert_eq!(solution.riccati_polynomial().len(), degree + 1);
    assert!(solution.verify().unwrap());
    *solution
}

fn pow(x: &Expr, n: i64) -> Expr {
    Expr::pow(x.clone(), n).unwrap()
}

fn q(n: i64, d: i64) -> Expr {
    Expr::from_normalized_rational(ratio(n, d))
}
