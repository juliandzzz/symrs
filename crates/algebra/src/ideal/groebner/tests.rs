use super::*;
use crate::Expr;
use num_rational::BigRational;
use num_traits::One;

#[path = "fixtures.rs"]
mod fixtures;

fn leading_term(poly: &Polynomial) -> Option<(&[u32], &BigRational)> {
    poly.terms().next_back()
}

fn polynomial(expression: Expr) -> Polynomial {
    Polynomial::from_expr(&expression).expect("test expression is a polynomial")
}

fn power(name: &str, exponent: u32) -> Expr {
    Expr::pow(Expr::symbol(name), exponent).expect("nonnegative test power")
}

fn add(terms: impl IntoIterator<Item = Expr>) -> Expr {
    Expr::add(terms)
}

fn mul(factors: impl IntoIterator<Item = Expr>) -> Expr {
    Expr::mul(factors)
}

fn assert_buchberger_criterion(basis: &GroebnerBasis) {
    for left in 0..basis.polynomials.len() {
        for right in left + 1..basis.polynomials.len() {
            let as_row = |index: usize| {
                ScaledRow::from_polynomial(&basis.polynomials[index], &basis.variables, basis.order)
                    .into_basis()
                    .unwrap()
            };
            let left = as_row(left);
            let right = as_row(right);
            let lcm = monomial_lcm(left.leading_monomial(), right.leading_monomial());
            let s = left
                .s_polynomial(&right, &lcm, &basis.limits, &mut GroebnerStats::default())
                .unwrap()
                .into_polynomial(&basis.variables);
            assert!(basis.normal_form(&s).unwrap().is_zero());
        }
    }
}

#[test]
fn graded_lex_orders_by_degree_then_forward_lex() {
    let x = Expr::symbol("x");
    let z = Expr::symbol("z");
    let negative_square = Expr::mul([Expr::integer(-1), power("y", 2)]);
    let homogeneous = polynomial(add([mul([x.clone(), z]), negative_square.clone()]));
    let nongraded = polynomial(add([x, negative_square]));
    for (input, lex, grlex, grevlex) in [
        (homogeneous, vec![1, 0, 1], vec![1, 0, 1], vec![0, 2, 0]),
        (nongraded, vec![1, 0], vec![0, 2], vec![0, 2]),
    ] {
        for (order, expected) in [
            (MonomialOrder::Lex, lex),
            (MonomialOrder::Grlex, grlex),
            (MonomialOrder::Grevlex, grevlex),
        ] {
            let basis = GroebnerBasis::compute_with_order(
                [input.clone()],
                order,
                GroebnerLimits::default(),
            )
            .unwrap();
            assert_eq!(
                order.leading_exponents(&basis.polynomials[0]),
                Some(expected.as_slice())
            );
            let leading_coefficient = basis.polynomials[0]
                .terms()
                .find(|(exponents, _)| *exponents == expected)
                .unwrap()
                .1;
            assert!(leading_coefficient.is_one());
            assert!(basis.normal_form(&input).unwrap().is_zero());
        }
    }
}

#[test]
fn empty_zero_and_unit_ideals_have_canonical_bases() {
    let empty = GroebnerBasis::compute([]).expect("empty ideal");
    assert!(empty.is_zero_ideal());
    assert!(!empty.is_unit_ideal());

    let zero = GroebnerBasis::compute([
        Polynomial::zero(),
        polynomial(add([
            power("x", 1),
            mul([Expr::integer(-1), Expr::symbol("x")]),
        ])),
    ])
    .expect("zero generators");
    assert!(zero.is_zero_ideal());

    let unit = GroebnerBasis::compute([
        polynomial(Expr::rational(7, 11).expect("nonzero rational")),
        polynomial(power("x", 2)),
    ])
    .expect("nonzero rational generates the unit ideal");
    assert_eq!(unit.polynomials, vec![Polynomial::one()]);
    assert!(unit.is_unit_ideal());
    assert!(unit.contains(&polynomial(power("y", 4))).unwrap());
}

#[test]
fn computes_reduced_lex_basis_and_membership() {
    let f = polynomial(add([
        power("x", 2),
        mul([Expr::integer(-1), Expr::symbol("y")]),
    ]));
    let g = polynomial(add([
        mul([Expr::symbol("x"), Expr::symbol("y")]),
        Expr::integer(-1),
    ]));
    let basis = GroebnerBasis::compute([f.clone(), g.clone()]).expect("Buchberger completion");

    assert!(basis.contains(&f).unwrap());
    assert!(basis.contains(&g).unwrap());
    assert!(!basis.contains(&polynomial(Expr::symbol("x"))).unwrap());
    assert!(basis.polynomials.iter().all(|polynomial| {
        leading_term(polynomial).is_some_and(|(_, coefficient)| coefficient.is_one())
    }));
    assert_buchberger_criterion(&basis);
}

#[test]
fn product_and_chain_criteria_skip_certified_pairs() {
    let x_squared_y = polynomial(mul([power("x", 2), Expr::symbol("y")]));
    let xy = polynomial(mul([Expr::symbol("x"), Expr::symbol("y")]));
    let xy_squared = polynomial(mul([Expr::symbol("x"), power("y", 2)]));
    let (chain, chain_stats) =
        GroebnerBasis::compute_with_stats([x_squared_y, xy_squared, xy], GroebnerLimits::default())
            .expect("monomial ideal");
    assert!(chain_stats.chain_criterion_skips > 0);
    assert_buchberger_criterion(&chain);

    let (product, product_stats) = GroebnerBasis::compute_with_stats(
        [polynomial(Expr::symbol("x")), polynomial(Expr::symbol("y"))],
        GroebnerLimits::default(),
    )
    .expect("relatively prime leading monomials");
    assert!(product_stats.product_criterion_skips > 0);
    assert_buchberger_criterion(&product);
}

#[test]
fn reduced_basis_is_invariant_under_generator_order_and_redundancy() {
    let f = polynomial(add([
        power("x", 2),
        mul([Expr::integer(-1), Expr::symbol("y")]),
    ]));
    let g = polynomial(add([
        mul([Expr::symbol("x"), Expr::symbol("y")]),
        Expr::integer(-1),
    ]));
    let redundant = &f + &g;
    let first = GroebnerBasis::compute([f.clone(), g.clone(), redundant.clone(), f.clone()])
        .expect("redundant generators");
    let second = GroebnerBasis::compute([redundant, g, f]).expect("reordered generators");
    assert!(first.same_basis(&second));
}

#[test]
fn exact_rational_coefficients_and_multivariate_normal_forms() {
    let half = Expr::rational(1, 2).expect("half");
    let third = Expr::rational(1, 3).expect("third");
    let f = polynomial(add([
        mul([half, power("x", 1)]),
        mul([third, Expr::symbol("y")]),
        Expr::integer(-1),
    ]));
    let basis = GroebnerBasis::compute([f.clone()]).expect("rational coefficients");
    assert!(basis.contains(&f).unwrap());
    assert_eq!(basis.len(), 1);
    assert_eq!(
        leading_term(basis.principal_generator().unwrap())
            .unwrap()
            .1
            .clone(),
        BigRational::one()
    );
}

#[test]
fn coefficient_limits_check_reduced_fractions_not_the_shared_denominator() {
    let frac = |n, d| Expr::rational(n, d).unwrap();
    let y_third = mul([frac(1, 3), Expr::symbol("y")]);
    let z_fifth = mul([frac(1, 5), Expr::symbol("z")]);
    let generator = polynomial(add([Expr::symbol("x"), y_third.clone(), z_fifth.clone()]));
    let limits = GroebnerLimits {
        max_coefficient_bits: 3,
        ..GroebnerLimits::default()
    };
    let (basis, stats) = GroebnerBasis::compute_with_stats([generator], limits).unwrap();
    assert_eq!(stats.max_coefficient_bits, 3);

    let w_seventh = mul([frac(1, 7), Expr::symbol("w")]);
    let input = polynomial(add([w_seventh.clone(), Expr::symbol("x")]));
    let expected = polynomial(add([
        w_seventh,
        mul([Expr::integer(-1), y_third]),
        mul([Expr::integer(-1), z_fifth]),
    ]));
    assert_eq!(basis.normal_form(&input).unwrap(), expected);

    let input = polynomial(mul([frac(1, 5), Expr::symbol("x")]));
    assert_eq!(
        basis.normal_form(&input),
        Err(GroebnerBasisError::ResourceLimit {
            resource: GroebnerResource::CoefficientBits,
            limit: 3,
        })
    );
}

#[test]
fn normal_form_handles_dual_and_wide_monomials() {
    let x = Expr::symbol("x");
    let y = Expr::symbol("y");
    let generator = polynomial(add([x.clone(), mul([Expr::integer(-2), y.clone()])]));
    let basis = GroebnerBasis::compute([generator]).unwrap();
    for arity in [8, 24] {
        let term = mul((2..arity).map(|i| Expr::symbol(format!("t{i:02}"))));
        let input = polynomial(mul([add([x.clone(), y.clone()]), term.clone()]));
        let expected = polynomial(mul([Expr::integer(3), y.clone(), term]));
        assert_eq!(basis.normal_form(&input).unwrap(), expected);
    }
}

#[test]
fn packed_shifts_detect_exponent_overflow() {
    let f = polynomial(add([Expr::symbol("x"), power("y", u32::MAX)]));
    let g = polynomial(mul([Expr::symbol("x"), Expr::symbol("y")]));
    assert_eq!(
        GroebnerBasis::compute([f, g]),
        Err(GroebnerBasisError::Polynomial(
            PolynomialError::ExponentOverflow
        )),
    );
}

#[test]
fn resource_limits_return_errors_instead_of_partial_bases() {
    let limits = GroebnerLimits {
        max_critical_pairs: 0,
        ..GroebnerLimits::default()
    };
    let pair_error = GroebnerBasis::compute_with_limits(
        [
            polynomial(power("x", 2)),
            polynomial(mul([power("x", 1), Expr::symbol("y")])),
        ],
        limits,
    )
    .expect_err("a required critical pair must respect the limit");
    assert!(matches!(
        pair_error,
        GroebnerBasisError::ResourceLimit {
            resource: GroebnerResource::CriticalPairs,
            ..
        }
    ));

    let limits = GroebnerLimits {
        max_terms_per_polynomial: 1,
        ..GroebnerLimits::default()
    };
    let term_error = GroebnerBasis::compute_with_limits(
        [polynomial(add([Expr::symbol("x"), Expr::symbol("y")]))],
        limits,
    )
    .expect_err("an oversized input polynomial must be rejected");
    assert!(matches!(
        term_error,
        GroebnerBasisError::ResourceLimit {
            resource: GroebnerResource::PolynomialTerms,
            ..
        }
    ));

    let limits = GroebnerLimits {
        max_variables: 0,
        ..GroebnerLimits::default()
    };
    let variable_error =
        GroebnerBasis::compute_with_limits([polynomial(Expr::symbol("x"))], limits)
            .expect_err("variable count must respect the configured limit");
    assert!(matches!(
        variable_error,
        GroebnerBasisError::ResourceLimit {
            resource: GroebnerResource::Variables,
            ..
        }
    ));

    let limits = GroebnerLimits {
        max_coefficient_bits: 1,
        ..GroebnerLimits::default()
    };
    let coefficient_error = GroebnerBasis::compute_with_limits(
        [polynomial(mul([Expr::integer(3), Expr::symbol("x")]))],
        limits,
    )
    .expect_err("coefficient bit length must respect the configured limit");
    assert!(matches!(
        coefficient_error,
        GroebnerBasisError::ResourceLimit {
            resource: GroebnerResource::CoefficientBits,
            ..
        }
    ));

    let limits = GroebnerLimits {
        max_reduction_steps: 0,
        ..GroebnerLimits::default()
    };
    let reduction_error =
        GroebnerBasis::compute_with_limits([polynomial(Expr::symbol("x"))], limits)
            .expect_err("remainder steps must respect the configured limit");
    assert!(matches!(
        reduction_error,
        GroebnerBasisError::ResourceLimit {
            resource: GroebnerResource::ReductionSteps,
            ..
        }
    ));
}

#[test]
fn modular_engine_agrees_with_order_aware_buchberger_on_seeded_systems() {
    let [x, y, z] = ["x", "y", "z"].map(Expr::symbol);
    let support = [
        Expr::integer(1),
        x.clone(),
        y.clone(),
        z.clone(),
        mul([x.clone(), x.clone()]),
        mul([x.clone(), y.clone()]),
        mul([x.clone(), z.clone()]),
        mul([y.clone(), y.clone()]),
        mul([y.clone(), z.clone()]),
        mul([z.clone(), z.clone()]),
    ];
    let mut state = 0x9e37_79b9_u64;
    let mut coefficient = || {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1);
        i64::try_from((state >> 32) % 7).unwrap() - 3
    };
    let limits = GroebnerLimits::default();
    for seed in 0..16 {
        let generators = (0..3).map(|_| {
            polynomial(add(support
                .iter()
                .map(|m| mul([Expr::integer(coefficient()), m.clone()]))))
        });
        let (input, variables) = collect_inputs(generators, &limits).unwrap();
        let order = MonomialOrder::Grevlex;
        let expected = buchberger(&input, variables.clone(), order, limits)
            .unwrap()
            .0;
        let actual = f4::compute(&input, &variables, order, limits)
            .unwrap()
            .expect("F4 can certify this trace");
        assert_eq!(actual, expected.polynomials, "seed {seed}");
    }
}

#[test]
fn medium_cyclic_and_katsura_agree_with_exact_buchberger() {
    let order = MonomialOrder::Grevlex;
    let limits = GroebnerLimits::default();
    for input in [fixtures::cyclic(5), fixtures::katsura(5)] {
        let (input, variables) = collect_inputs(input, &limits).unwrap();
        let (exact, _) = buchberger(&input, variables.clone(), order, limits).unwrap();
        let modular = f4::compute(&input, &variables, order, limits)
            .unwrap()
            .expect("F4 can certify the system");
        assert_eq!(modular, exact.polynomials);
        let converted = fglm::convert(&exact.polynomials, &variables, &limits)
            .unwrap()
            .unwrap();
        let lex = GroebnerBasis::compute(input).unwrap();
        assert_eq!(lex.polynomials, converted);
    }
}
