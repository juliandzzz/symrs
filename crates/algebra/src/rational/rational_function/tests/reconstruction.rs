use num_bigint::BigInt;

use super::super::gcd::polynomial_gcd;
use super::support::*;
use super::*;

#[test]
fn gcd_with_zero_in_either_order_returns_the_lex_monic_associate() {
    let zero = Polynomial::zero();
    let x = Expr::symbol("x");
    let input = polynomial(&Expr::add([
        Expr::mul([Expr::integer(-2), x.clone()]),
        Expr::integer(3),
    ]));
    let monic = polynomial(&Expr::add([x.clone(), Expr::rational(-3, 2).unwrap()]));
    let x = polynomial(&x);
    assert_eq!(polynomial_gcd(&zero, &x).unwrap(), x);
    assert_eq!(polynomial_gcd(&x, &zero).unwrap(), x);
    assert_eq!(polynomial_gcd(&zero, &input).unwrap(), monic);
    assert_eq!(polynomial_gcd(&input, &zero).unwrap(), monic);
    assert_eq!(polynomial_gcd(&zero, &zero).unwrap(), zero);
    assert_eq!(
        polynomial_gcd(&zero, &polynomial(&Expr::integer(3))).unwrap(),
        Polynomial::one()
    );
}

#[test]
fn cancels_bivariate_content_and_primitive_factor() {
    let x = Expr::symbol("x");
    let y = Expr::symbol("y");
    let content = Expr::add([x.clone(), Expr::integer(3)]);
    let common = Expr::add([x.clone(), y.clone(), Expr::integer(1)]);
    let left_cofactor = Expr::add([x.clone(), y.clone(), Expr::integer(2)]);
    let right_cofactor = Expr::add([
        x.clone(),
        Expr::mul([Expr::integer(2), y.clone()]),
        Expr::integer(3),
    ]);
    let left = polynomial(&Expr::mul([
        Expr::rational(2, 7).expect("rational scalar"),
        content.clone(),
        common.clone(),
        left_cofactor.clone(),
    ]));
    let right = polynomial(&Expr::mul([
        Expr::rational(-3, 11).expect("rational scalar"),
        content.clone(),
        common.clone(),
        right_cofactor.clone(),
    ]));
    assert_eq!(
        polynomial_gcd(&left, &right).expect("exact GCD"),
        polynomial(&Expr::mul([content, common])),
    );
    let scale = Expr::rational(-22, 21).expect("rational scale");
    let reduced = RationalFunction::new(left, right).unwrap();
    assert_eq!(
        reduced.numerator(),
        &polynomial(&Expr::mul([scale, left_cofactor]))
    );
    assert_eq!(reduced.denominator(), &polynomial(&right_cofactor));
}

#[test]
fn finds_sparse_common_factors_with_three_to_six_variables() {
    let variables = (0..6)
        .map(|index| Expr::symbol(format!("x{index}")))
        .collect::<Vec<_>>();
    let power = |expression: Expr, exponent: i64| {
        Expr::pow(expression, exponent).expect("nonnegative exponent")
    };

    for variable_count in 3..=6 {
        let x = variables[0].clone();
        let y = variables[1].clone();
        let z = variables[2].clone();
        let mut factor_terms = vec![
            power(x.clone(), 31),
            Expr::mul([power(y.clone(), 17), power(z.clone(), 11)]),
            power(z, 23),
            Expr::mul([power(x.clone(), 3), power(y.clone(), 2)]),
            Expr::integer(11),
        ];
        factor_terms.extend(
            variables[3..variable_count]
                .iter()
                .cloned()
                .map(|variable| power(variable, 19)),
        );
        let factor = Expr::add(factor_terms);
        let main = variables[variable_count - 1].clone();
        let left_cofactor = Expr::add([main.clone(), x.clone(), Expr::integer(1)]);
        let right_cofactor = Expr::add([main, y.clone(), Expr::integer(2)]);
        let left = polynomial(&Expr::mul([factor.clone(), left_cofactor]));
        let right = polynomial(&Expr::mul([factor.clone(), right_cofactor]));
        let expected = monic_polynomial(&polynomial(&factor)).expect("monic factor");
        assert_eq!(
            polynomial_gcd(&left, &right).expect("exact sparse GCD"),
            expected,
            "variable count {variable_count}",
        );
    }
}

#[test]
fn gcd_preserves_polynomial_and_monomial_content() {
    let x0 = Expr::symbol("x0");
    let x1 = Expr::symbol("x1");
    let x2 = Expr::symbol("x2");
    let x3 = Expr::symbol("x3");
    let shared_content = Expr::add([x0.clone(), x1.clone(), Expr::integer(1)]);
    let common = Expr::add([
        Expr::pow(x3.clone(), 19).expect("power"),
        Expr::pow(x2.clone(), 3).expect("power"),
        x0.clone(),
        Expr::integer(1),
    ]);
    let monomial = Expr::mul([
        Expr::pow(x0.clone(), 2).expect("power"),
        Expr::pow(x2.clone(), 3).expect("power"),
    ]);
    let left = polynomial(&Expr::mul([
        Expr::rational(7, 13).expect("rational scale"),
        monomial.clone(),
        shared_content.clone(),
        Expr::add([x0.clone(), Expr::integer(2)]),
        common.clone(),
        Expr::add([x3.clone(), x2.clone()]),
    ]));
    let right = polynomial(&Expr::mul([
        Expr::rational(-11, 17).expect("rational scale"),
        monomial.clone(),
        shared_content.clone(),
        Expr::add([x1.clone(), Expr::integer(3)]),
        common.clone(),
        Expr::add([x3, x2, Expr::integer(1)]),
    ]));
    let expected = monic_polynomial(&polynomial(&Expr::mul([monomial, shared_content, common])))
        .expect("monic expected GCD");

    assert_eq!(polynomial_gcd(&left, &right).unwrap(), expected);
}

#[test]
fn cancels_sparse_factors_with_three_to_six_variables() {
    let variables = (0..6)
        .map(|index| Expr::symbol(format!("x{index}")))
        .collect::<Vec<_>>();

    for variable_count in 3..=6 {
        let x0 = variables[0].clone();
        let x1 = variables[1].clone();
        let mut terms = vec![
            Expr::pow(x0.clone(), 13).expect("power"),
            Expr::pow(x1.clone(), 7).expect("power"),
            Expr::pow(variables[2].clone(), 5).expect("power"),
            Expr::integer(11),
        ];
        terms.extend(
            variables[3..variable_count]
                .iter()
                .cloned()
                .map(|variable| Expr::pow(variable, 9).expect("power")),
        );
        let factor = Expr::add(terms);
        let common = if variable_count == 4 {
            Expr::pow(factor, 2).expect("repeated common factor")
        } else {
            factor
        };
        let main = variables[variable_count - 1].clone();
        let left_cofactor = Expr::add([main.clone(), x0, Expr::integer(1)]);
        let right_cofactor = Expr::add([main, x1, Expr::integer(2)]);
        let left = polynomial(&Expr::mul([common.clone(), left_cofactor.clone()]));
        let right = polynomial(&Expr::mul([common, right_cofactor.clone()]));
        let reduced = RationalFunction::new(left, right).unwrap();
        assert_eq!(reduced.numerator(), &polynomial(&left_cofactor));
        assert_eq!(reduced.denominator(), &polynomial(&right_cofactor));
    }
}

#[test]
fn gcd_preserves_large_rational_multivariate_coefficients() {
    let x = Expr::symbol("x0");
    let y = Expr::symbol("x1");
    let z = Expr::symbol("x2");
    let large = (BigInt::one() << 128u32) + BigInt::one();
    let coefficient =
        Expr::rational(large, BigInt::from(17)).expect("large exact rational coefficient");
    let factor = Expr::add([
        Expr::pow(x.clone(), 21).expect("power"),
        Expr::mul([
            coefficient,
            Expr::pow(y.clone(), 9).expect("power"),
            Expr::pow(z.clone(), 4).expect("power"),
        ]),
        Expr::integer(11),
    ]);
    let left_cofactor = Expr::add([z.clone(), x.clone(), Expr::integer(1)]);
    let right_cofactor = Expr::add([z, y, Expr::integer(2)]);
    let left = polynomial(&Expr::mul([factor.clone(), left_cofactor]));
    let right = polynomial(&Expr::mul([factor.clone(), right_cofactor]));
    let expected = monic_polynomial(&polynomial(&factor)).expect("monic factor");

    assert_eq!(
        polynomial_gcd(&left, &right).expect("exact rational GCD"),
        expected
    );
}

#[test]
fn cancels_common_factor_with_high_degree_coprime_cofactors() {
    let x = Expr::symbol("x");
    let y = Expr::symbol("y");
    let z = Expr::symbol("z");
    let factor = Expr::add([
        Expr::pow(x.clone(), 9).expect("power"),
        Expr::pow(y.clone(), 5).expect("power"),
        Expr::pow(z.clone(), 3).expect("power"),
        Expr::integer(1),
    ]);
    let left_cofactor = Expr::add([Expr::pow(z.clone(), 70).expect("power"), Expr::integer(1)]);
    let right_cofactor = Expr::add([Expr::pow(z.clone(), 70).expect("power"), Expr::integer(2)]);
    let left_cofactor_poly = polynomial(&left_cofactor);
    let right_cofactor_poly = polynomial(&right_cofactor);
    assert!(!certifies_coprime(
        &left_cofactor_poly,
        &right_cofactor_poly
    ));
    let left = polynomial(&Expr::mul([factor.clone(), left_cofactor]));
    let right = polynomial(&Expr::mul([factor.clone(), right_cofactor]));
    let expected = monic_polynomial(&polynomial(&factor)).expect("monic factor");

    assert_eq!(polynomial_gcd(&left, &right).unwrap(), expected);
}

#[test]
fn gcd_keeps_coefficient_ring_content() {
    let [x, y, z] = ["x", "y", "z"].map(Expr::symbol);
    for content in [
        Expr::add([x.clone(), Expr::integer(1)]),
        Expr::add([x, y, Expr::integer(1)]),
    ] {
        let left = polynomial(&Expr::mul([
            content.clone(),
            Expr::add([z.clone(), Expr::integer(1)]),
        ]));
        let right = polynomial(&Expr::mul([
            content.clone(),
            Expr::add([z.clone(), Expr::integer(2)]),
        ]));
        assert_eq!(polynomial_gcd(&left, &right).unwrap(), polynomial(&content));
    }
}

#[test]
fn gcd_preserves_large_coefficient_ring_content() {
    let [x, y, z] = ["x", "y", "z"].map(Expr::symbol);
    let content = Expr::add([
        Expr::integer(1),
        Expr::mul([
            Expr::integer(BigInt::from(59).pow(11)),
            Expr::pow(x, 13).unwrap(),
        ]),
        Expr::mul([
            Expr::integer(-BigInt::from(53).pow(13)),
            Expr::pow(y, 11).unwrap(),
        ]),
    ]);
    let h = Expr::add([z.clone(), Expr::integer(1)]);
    let input = |constant| {
        polynomial(&Expr::mul([
            content.clone(),
            h.clone(),
            Expr::add([z.clone(), Expr::integer(constant)]),
        ]))
    };
    let (left, right) = (input(3), input(4));
    let expected = monic_polynomial(&polynomial(&Expr::mul([content, h]))).unwrap();
    assert_eq!(polynomial_gcd(&left, &right).unwrap(), expected);
}

#[test]
fn gcd_preserves_dense_repeated_multivariate_factor() {
    let variables = (0..4)
        .map(|index| Expr::symbol(format!("x{index}")))
        .collect::<Vec<_>>();
    let sum = variables
        .iter()
        .cloned()
        .chain([Expr::integer(1)])
        .sum::<Expr>();
    let factor = Expr::pow(sum, 3).expect("repeated dense factor");
    let main = variables[3].clone();
    let left = polynomial(&Expr::mul([
        factor.clone(),
        Expr::add([main.clone(), variables[0].clone(), Expr::integer(1)]),
    ]));
    let right = polynomial(&Expr::mul([
        factor.clone(),
        Expr::add([main, variables[1].clone(), Expr::integer(2)]),
    ]));
    let expected = monic_polynomial(&polynomial(&factor)).expect("monic factor");
    assert_eq!(polynomial_gcd(&left, &right).unwrap(), expected);
}

#[test]
fn finds_common_bivariate_factor_for_seeded_cofactors() {
    let x = Expr::symbol("x");
    let y = Expr::symbol("y");
    let common = polynomial(&Expr::add([x.clone(), y.clone(), Expr::integer(1)]));
    let mut seed = 0x43a7_5c91_d20e_6b8fu64;
    for _ in 0..8 {
        seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
        let left_offset = (seed % 19 + 1) as i64;
        let right_offset = (seed.rotate_left(17) % 19 + 1) as i64;
        let left = polynomial(&Expr::mul([
            common.to_expr(),
            Expr::add([x.clone(), Expr::integer(left_offset)]),
        ]));
        let right = polynomial(&Expr::mul([
            common.to_expr(),
            Expr::add([y.clone(), Expr::integer(right_offset)]),
        ]));
        assert_eq!(
            polynomial_gcd(&left, &right).expect("seeded exact GCD"),
            common,
        );
    }
}

#[test]
fn gcd_is_lex_monic_even_when_graded_lex_leader_differs() {
    let x = Expr::symbol("x");
    let y = Expr::symbol("y");
    let common = Expr::add([
        Expr::mul([Expr::integer(2), x.clone()]),
        Expr::mul([Expr::integer(3), Expr::pow(y.clone(), 3).unwrap()]),
        Expr::integer(1),
    ]);
    let numerator = polynomial(&Expr::mul([
        common.clone(),
        Expr::add([x.clone(), Expr::integer(1)]),
    ]));
    let denominator = polynomial(&Expr::mul([
        common,
        Expr::add([y.clone(), Expr::integer(2)]),
    ]));
    let expected = polynomial(&Expr::add([
        x,
        Expr::mul([Expr::rational(3, 2).unwrap(), Expr::pow(y, 3).unwrap()]),
        Expr::rational(1, 2).unwrap(),
    ]));
    assert_eq!(polynomial_gcd(&numerator, &denominator).unwrap(), expected);
}

#[test]
fn gcd_preserves_very_large_bivariate_coefficients() {
    let x = Expr::symbol("x");
    let y = Expr::symbol("y");
    let large = BigInt::one() << 500u32;
    let common = Expr::add([
        x.clone(),
        Expr::mul([Expr::integer(large), y.clone()]),
        Expr::integer(1),
    ]);
    let numerator = polynomial(&Expr::mul([
        common.clone(),
        Expr::add([x, Expr::integer(1)]),
    ]));
    let denominator = polynomial(&Expr::mul([
        common.clone(),
        Expr::add([y, Expr::integer(2)]),
    ]));
    assert_eq!(
        polynomial_gcd(&numerator, &denominator).unwrap(),
        polynomial(&common)
    );
}

#[test]
fn modular_kronecker_path_certifies_seeded_rational_coprime_pairs() {
    let x = Expr::symbol("x");
    let y = Expr::symbol("y");
    let mut seed = 0x92d6_8ca4_117b_03f5u64;

    for _case in 0..12 {
        seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
        let root = (BigInt::from(seed) << 80u32) + BigInt::from(seed >> 17);
        let other_root = root.pow(6) + BigInt::one();
        let numerator = polynomial(&Expr::mul([
            Expr::rational(1, 13).expect("nonzero rational denominator"),
            Expr::pow(Expr::add([x.clone(), Expr::integer(-root.clone())]), 5)
                .expect("fifth power"),
        ]));
        let denominator = polynomial(&Expr::mul([
            Expr::rational(3, 17).expect("nonzero rational denominator"),
            Expr::pow(Expr::add([y.clone(), Expr::integer(-other_root)]), 5).expect("fifth power"),
        ]));
        let (aligned_numerator, aligned_denominator, _) =
            aligned(&numerator, &denominator).expect("compatible polynomial variables");

        assert!(certifies_coprime(&aligned_numerator, &aligned_denominator));
        assert_eq!(
            polynomial_gcd(&numerator, &denominator).expect("exact polynomial GCD"),
            Polynomial::one()
        );
    }
}

#[test]
fn cancels_repeated_factors_with_large_rational_cofactors() {
    let x = Expr::symbol("x");
    let y = Expr::symbol("y");
    let factor = Expr::add([x.clone(), y.clone(), Expr::integer(1)]);
    let repeated = Expr::pow(factor, 2).expect("repeated common factor");
    let large = (BigInt::one() << 160u32) + BigInt::from(97);
    let numerator_cofactor = Expr::add([
        Expr::pow(x, 2).expect("square"),
        Expr::rational(large.clone(), 13).expect("large rational coefficient"),
    ]);
    let denominator_cofactor = Expr::add([
        Expr::pow(y, 2).expect("square"),
        Expr::rational(large + BigInt::one(), 19).expect("large rational coefficient"),
    ]);
    let numerator = polynomial(&Expr::mul([repeated.clone(), numerator_cofactor.clone()]));
    let denominator = polynomial(&Expr::mul([repeated.clone(), denominator_cofactor.clone()]));
    let expected_gcd = polynomial(&repeated);
    let (aligned_numerator, aligned_denominator, _) =
        aligned(&numerator, &denominator).expect("alignment");

    assert!(!certifies_coprime(&aligned_numerator, &aligned_denominator));
    assert_eq!(
        polynomial_gcd(&numerator, &denominator).unwrap(),
        expected_gcd
    );
    let reduced = RationalFunction::new(numerator, denominator).expect("nonzero denominator");
    assert_eq!(
        reduced,
        RationalFunction::new(
            polynomial(&numerator_cofactor),
            polynomial(&denominator_cofactor),
        )
        .expect("coprime cofactors"),
    );
}

#[test]
fn cancels_high_degree_sparse_common_factor() {
    let x = Expr::symbol("x");
    let y = Expr::symbol("y");
    let factor = Expr::add([
        Expr::pow(x.clone(), 17).expect("seventeenth power"),
        Expr::pow(y.clone(), 15).expect("fifteenth power"),
        Expr::integer(1),
    ]);
    let numerator = polynomial(&Expr::mul([
        factor.clone(),
        Expr::add([x.clone(), Expr::integer(1)]),
    ]));
    let denominator = polynomial(&Expr::mul([
        factor.clone(),
        Expr::add([y.clone(), Expr::integer(2)]),
    ]));

    assert_eq!(
        polynomial_gcd(&numerator, &denominator).unwrap(),
        polynomial(&factor)
    );
    let reduced = RationalFunction::new(numerator, denominator).expect("nonzero denominator");
    assert_eq!(
        reduced,
        RationalFunction::new(
            polynomial(&Expr::add([x, Expr::integer(1)])),
            polynomial(&Expr::add([y, Expr::integer(2)])),
        )
        .expect("coprime linear cofactors"),
    );
}
