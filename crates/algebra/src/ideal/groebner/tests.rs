use super::*;
use num_rational::BigRational;
use num_traits::One;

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
fn larger_generator_sets_respect_custom_and_unbounded_limits() {
    const UNBOUNDED: GroebnerLimits = GroebnerLimits::unbounded();
    let inputs = || std::iter::repeat_n(Polynomial::zero(), 257).chain([Polynomial::one()]);
    for limits in [
        GroebnerLimits::default(),
        UNBOUNDED.with_max_generators(258),
        UNBOUNDED,
    ] {
        assert!(
            GroebnerBasis::compute_with_limits(inputs(), limits)
                .unwrap()
                .is_unit_ideal()
        );
    }
    assert_eq!(
        GroebnerBasis::compute_with_limits(inputs(), UNBOUNDED.with_max_generators(257)),
        Err(resource_error(GroebnerResource::Generators, 257))
    );
    let input = [polynomial(power("x", 2)), polynomial(power("y", 2))];
    let basis = GroebnerBasis::compute_with_limits(input.clone(), UNBOUNDED).unwrap();
    assert!(input.iter().all(|p| basis.contains(p).unwrap()));
}

#[test]
fn cancelled_generator_stream_stops_before_completion() {
    let token = symrs_core::CancellationToken::new();
    let inputs = (0..5).map(|i| {
        if i == 2 {
            token.cancel();
        }
        Polynomial::one()
    });
    let result = symrs_core::with_cancellation(&token, || GroebnerBasis::compute(inputs));
    assert_eq!(
        result,
        Err(GroebnerBasisError::Cancelled(
            symrs_core::Cancelled::requested()
        ))
    );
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
fn modular_budgets_are_terminal_even_if_another_engine_could_finish() {
    // F4 charges both input rows; Buchberger deduplicates before charging.
    let inputs = [polynomial(power("x", 2)), polynomial(power("x", 2))];
    let limits = GroebnerLimits {
        max_total_basis_terms: 1,
        ..GroebnerLimits::default()
    };
    assert!(GroebnerBasis::compute_with_stats(inputs.clone(), limits).is_ok());
    assert_eq!(
        GroebnerBasis::compute_with_order(inputs, MonomialOrder::Grevlex, limits),
        Err(resource_error(GroebnerResource::BasisTerms, 1))
    );

    // Both F4 orders fit, but the FGLM staircase alone exceeds the step bound.
    let inputs = [polynomial(power("x", 64)), polynomial(power("y", 64))];
    let limits = GroebnerLimits {
        max_reduction_steps: 32,
        ..GroebnerLimits::default()
    };
    assert!(
        GroebnerBasis::compute_with_order(inputs.clone(), MonomialOrder::Grevlex, limits).is_ok()
    );
    assert_eq!(
        GroebnerBasis::compute_with_limits(inputs, limits),
        Err(resource_error(GroebnerResource::ReductionSteps, 32))
    );
}

#[test]
fn modular_dispatch_certifies_generators_after_a_long_unlucky_prefix() {
    let limits = GroebnerLimits::default();
    for count in [64, 70] {
        let lead: num_bigint::BigInt = crate::large_primes(count)
            .map(num_bigint::BigInt::from)
            .product();
        let input = [
            polynomial(mul([Expr::integer(lead), power("x", 2)])),
            polynomial(add([Expr::symbol("y"), Expr::integer(-1)])),
        ];
        let (input, variables) = collect_inputs(input, &limits).unwrap();
        let basis = try_modular(&input, &variables, MonomialOrder::Grevlex, limits)
            .unwrap()
            .expect("direct F4 must certify the generators without Buchberger");
        assert_eq!(basis.len(), 2);
        assert!(basis.contains(&polynomial(power("x", 2))).unwrap());
        assert!(basis.contains(&input[1]).unwrap());
    }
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
        let actual =
            f4::compute(&input, &variables, order, limits).expect("F4 can certify this trace");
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
        let modular =
            f4::compute(&input, &variables, order, limits).expect("F4 can certify the system");
        assert_eq!(modular, exact.polynomials);
        let converted = fglm::convert(&exact.polynomials, &variables, &limits)
            .unwrap()
            .unwrap();
        let lex = GroebnerBasis::compute(input).unwrap();
        assert_eq!(lex.polynomials, converted);
    }
}

#[test]
fn lex_of_three_magnon_curve_retains_the_degree_fourteen_projection() {
    // Reduced generators of the L=7, M=3 Bethe family at (-2,-1,0,1,2,3,t).
    // The moving site t belongs to the ring, so the quotient is infinite.
    let [a, b, c, t] = ["a", "b", "c", "t"].map(Expr::symbol);
    let tt = &t * &t;
    let generators = [
        3 * &c * &c + (6 + 2 * &t) * &c + 3 * &t - 2 * &b - 8,
        45 * &a * &a
            + &a * ((84 + 18 * &t) * &c - (162 + 54 * &t + 108 * &c) * &b - 216 - 72 * &t)
            + &b * &b * (18 * &b + 48 - 27 * &t)
            + &b * ((144 + 48 * &t) * &c - 130 + 78 * &t)
            - &c * (204 + 194 * &t + 42 * &tt)
            - 46
            - 51 * &t
            - 63 * &tt,
        -(&a * &a) * (162 + 54 * &t + 81 * &c)
            + &a * &b * (54 * &b + 612 + 108 * &t + 36 * &tt + (162 + 54 * &t) * &c)
            + &a * (170 + 402 * &t + 66 * &tt + (216 + 72 * &t) * &c)
            + &b * &b * (-288 - 42 * &t + 18 * &tt + (27 * &t - 144) * &c)
            + &b * (-384 - 56 * &t + 24 * &tt + (192 - 36 * &t) * &c)
            + &c * (182 - 117 * &t + 63 * &tt)
            + 1092
            + 598 * &t
            + 78 * &tt,
    ]
    .map(polynomial);
    let lex = GroebnerBasis::compute(generators.clone()).unwrap();
    assert_eq!(lex.order(), MonomialOrder::Lex);
    assert!(!lex.is_zero_dimensional(&lex.variables));
    assert_eq!(
        lex.leading_monomials(&lex.variables).unwrap(),
        [
            [0, 0, 14, 0],
            [0, 1, 0, 0],
            [1, 0, 0, 10],
            [1, 0, 1, 0],
            [2, 0, 0, 0]
        ]
    );
    for input in &generators {
        assert!(lex.contains(input).unwrap());
    }
}

pub(super) fn nonlinear([a, b, c]: [u32; 3]) -> Vec<Polynomial> {
    let [x, y, z] = ["x", "y", "z"].map(Expr::symbol);
    let scale = |k: i32, v: &Expr| mul([Expr::integer(k), v.clone()]);
    vec![
        polynomial(add([
            power("x", a),
            scale(-2, &y),
            scale(-3, &z),
            Expr::integer(-1),
        ])),
        polynomial(add([
            power("y", b),
            scale(-1, &x),
            scale(-2, &z),
            Expr::integer(-2),
        ])),
        polynomial(add([
            power("z", c),
            scale(-1, &x),
            scale(-3, &y),
            Expr::integer(-5),
        ])),
    ]
}

pub(super) fn large_cyclic(bits: usize) -> Vec<Polynomial> {
    let mut system = fixtures::cyclic(5);
    let constant = num_bigint::BigInt::from(1) << bits;
    let last = system.last_mut().unwrap();
    *last = polynomial(add([
        mul((0..5).map(|i| Expr::symbol(format!("x{i:02}")))),
        Expr::integer(-constant - 123),
    ]));
    system
}

#[test]
#[ignore = "manual kernel timings, run with --release --ignored --nocapture"]
fn measure_groebner_kernels() {
    let limits = GroebnerLimits::default();
    for (name, system) in [
        ("cyclic5-big", large_cyclic(88)),
        ("d16", nonlinear([2, 2, 4])),
        ("d27", nonlinear([3, 3, 3])),
        ("d36", nonlinear([3, 3, 4])),
        ("katsura4", fixtures::katsura(4)),
        ("katsura5", fixtures::katsura(5)),
        ("cyclic5", fixtures::cyclic(5)),
    ] {
        let (input, variables) = collect_inputs(system, &limits).unwrap();
        let timing = |operation: &mut dyn FnMut()| {
            let mut times = [std::time::Duration::ZERO; 3];
            for time in &mut times {
                let start = std::time::Instant::now();
                operation();
                *time = start.elapsed();
            }
            times.sort_unstable();
            times[1]
        };
        let compute = || f4::compute(&input, &variables, MonomialOrder::Grevlex, limits).unwrap();
        let basis = compute();
        eprintln!(
            "{name} F4 {:?}",
            timing(&mut || {
                std::hint::black_box(compute());
            })
        );
        if name != "cyclic5-big" {
            let time = timing(&mut || {
                std::hint::black_box(fglm::convert(&basis, &variables, &limits).unwrap().unwrap());
            });
            eprintln!("{name} FGLM {time:?}");
        }
    }
}
