use super::*;
use crate::DomainCondition;

#[test]
fn partial_derivatives_and_powers_keep_the_ambient_ring() {
    let x = Symbol::new("x");
    let y = Symbol::new("y");
    let p = Polynomial::from_expr(&(Expr::symbol("x") + Expr::symbol("y"))).unwrap();
    let dx = p.partial_derivative(&x);
    assert_eq!(dx.variables(), p.variables());
    assert_eq!(dx.to_expr(), Expr::integer(1));
    assert_eq!(p.pow(0), dx);
    for zero in [
        dx.partial_derivative(&y),
        p.partial_derivative(&Symbol::new("z")),
    ] {
        assert!(zero.is_zero());
        assert_eq!(zero.variables(), p.variables());
    }
    let half = BigRational::new(1.into(), 2.into());
    let point = HashMap::from([(x.clone(), half.clone()), (y, BigRational::one())]);
    let cubic = p.try_pow(3).unwrap();
    assert_eq!(
        cubic.evaluate_rational(&point),
        Ok(BigRational::new(27.into(), 8.into()))
    );
    assert_eq!(
        cubic.partial_derivative(&x).evaluate_rational(&point),
        Ok(BigRational::new(27.into(), 4.into()))
    );
    assert_eq!(
        p.evaluate_rational(&HashMap::from([(x, half)])),
        Err(PolynomialError::MissingValue("y".into()))
    );
    let large = Polynomial::from_expr(&Expr::pow(Expr::symbol("x"), u32::MAX).unwrap()).unwrap();
    assert_eq!(large.try_pow(2), Err(PolynomialError::ExponentOverflow));
}

#[test]
fn unsupported_shared_dag_has_a_bounded_diagnostic() {
    let mut e = Expr::symbol("λ");
    let small = Expr::apply("sin", [e.clone()]);
    assert_eq!(format_expr_bounded(&small, 32), small.to_string());
    assert_eq!(format_expr_bounded(&e, 1), ".");
    for _ in 0..30 {
        e = Expr::add([Expr::apply("sin", [e.clone()]), Expr::apply("cos", [e])]);
    }
    let Err(PolynomialError::UnsupportedExpression(message)) = Polynomial::from_expr(&e) else {
        panic!("expected a nonpolynomial expression");
    };
    assert!(message.len() <= 512 && message.ends_with("..."));
}

#[test]
fn exact_polynomial_round_trip_and_arithmetic() {
    let x = Expr::symbol("x");
    let y = Expr::symbol("y");
    let expression = Expr::add([
        Expr::pow(x.clone(), 2).expect("positive power"),
        Expr::mul([Expr::integer(3), x.clone(), y.clone()]),
        Expr::integer(1),
    ]);
    let polynomial = Polynomial::from_expr(&expression).expect("polynomial fragment");
    assert_eq!(polynomial.term_count(), 3);
    assert_eq!(
        Polynomial::from_expr(&polynomial.to_expr()).expect("round trip"),
        polynomial
    );

    let sum = Polynomial::from_expr(&Expr::add([x.clone(), y.clone()])).expect("sum polynomial");
    let square = sum.mul(&sum).expect("small exponent products");
    assert_eq!(square.term_count(), 3);
    assert_eq!(
        Polynomial::from_expr(&square.to_expr()).expect("converted product"),
        square,
    );
}

#[test]
fn ambient_ring_tag_distinguishes_same_terms_and_preserves_hash_contract() {
    let x = Expr::symbol("x");
    let polynomial = Polynomial::from_expr(&x).expect("x is a polynomial");
    let negative_x =
        Polynomial::from_expr(&Expr::mul([Expr::integer(-1), x])).expect("-x is a polynomial");
    let cancelled = polynomial + negative_x;
    let rational_zero = Polynomial::zero();

    assert!(cancelled.is_zero());
    assert_eq!(cancelled.to_expr(), Expr::integer(0));
    assert_eq!(cancelled.variables(), &[Symbol::new("x")]);
    assert!(rational_zero.is_zero());
    assert!(rational_zero.variables().is_empty());
    assert_eq!(cancelled.terms, rational_zero.terms);
    assert_ne!(cancelled, rational_zero);
    assert_eq!(
        structural_hash(&cancelled),
        structural_hash(&cancelled.clone())
    );

    let mut values = std::collections::HashSet::<
        Polynomial,
        std::hash::BuildHasherDefault<ConstantHasher>,
    >::default();
    assert!(values.insert(cancelled.clone()));
    assert!(!values.insert(cancelled.clone()));
    assert!(values.insert(rational_zero.clone()));
    assert!(values.contains(&cancelled));
    assert!(values.contains(&rational_zero));
    assert_eq!(values.len(), 2);
}

fn structural_hash(polynomial: &Polynomial) -> u64 {
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    std::hash::Hash::hash(polynomial, &mut hasher);
    std::hash::Hasher::finish(&hasher)
}

#[derive(Default)]
struct ConstantHasher;

impl std::hash::Hasher for ConstantHasher {
    fn finish(&self) -> u64 {
        0
    }

    fn write(&mut self, _bytes: &[u8]) {}
}

#[test]
fn addition_of_disjoint_supports_uses_union_ambient_ring() {
    let x = Expr::symbol("x");
    let y = Expr::symbol("y");
    let left = Polynomial::from_expr(&x).expect("x is a polynomial");
    let right = Polynomial::from_expr(&y).expect("y is a polynomial");

    let sum = left + right;

    assert_eq!(sum.variables(), &[Symbol::new("x"), Symbol::new("y")]);
    assert_eq!(sum.term_count(), 2);
    assert_eq!(sum.to_expr(), Expr::add([x, y]));
    assert_eq!(
        Polynomial::from_expr(&sum.to_expr()).expect("sum round trip"),
        sum
    );
}

#[test]
fn packed_integer_multiplication_matches_exact_sparse_product() {
    let x = Expr::symbol("x");
    let y = Expr::symbol("y");
    let z = Expr::symbol("z");
    let left = Polynomial::from_expr(&Expr::add([
        Expr::mul([
            Expr::integer(3),
            Expr::pow(x.clone(), 2).expect("square"),
            z.clone(),
        ]),
        Expr::mul([
            Expr::integer(-2),
            y.clone(),
            Expr::pow(z.clone(), 2).expect("square"),
        ]),
        x.clone(),
        Expr::integer(5),
    ]))
    .expect("left integer polynomial");
    let right = Polynomial::from_expr(&Expr::add([
        Expr::mul([Expr::integer(-4), x.clone(), y.clone()]),
        Expr::mul([Expr::integer(7), Expr::pow(y, 2).expect("square")]),
        Expr::integer(-11),
        z,
    ]))
    .expect("right integer polynomial");
    let variables = union_variables(&left.variables, &right.variables);
    let indices = variable_indices(&variables);
    let left_terms = remap_terms(&left, &indices);
    let right_terms = remap_terms(&right, &indices);
    let expected = multiply_term_maps_naive(&left_terms, &right_terms).expect("naive product");
    assert_eq!(
        left.mul(&right).expect("public multiplication").terms,
        expected
    );
    let expression_product = Expr::mul([left.to_expr(), right.to_expr()]);
    assert_eq!(
        Polynomial::from_expr(&expression_product)
            .expect("Expr product conversion")
            .terms,
        expected
    );
}

#[test]
fn packed_multiplication_clears_unbounded_denominators_across_rings() {
    let make = |name: &str, shift: u32| Polynomial {
        variables: vec![Symbol::new(name)],
        terms: (0..5u32)
            .map(|i| {
                let numerator = BigInt::from(i + 1) << (i * 13);
                let denominator = (BigInt::one() << shift) + BigInt::from(2 * i + 1);
                (
                    Monomial(Box::new([i])),
                    BigRational::new(
                        if i.is_multiple_of(2) {
                            numerator
                        } else {
                            -numerator
                        },
                        denominator,
                    ),
                )
            })
            .collect(),
    };
    let left = make("y", 89);
    let right = make("x", 135);
    let variables = union_variables(&left.variables, &right.variables);
    let indices = variable_indices(&variables);
    let expected = multiply_term_maps_naive(
        &remap_terms(&left, &indices),
        &remap_terms(&right, &indices),
    )
    .unwrap();
    let product = left.mul(&right).unwrap();
    assert_eq!(product.variables, variables);
    assert_eq!(product.terms, expected);
    let expression = Expr::mul([left.to_expr(), right.to_expr()]);
    assert_eq!(Polynomial::from_expr(&expression).unwrap(), product);
    let square = multiply_term_maps_naive(&left.terms, &left.terms).unwrap();
    assert_eq!(left.mul(&left).unwrap().terms, square);
    let power = Expr::pow(left.to_expr(), 2).unwrap();
    assert_eq!(Polynomial::from_expr(&power).unwrap().terms, square);
}

#[test]
fn packed_width_boundaries_match_exact_convolution() {
    // Four rows add two multiplicity bits and one sign bit. The first six
    // cases straddle each dispatch boundary; the rest exercise asymmetric limbs.
    for (left_bits, right_bits) in [
        (29u32, 30u32),
        (30, 30),
        (61, 62),
        (62, 62),
        (125, 126),
        (126, 126),
        (197, 54),
        (1, 250),
        (80, 398),
    ] {
        // With sixteen variables the products require 16 * 5 = 80 key bits.
        for arity in [1, 16] {
            let make = |bits: u32, alternating: bool| {
                let magnitude = (BigInt::one() << bits) - BigInt::one();
                Polynomial {
                    variables: (0..arity)
                        .map(|i| Symbol::new(format!("x{i:02}")))
                        .collect(),
                    terms: (0..4u32)
                        .map(|i| {
                            let negative = !alternating || i.is_multiple_of(2);
                            let coefficient = if negative {
                                -&magnitude
                            } else {
                                magnitude.clone()
                            };
                            (
                                Monomial(vec![5 * i; arity].into_boxed_slice()),
                                BigRational::from_integer(coefficient),
                            )
                        })
                        .collect(),
                }
            };
            let left = make(left_bits, false);
            let right = make(right_bits, true);
            let expected = multiply_term_maps_naive(&left.terms, &right.terms).unwrap();
            assert_eq!(expected.len(), 4);
            assert_eq!(left.mul(&right).unwrap().terms, expected);
            let a = CompactPoly::from_polynomial(&left).0;
            let b = CompactPoly::from_polynomial(&right).0;
            let packed = packed_heap::multiply(&a.terms, &b.terms, arity)
                .unwrap()
                .unwrap();
            assert!(
                packed
                    .windows(2)
                    .all(|pair| pair[0].monomial > pair[1].monomial)
            );
            assert_eq!(a.mul(&b).unwrap().terms, packed);
        }
    }
}

#[test]
fn packed_parallel_merges_preserve_signs_and_cross_chunk_cancellation() {
    let pool = |threads| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
    };
    let serial = pool(1);
    let parallel = pool(4);
    let n = 385u32;
    for shift in [8u32, 40, 90, 160] {
        let scale = (BigInt::one() << shift) - BigInt::one();
        let square = &scale * &scale;
        let stream = |count: u32, alternating: bool| {
            (0..count)
                .rev()
                .map(|i| Term {
                    monomial: PackedMonomial::new(&[i]),
                    coefficient: SmallInt::from(if alternating && !i.is_multiple_of(2) {
                        -&scale
                    } else {
                        scale.clone()
                    }),
                })
                .collect::<Vec<_>>()
        };
        let left = stream(n, false);
        for m in [n, n + 3] {
            let right = stream(m, true);
            let multiply = || packed_heap::multiply(&left, &right, 1).unwrap().unwrap();
            let actual = parallel.install(multiply);
            assert_eq!(actual, serial.install(multiply));
            // The contributing columns form an alternating interval. Even
            // lengths cancel; odd lengths retain the sign of the first column.
            let expected = (0..n + m - 1)
                .rev()
                .filter_map(|degree| {
                    let first = degree.saturating_sub(n - 1);
                    let last = degree.min(m - 1);
                    (last - first).is_multiple_of(2).then(|| Term {
                        monomial: PackedMonomial::new(&[degree]),
                        coefficient: SmallInt::from(if first.is_multiple_of(2) {
                            square.clone()
                        } else {
                            -&square
                        }),
                    })
                })
                .collect::<Vec<_>>();
            assert_eq!(actual, expected);
        }
        let squared = parallel.install(|| packed_heap::multiply(&left, &left, 1).unwrap().unwrap());
        assert_eq!(squared.len(), (2 * n - 1) as usize);
        assert_eq!(squared[n as usize - 1].coefficient.to_bigint(), square * n);
    }
}

#[test]
fn maximal_packed_lanes_do_not_mask_exponent_overflow() {
    let make = |maximum: u32| Polynomial {
        variables: ["a", "b", "c", "d"].map(Symbol::new).to_vec(),
        terms: [0, 1, 2, maximum]
            .into_iter()
            .map(|e| (Monomial(Box::new([e; 4])), BigRational::one()))
            .collect(),
    };
    let left = make(1 << 31);
    let right = make((1 << 31) - 1);
    let product = left.mul(&right).unwrap();
    assert_eq!(
        product.terms,
        multiply_term_maps_naive(&left.terms, &right.terms).unwrap()
    );
    let compact = CompactPoly::from_polynomial(&left).0;
    assert_eq!(compact.pow(2), Err(PolynomialError::ExponentOverflow));
    assert_eq!(left.mul(&left), Err(PolynomialError::ExponentOverflow));
}

#[test]
fn thousands_of_terms_round_trip_through_canonical_expression_constructors() {
    let base = Expr::add(["a", "b", "c", "d", "f", "g"].map(Expr::symbol));
    let polynomial = Polynomial::from_expr(&Expr::pow(base, 11).unwrap()).unwrap();
    assert_eq!(polynomial.term_count(), 4_368);
    let expression = polynomial.to_expr();
    let symbols = polynomial
        .variables
        .iter()
        .map(Expr::from)
        .collect::<Vec<_>>();
    let expected = Expr::add(polynomial.terms().map(|(exponents, coefficient)| {
        let powers = symbols
            .iter()
            .zip(exponents)
            .filter(|&(_, &e)| e > 0)
            .map(|(symbol, &e)| Expr::pow(symbol.clone(), e).unwrap());
        Expr::mul(std::iter::once(Expr::from(coefficient.clone())).chain(powers))
    }));
    assert_eq!(expression, expected);
    assert_eq!(Polynomial::from_expr(&expression).unwrap(), polynomial);
}

#[test]
fn evaluation_is_exact_and_missing_variables_are_reported() {
    let x = Expr::symbol("x");
    let p = Polynomial::from_expr(&Expr::add([
        Expr::pow(x.clone(), 2).expect("positive power"),
        Expr::rational(1, 2).expect("nonzero denominator"),
    ]))
    .expect("polynomial");
    let value = p
        .evaluate(&HashMap::from([(Symbol::new("x"), BigInt::from(3))]))
        .expect("complete assignment");
    assert_eq!(value, BigRational::new(BigInt::from(19), BigInt::from(2)));
    assert!(matches!(
        p.evaluate(&HashMap::new()),
        Err(PolynomialError::MissingValue(_))
    ));
}

#[test]
fn conversion_does_not_discard_domain_conditions_or_functions() {
    let x = Expr::symbol("x");
    let guarded = Expr::pow(x.clone(), -1).expect("guarded inverse");
    assert_eq!(
        Polynomial::from_expr(&guarded),
        Err(PolynomialError::DomainRestricted)
    );
    let application = Expr::apply("f", [x.clone()]);
    assert!(matches!(
        Polynomial::from_expr(&application),
        Err(PolynomialError::UnsupportedExpression(_))
    ));

    let zero_power = Expr::pow(x.clone(), 0).expect("algebraic zero power");
    assert_eq!(
        Polynomial::from_expr(&zero_power).unwrap().to_expr(),
        Expr::integer(1)
    );
    let guarded_cancelled = Expr::mul([x.clone(), guarded.clone()]);
    assert_eq!(
        Polynomial::from_expr(&guarded_cancelled),
        Err(PolynomialError::DomainRestricted)
    );
    let zero_times_inverse = Expr::mul([Expr::integer(0), guarded]);
    assert_eq!(zero_times_inverse.as_rational(), Some(&BigRational::zero()));
    assert_eq!(
        zero_times_inverse.domain_conditions(),
        &[DomainCondition::NonZero(x)]
    );
    assert_eq!(
        Polynomial::from_expr(&zero_times_inverse),
        Err(PolynomialError::DomainRestricted)
    );
    let _condition_type_check = DomainCondition::NonZero(Expr::integer(1));
}

#[test]
fn polynomial_zero_exponent_is_total_and_converts_to_constant() {
    let x = Symbol::new("x");
    let polynomial = Polynomial {
        variables: vec![x.clone()],
        terms: BTreeMap::from([(Monomial(vec![0].into_boxed_slice()), BigRational::one())]),
    };
    let at_zero = polynomial
        .evaluate(&HashMap::from([(x, BigInt::from(0))]))
        .expect("the zero assignment is valid");
    assert_eq!(at_zero, BigRational::one());

    let expression = polynomial.to_expr();
    assert_eq!(expression, Expr::integer(1));
    assert!(expression.domain_conditions().is_empty());
    let converted_back = Polynomial::from_expr(&expression).expect("plain constant");
    assert_eq!(
        converted_back
            .evaluate(&HashMap::new())
            .expect("constant has no required assignments"),
        BigRational::one()
    );
}

#[test]
fn canceled_symbol_conversion_has_empty_polynomial_support() {
    let x = Expr::symbol("x");
    let canceled = Expr::add([x.clone(), Expr::mul([Expr::integer(-1), x])]);
    assert_eq!(canceled, Expr::integer(0));

    let polynomial = Polynomial::from_expr(&canceled).expect("normalized zero is polynomial");
    assert!(polynomial.variables.is_empty());
    assert_eq!(
        polynomial.evaluate(&HashMap::new()),
        Ok(BigRational::zero())
    );
}

#[test]
fn algebraic_conversion_keeps_partial_domains_explicit() {
    let x = Expr::symbol("x");
    let x_minus_x = Expr::add([x.clone(), Expr::mul([Expr::integer(-1), x.clone()])]);
    assert_eq!(x_minus_x.as_rational(), Some(&BigRational::zero()));
    assert!(x_minus_x.domain_conditions().is_empty());
    assert_eq!(
        Polynomial::from_expr(&x_minus_x)
            .expect("algebraic zero is a plain polynomial")
            .evaluate(&HashMap::new()),
        Ok(BigRational::zero())
    );

    let inverse = Expr::pow(x.clone(), -1).expect("symbolic inverse");
    let x_over_x = Expr::mul([x.clone(), inverse]);
    assert_eq!(x_over_x.as_rational(), Some(&BigRational::one()));
    assert_eq!(
        x_over_x.domain_conditions(),
        &[DomainCondition::NonZero(x.clone())]
    );
    assert_eq!(
        Polynomial::from_expr(&x_over_x),
        Err(PolynomialError::DomainRestricted)
    );

    let x_squared = Expr::pow(x.clone(), 2).expect("positive power");
    let numerator = Expr::add([x_squared, Expr::integer(-1)]);
    let denominator = Expr::add([x, Expr::integer(-1)]);
    let quotient = Expr::mul([
        numerator,
        Expr::pow(denominator.clone(), -1).expect("guarded denominator"),
    ]);
    assert!(
        quotient
            .domain_conditions()
            .contains(&DomainCondition::NonZero(denominator))
    );
    assert_eq!(
        Polynomial::from_expr(&quotient),
        Err(PolynomialError::DomainRestricted)
    );
}

#[test]
fn polynomial_stdlib_ops_sum_and_into_iterator_work() {
    let x = Polynomial::from_expr(&Expr::symbol("x")).unwrap();
    let y = Polynomial::from_expr(&Expr::symbol("y")).unwrap();
    let p = (&x + &y) - &Polynomial::one();
    assert_eq!(
        p.to_expr(),
        &Expr::symbol("x") + &Expr::symbol("y") - Expr::integer(1)
    );
    assert_eq!(
        (-&p).to_expr(),
        Expr::integer(1) - &Expr::symbol("x") - &Expr::symbol("y")
    );

    let mut acc = x.clone();
    acc += &y;
    acc -= Polynomial::one();
    assert_eq!(acc, p);

    let summed: Polynomial = [&x, &y, &-&Polynomial::one()].into_iter().sum();
    assert_eq!(summed, p);
    let empty: Polynomial = std::iter::empty::<Polynomial>().sum();
    assert!(empty.is_zero());

    let ref_terms: Vec<_> = (&p)
        .into_iter()
        .map(|(m, c)| (Box::<[u32]>::from(m), c.clone()))
        .collect();
    let owned_terms: Vec<_> = p.into_iter().collect();
    assert_eq!(ref_terms, owned_terms);
    assert_eq!(owned_terms.len(), 3);
}

#[test]
fn polynomial_default_and_conversions_work() {
    assert_eq!(Polynomial::default(), Polynomial::zero());
    let expr = Expr::add([Expr::symbol("x"), Expr::integer(2)]);
    let poly = Polynomial::try_from(&expr).expect("polynomial expression");
    assert_eq!(Expr::from(&poly), expr);
    assert_eq!(Expr::from(poly.clone()), expr);
}

#[test]
fn unipolynomial_and_compact_poly_stdlib_traits_work() {
    use crate::{CompactPoly, UniPolynomial};
    use num_rational::BigRational;

    let q = |n: i64| BigRational::from_integer(n.into());
    let a: UniPolynomial = [q(1), q(2)].into_iter().collect();
    let b: UniPolynomial = [q(3), q(-1)].into_iter().collect();
    assert_eq!(UniPolynomial::default(), UniPolynomial::zero());
    assert_eq!(a.coefficients(), &[q(1), q(2)]);
    assert_eq!(a[1], q(2));
    assert_eq!((&a + &b).coefficients(), &[q(4), q(1)]);
    assert_eq!((&a - &b).coefficients(), &[q(-2), q(3)]);
    assert_eq!((&a * &b).coefficients(), &[q(3), q(5), q(-2)]);
    assert_eq!((-&a).coefficients(), &[q(-1), q(-2)]);

    let mut acc = a.clone();
    acc += &b;
    acc -= &b;
    acc *= &b;
    assert_eq!(acc, &a * &b);
    assert_eq!([&a, &b].into_iter().sum::<UniPolynomial>(), &a + &b);
    assert_eq!([&a, &b].into_iter().product::<UniPolynomial>(), &a * &b);

    assert!(CompactPoly::default().is_zero());
    let (cx, _) = CompactPoly::from_polynomial(&Polynomial::from_expr(&Expr::symbol("x")).unwrap());
    let (cy, _) = CompactPoly::from_polynomial(&Polynomial::from_expr(&Expr::symbol("y")).unwrap());
    assert_eq!(
        (&(&cx + &cy) - &cy).to_polynomial().to_expr(),
        Expr::symbol("x")
    );
    assert!((-&cx + &cx).is_zero());
}
