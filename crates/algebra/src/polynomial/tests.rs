use super::*;
use crate::DomainCondition;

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
        Expr::integer(5),
    ]))
    .expect("left integer polynomial");
    let right = Polynomial::from_expr(&Expr::add([
        Expr::mul([Expr::integer(-4), x.clone(), y.clone()]),
        Expr::mul([Expr::integer(7), Expr::pow(y, 2).expect("square")]),
        z,
    ]))
    .expect("right integer polynomial");
    let variables = union_variables(&left.variables, &right.variables);
    let indices = variable_indices(&variables);
    let left_terms = remap_terms(&left, &indices);
    let right_terms = remap_terms(&right, &indices);
    let expected = multiply_term_maps_naive(&left_terms, &right_terms).expect("naive product");
    let fast =
        multiply_packed_integer_maps_fast(&left_terms, &right_terms).expect("fast path applies");
    assert_eq!(fast, expected);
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
fn packed_multiplication_handles_rational_scaling_and_fallback_bounds() {
    let left = Polynomial {
        variables: vec![Symbol::new("x")],
        terms: BTreeMap::from([
            (
                Monomial(vec![0].into_boxed_slice()),
                BigRational::from_integer(BigInt::from(1u8) << 50),
            ),
            (
                Monomial(vec![1].into_boxed_slice()),
                BigRational::from_integer(-(BigInt::from(1u8) << 48u32)),
            ),
        ]),
    };
    let right = Polynomial {
        variables: vec![Symbol::new("y")],
        terms: BTreeMap::from([
            (
                Monomial(vec![0].into_boxed_slice()),
                BigRational::from_integer(BigInt::from(1u8) << 38),
            ),
            (
                Monomial(vec![1].into_boxed_slice()),
                BigRational::from_integer(BigInt::from(1u8) << 36),
            ),
        ]),
    };
    let variables = union_variables(&left.variables, &right.variables);
    let indices = variable_indices(&variables);
    let left_terms = remap_terms(&left, &indices);
    let right_terms = remap_terms(&right, &indices);
    let fast =
        multiply_packed_integer_maps_fast(&left_terms, &right_terms).expect("i128 bound is safe");
    assert_eq!(
        fast,
        multiply_term_maps_naive(&left_terms, &right_terms).unwrap()
    );

    let rational = Polynomial::from_expr(&Expr::add([
        Expr::mul([Expr::rational(1, 2).expect("half"), Expr::symbol("x")]),
        Expr::mul([Expr::rational(1, 3).expect("third"), Expr::symbol("y")]),
        Expr::rational(1, 4).expect("quarter"),
    ]))
    .expect("rational polynomial");
    let integer = Polynomial::from_expr(&Expr::symbol("x")).expect("integer polynomial");
    let indices = variable_indices(&rational.variables);
    let rational_terms = remap_terms(&rational, &indices);
    let integer_terms = remap_terms(&integer, &indices);
    let fast = multiply_packed_integer_maps_fast(&rational_terms, &integer_terms)
        .expect("bounded rational denominators");
    assert_eq!(
        fast,
        multiply_term_maps_naive(&rational_terms, &integer_terms).expect("naive product")
    );
    assert_eq!(
        rational
            .mul(&integer)
            .expect("public rational product")
            .terms,
        fast
    );

    let wide_denominator = BigInt::one() << (MAX_PACKED_DENOMINATOR_BITS + 1) as usize;
    let wide_rational = Polynomial {
        variables: vec![Symbol::new("x")],
        terms: BTreeMap::from([(
            Monomial(vec![0].into_boxed_slice()),
            BigRational::new(BigInt::one(), wide_denominator),
        )]),
    };
    let indices = variable_indices(&wide_rational.variables);
    let wide_terms = remap_terms(&wide_rational, &indices);
    let integer_terms = remap_terms(&integer, &indices);
    assert!(multiply_packed_integer_maps_fast(&wide_terms, &integer_terms).is_none());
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

    let guarded_zero_power = Expr::pow(x.clone(), 0).expect("guarded zero power");
    assert_eq!(
        Polynomial::from_expr(&guarded_zero_power),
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
fn polynomial_default_display_and_conversions_work() {
    assert_eq!(Polynomial::default(), Polynomial::zero());
    let expr = Expr::add([Expr::symbol("x"), Expr::integer(2)]);
    let poly = Polynomial::try_from(&expr).expect("polynomial expression");
    assert_eq!(Expr::from(&poly), expr);
    assert_eq!(Expr::from(poly.clone()), expr);
    assert_eq!(poly.to_string(), expr.to_string());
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
