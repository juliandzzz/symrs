use super::support::*;
use super::*;
use crate::structured_coprime::certifies_coprime_linear_powers;

#[test]
fn shared_polynomial_diamonds_lower_once_per_value_node() {
    let [x, y] = ["x", "y"].map(Expr::symbol);
    let seed = Expr::add([x.clone(), Expr::mul([Expr::integer(2), y.clone()])]);
    let mut diamond = seed.clone();
    for depth in 1..=32 {
        diamond = Expr::add([
            Expr::mul([x.clone(), diamond.clone()]),
            Expr::mul([y.clone(), diamond]),
        ]);
        if !matches!(depth, 12 | 24 | 32) {
            continue;
        }
        assert!(diamond.node_count() <= 6 + 3 * depth);
        let expected = polynomial(&Expr::mul([
            seed.clone(),
            Expr::pow(Expr::add([x.clone(), y.clone()]), depth).unwrap(),
        ]));
        assert_eq!(expected.term_count(), depth + 2);
        assert_eq!(Polynomial::from_expr(&diamond).unwrap(), expected);
        assert_eq!(
            RationalFunction::from_expr_algebraic(&diamond)
                .unwrap()
                .to_polynomial()
                .unwrap(),
            expected
        );
    }
}

#[test]
fn algebraic_cancellation_and_strict_domain_guards_are_separate() {
    let x = Expr::symbol("x");
    let denominator = difference(x.clone(), Expr::integer(1));
    let numerator = difference(Expr::pow(x.clone(), 2).expect("square"), Expr::integer(1));
    let quotient = Expr::mul([
        numerator,
        Expr::pow(denominator.clone(), -1).expect("guarded inverse"),
    ]);
    let algebraic =
        RationalFunction::from_expr_algebraic(&quotient).expect("rational expression fragment");
    assert_eq!(
        algebraic,
        RationalFunction::from_polynomial(polynomial(&Expr::add([x.clone(), Expr::integer(1),])))
    );
    let strict = RationalFunction::simplify_expr_preserving_domain(&quotient)
        .expect("domain-preserving rational simplification");
    assert_eq!(strict.as_rational(), None);
    assert_eq!(
        strict.domain_conditions(),
        &[crate::DomainCondition::NonZero(denominator)]
    );
    assert_eq!(
        strict,
        Expr::add([x.clone(), Expr::integer(1)]).with_domain_condition(
            crate::DomainCondition::NonZero(difference(x.clone(), Expr::integer(1)))
        )
    );

    let inverse = Expr::pow(x.clone(), -1).expect("guarded inverse");
    let x_over_x = Expr::mul([x.clone(), inverse.clone()]);
    let algebraic_x_over_x =
        RationalFunction::from_expr_algebraic(&x_over_x).expect("field element");
    assert!(algebraic_x_over_x.is_one());
    assert_eq!(
        RationalFunction::simplify_expr_preserving_domain(&x_over_x)
            .expect("guard preservation")
            .domain_conditions(),
        &[crate::DomainCondition::NonZero(x.clone())]
    );

    let zero_over_x = Expr::mul([Expr::integer(0), inverse]);
    assert!(
        RationalFunction::from_expr_algebraic(&zero_over_x)
            .expect("zero field element")
            .is_zero()
    );
    let strict_zero = RationalFunction::simplify_expr_preserving_domain(&zero_over_x)
        .expect("strict zero simplification");
    assert_eq!(strict_zero.as_rational(), Some(&BigRational::zero()));
    assert_eq!(
        strict_zero.domain_conditions(),
        &[crate::DomainCondition::NonZero(x)]
    );

    let unsupported = Expr::apply("sin", [Expr::symbol("x")]);
    assert!(matches!(
        RationalFunction::simplify_expr_preserving_domain(&unsupported),
        Err(RationalFunctionError::UnsupportedExpression(_))
    ));
}

#[test]
fn multivariate_difference_cancellation_retains_x_neq_y() {
    let x = Expr::symbol("x");
    let y = Expr::symbol("y");
    let denominator = difference(x.clone(), y.clone());
    let numerator = difference(
        Expr::pow(x.clone(), 2).expect("square"),
        Expr::pow(y.clone(), 2).expect("square"),
    );
    let quotient = Expr::mul([
        numerator,
        Expr::pow(denominator.clone(), -1).expect("guarded inverse"),
    ]);
    let strict = RationalFunction::simplify_expr_preserving_domain(&quotient)
        .expect("supported rational expression");
    assert_eq!(
        strict,
        Expr::add([x.clone(), y.clone()])
            .with_domain_condition(crate::DomainCondition::NonZero(denominator))
    );
    let algebraic =
        RationalFunction::from_expr_algebraic(&quotient).expect("algebraic interpretation");
    assert_eq!(
        algebraic.to_expr().expect("strict expression"),
        Expr::add([x, y])
    );
}

#[test]
fn combines_structurally_coprime_linear_power_denominators_exactly() {
    let variables = ["a", "b", "c", "d", "f", "g"].map(Expr::symbol);
    let left_form = Expr::add(variables.clone());
    let mut right_terms = variables;
    right_terms[0] *= 2;
    let right_form = Expr::add(right_terms);
    let left_denominator = Expr::add([
        Expr::pow(left_form, 5).expect("fifth power"),
        Expr::integer(3),
    ]);
    let right_denominator = Expr::add([
        Expr::pow(right_form, 5).expect("fifth power"),
        Expr::integer(4),
    ]);
    let left = RationalFunction::new(Polynomial::one(), polynomial(&left_denominator))
        .expect("left denominator is nonzero");
    let right = RationalFunction::new(Polynomial::one(), polynomial(&right_denominator))
        .expect("right denominator is nonzero");
    assert!(certifies_coprime_linear_powers(
        left.denominator(),
        right.denominator()
    ));

    let common_denominator = left
        .denominator()
        .mul(right.denominator())
        .expect("bounded denominator product");
    let left_product = left
        .numerator()
        .mul(right.denominator())
        .expect("left cross-product");
    let right_product = right
        .numerator()
        .mul(left.denominator())
        .expect("right cross-product");
    let expected_sum_numerator = left_product.add(&right_product);
    let expected_difference_numerator =
        subtract_polynomials(&left_product, &right_product).expect("aligned numerator difference");
    let sum = left.add(&right).expect("exact sum");
    let difference = left.sub(&right).expect("exact difference");
    assert_eq!(sum.numerator(), &expected_sum_numerator);
    assert_eq!(sum.denominator(), &common_denominator);
    assert_eq!(difference.numerator(), &expected_difference_numerator);
    assert_eq!(difference.denominator(), &common_denominator);
}

#[test]
fn rational_function_default_neg_and_from_traits_work() {
    assert_eq!(RationalFunction::default(), RationalFunction::zero());
    let p = Polynomial::from_expr(&Expr::symbol("x")).unwrap();
    let rf = RationalFunction::from(p.clone());
    assert_eq!(rf.numerator(), &p);
    assert_eq!(-&rf, rf.neg());
    let c = RationalFunction::from(BigRational::new(3.into(), 2.into()));
    assert_eq!(c.as_rational(), Some(BigRational::new(3.into(), 2.into())));
}

fn six_variable_difference(degree: u32) -> (Expr, [Expr; 4]) {
    let [a, b, c, d] = [1, 2, 3, 4].map(|weight| {
        let mut vars = ["a", "b", "c", "d", "f", "g"].map(Expr::symbol);
        vars[0] *= weight;
        Expr::add([
            Expr::pow(Expr::add(vars), degree).unwrap(),
            Expr::integer(weight + 2),
        ])
    });
    let source = difference(
        Expr::mul([a.clone(), Expr::pow(b.clone(), -1).unwrap()]),
        Expr::mul([c.clone(), Expr::pow(d.clone(), -1).unwrap()]),
    );
    (source, [a, b, c, d])
}

#[test]
fn six_variable_cancellation_matches_exact_cross_products_and_source_guards() {
    use crate::{CompactPoly, SmallInt};
    use num_bigint::BigInt;

    for degree in [8u32, 10] {
        let (source, parts) = six_variable_difference(degree);
        let value = RationalFunction::from_expr_algebraic(&source).unwrap();
        let [a, b, c, d] = parts.map(|e| CompactPoly::from_polynomial(&polynomial(&e)).0);
        let expected_num = a.mul(&d).unwrap().sub(&c.mul(&b).unwrap());
        let expected_den = b.mul(&d).unwrap();
        // The lex lead of b*d is (2*4)^degree; every coefficient must agree
        // after undoing this common scale, not just some evaluation points.
        let scale = BigInt::from(8).pow(degree);
        for (part, expected) in [
            (value.numerator(), expected_num),
            (value.denominator(), expected_den),
        ] {
            let (cleared, denom) = CompactPoly::from_polynomial(part);
            let factor = &scale / &denom;
            assert_eq!(&factor * denom, scale);
            assert!(cleared.scale(&SmallInt::from(factor)) == expected);
        }
        let expected = value
            .to_expr()
            .unwrap()
            .with_conditions(source.domain_conditions().iter().cloned());
        assert!(RationalFunction::simplify_expr_preserving_domain(&source).unwrap() == expected);
    }
}

#[test]
fn huge_but_short_degree_fourteen() {
    let (source, _) = six_variable_difference(14);
    let start = std::time::Instant::now();
    let value = RationalFunction::from_expr_algebraic(&source).unwrap();
    eprintln!("degree 14 from_expr_algebraic: {:?}", start.elapsed());
    assert_eq!(value.numerator().term_count(), 178_480);
    assert_eq!(value.denominator().term_count(), 248_965);
}

#[test]
fn shared_denominator_factor_cancels_only_after_adding() {
    let [x, y] = ["x", "y"].map(Expr::symbol);
    let shared = Expr::add([x.clone(), y.clone()]);
    let inverse_product = |v| Expr::pow(Expr::mul([v, shared.clone()]), -1).unwrap();
    let source = Expr::add([inverse_product(x.clone()), inverse_product(y.clone())]);
    let reduced = Expr::pow(Expr::mul([x, y]), -1).unwrap();
    assert_eq!(
        RationalFunction::cancel_expr_algebraic(&source).unwrap(),
        reduced
    );
    assert_eq!(
        RationalFunction::simplify_expr_preserving_domain(&source).unwrap(),
        reduced.with_conditions(source.domain_conditions().iter().cloned())
    );
}

#[test]
fn unsupported_shared_dags_have_bounded_diagnostics() {
    let mut expression = Expr::symbol("x");
    for depth in 1..=30 {
        expression = Expr::add([
            Expr::apply("sin", [expression.clone()]),
            Expr::apply("cos", [expression]),
        ]);
        if !matches!(depth, 10 | 20 | 30) {
            continue;
        }
        assert_eq!(expression.node_count(), 1 + 3 * depth);
        let Err(RationalFunctionError::UnsupportedExpression(preview)) =
            RationalFunction::from_expr_algebraic(&expression)
        else {
            panic!("expected a bounded unsupported-function error")
        };
        assert!(preview.len() <= 256);
        assert!(preview.ends_with("..."));
    }
}

#[test]
fn compact_lowering_preserves_conversion_errors() {
    let x = Expr::symbol("x");
    let unsupported = Expr::pow_rational(x.clone(), BigRational::new(1.into(), 2.into())).unwrap();
    let too_large = Expr::pow(x.clone(), u64::from(u32::MAX) + 1).unwrap();
    let square = Expr::pow(Expr::add([x.clone(), Expr::integer(1)]), 2).unwrap();
    let expanded = Expr::add([
        Expr::pow(x.clone(), 2).unwrap(),
        Expr::mul([Expr::integer(2), x]),
        Expr::integer(1),
    ]);
    let pole = Expr::pow(difference(square, expanded), -1).unwrap();
    for (input, error) in [
        (
            &unsupported,
            RationalFunctionError::UnsupportedExpression(unsupported.to_string()),
        ),
        (&too_large, RationalFunctionError::ExponentOverflow),
        (&pole, RationalFunctionError::ZeroDenominator),
    ] {
        assert_eq!(
            RationalFunction::from_expr_algebraic(input),
            Err(error.clone())
        );
        assert_eq!(RationalFunction::cancel_expr_algebraic(input), Err(error));
    }
}
