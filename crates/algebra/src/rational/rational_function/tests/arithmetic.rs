use super::support::*;
use super::*;

#[test]
fn normalizes_units_zero_and_polynomial_round_trips() {
    let x = Expr::symbol("x");
    let polynomial_expr = Expr::add([
        Expr::pow(x.clone(), 2).expect("positive power"),
        Expr::integer(2),
    ]);
    let source_polynomial = polynomial(&polynomial_expr);
    let value = RationalFunction::from_polynomial(source_polynomial.clone());
    assert_eq!(
        value.to_polynomial().expect("polynomial denominator"),
        source_polynomial
    );
    assert_eq!(
        RationalFunction::from_expr_algebraic(&value.to_expr().expect("strict expression"))
            .expect("algebraic round trip"),
        value
    );

    let x_poly = polynomial(&x);
    let negative_x = x_poly
        .mul(&polynomial(&Expr::integer(-1)))
        .expect("scalar product");
    let ratio = RationalFunction::new(
        x_poly
            .mul(&polynomial(&Expr::integer(2)))
            .expect("scalar product"),
        negative_x
            .mul(&polynomial(&Expr::integer(4)))
            .expect("scalar product"),
    )
    .expect("nonzero denominator");
    assert_eq!(
        ratio.as_rational(),
        Some(BigRational::new((-1).into(), 2.into()))
    );
    assert_eq!(
        RationalFunction::new(Polynomial::zero(), Polynomial::one()).expect("zero function"),
        RationalFunction::zero()
    );
    assert_eq!(
        RationalFunction::new(Polynomial::one(), Polynomial::zero()),
        Err(RationalFunctionError::ZeroDenominator)
    );
    assert_eq!(value.to_polynomial(), Ok(source_polynomial));
    let non_polynomial = RationalFunction::new(
        Polynomial::one(),
        polynomial(&difference(x, Expr::integer(1))),
    )
    .expect("nonzero denominator");
    assert_eq!(
        non_polynomial.to_polynomial(),
        Err(RationalFunctionError::NotPolynomial)
    );
}

#[test]
fn cancels_multivariate_common_factors_and_is_idempotent() {
    let x = Expr::symbol("x");
    let y = Expr::symbol("y");
    let z = Expr::symbol("z");
    let common = Expr::add([x.clone(), y.clone()]);
    let numerator = Expr::mul([common.clone(), Expr::add([x.clone(), z.clone()])]);
    let denominator = Expr::mul([common, Expr::add([y.clone(), z.clone()])]);
    let function = RationalFunction::new(polynomial(&numerator), polynomial(&denominator))
        .expect("nonzero polynomial denominator");
    let expected = RationalFunction::new(
        polynomial(&Expr::add([x, z.clone()])),
        polynomial(&Expr::add([y, z])),
    )
    .expect("nonzero polynomial denominator");
    assert_eq!(function, expected);
    assert_eq!(
        RationalFunction::new(function.numerator().clone(), function.denominator().clone(),)
            .expect("already normalized"),
        function
    );
}

#[test]
fn negative_wide_lex_lead_scales_both_streams_and_trims_axes() {
    use num_bigint::BigInt;

    let [x, y] = ["x", "y"].map(Expr::symbol);
    let scale = BigInt::one() << 90u32;
    let y7 = Expr::pow(y.clone(), 7).unwrap();
    let num = difference(Expr::mul([Expr::integer(6), y.clone()]), Expr::integer(1));
    let den = difference(
        Expr::mul([Expr::integer(3), y7.clone()]),
        Expr::mul([Expr::integer(scale.clone()), x.clone()]),
    );
    let value = RationalFunction::new(polynomial(&num), polynomial(&den)).unwrap();
    let rational = |k| Expr::rational(k, scale.clone()).unwrap();
    let monic_num = polynomial(&Expr::add([Expr::mul([rational(-6), y]), rational(1)]));
    let monic_den = polynomial(&Expr::add([x, Expr::mul([rational(-3), y7])]));
    assert_eq!(value.numerator(), &monic_num);
    assert_eq!(value.denominator(), &monic_den);
    let quotient = Expr::mul([num, Expr::pow(den, -1).unwrap()]);
    assert_eq!(
        RationalFunction::cancel_expr_algebraic(&quotient),
        value.to_expr()
    );
    assert_eq!(
        value.mul(&value.reciprocal().unwrap()).unwrap(),
        RationalFunction::one()
    );
}

#[test]
fn exact_quotient_restores_rational_content_and_rejects_remainders() {
    let [x, y] = ["x", "y"].map(Expr::symbol);
    let divisor = polynomial(&Expr::mul([
        Expr::rational(-3, 7).unwrap(),
        Expr::add([x, Expr::integer(2)]),
    ]));
    let quotient = polynomial(&Expr::add([
        Expr::mul([Expr::rational(1, 4).unwrap(), y]),
        Expr::rational(5, 6).unwrap(),
    ]));
    let dividend = divisor.mul(&quotient).unwrap();
    assert_eq!(exact_quotient(&dividend, &divisor), Ok(quotient));
    assert!(matches!(
        exact_quotient(&Polynomial::one(), &divisor),
        Err(RationalFunctionError::GcdInvariant(_))
    ));
    assert_eq!(
        exact_quotient(&dividend, &Polynomial::zero()),
        Err(RationalFunctionError::ZeroDenominator)
    );
}

#[test]
fn compact_arithmetic_and_hashing_do_not_materialize_sparse_views() {
    use std::hash::{DefaultHasher, Hash, Hasher};

    let hash = |value: &RationalFunction| {
        let mut state = DefaultHasher::new();
        value.hash(&mut state);
        state.finish()
    };
    let x = RationalFunction::variable(Symbol::new("x"));
    let one = RationalFunction::one();
    let base = x.add(&one).unwrap();
    let denominator = x.sub(&one).unwrap();
    for exponent in [32, 128, 512] {
        let power = base.pow(exponent).unwrap();
        let quotient = power.div(&denominator).unwrap();
        let shifted = quotient.add(&one).unwrap();
        let recovered = shifted.sub(&one).unwrap();
        let product = recovered.mul(&denominator).unwrap();
        assert_eq!(product, power);
        assert_eq!(recovered, quotient);
        assert_eq!(
            quotient.neg().add(&recovered).unwrap(),
            RationalFunction::zero()
        );
        assert!(quotient.as_rational().is_none());
        assert_eq!(quotient.to_expr().unwrap(), recovered.to_expr().unwrap());
        let expected_hash = hash(&quotient);
        let compact_bytes = quotient.estimated_size_bytes();
        for value in [
            &base,
            &denominator,
            &power,
            &quotient,
            &shifted,
            &recovered,
            &product,
        ] {
            assert!(value.0.sparse.get().is_none());
        }
        let alias = quotient.clone();
        assert_eq!(quotient.numerator().term_count(), exponent as usize + 1);
        assert!(std::ptr::eq(alias.denominator(), quotient.denominator()));
        assert!(quotient.estimated_size_bytes() > compact_bytes);
        assert_eq!(hash(&quotient), expected_hash);
        assert_eq!(hash(&recovered), expected_hash);
        assert_eq!(quotient, recovered);
        assert!(recovered.0.sparse.get().is_none());
    }
}
