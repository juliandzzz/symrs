use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Zero};

use crate::math::gosper::shift_rational_function;

use super::evaluation::rational_power;

use super::*;
use crate::{Expr, RationalFunction};

fn symbol() -> (Symbol, RationalFunction) {
    let variable = Symbol::new("k");
    (variable.clone(), RationalFunction::variable(variable))
}

fn polynomial(expression: Expr) -> Polynomial {
    Polynomial::from_expr(&expression).expect("polynomial expression")
}

fn ratio(value: i64) -> BigRational {
    BigRational::from_integer(BigInt::from(value))
}

fn sum(
    rational: &RationalFunction,
    variable: &Symbol,
    q: &BigRational,
    lower: i64,
    upper: i64,
) -> Result<FiniteSumResult, FiniteSumError> {
    finite_rational_geometric_sum(
        rational,
        variable,
        q,
        &BigInt::from(lower),
        &BigInt::from(upper),
    )
}

#[test]
fn polynomial_geometric_sums_have_independent_difference_certificates() {
    let (k, x) = symbol();
    let p = polynomial(Expr::add([
        Expr::mul([
            Expr::integer(2),
            Expr::pow(Expr::symbol("k"), 2).expect("square"),
        ]),
        Expr::mul([Expr::integer(-3), x.to_expr().expect("x expression")]),
        Expr::integer(1),
    ]));
    let result = finite_polynomial_geometric_sum(
        &p,
        &k,
        &BigRational::new(BigInt::from(3), BigInt::from(2)),
        &BigInt::from(-2),
        &BigInt::from(5),
    )
    .expect("finite polynomial-geometric sum");
    let direct = (-2_i64..=5).fold(BigRational::zero(), |sum, value| {
        let k = BigInt::from(value);
        let polynomial_value = BigRational::from_integer(2 * &k * &k - 3 * &k + 1);
        sum + polynomial_value
            * rational_power(
                &BigRational::new(BigInt::from(3), BigInt::from(2)),
                &k,
                &FiniteSumLimits::default(),
            )
            .expect("small exact power")
    });
    assert_eq!(result.value(), &direct);
    assert_eq!(result.method(), FiniteSumMethod::PolynomialGeometric);
    assert!(
        result
            .certificate()
            .expect("telescoping certificate")
            .verify()
    );
}

#[test]
fn rational_telescoping_and_nonsummable_terms_are_both_usable() {
    let (k, x) = symbol();
    let denominator = x
        .mul(&x.add(&RationalFunction::one()).expect("k+1"))
        .expect("product");
    let telescoping = RationalFunction::one()
        .div(&denominator)
        .expect("rational term");
    let result =
        sum(&telescoping, &k, &BigRational::one(), 1, 8).expect("telescoping rational sum");
    assert_eq!(
        result.value(),
        &BigRational::new(BigInt::from(8), BigInt::from(9))
    );
    assert_eq!(result.method(), FiniteSumMethod::Gosper);
    assert!(
        result
            .certificate()
            .expect("Gosper finite certificate")
            .verify()
    );

    let nonsummable = RationalFunction::one().div(&x).expect("1/k");
    let result =
        sum(&nonsummable, &k, &BigRational::one(), 1, 5).expect("finite exact enumeration");
    assert_eq!(
        result.value(),
        &BigRational::new(BigInt::from(137), BigInt::from(60))
    );
    assert_eq!(result.method(), FiniteSumMethod::DirectEnumeration);
    assert!(result.certificate().is_none());
}

#[test]
fn faulhaber_sums_cover_negative_reversed_bounds_and_zero_terms() {
    let (k, x) = symbol();
    let square = polynomial(Expr::pow(Expr::symbol("k"), 2).expect("square"));
    let forward = finite_polynomial_geometric_sum(
        &square,
        &k,
        &BigRational::one(),
        &BigInt::from(-4),
        &BigInt::from(-1),
    )
    .expect("negative interval");
    assert_eq!(
        forward.value(),
        &BigRational::from_integer(BigInt::from(30))
    );
    assert_eq!(forward.method(), FiniteSumMethod::PowerSumPolynomial);
    assert!(
        forward
            .certificate()
            .expect("power-sum certificate")
            .verify()
    );

    let reversed = finite_polynomial_geometric_sum(
        &square,
        &k,
        &BigRational::one(),
        &BigInt::from(4),
        &BigInt::from(1),
    )
    .expect("Karr reversed interval");
    assert_eq!(
        reversed.value(),
        &BigRational::from_integer(BigInt::from(-13))
    );
    assert!(
        reversed
            .certificate()
            .expect("reversed certificate")
            .verify()
    );

    let zero_at_endpoint =
        sum(&x, &k, &BigRational::one(), -2, 2).expect("polynomial with endpoint zero");
    assert_eq!(zero_at_endpoint.value(), &BigRational::zero());
    assert!(
        zero_at_endpoint
            .certificate()
            .expect("zero endpoint cert")
            .verify()
    );
}

#[test]
fn poles_and_shift_quotient_singularities_are_checked_pointwise() {
    let (k, x) = symbol();
    let pole = RationalFunction::one()
        .div(
            &x.sub(&RationalFunction::from_rational(ratio(2)))
                .expect("k-2"),
        )
        .expect("1/(k-2)");
    assert!(matches!(
        sum(&pole, &k, &BigRational::one(), 0, 4),
        Err(FiniteSumError::PoleAt { index }) if index == BigInt::from(2)
    ));

    let zero_term = x.clone();
    let result = sum(&zero_term, &k, &BigRational::one(), -1, 1)
        .expect("ratio has a pole at zero, but polynomial difference is regular");
    assert!(
        result
            .certificate()
            .expect("polynomial certificate")
            .verify()
    );
}

#[test]
fn inconclusive_domain_validation_falls_back_and_resource_limits_are_typed() {
    let (k, x) = symbol();
    let half = RationalFunction::from_rational(BigRational::new(BigInt::one(), BigInt::from(2)));
    let denominator = x
        .pow(2)
        .expect("k square")
        .sub(&half.pow(2).expect("one quarter"))
        .expect("k squared minus quarter");
    let g = RationalFunction::one()
        .div(&denominator)
        .expect("noninteger poles");
    let g_shift = shift_rational_function(&g, &k, 1).expect("shifted g");
    let term = g_shift.sub(&g).expect("exact rational difference");
    let limits = FiniteSumLimits {
        max_domain_scan: 0,
        max_direct_terms: 2_000,
        ..FiniteSumLimits::default()
    };
    let result = finite_rational_geometric_sum_with_limits(
        &term,
        &k,
        &BigRational::one(),
        &BigInt::from(0),
        &BigInt::from(1_000),
        &limits,
    )
    .expect("pointwise exact fallback");
    assert_eq!(result.method(), FiniteSumMethod::DirectEnumeration);
    assert_eq!(
        result.value(),
        &(BigRational::from_integer(BigInt::from(4))
            + BigRational::new(BigInt::from(4), BigInt::from(4_008_003)))
    );

    let harmonic = RationalFunction::one().div(&x).expect("1/k");
    let limits = FiniteSumLimits {
        max_direct_terms: 2,
        ..FiniteSumLimits::default()
    };
    assert!(matches!(
        finite_rational_geometric_sum_with_limits(
            &harmonic,
            &k,
            &BigRational::one(),
            &BigInt::from(1),
            &BigInt::from(5),
            &limits,
        ),
        Err(FiniteSumError::ResourceLimit(
            FiniteSumResource::DirectTerms { .. }
        ))
    ));

    let square = polynomial(Expr::pow(Expr::symbol("k"), 2).expect("square"));
    let huge_bound = BigInt::one() << 20_000_u32;
    assert!(matches!(
        finite_polynomial_geometric_sum(
            &square,
            &k,
            &BigRational::one(),
            &BigInt::zero(),
            &huge_bound,
        ),
        Err(FiniteSumError::ResourceLimit(
            FiniteSumResource::CoefficientBits { .. }
        ))
    ));
}

#[test]
fn multivariate_input_and_zero_geometric_ratio_are_rejected() {
    let (k, x) = symbol();
    let y = RationalFunction::variable(Symbol::new("y"));
    let multivariate = x.add(&y).expect("x+y");
    assert!(matches!(
        sum(&multivariate, &k, &BigRational::one(), 1, 2),
        Err(FiniteSumError::OtherVariable(_))
    ));
    assert!(matches!(
        sum(&x, &k, &BigRational::zero(), 1, 2),
        Err(FiniteSumError::ZeroGeometricRatio)
    ));
}
