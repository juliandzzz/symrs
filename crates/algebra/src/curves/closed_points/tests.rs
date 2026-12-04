use num_rational::BigRational;
use num_traits::{One, Zero};

use super::*;

#[test]
fn separates_nonprimitive_coordinates_in_input_order() {
    let variables = [Symbol::new("z"), Symbol::new("a")];
    let two = BigRational::from_integer(2.into());
    let three = BigRational::from_integer(3.into());
    let generators = [
        (&UniPolynomial::monomial(2, BigRational::one()) - UniPolynomial::constant(two.clone()))
            .to_polynomial(&variables[0]),
        (&UniPolynomial::monomial(2, BigRational::one()) - UniPolynomial::constant(three.clone()))
            .to_polynomial(&variables[1]),
    ];
    let limits = ClosedPointLimits::default();
    assert_eq!(
        closed_points(
            &generators,
            &variables,
            limits.with_max_separator_attempts(1)
        ),
        Err(CurveError::LimitExceeded("closed point separator attempts"))
    );
    let points = closed_points(&generators, &variables, limits).unwrap();
    assert_eq!(points.len(), 1);
    let point = &points[0];
    assert_eq!(point.degree(), 4);
    let [x, y] = point.coordinates();
    let residue = |p: UniPolynomial| p.div_rem(point.modulus()).unwrap().1;
    assert_eq!(residue(x * x), UniPolynomial::constant(two));
    assert_eq!(residue(y * y), UniPolynomial::constant(three));
    assert_eq!(x + y, UniPolynomial::monomial(1, BigRational::one()));
}

#[test]
fn radicalizes_and_factors_a_scheme_with_multiple_residue_degrees() {
    let variables = [Symbol::new("x"), Symbol::new("y")];
    let t = UniPolynomial::monomial(1, BigRational::one());
    let x = t.to_polynomial(&variables[0]);
    let y = t.to_polynomial(&variables[1]);
    let generators = [
        x.mul(&x).unwrap().mul(&(&x - Polynomial::one())).unwrap(),
        y.mul(&y).unwrap() - &x - &x,
    ];
    let points = closed_points(&generators, &variables, ClosedPointLimits::default()).unwrap();
    assert_eq!(
        points.iter().map(ClosedPoint::degree).collect::<Vec<_>>(),
        [1, 2]
    );
    assert!(points[0].coordinates().iter().all(UniPolynomial::is_zero));
    let [x, y] = points[1].coordinates();
    assert_eq!(x, &UniPolynomial::one());
    assert_eq!(
        (y * y)
            .div_rem(points[1].modulus())
            .unwrap()
            .1
            .coefficient(0),
        BigRational::from_integer(2.into())
    );
}

#[test]
fn distinguishes_empty_positive_dimensional_and_bounded_schemes() {
    let variables = [Symbol::new("x"), Symbol::new("y")];
    let limits = ClosedPointLimits::default();
    let x = UniPolynomial::monomial(1, BigRational::one()).to_polynomial(&variables[0]);
    assert!(
        closed_points(&[Polynomial::one()], &variables, limits)
            .unwrap()
            .is_empty()
    );
    assert_eq!(
        closed_points(&[x], &variables, limits),
        Err(CurveError::InvalidInput(
            "closed point scheme has positive dimension"
        ))
    );
    let polynomial = UniPolynomial::from_coefficients([BigRational::zero(), BigRational::one()]);
    let generators = variables
        .each_ref()
        .map(|variable| polynomial.to_polynomial(variable));
    assert_eq!(
        closed_points(&generators, &variables, limits.with_max_input_degree(0)),
        Err(CurveError::LimitExceeded("closed point input degree"))
    );
}
