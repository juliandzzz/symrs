mod algebraic;
mod pullback;
mod reduction;

use num_rational::BigRational;

use crate::{RationalFunction, Symbol};

use super::*;

#[test]
fn mixed_ore_actions_and_rational_quotient_rule() {
    let [x, n, z, t, q] = ["x", "n", "z", "t", "q"].map(Symbol::new);
    let [xr, nr, zr, tr, qr] = [&x, &n, &z, &t, &q].map(|s| RationalFunction::variable(s.clone()));
    let ring = OreAlgebra::new(
        vec![x.clone(), n.clone(), z.clone(), t.clone(), q],
        vec![
            OreAction::Differential(x.clone()),
            OreAction::Shift(n.clone()),
            OreAction::Euler(z),
            OreAction::QShift {
                variable: t,
                ratio: qr.clone(),
            },
        ],
        TermOrder::Top,
    )
    .unwrap();
    let [d, s, e, qshift] = [0, 1, 2, 3].map(|i| ring.generator(i).unwrap());
    let one = RationalFunction::one();
    let zero = RationalFunction::zero();
    for (op, x, sigma, delta) in [
        (&d, xr.clone(), xr.clone(), one.clone()),
        (&s, nr.clone(), nr.add(&one).unwrap(), zero.clone()),
        (&e, zr.clone(), zr.clone(), zr),
        (&qshift, tr.clone(), tr.mul(&qr).unwrap(), zero),
        (
            &d,
            xr.reciprocal().unwrap(),
            xr.reciprocal().unwrap(),
            xr.pow(2).unwrap().reciprocal().unwrap().neg(),
        ),
    ] {
        assert_eq!(
            mul(&ring, op, &scalar(&ring, x)),
            op.scale(sigma).unwrap().add(&scalar(&ring, delta)).unwrap()
        );
    }
    let x = scalar(&ring, xr);
    let v = scalar(&ring, nr);
    let coefficients = x.add(&v).unwrap();
    assert_eq!(
        mul(&ring, &mul(&ring, &d, &s), &coefficients),
        mul(&ring, &d, &mul(&ring, &s, &coefficients))
    );
    let noncommuting = OreAlgebra::new(
        vec![n],
        vec![
            OreAction::Euler(x_of(&ring, 1)),
            OreAction::Shift(x_of(&ring, 1)),
        ],
        TermOrder::Top,
    );
    assert_eq!(noncommuting, Err(Error::NoncommutingActions(0, 1)));
}

#[test]
fn left_division_accounts_for_shifted_leading_coefficient() {
    let ring = algebra(["n"], OreAction::Shift, TermOrder::Pot);
    let n = coordinate(&ring, 0);
    let s = ring.generator(0).unwrap();
    let divisor = s.scale(&n).unwrap().add(&scalar(&ring, rf(1))).unwrap();
    let quotient = s.scale(rf(2)).unwrap();
    let remainder = scalar(&ring, n);
    let dividend = mul(&ring, &quotient, &divisor).add(&remainder).unwrap();
    let result = LeftDivision::compute(&ring, &dividend, &[divisor], OreLimits::default()).unwrap();
    assert_eq!(result.quotients(), &[quotient]);
    assert_eq!(result.remainder(), &remainder);
}

#[test]
fn ore_buchberger_completes_cross_derivative_and_counts_standard_monomials() {
    let limits = OreLimits::default();
    let ring = algebra(
        ["x", "y"],
        OreAction::Differential,
        TermOrder::Elimination(vec![1]),
    );
    let x = ring.generator(0).unwrap();
    let y = ring.generator(1).unwrap();
    let xy = mul(&ring, &x, &y);
    let infinite = LeftGroebnerBasis::compute(&ring, std::slice::from_ref(&xy), limits).unwrap();
    assert_eq!(infinite.dimension(limits).unwrap(), Some(1));
    assert_eq!(infinite.rank(limits).unwrap(), None);
    let elimination_ring = algebra(["x", "y"], OreAction::Differential, TermOrder::Pot);
    let x_lex = elimination_ring.generator(0).unwrap();
    let y_lex = elimination_ring.generator(1).unwrap();
    let relation = mul(&elimination_ring, &x_lex, &x_lex).sub(&y_lex).unwrap();
    let cross = mul(&elimination_ring, &x_lex, &y_lex);
    let finite = LeftGroebnerBasis::compute(&elimination_ring, &[relation, cross], limits).unwrap();
    assert!(
        finite
            .normal_form(&mul(&elimination_ring, &y_lex, &y_lex), limits)
            .unwrap()
            .is_zero()
    );
    assert_eq!(finite.dimension(limits).unwrap(), Some(0));
    assert_eq!(finite.rank(limits).unwrap(), Some(3));
    let inconsistency = x.sub(&scalar(&ring, coordinate(&ring, 1))).unwrap();
    let unit = LeftGroebnerBasis::compute(&ring, &[inconsistency, y], limits).unwrap();
    assert_eq!(unit.rank(limits).unwrap(), Some(0));
    assert_eq!(unit.dimension(limits).unwrap(), None);
    assert!(
        unit.normal_form(&scalar(&ring, rf(1)), limits)
            .unwrap()
            .is_zero()
    );
}

#[test]
fn admissible_orders_prioritize_position_total_degree_or_elimination() {
    let limits = OreLimits::default();
    for (order, expected) in [
        (TermOrder::Pot, [1, 0]),
        (TermOrder::Top, [0, 2]),
        (TermOrder::Elimination(vec![1]), [0, 2]),
    ] {
        let ring = algebra(["x", "y"], OreAction::Differential, order);
        let p = ring
            .polynomial([(vec![1, 0], rf(1)), (vec![0, 2], rf(1))])
            .unwrap();
        assert_eq!(ring.leading_term(&p).unwrap().unwrap().0, expected);
        let result = LeftGroebnerBasis::compute(&ring, &[p], limits.with_work(0));
        assert_eq!(result, Err(Error::ResourceLimit("work")));
    }
}

#[test]
fn creative_telescoping_binomial_squared() {
    // f(n,k) = binomial(n,k)^2; support boundary handling is separate.
    let limits = OreLimits::default();
    let ring = algebra(["n", "k"], OreAction::Shift, TermOrder::Top);
    let [n, k] = [0, 1].map(|i| coordinate(&ring, i));
    let h = n.sub(&k).unwrap();
    let a = n.add(&rf(1)).unwrap();
    let denominator = h.add(&rf(1)).unwrap().pow(2).unwrap();
    let shift_n = a.pow(2).unwrap().div(&denominator).unwrap();
    let shift_k = h.div(&k.add(&rf(1)).unwrap()).unwrap().pow(2).unwrap();
    let ideal = LeftGroebnerBasis::compute(
        &ring,
        &[
            annihilator(&ring, 0, shift_n),
            annihilator(&ring, 1, shift_k),
        ],
        limits,
    )
    .unwrap();
    assert_eq!(ideal.rank(limits).unwrap(), Some(1));
    let elimination = Elimination::new(1).with_denominator(denominator.to_polynomial().unwrap());
    let certificate = creative_telescoping(
        &ideal,
        &[elimination],
        TelescopingLimits::default().with_order(1),
    )
    .unwrap()
    .unwrap();
    let expected = ring
        .generator(0)
        .unwrap()
        .scale(&a)
        .unwrap()
        .sub(&scalar(&ring, n.mul(&rf(4)).unwrap().add(&rf(2)).unwrap()))
        .unwrap();
    assert_associate(&ring, certificate.operator(), &expected);
    assert!(certificate.verify(&ideal, limits).unwrap());
    let automatic = creative_telescoping(
        &ideal,
        &[Elimination::new(1)],
        TelescopingLimits::default()
            .with_order(1)
            .with_matrix_entries(0),
    )
    .unwrap()
    .unwrap();
    assert_associate(&ring, automatic.operator(), &expected);
    assert!(automatic.verify(&ideal, limits).unwrap());
}

#[test]
fn creative_telescoping_bessel_contour_integrand() {
    // exp(x*(t - 1/t)/2)/t integrates around the origin to 2*pi*i*J_0(x).
    let limits = OreLimits::default();
    let ring = algebra(["x", "t"], OreAction::Differential, TermOrder::Pot);
    let [x, t] = [0, 1].map(|i| coordinate(&ring, i));
    let inv_t = t.reciprocal().unwrap();
    let a = t.sub(&inv_t).unwrap().div(&rf(2)).unwrap();
    let b = inv_t
        .pow(2)
        .unwrap()
        .add(&rf(1))
        .unwrap()
        .mul(&x)
        .unwrap()
        .div(&rf(2))
        .unwrap()
        .sub(&inv_t)
        .unwrap();
    let ideal = LeftGroebnerBasis::compute(
        &ring,
        &[annihilator(&ring, 0, a), annihilator(&ring, 1, b)],
        limits,
    )
    .unwrap();
    let certificate = creative_telescoping(
        &ideal,
        &[Elimination::new(1)],
        TelescopingLimits::default().with_numerator_degree(2),
    )
    .unwrap()
    .unwrap();
    let expected = ring
        .polynomial([
            (vec![2, 0], x.pow(2).unwrap()),
            (vec![1, 0], x.clone()),
            (vec![0, 0], x.pow(2).unwrap()),
        ])
        .unwrap();
    assert_associate(&ring, certificate.operator(), &expected);
    assert!(certificate.verify(&ideal, limits).unwrap());
    let reduced = creative_telescoping(
        &ideal,
        &[Elimination::new(1)],
        TelescopingLimits::default().with_matrix_entries(4),
    )
    .unwrap()
    .unwrap();
    assert_associate(&ring, reduced.operator(), &expected);
    assert!(reduced.verify(&ideal, limits).unwrap());
}

#[test]
fn simultaneous_certificates_for_two_integration_variables() {
    // exp(-(y-x)^2 -(z-x)^2) has two linearly independent certificate columns.
    let limits = OreLimits::default();
    let ring = algebra(["x", "y", "z"], OreAction::Differential, TermOrder::Top);
    let [x, y, z] = [0, 1, 2].map(|i| coordinate(&ring, i));
    let b = x.sub(&y).unwrap().mul(&rf(2)).unwrap();
    let c = x.sub(&z).unwrap().mul(&rf(2)).unwrap();
    let ideal = LeftGroebnerBasis::compute(
        &ring,
        &[
            annihilator(&ring, 0, b.add(&c).unwrap().neg()),
            annihilator(&ring, 1, b),
            annihilator(&ring, 2, c),
        ],
        limits,
    )
    .unwrap();
    let parts = [Elimination::new(1), Elimination::new(2)];
    let search = TelescopingLimits::default().with_numerator_degree(0);
    assert!(
        creative_telescoping(&ideal, &parts, search.with_order(0))
            .unwrap()
            .is_none()
    );
    let certificate = creative_telescoping(&ideal, &parts, search.with_order(1))
        .unwrap()
        .unwrap();
    assert_associate(&ring, certificate.operator(), &ring.generator(0).unwrap());
    assert_eq!(certificate.delta_parts().len(), 2);
    assert!(certificate.delta_parts().iter().all(|(_, q)| !q.is_zero()));
    assert!(certificate.verify(&ideal, limits).unwrap());
    let wrong = LeftGroebnerBasis::compute(
        &ring,
        &[
            annihilator(&ring, 0, rf(1)),
            ring.generator(1).unwrap(),
            ring.generator(2).unwrap(),
        ],
        limits,
    )
    .unwrap();
    assert!(!certificate.verify(&wrong, limits).unwrap());
}

fn assert_associate(ring: &OreAlgebra, actual: &OrePolynomial, expected: &OrePolynomial) {
    let (_, a) = ring.leading_term(actual).unwrap().unwrap();
    let (_, b) = ring.leading_term(expected).unwrap().unwrap();
    assert_eq!(actual, &expected.scale(a.div(b).unwrap()).unwrap());
}

fn algebra<const N: usize>(
    names: [&str; N],
    action: impl Fn(Symbol) -> OreAction,
    order: TermOrder,
) -> OreAlgebra {
    let variables = names.map(Symbol::new).to_vec();
    let actions = variables.iter().cloned().map(action).collect();
    OreAlgebra::new(variables, actions, order).unwrap()
}

fn x_of(ring: &OreAlgebra, i: usize) -> Symbol {
    ring.variables()[i].clone()
}

fn coordinate(ring: &OreAlgebra, i: usize) -> RationalFunction {
    RationalFunction::variable(x_of(ring, i))
}

fn annihilator(ring: &OreAlgebra, i: usize, ratio: RationalFunction) -> OrePolynomial {
    ring.generator(i)
        .unwrap()
        .sub(&scalar(ring, ratio))
        .unwrap()
}

fn mul(ring: &OreAlgebra, left: &OrePolynomial, right: &OrePolynomial) -> OrePolynomial {
    ring.multiply(left, right, OreLimits::default()).unwrap()
}

fn scalar(ring: &OreAlgebra, value: RationalFunction) -> OrePolynomial {
    ring.scalar(value).unwrap()
}

fn rf(value: i64) -> RationalFunction {
    RationalFunction::from_rational(BigRational::from_integer(value.into()))
}
