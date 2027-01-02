//! Algebraic constants, exact actions, and ideals over the extended field.

use super::*;
use crate::{CancellationToken, Cancelled, ExactConstant, Expr, with_cancellation};

fn radical(n: i64, degree: i64) -> Expr {
    Expr::pow_rational(Expr::integer(n), BigRational::new(1.into(), degree.into())).unwrap()
}

fn embed(ring: &OreAlgebra, expression: &Expr) -> OrePolynomial {
    ring.scalar(expression).unwrap()
}

#[test]
fn algebraic_scalars_reduce_to_rationals_and_respect_dependent_extensions() {
    let ring = algebra(["x"], OreAction::Differential, TermOrder::Top);
    let root = embed(&ring, &radical(3, 2));
    let i = embed(&ring, &Expr::exact_constant(ExactConstant::ImaginaryUnit));
    let cube_root = embed(&ring, &radical(5, 3));
    assert_eq!(mul(&ring, &root, &root), scalar(&ring, rf(3)));
    assert_eq!(mul(&ring, &i, &i), scalar(&ring, rf(-1)));
    assert_eq!(
        mul(&ring, &mul(&ring, &cube_root, &cube_root), &cube_root),
        scalar(&ring, rf(5))
    );
    let product = mul(&ring, &root.add(&i).unwrap(), &root.sub(&i).unwrap());
    assert_eq!(product, scalar(&ring, rf(4)));
    let dependent = embed(&ring, &radical(12, 2));
    assert!(
        dependent
            .sub(&root.scale(rf(2)).unwrap())
            .unwrap()
            .is_zero()
    );
    let fourth = embed(&ring, &radical(4, 4));
    assert!(fourth.sub(&embed(&ring, &radical(2, 2))).unwrap().is_zero());
    let nested = Expr::pow_rational(
        Expr::add([Expr::integer(2), radical(3, 2)]),
        BigRational::new(1.into(), 2.into()),
    )
    .unwrap();
    let nested = embed(&ring, &nested);
    let square = mul(&ring, &nested, &nested);
    assert!(
        square
            .sub(&root)
            .unwrap()
            .sub(&scalar(&ring, rf(2)))
            .unwrap()
            .is_zero()
    );
}

#[test]
fn algebraic_quotient_rule_commutation_and_exact_annihilator() {
    let ring = algebra(["x"], OreAction::Differential, TermOrder::Top);
    let limits = OreLimits::default();
    let d = ring.generator(0).unwrap();
    let root = embed(&ring, &radical(3, 2));
    let denominator = Expr::add([Expr::symbol("x"), radical(3, 2)]);
    let x_plus = embed(&ring, &denominator);
    let reciprocal = Expr::pow(denominator, -1).unwrap();
    let inverse = embed(&ring, &reciprocal);
    let one = scalar(&ring, rf(1));
    assert_eq!(mul(&ring, &inverse, &x_plus), one);
    assert_eq!(mul(&ring, &d, &root), mul(&ring, &root, &d));
    assert_eq!(
        mul(&ring, &d, &x_plus)
            .sub(&mul(&ring, &x_plus, &d))
            .unwrap(),
        one
    );
    let operator = mul(&ring, &x_plus, &d).add(&one).unwrap();
    assert_eq!(
        ring.apply(&operator, &reciprocal, limits).unwrap(),
        Expr::integer(0)
    );
    let ideal = LeftGroebnerBasis::compute(&ring, &[operator], limits).unwrap();
    let monic = d.add(&inverse).unwrap();
    assert!(ideal.normal_form(&monic, limits).unwrap().is_zero());
    assert_eq!(ideal.rank(limits).unwrap(), Some(1));
    let d_minus_root = d.sub(&root).unwrap();
    let ideal = LeftGroebnerBasis::compute(&ring, &[d_minus_root], limits).unwrap();
    let second = mul(&ring, &d, &d).sub(&scalar(&ring, rf(3))).unwrap();
    assert!(ideal.normal_form(&second, limits).unwrap().is_zero());
}

#[test]
fn bound_root_variable_never_collides_with_a_shift_coordinate() {
    let ring = algebra(["t", "I"], OreAction::Shift, TermOrder::Top);
    let t = Expr::symbol("t");
    let poly = Expr::add([
        Expr::pow(t.clone(), 3).unwrap(),
        t.clone(),
        Expr::integer(-1),
    ]);
    let alpha = Expr::apply("Root", [poly, Expr::integer(0)]);
    let a = embed(&ring, &alpha);
    let cube = mul(&ring, &mul(&ring, &a, &a), &a);
    assert_eq!(cube.add(&a).unwrap(), scalar(&ring, rf(1)));
    let shift = ring.generator(0).unwrap();
    let input = Expr::add([t, alpha]);
    let shifted = ring.apply(&shift, &input, OreLimits::default()).unwrap();
    assert_eq!(shifted, Expr::add([input, Expr::integer(1)]));
    let i = Expr::exact_constant(ExactConstant::ImaginaryUnit);
    let difference = ring
        .generator(1)
        .unwrap()
        .sub(&scalar(&ring, rf(1)))
        .unwrap();
    assert_eq!(
        ring.apply(&difference, &i, OreLimits::default()).unwrap(),
        Expr::integer(0)
    );
    assert_eq!(
        ring.apply(&difference, &Expr::symbol("I"), OreLimits::default())
            .unwrap(),
        Expr::integer(1)
    );
    assert_eq!(
        ring.scalar(OreCoefficient::from_expr(&Expr::symbol("u")).unwrap()),
        Err(Error::InvalidRing)
    );
    assert!(OreCoefficient::from_expr(&Expr::apply("sqrt", [Expr::symbol("t")])).is_err());
}

#[test]
fn algebraic_telescoping_uses_extension_valued_unknowns() {
    let ring = algebra(["x", "y"], OreAction::Differential, TermOrder::Top);
    let limits = OreLimits::default();
    let dx = ring.generator(0).unwrap();
    let dy = ring.generator(1).unwrap();
    let relation = dx.sub(&embed(&ring, &radical(3, 2))).unwrap();
    let ideal = LeftGroebnerBasis::compute(&ring, &[relation.clone(), dy], limits).unwrap();
    let search = TelescopingLimits::default()
        .with_order(1)
        .with_numerator_degree(0);
    let certificate = creative_telescoping(&ideal, &[Elimination::new(1)], search)
        .unwrap()
        .unwrap();
    assert_associate(&ring, certificate.operator(), &relation);
    assert!(certificate.verify(&ideal, limits).unwrap());
}

#[test]
fn high_order_rational_input_stays_in_the_base_field_without_fixed_term_limits() {
    let ring = algebra(["x"], OreAction::Differential, TermOrder::Top);
    let limits = OreLimits::default();
    let operator = ring.polynomial([(vec![5000], Expr::symbol("x"))]).unwrap();
    let (_, coefficient) = ring.leading_term(&operator).unwrap().unwrap();
    assert_eq!(
        coefficient.as_rational_function(),
        Some(&coordinate(&ring, 0))
    );
    let basis = LeftGroebnerBasis::compute(&ring, &[operator], limits).unwrap();
    assert_eq!(basis.rank(limits).unwrap(), Some(5000));
    assert_eq!(
        basis.rank(limits.with_terms(100)),
        Err(Error::ResourceLimit("term count"))
    );
}

#[test]
fn algebraic_input_and_ore_work_honor_cancellation() {
    let ring = algebra(["x"], OreAction::Differential, TermOrder::Top);
    let d = ring.generator(0).unwrap();
    let input = radical(3, 2);
    let token = CancellationToken::new();
    token.cancel();
    with_cancellation(&token, || {
        assert_eq!(
            ring.scalar(&input),
            Err(Error::Cancelled(Cancelled::requested()))
        );
        assert_eq!(
            ring.multiply(&d, &d, OreLimits::default()),
            Err(Error::Cancelled(Cancelled::requested()))
        );
    });
}
