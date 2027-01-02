//! Cross the function registry, Weyl action and reduction boundaries.

use super::*;
use crate::Expr;
use crate::math::DifferentialOreOperator;
use crate::math::special::{FunctionRegistry, OreOperator};

fn airy() -> DifferentialOreOperator {
    let call = Expr::apply("AiryAi", [Expr::symbol("u")]);
    let Some(OreOperator::Differential(op)) =
        FunctionRegistry::builtins().annihilator(&call).unwrap()
    else {
        panic!("missing Airy equation")
    };
    op
}

#[test]
fn airy_laplace_transform_has_first_order_telescoper() -> Result<()> {
    let ring = algebra(["t", "x"], OreAction::Differential, TermOrder::Top);
    let [t, x] = [0, 1].map(|i| coordinate(&ring, i));
    let limits = OreLimits::default();
    let gradient = [(x_of(&ring, 0), x.clone()), (x_of(&ring, 1), t.clone())];
    let ideal = LeftGroebnerBasis::differential_pullback(&airy(), &x, &gradient, limits)?;
    assert_eq!(ideal.rank(limits)?, Some(2));
    let certificate = creative_telescoping(
        &ideal,
        &[Elimination::new(1)],
        TelescopingLimits::default().with_order(1),
    )?
    .unwrap();
    // (D_t - t²) e^(tx) Ai(x) = D_x [e^(tx)(Ai'(x) - t Ai(x))].
    assert_eq!(
        certificate.operator(),
        &ring.generator(0)?.sub(&ring.scalar(t.pow(2)?)?)?
    );
    assert!(certificate.verify(&ideal, limits)?);
    Ok(())
}

#[test]
fn nonlinear_argument_retains_chain_rule_and_rejects_nonclosed_twist() -> Result<()> {
    let ring = algebra(["x", "t"], OreAction::Differential, TermOrder::Top);
    let x = coordinate(&ring, 0);
    let limits = OreLimits::default();
    let mut gradient = [(x_of(&ring, 0), rf(0)), (x_of(&ring, 1), rf(0))];
    let ideal = LeftGroebnerBasis::differential_pullback(&airy(), &x.pow(2)?, &gradient, limits)?;
    let expected = ring.polynomial([
        (vec![2, 0], rf(1)),
        (vec![1, 0], x.reciprocal()?.neg()),
        (vec![0, 0], rf(-4).mul(&x.pow(4)?)?),
    ])?;
    assert!(ideal.normal_form(&expected, limits)?.is_zero());
    gradient[1].1 = x.clone();
    assert_eq!(
        LeftGroebnerBasis::differential_pullback(&airy(), &x, &gradient, limits),
        Err(Error::InvalidRing)
    );
    Ok(())
}
