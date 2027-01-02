use std::error::Error;
use std::num::NonZeroUsize;

use symrs::Symbol;
use symrs::math::expr_minimal_polynomial;
use symrs::prelude::*;
use symrs::tensor_ir::{DimExpr, TensorBindings, TensorExpr};
use symrs::units::{BaseDimension, Dimension, DimensionEnv, buckingham_pi, restore_natural_units};

fn main() -> Result<(), Box<dyn Error>> {
    // 1. Buckingham Pi theorem & natural-unit restoration (zero overhead on Expr).
    let length = Dimension::base(BaseDimension::Length);
    let mass = Dimension::base(BaseDimension::Mass);
    let time = Dimension::base(BaseDimension::Time);
    let temp = Dimension::base(BaseDimension::Temperature);
    let velocity = length.checked_sub(time)?;
    let density = mass.checked_sub(length.checked_scale(3)?)?;
    let viscosity = mass.checked_sub(length)?.checked_sub(time)?;
    let groups = buckingham_pi(&[
        (sym("rho"), density),
        (sym("v"), velocity),
        (sym("L"), length),
        (sym("mu"), viscosity),
    ])?;
    println!("Reynolds group: {}", groups[0].expression);

    let mut unit_env = DimensionEnv::new();
    unit_env.insert("M", mass);
    let natural_hawking = int(1).div(&(int(8) * pi() * sym("M")))?;
    let hawking_si = restore_natural_units(
        &natural_hawking,
        temp,
        &unit_env,
        &["hbar", "c", "G", "k_B"],
    )?;
    println!("Hawking temperature (SI): {hawking_si}");

    // 2. Symbolic-dimension Einstein tensor AD: grad_P logdet(P) = P^{-T}.
    let n = DimExpr::named("n");
    let p = TensorExpr::variable("P", vec![n.clone(), n]);
    let grad_logdet = p.logdet()?.gradient(&p)?;
    let expected = p.inverse()?.transpose()?;
    let mut bindings = TensorBindings::default();
    bindings.set_size("n", NonZeroUsize::new(2).expect("nonzero"));
    bindings.bind(&p, vec![int(5), int(11), int(11), int(25)])?;
    assert_eq!(bindings.matrix(&grad_logdet)?, bindings.matrix(&expected)?);
    println!("Verified symbolic grad_P logdet(P) == P^(-T) at n=2.");

    // 3. Parametric minimal polynomial of sqrt(a) + sqrt(b).
    let expr = sqrt(sym("a")) + sqrt(sym("b"));
    let minpoly = expr_minimal_polynomial(&expr, &Symbol::new("x"))?;
    println!("Minimal polynomial of sqrt(a) + sqrt(b): {minpoly}");
    Ok(())
}
