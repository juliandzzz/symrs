use super::*;

#[test]
fn non_diagonal_coupling_has_repulsive_and_attractive_directions() -> Result<(), StabilityError> {
    let g = Expr::symbol("g");
    let h = Expr::symbol("h");
    let beta = [
        Expr::add([g.clone(), Expr::mul([Expr::integer(2), h.clone()])]),
        Expr::add([h, Expr::mul([Expr::integer(2), g])]),
    ];
    let flow = RgFlow::new(vec![Symbol::new("g"), Symbol::new("h")], &beta)?;
    let fixed =
        FixedPointStability::analyze(&flow, &[RationalFunction::zero(), RationalFunction::zero()])?;
    let w = Symbol::new("omega");
    let eigen = fixed.eigenvalues(&w)?;
    assert!(eigen.contains(&(Expr::integer(-1), 1)) && eigen.contains(&(Expr::integer(3), 1)));
    assert!(matches!(
        FixedPointStability::analyze(&flow, &[RationalFunction::one(), RationalFunction::zero()]),
        Err(StabilityError::NotFixed { .. })
    ));
    Ok(())
}

#[test]
fn stability_roots_over_the_parameter_field() -> Result<(), StabilityError> {
    let g = Expr::symbol("g");
    let a = Symbol::new("a");
    let beta = [
        Expr::add([
            Expr::integer(-1),
            Expr::mul([Expr::symbol(a.name()), g.clone()]),
        ]),
        Expr::mul([g, Expr::symbol("h")]),
    ];
    let flow = RgFlow::new(vec![Symbol::new("g"), Symbol::new("h")], &beta)?;
    let scale = RationalFunction::variable(a.clone());
    let inv = RationalFunction::one().div(&scale)?;
    let fixed = FixedPointStability::analyze(&flow, &[inv.clone(), RationalFunction::zero()])?;
    let w = Symbol::new("omega");
    let z = RationalFunction::variable(w.clone());
    assert_eq!(
        fixed.characteristic_polynomial(&w)?,
        z.sub(&scale)?.mul(&z.sub(&inv)?)?
    );
    assert!(matches!(
        fixed.characteristic_polynomial(&a),
        Err(StabilityError::SpectralConflict)
    ));
    Ok(())
}
