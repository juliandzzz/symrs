use super::*;

fn boundary(point: i64, value: i64) -> DirichletBoundary {
    DirichletBoundary {
        point: BigRational::from_integer(point.into()),
        value: BigRational::from_integer(value.into()),
    }
}

#[test]
fn left_layer_matches_its_inner_data_and_opposite_outer_data() -> Result<()> {
    let x = Symbol::new("x");
    let eps = Symbol::new("eps");
    let zero = Expr::integer(0);
    let one = Expr::integer(1);
    let matching = match_linear_boundary_layer(
        &x,
        &eps,
        &one,
        &one,
        &zero,
        &[boundary(0, 0), boundary(1, 1)],
    )?;
    assert_eq!(matching.side, BoundaryLayerSide::Left);
    assert_eq!(matching.decay_rate, one);
    assert_eq!(matching.overlap, exp(one.clone()));
    assert_eq!(at(&matching.outer, &x, &one)?, one);
    assert!((derivative(&matching.outer, &x)? + &matching.outer).is_zero());
    assert!(at(&matching.inner, &x, &zero)?.is_zero());
    assert!(at(&matching.composite, &x, &zero)?.is_zero());
    Ok(())
}

#[test]
fn right_layer_uses_certified_variable_drift_and_forced_outer() -> Result<()> {
    let x = Symbol::new("x");
    let eps = Symbol::new("eps");
    let a = -1 - Expr::from(&x);
    let data = [boundary(0, 1), boundary(1, 3)];
    let matching = match_linear_boundary_layer(&x, &eps, &a, &Expr::integer(0), &a, &data)?;
    assert_eq!(matching.side, BoundaryLayerSide::Right);
    assert_eq!(matching.decay_rate, Expr::integer(2));
    assert_eq!(
        matching.overlap.as_rational(),
        Expr::integer(2).as_rational()
    );
    assert_eq!(
        at(&matching.composite, &x, &Expr::integer(1))?.as_rational(),
        Some(&data[1].value)
    );
    Ok(())
}

#[test]
fn geometry_checks_interior_zeros_and_gaussian_overlap() -> Result<()> {
    let x = Symbol::new("x");
    let eps = Symbol::new("eps");
    let data = [boundary(-1, 0), boundary(1, 2)];
    let bounds = [&data[0].point, &data[1].point];
    let zero = Expr::integer(0);
    let point = BigRational::zero();
    let a = 8 * Expr::from(&x);
    let positive = analyze_simple_turning_point(&x, &a, &zero, &zero, bounds, &point)?;
    assert_eq!(positive.direction, TurningPointDirection::TowardPoint);
    assert_eq!(positive.overlap, TurningPointOverlap::ArbitraryConstants);
    let composite = match_pure_drift_turning_layer(&x, &eps, &a, &data, &point)?;
    let inv_width = Expr::pow_rational(
        positive_parameter(&Expr::from(&eps))?,
        BigRational::new((-1).into(), 2.into()),
    )?;
    assert_eq!(composite, 1 + erf(2 * Expr::from(&x) * inv_width));
    let negative = analyze_simple_turning_point(&x, &-&a, &zero, &zero, bounds, &point)?;
    assert_eq!(negative.direction, TurningPointDirection::AwayFromPoint);
    assert_eq!(negative.overlap, TurningPointOverlap::EqualConstants);
    let two_zeros = a.pow_i64(2)? - rational(1, 4);
    assert!(matches!(
        match_linear_boundary_layer(&x, &eps, &two_zeros, &zero, &zero, &data),
        Err(AsymptoticsError::Unsupported(_))
    ));
    Ok(())
}

#[test]
fn semilinear_quadratic_reduction_proves_absence_of_poles() -> Result<()> {
    let x = Symbol::new("x");
    let y = Symbol::new("y");
    let eps = Symbol::new("eps");
    let data = [boundary(0, 0), boundary(1, 1)];
    let a = Expr::integer(2);
    let dependent = Expr::from(&y);
    let quadratic = dependent.pow_i64(2)?;
    let regular = match_semilinear_boundary_layer(&x, &y, &eps, &a, &quadratic, &data)?;
    assert_eq!(regular.overlap.as_rational(), a.as_rational());
    let residual = &a * derivative(&regular.outer, &x)? + regular.outer.pow_i64(2)?;
    assert!(normalize(&residual).is_zero());
    assert!(matches!(
        match_semilinear_boundary_layer(&x, &y, &eps, &a, &(&a * &quadratic), &data),
        Err(AsymptoticsError::Degenerate(_))
    ));
    assert!(matches!(
        match_semilinear_boundary_layer(&x, &y, &eps, &a, &dependent.pow_i64(3)?, &data),
        Err(AsymptoticsError::Unsupported(_))
    ));
    Ok(())
}
