use super::*;
use optics::OpticalTransition;
use symrs::{ExprError, cos, expand, rat, sin, sym, trigsimp};

#[test]
fn shift_and_injection_do_not_see_band_rephasings() -> Result<(), ExprError> {
    let t =
        OpticalTransition::from_local_data([2.into(), 1.into()], [3.into(), (-4).into()], 5.into());
    let other =
        OpticalTransition::from_local_data([(-1).into(), 2.into()], [0.into(), 0.into()], 5.into());
    let v = sym("velocity");
    assert_eq!(t.shift_weight(), 36.into());
    assert_eq!(t.shift_vector()?, rat(36, 5)?);
    assert_eq!(t.injection_kernel(&other, &v), [0.into(), 5 * &v]);
    assert_eq!(t.mixed_shift(&other)?, 1.into());
    assert_eq!(t.mixed_shift(&t)?, t.shift_weight());
    // A nonconstant U(1) gauge: local phase (3+4i)/5, arbitrary derivative q.
    let q = sym("q");
    let rotated = |a: Expr, b: Expr| -> Result<[Expr; 2], ExprError> {
        Ok([
            (3 * &a - 4 * &b).div(&5.into())?,
            (4 * a + 3 * b).div(&5.into())?,
        ])
    };
    let gauged = OpticalTransition::from_local_data(
        rotated(2.into(), 1.into())?,
        rotated(3 - &q, 2 * &q - 4)?,
        5 + &q,
    );
    let gauged_other = OpticalTransition::from_local_data(
        rotated((-1).into(), 2.into())?,
        rotated(-2 * &q, -&q)?,
        5 + &q,
    );
    assert_eq!(expand(&gauged.shift_vector()?)?, t.shift_vector()?);
    assert_eq!(
        gauged.injection_kernel(&gauged_other, &v),
        t.injection_kernel(&other, &v)
    );
    assert_eq!(
        expand(&gauged.mixed_shift(&gauged_other)?)?,
        t.mixed_shift(&other)?
    );
    Ok(())
}

#[test]
fn transition_from_real_eigenstates_has_no_shift() -> Result<(), optics::OpticalError> {
    let k = sym("k");
    let axis = Symbol::new("k");
    let g = [[cos(&k), 0.into()], [sin(&k), 0.into()]];
    let e = [[-sin(&k), 0.into()], [cos(&k), 0.into()]];
    let pair = OpticalTransition::from_eigenstates(&e, &g, &axis, &axis)?;
    assert!(trigsimp(&pair.shift_weight()).is_zero());
    let dark =
        OpticalTransition::from_local_data([0.into(), 0.into()], [1.into(), 0.into()], 2.into());
    assert!(dark.shift_vector().is_err());
    assert!(dark.shift_weight().is_zero());
    Ok(())
}

#[test]
fn hall_and_dipole_signs_follow_the_same_connection_convention()
-> Result<(), Box<dyn std::error::Error>> {
    assert_eq!(tknn_conductivity(-2, &3.into(), &4.into())?, rat(-9, 2)?);
    assert_eq!(
        kubo_curvature(&[1.into(), 0.into()], &[0.into(), 1.into()], &2.into())?,
        rat(-1, 2)?
    );
    assert!(kubo_curvature(&[1.into(), 0.into()], &[0.into(), 1.into()], &0.into()).is_err());
    let k = sym("k");
    let f = sym("f");
    assert_eq!(
        berry_dipole_density(&(&k * &k), &f, &Symbol::new("k"))?,
        2 * k * f
    );
    Ok(())
}
