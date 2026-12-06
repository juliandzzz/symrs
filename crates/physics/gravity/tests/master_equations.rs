use std::error::Error;

use symrs::{RationalFunction, differentiate};
use symrs_core::{Expr, Symbol, int, rat, sym};
use symrs_gravity::bhpt::{
    schwarzschild::{DarbouxPair, regge_wheeler, zerilli},
    teukolsky::KerrMode,
};

#[test]
fn darboux_factorizations_hold_as_multivariate_identities() -> Result<(), Box<dyn Error>> {
    let pair = DarbouxPair::new(Symbol::new("r"), &sym("M"), &sym("l"))?;
    assert!(DarbouxPair::new(Symbol::new("r"), &sym("r"), &int(2)).is_err());
    assert!(pair.certify()?);
    Ok(())
}

#[test]
fn schwarzschild_photon_sphere_values_and_invalid_spin() -> Result<(), Box<dyn Error>> {
    let (r, m, l) = (int(3), int(1), int(2));
    assert_eq!(regge_wheeler(&r, &m, &l, 0)?, rat(20, 81)?);
    assert_eq!(regge_wheeler(&r, &m, &l, 1)?, rat(2, 9)?);
    assert_eq!(regge_wheeler(&r, &m, &l, 2)?, rat(4, 27)?);
    assert_eq!(zerilli(&r, &m, &l)?, rat(110, 729)?);
    assert!(regge_wheeler(&r, &m, &l, 3).is_err());
    assert!(zerilli(&int(0), &m, &l).is_err());
    Ok(())
}

#[test]
fn teukolsky_static_scalar_reduces_to_two_legendre_operators() -> Result<(), Box<dyn Error>> {
    let mode = KerrMode::new(0, 0, int(1), int(0), int(0), int(6))?;
    let x = Symbol::new("x");
    let u = sym("x");
    let solution = rat(1, 2)? * (3 * &u * &u - 1);
    let first = differentiate(&solution, &x)?;
    let second = differentiate(&first, &x)?;
    for ode in [mode.angular(&u)?, mode.radial(&(&u + 1))?] {
        let residual = ode.residual(&solution, &first, &second);
        assert!(RationalFunction::from_expr_algebraic(&residual)?.is_zero());
    }
    Ok(())
}

#[test]
fn rotating_spin_weighted_coefficients_use_angular_not_radial_eigenvalue()
-> Result<(), Box<dyn Error>> {
    let mode = KerrMode::new(-2, 2, int(1), rat(1, 2)?, int(1), int(4))?;
    assert_eq!(mode.radial_separation_constant(), rat(9, 4)?);
    let eq = mode.angular(&rat(1, 2)?)?;
    assert_eq!(eq.value, rat(83, 48)?);
    let radial = mode.radial(&int(2))?;
    assert_eq!((radial.second, radial.first), (rat(1, 4)?, int(-2)));
    assert!(KerrMode::new(3, 0, int(1), int(0), int(0), Expr::integer(1)).is_err());
    Ok(())
}

#[test]
fn darboux_maps_invert_on_shell_but_not_at_the_algebraically_special_frequency()
-> Result<(), Box<dyn Error>> {
    let pair = DarbouxPair::new(Symbol::new("r"), &int(1), &int(2))?;
    let (u, du, w2) = (sym("u"), sym("du"), sym("w2"));
    let polar = pair.axial_to_polar(&u, &du);
    let dwstar =
        (1 - (2 * sym("r").pow_i64(-1)?)) * differentiate(&pair.superpotential, &Symbol::new("r"))?;
    let dpolar = (&pair.regge_wheeler - &w2) * &u + dwstar * &u + &pair.superpotential * &du;
    assert!(
        RationalFunction::from_expr_algebraic(&(pair.polar_to_axial(&polar, &dpolar, &w2)? - &u))?
            .is_zero()
    );
    assert!(pair.polar_to_axial(&polar, &dpolar, &pair.beta).is_err());
    Ok(())
}
