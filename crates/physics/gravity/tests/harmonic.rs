use std::error::Error;

use symrs::{Polynomial, RationalFunction};
use symrs_core::{int, rat, sym};
use symrs_gravity::pn_eft::{
    dynamics::circular_binding_energy_2pn,
    harmonic::{adm_position_shift, binding_energy_2pn},
};

#[test]
fn circular_harmonic_energy_reproduces_invariant_frequency_energy() -> Result<(), Box<dyn Error>> {
    let (nu, u) = (sym("nu"), sym("u"));
    // Blanchet–Iyer Eq. (6.3): Ω²r³/(GM)=1+au+bu² in harmonic coordinates.
    let a = &nu - 3;
    let b = 6 + rat(41, 4)? * &nu + &nu * &nu;
    let v_sq = &u * (1 + &a * &u + &b * &u * &u);
    let x = &u * (1 + rat(1, 3)? * &a * &u + (rat(1, 3)? * &b - rat(1, 9)? * &a * &a) * &u * &u);
    let harmonic = binding_energy_2pn(&nu, &u, &v_sq, &int(0))?.through_2pn();
    let invariant = circular_binding_energy_2pn(&nu, &x)?.through_2pn();
    let residual = Polynomial::from_expr(&(harmonic - invariant))?;
    let index = residual
        .variables()
        .iter()
        .position(|v| v.name() == "u")
        .ok_or("expected 3PN remainder")?;
    assert!(residual.terms().all(|(powers, _)| powers[index] >= 4));
    Ok(())
}

#[test]
fn harmonic_to_adm_shift_retains_the_velocity_dependent_direction() -> Result<(), Box<dyn Error>> {
    let (nu, u) = (sym("nu"), sym("u"));
    let n = [int(1), int(0), int(0)];
    let v = [int(2), int(3), int(0)];
    let dx = adm_position_shift(&nu, &u, &n, &v)?;
    assert_eq!(dx[1], rat(27, 2)? * &nu);
    assert!(dx[2].is_zero());
    // For a leading circular solution v² = u and n·v=0; here v=2 e_y.
    let circ = adm_position_shift(&nu, &int(4), &n, &[int(0), int(2), int(0)])?;
    let expected = 4 * (-rat(1, 4)? - rat(29, 8)? * &nu); // Eq. (6.19)
    assert!(RationalFunction::from_expr_algebraic(&(&circ[0] - expected))?.is_zero());
    Ok(())
}
