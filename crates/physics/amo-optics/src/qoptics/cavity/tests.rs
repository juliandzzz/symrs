use symrs_core::{expand, int, rat};

use crate::qoptics::states::SingleModeState;

use super::*;

#[test]
fn kerr_wigner_keeps_quantum_term_and_truncation_removes_it() -> Result<(), CavityError> {
    let plane = PhasePlane::new("x", "p")?;
    let [x, p] = plane.coordinates();
    let cavity = DrivenCavity::new(int(0), int(4), rat(1, 2)?, [int(0), int(0)])?;
    let exact = cavity.kerr_wigner(&plane, &int(2))?;
    let approximate = cavity.kerr_fokker_planck(&plane, &int(2))?;
    assert_eq!(exact.order(), 3);
    assert_eq!(approximate.order(), 2);
    let terms = exact.terms().collect::<std::collections::BTreeMap<_, _>>();
    assert_eq!(
        terms.get(&[0, 3]).copied(),
        Some(&Expr::mul([rat(-1, 4)?, x.clone()]))
    );
    assert_eq!(
        terms.get(&[3, 0]).copied(),
        Some(&Expr::mul([rat(1, 4)?, p.clone()]))
    );
    assert_eq!(terms.get(&[2, 0]).copied(), Some(&int(2)));
    assert_eq!(terms.get(&[0, 0]).copied(), Some(&int(4)));
    let w = Expr::pow(p, 3)?;
    let expected = Expr::mul([rat(-3, 2)?, x]);
    assert_eq!(
        expand(&Expr::add([
            exact.apply(&w)?,
            scale(approximate.apply(&w)?, -1, 1)?
        ]))?,
        expected
    );
    Ok(())
}

#[test]
fn loss_only_leaves_vacuum_wigner_stationary() -> Result<(), CavityError> {
    let plane = PhasePlane::new("x", "p")?;
    let [x, p] = plane.coordinates();
    let cavity = DrivenCavity::new(int(0), int(1), int(0), [int(0), int(0)])?;
    let vacuum = SingleModeState::fock(0).wigner(&x, &p)?;
    assert!(expand(&cavity.kerr_wigner(&plane, &int(0))?.apply(&vacuum)?)?.is_zero());
    Ok(())
}

#[test]
fn jaynes_cummings_has_atomic_precession_and_wigner_transport() -> Result<(), CavityError> {
    use PauliComponent::{Identity, X, Y, Z};
    let plane = PhasePlane::new("x", "p")?;
    let [x, p] = plane.coordinates();
    let cavity = DrivenCavity::new(int(0), int(0), int(0), [int(0), int(0)])?;
    let jc = cavity.jaynes_cummings(&plane, &int(3), &int(1))?;
    assert_eq!(jc.generator(X, Y).apply(&int(1))?, int(-3));
    assert_eq!(jc.generator(Y, X).apply(&int(1))?, int(3));
    assert_eq!(
        jc.generator(Z, Y).apply(&int(1))?,
        Expr::mul([sqrt_two()?, x.clone()])
    );
    assert_eq!(
        jc.generator(Identity, X).apply(&p)?,
        scale(sqrt_two()?, 1, 2)?
    );
    assert_eq!(
        jc.generator(Y, Identity).apply(&x)?,
        scale(sqrt_two()?, 1, 2)?
    );
    assert_eq!(jc.generator(X, Identity).apply(&x)?, int(0));
    assert_eq!(
        jc.apply(&[int(0), int(1), int(0), int(0)])?,
        [int(0), int(0), int(3), Expr::mul([sqrt_two()?, p])],
    );
    Ok(())
}

#[test]
fn resonant_reflection_and_hom_dip_have_exact_limits() -> Result<(), CavityError> {
    let cavity = DrivenCavity::new(int(1), int(2), int(0), [int(0), int(0)])?;
    assert_eq!(cavity.susceptibility(&int(1))?, int(1));
    assert_eq!(cavity.reflection(&int(1), &int(2))?, int(-1));
    assert_eq!(hong_ou_mandel_coincidence([&int(0), &int(0)])?, rat(1, 2)?);
    assert_eq!(
        hong_ou_mandel_coincidence([&rat(3, 5)?, &rat(4, 5)?])?,
        int(0)
    );
    Ok(())
}
