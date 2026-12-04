use num_rational::BigRational;
use symrs_core::{int, sym};

use super::*;
use crate::cft::algebras::install_bc;
use crate::cft::brst::BosonicBrst;
use crate::cft::{CftError, Generator, Parity};

#[test]
fn quotient_removes_exact_pairs_and_preserves_a_spectator() -> Result<(), CftError> {
    let mut algebra = OpeAlgebra::default();
    let one = BigRational::from_integer(1.into());
    let (b, c) = install_bc(&mut algebra, "b", "c", one.clone())?;
    let current = Generator::new("J", Parity::Bosonic, one.clone()).field();
    let spectator = Generator::new("K", Parity::Bosonic, one.clone()).field();
    let odd_spectator = Generator::new("r", Parity::Fermionic, one).field();
    // Q = ∮c J, where J is null. Qb=J and Q annihilates both spectators.
    let charge = ContourCharge::new(algebra.normal(&c.field(), &current));
    assert_eq!(charge.act(&algebra, &b.field()), current);
    let incoming = [b.field().scale(sym("k"))];
    let states = [current.clone(), spectator.clone(), current.plus(&spectator)];
    assert_eq!(
        cohomology(&algebra, &charge, &incoming, &states).unwrap(),
        [spectator]
    );
    let mixed = [b.field().plus(&odd_spectator), b.field().scale(sym("t"))];
    assert_eq!(
        cohomology(&algebra, &charge, &[], &mixed).unwrap(),
        [odd_spectator]
    );
    assert!(matches!(
        cohomology(&algebra, &charge, &incoming, &[]),
        Err(CohomologyError::NotClosed(0))
    ));
    Ok(())
}

#[test]
fn a_physical_charge_must_be_nilpotent_before_taking_cohomology() -> Result<(), CftError> {
    let mut algebra = OpeAlgebra::default();
    let critical = BosonicBrst::install(&mut algebra, int(26))?;
    let boundary = critical.charge.act(&algebra, &critical.b.field());
    assert!(!boundary.is_zero());
    assert!(
        cohomology(
            &algebra,
            &critical.charge,
            &[critical.b.field()],
            &[boundary]
        )
        .unwrap()
        .is_empty()
    );
    let mut noncritical = OpeAlgebra::default();
    let anomalous = BosonicBrst::install(&mut noncritical, int(25))?;
    assert!(matches!(
        cohomology(&noncritical, &anomalous.charge, &[], &[]),
        Err(CohomologyError::NotNilpotent)
    ));
    assert!(matches!(
        cohomology(&algebra, &ContourCharge::new(Field::one()), &[], &[]),
        Err(CohomologyError::EvenCurrent)
    ));
    Ok(())
}
