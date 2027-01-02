//! Cohomology of an explicit finite sector of unintegrated local fields.

use std::collections::BTreeMap;

use symrs::math::simplify::{BridgeError, ExprFieldBridge};
use symrs_algebra::linear::{
    CanonicalField,
    exact_field::FieldError,
    online_basis::{OnlineBasis, PivotDirection},
};
use symrs_algebra::{RationalFunction, RationalFunctionError};
use thiserror::Error;

use crate::cft::contour::ContourCharge;
use crate::cft::field::{Field, Jet};
use crate::cft::nop::odd;
use crate::cft::ope::OpeAlgebra;
use crate::cft::scalar::coefficient_bridge;

#[derive(Debug, Error)]
pub enum CohomologyError {
    #[error("a BRST current must have odd parity")]
    EvenCurrent,
    #[error("the contour anticommutator does not vanish modulo total derivatives")]
    NotNilpotent,
    #[error("the differential of incoming state {0} lies outside the specified sector")]
    NotClosed(usize),
    #[error(transparent)]
    Scalar(#[from] RationalFunctionError),
    #[error(transparent)]
    Bridge(#[from] BridgeError),
    #[error(transparent)]
    Basis(#[from] FieldError<RationalFunctionError>),
}

/// Returns closed field representatives forming a basis of
/// `ker(Q|states) / Q(incoming)` over the formal coefficient field.
///
/// Both slices are spanning lists, not necessarily linearly independent.
/// For the full cohomology at one grade, supply the whole state sector and
/// the entire preceding grade that maps into it. No weight, ghost-picture,
/// relative-condition or Fock-space truncation is chosen implicitly.
/// Specialize parameters *before* calling to obtain cohomology at a locus
/// where a generic pivot vanishes. The charge must be nilpotent modulo total
/// derivatives, but the states are **not** taken modulo total derivatives.
pub fn cohomology(
    algebra: &OpeAlgebra,
    charge: &ContourCharge,
    incoming: &[Field],
    states: &[Field],
) -> Result<Vec<Field>, CohomologyError> {
    symrs_core::check_cancelled_now().map_err(BridgeError::from)?;
    if charge.current().terms().any(|(word, _)| !odd(word)) {
        return Err(CohomologyError::EvenCurrent);
    }
    if !charge.bracket(algebra, charge).is_zero() {
        return Err(CohomologyError::NotNilpotent);
    }
    let mut bridge = coefficient_bridge();
    let field = CanonicalField::<RationalFunction>::new();
    let mut domain = OnlineBasis::rank_only(field, PivotDirection::Ascending);
    for state in states {
        domain.insert(encode(&mut bridge, &algebra.canonical(state))?)?;
    }
    let mut quotient = OnlineBasis::rank_only(field, PivotDirection::Ascending);
    for (index, state) in incoming.iter().enumerate() {
        let boundary = encode(&mut bridge, &charge.act(algebra, state))?;
        if !domain.remainder(boundary.clone())?.is_empty() {
            return Err(CohomologyError::NotClosed(index));
        }
        quotient.insert(boundary)?;
    }

    // Traverse monic domain pivots in PBW order, independently of insertion order.
    let mut pivots: Vec<_> = (0..domain.rank())
        .map(|index| domain.pivot(index).expect("index below rank"))
        .collect();
    pivots.sort_unstable_by_key(|(word, _)| *word);
    let mut differential = OnlineBasis::new(field, PivotDirection::Ascending);
    let mut preimages: Vec<Field> = Vec::new();
    let mut classes = Vec::new();
    for (word, row) in pivots {
        let inverse = bridge.restore(&row[word].reciprocal()?)?;
        let state = decode(&bridge, row)?.try_scale(inverse)?;
        let image = encode(&mut bridge, &charge.act(algebra, &state))?;
        let Some(coordinates) = differential.insert_with_coordinates(image)? else {
            preimages.push(state);
            continue;
        };

        // A dependence among images lifts to a closed combination of their inputs.
        let mut cycle = state;
        for (index, weight) in coordinates {
            let term = preimages[index].try_scale(bridge.restore(&weight)?)?;
            cycle = cycle.try_minus(&term)?;
        }
        let next = quotient.rank();
        if quotient.insert(encode(&mut bridge, &cycle)?)?.is_some() {
            let (_, class) = quotient.pivot(next).expect("newly inserted pivot");
            classes.push(decode(&bridge, class)?);
        }
    }
    Ok(classes)
}

type PbwRow = BTreeMap<Vec<Jet>, RationalFunction>;

fn encode(bridge: &mut ExprFieldBridge, field: &Field) -> Result<PbwRow, BridgeError> {
    field
        .terms()
        .map(|(word, value)| Ok((word.to_vec(), bridge.intern_expr(value)?)))
        .collect()
}

fn decode(bridge: &ExprFieldBridge, row: &PbwRow) -> Result<Field, CohomologyError> {
    let mut field = Field::zero();
    for (word, value) in row {
        field.try_accumulate(word.clone(), bridge.restore(value)?)?;
    }
    Ok(field)
}

#[cfg(test)]
mod tests {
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
    fn dependent_nonzero_images_lift_to_a_closed_class() -> Result<(), CftError> {
        let mut algebra = OpeAlgebra::default();
        let one = BigRational::from_integer(1.into());
        let (b1, c1) = install_bc(&mut algebra, "b1", "c1", one.clone())?;
        let (b2, c2) = install_bc(&mut algebra, "b2", "c2", one.clone())?;
        let current = Generator::new("J", Parity::Bosonic, one).field();
        let ghosts = c1.field().plus(&c2.field().scale(sym("k")));
        let charge = ContourCharge::new(algebra.normal(&ghosts, &current));
        let states = [b1.field(), b2.field()];
        assert_eq!(charge.act(&algebra, &states[0]), current);
        assert_eq!(charge.act(&algebra, &states[1]), current.scale(sym("k")));
        let classes = cohomology(&algebra, &charge, &[], &states).unwrap();
        assert_eq!(classes.len(), 1);
        assert!(!classes[0].is_zero());
        assert!(charge.act(&algebra, &classes[0]).is_zero());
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
}
