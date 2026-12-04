use super::*;
use Parity::{Even as E, Odd as O};

#[test]
fn parity_inversions_distinguish_weak_stacks_from_strong_inversions() {
    assert_eq!(fu_kane_2d([&[O, E], &[E, E], &[O, O], &[E, E]]), Ok(1));
    assert_eq!(
        fu_kane_3d([&[E], &[O], &[E], &[E], &[E], &[E], &[E], &[O]]),
        Ok([0, 0, 1, 1])
    );
    assert_eq!(
        fu_kane_2d([&[], &[E], &[E], &[E]]),
        Err(IndicatorError::InconsistentFilling)
    );
}

#[test]
fn rotation_lifts_include_the_spinful_atomic_origin_correction() {
    for spectrum in [
        RotationEigenvalues::C2([&[0]; 4]),
        RotationEigenvalues::C3([&[0]; 3]),
        RotationEigenvalues::C4([&[0]; 3]),
        RotationEigenvalues::C6([&[0]; 3]),
    ] {
        assert_eq!(spectrum.chern_residue(true), Ok(0));
    }
    let c6 = RotationEigenvalues::C6([&[0], &[1], &[1]]);
    assert_eq!(c6.chern_residue(false), Ok(5));
    assert!(
        RotationEigenvalues::C4([&[0], &[0], &[2]])
            .chern_residue(false)
            .is_err()
    );
}

#[test]
fn compatibility_is_weaker_than_the_supplied_ebr_witness() -> Result<(), IndicatorError> {
    let generator = [1u32, 1, 2].map(BigUint::from);
    let table = CompatibilityTable::new(
        3,
        vec![vec![1.into(), 1.into(), (-1).into()]],
        vec![generator.to_vec()],
    )?;
    let other = [2u32, 0, 2].map(BigUint::from);
    assert!(table.is_compatible(&other)?);
    assert!(!table.verifies_decomposition(&other, &[1u32.into()])?);
    assert!(table.verifies_decomposition(&generator, &[1u32.into()])?);
    assert!(!table.is_compatible(&[2u32, 0, 1].map(BigUint::from))?);
    Ok(())
}
