use std::collections::BTreeMap;

use num_rational::BigRational;

use super::{
    GaussianRational, Hamiltonian, KpError, SymmetryConstraint, SymmetryKind, invariant_basis,
};

#[test]
fn unconstrained_space_is_the_full_hermitian_coordinate_basis() -> Result<(), KpError> {
    let basis = invariant_basis(2, 2, 3, &[])?;
    assert_eq!(ranks(&basis, 3), [4, 8, 12, 16]);
    assert!(basis.iter().all(|polynomial| polynomial.terms().len() == 1));
    assert_eq!(invariant_basis(0, 3, usize::MAX, &[])?.len(), 9);
    Ok(())
}

#[test]
fn dense_rational_rotation_mixes_the_whole_homogeneous_polynomial() -> Result<(), KpError> {
    let rotation = SymmetryConstraint::new(
        SymmetryKind::Unitary,
        vec![vec![q(1, 2), q(-5, 4)], vec![q(1, 1), q(-1, 2)]],
        electronic([[1]]),
    )?;
    let basis = invariant_basis(2, 1, 4, std::slice::from_ref(&rotation))?;
    assert_eq!(ranks(&basis, 4), [1, 0, 1, 0, 3]);
    for polynomial in &basis {
        assert!(polynomial.is_covariant_under(&rotation)?);
    }
    let quadratic = Hamiltonian::new(
        2,
        1,
        BTreeMap::from([
            (vec![2, 0], electronic([[4]])),
            (vec![1, 1], electronic([[-4]])),
            (vec![0, 2], electronic([[5]])),
        ]),
    )?;
    assert!(quadratic.is_covariant_under(&rotation)?);
    assert_eq!(
        quadratic.evaluate(&[q(1, 2), q(-1, 3)])?,
        vec![vec![GaussianRational::from_rational(q(20, 9))?]]
    );
    let not_invariant = Hamiltonian::new(2, 1, BTreeMap::from([(vec![2, 0], electronic([[1]]))]))?;
    assert!(!not_invariant.is_covariant_under(&rotation)?);
    Ok(())
}

#[test]
fn symmetry_kinds_impose_the_correct_conjugation_and_energy_sign() -> Result<(), KpError> {
    let time_reversal = SymmetryConstraint::new(
        SymmetryKind::Antiunitary,
        momentum([[-1]]),
        electronic([[0, 1], [-1, 0]]),
    )?;
    let particle_hole = SymmetryConstraint::new(
        SymmetryKind::ParticleHole,
        momentum([[-1]]),
        electronic([[0, 1], [1, 0]]),
    )?;
    let chiral = SymmetryConstraint::new(
        SymmetryKind::Chiral,
        momentum([[1]]),
        electronic([[1, 0], [0, -1]]),
    )?;
    for (generator, expected) in [
        (&time_reversal, [1, 3, 1]),
        (&particle_hole, [1, 3, 1]),
        (&chiral, [2, 2, 2]),
    ] {
        let basis = invariant_basis(1, 2, 2, std::slice::from_ref(generator))?;
        assert_eq!(ranks(&basis, 2), expected);
        for polynomial in basis {
            assert!(polynomial.is_covariant_under(generator)?);
        }
    }
    let pauli_y = vec![
        vec![
            GaussianRational::zero(),
            -GaussianRational::imaginary_unit(),
        ],
        vec![GaussianRational::imaginary_unit(), GaussianRational::zero()],
    ];
    let term = Hamiltonian::new(1, 2, BTreeMap::from([(vec![1], pauli_y)]))?;
    assert!(term.is_covariant_under(&time_reversal)?);
    assert!(term.is_covariant_under(&particle_hole)?);
    assert!(term.is_covariant_under(&chiral)?);
    let generators = [time_reversal, particle_hole, chiral];
    let basis = invariant_basis(1, 2, 2, &generators)?;
    assert_eq!(ranks(&basis, 2), [0, 2, 0]);
    for polynomial in &basis {
        for generator in &generators {
            assert!(polynomial.is_covariant_under(generator)?);
        }
    }
    let reversed = [
        generators[2].clone(),
        generators[1].clone(),
        generators[0].clone(),
    ];
    assert_eq!(invariant_basis(1, 2, 2, &reversed)?, basis);
    Ok(())
}

#[test]
fn projective_rescaling_does_not_change_the_kernel() -> Result<(), KpError> {
    let one = GaussianRational::one();
    let negative_i = -GaussianRational::imaginary_unit();
    let u = vec![vec![one.clone(), negative_i.clone()], vec![negative_i, one]];
    let scalar = GaussianRational::new(q(2, 1), q(3, 1))?;
    let scaled = u
        .iter()
        .map(|row| row.iter().map(|z| scalar.clone() * z.clone()).collect())
        .collect();
    let r = momentum([[0, -1], [1, 0]]);
    let original = SymmetryConstraint::new(SymmetryKind::Unitary, r.clone(), u)?;
    let scaled = SymmetryConstraint::new(SymmetryKind::Unitary, r, scaled)?;
    let basis = invariant_basis(2, 2, 2, std::slice::from_ref(&original))?;
    assert_eq!(
        basis,
        invariant_basis(2, 2, 2, std::slice::from_ref(&scaled))?
    );
    assert_eq!(ranks(&basis, 2), [2, 2, 2]);
    for polynomial in basis {
        assert!(polynomial.is_covariant_under(&original)?);
        assert!(polynomial.is_covariant_under(&scaled)?);
    }
    Ok(())
}

#[test]
fn three_band_reflection_has_the_expected_even_and_odd_dimensions() -> Result<(), KpError> {
    let reflection = SymmetryConstraint::new(
        SymmetryKind::Unitary,
        (0..3)
            .map(|i| {
                (0..3)
                    .map(|j| if i == j { q(1, 3) } else { q(-2, 3) })
                    .collect()
            })
            .collect(),
        electronic([[1, -2, -2], [-2, 1, -2], [-2, -2, 1]]),
    )?;
    let basis = invariant_basis(3, 3, 2, std::slice::from_ref(&reflection))?;
    assert_eq!(ranks(&basis, 2), [5, 14, 28]);
    for polynomial in basis {
        assert!(polynomial.is_covariant_under(&reflection)?);
    }
    Ok(())
}

#[test]
fn rejects_non_actions_and_incompatible_spaces() -> Result<(), KpError> {
    let unitary = SymmetryKind::Unitary;
    assert!(matches!(
        SymmetryConstraint::new(unitary, vec![vec![]], electronic([[1]])),
        Err(KpError::MomentumShape)
    ));
    assert!(matches!(
        SymmetryConstraint::new(unitary, momentum([[1, 1], [2, 2]]), electronic([[1]])),
        Err(KpError::SingularMomentum)
    ));
    assert!(matches!(
        SymmetryConstraint::new(unitary, vec![], vec![]),
        Err(KpError::ElectronicShape)
    ));
    assert!(matches!(
        SymmetryConstraint::new(unitary, vec![], electronic([[1, 0], [0, 2]])),
        Err(KpError::NonUnitaryElectronic)
    ));
    assert!(matches!(
        SymmetryConstraint::new(unitary, vec![], electronic([[1, 0], [1, 0]])),
        Err(KpError::NonUnitaryElectronic)
    ));
    assert!(matches!(
        SymmetryConstraint::new(
            unitary,
            vec![vec![BigRational::new_raw(1.into(), 0.into())]],
            electronic([[1]])
        ),
        Err(KpError::InvalidRational)
    ));
    let constant = SymmetryConstraint::new(unitary, vec![], electronic([[1]]))?;
    assert!(matches!(
        invariant_basis(1, 1, 0, std::slice::from_ref(&constant)),
        Err(KpError::MomentumDimension { .. })
    ));
    assert!(matches!(
        invariant_basis(0, 2, 0, &[constant]),
        Err(KpError::BandDimension { .. })
    ));
    assert_eq!(invariant_basis(1, 0, 0, &[]), Err(KpError::ZeroBands));
    assert_eq!(
        invariant_basis(1, 1, usize::MAX, &[]),
        Err(KpError::BasisTooLarge)
    );
    Ok(())
}

#[test]
fn hamiltonian_boundary_checks_exact_hermiticity_and_canonicalizes_zero() -> Result<(), KpError> {
    assert_eq!(
        Hamiltonian::new(
            1,
            2,
            BTreeMap::from([(vec![0], electronic([[0, 1], [0, 0]]))])
        ),
        Err(KpError::NonHermitian { powers: vec![0] })
    );
    assert!(matches!(
        Hamiltonian::new(1, 2, BTreeMap::from([(vec![0], electronic([[1]]))])),
        Err(KpError::CoefficientShape { .. })
    ));
    let zero = Hamiltonian::new(2, 1, BTreeMap::from([(vec![1, 1], electronic([[0]]))]))?;
    assert!(zero.terms().is_empty());
    assert_eq!(zero.evaluate(&[q(2, 1), q(1, 2)])?, electronic([[0]]));
    assert!(matches!(
        zero.evaluate(&[q(1, 1)]),
        Err(KpError::MomentumDimension { .. })
    ));
    Ok(())
}

#[test]
fn independent_degree_blocks_keep_the_same_basis_across_thread_counts() -> Result<(), KpError> {
    let inversion = SymmetryConstraint::new(
        SymmetryKind::Unitary,
        momentum([[-1, 0], [0, -1]]),
        electronic([[1]]),
    )?;
    let basis_with = |threads| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .expect("test thread pool")
            .install(|| invariant_basis(2, 1, 44, std::slice::from_ref(&inversion)))
    };
    let serial = basis_with(1)?;
    let parallel = basis_with(2)?;
    assert_eq!(serial, parallel);
    assert_eq!(
        ranks(&serial, 44),
        (0..=44)
            .map(|degree| if degree % 2 == 0 { degree + 1 } else { 0 })
            .collect::<Vec<_>>()
    );
    Ok(())
}

fn ranks(basis: &[Hamiltonian], max_degree: usize) -> Vec<usize> {
    let mut ranks = vec![0; max_degree + 1];
    for polynomial in basis {
        let mut degrees = polynomial
            .terms()
            .keys()
            .map(|powers| powers.iter().sum::<usize>());
        let degree = degrees.next().expect("basis elements must not vanish");
        assert!(degrees.all(|other| other == degree));
        ranks[degree] += 1;
    }
    ranks
}

fn momentum<const N: usize>(entries: [[i64; N]; N]) -> Vec<Vec<BigRational>> {
    entries
        .into_iter()
        .map(|row| row.into_iter().map(|value| q(value, 1)).collect())
        .collect()
}

fn electronic<const N: usize>(entries: [[i64; N]; N]) -> Vec<Vec<GaussianRational>> {
    entries
        .into_iter()
        .map(|row| {
            row.into_iter()
                .map(GaussianRational::from_integer)
                .collect()
        })
        .collect()
}

fn q(numerator: i64, denominator: i64) -> BigRational {
    BigRational::new(numerator.into(), denominator.into())
}
