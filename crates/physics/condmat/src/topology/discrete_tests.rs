use std::f64::consts::FRAC_PI_2;

use super::*;

#[test]
fn dense_complex_eigensystem_handles_degenerate_bands_and_energy_scales()
-> Result<(), DiscreteTopologyError> {
    let energies = [-5.0, -2.0, 1.0, 1.0, 4.0];
    let fourier = |i, j| {
        let theta = TAU * (i * j) as f64 / energies.len() as f64;
        Complex64::new(theta.cos(), theta.sin()) / (energies.len() as f64).sqrt()
    };
    let entry = |i, j| {
        energies
            .iter()
            .enumerate()
            .fold(Complex64::default(), |sum, (k, &e)| {
                sum + fourier(i, k) * fourier(j, k).conj() * e
            })
    };
    for scale in [1e-250, 1.0, 1e250] {
        let eigensystem =
            BlochHamiltonian::from_fn(5, |i, j| entry(i, j) * scale)?.eigensystem()?;
        assert!(eigensystem.eigenvector(5).is_none());
        for (i, (&expected, &actual)) in energies.iter().zip(eigensystem.energies()).enumerate() {
            let vector = eigensystem.eigenvector(i).expect("valid band index");
            assert!((actual / scale - expected).abs() < 1e-12);
            for (row, &element) in vector.iter().enumerate() {
                let hv = vector
                    .iter()
                    .enumerate()
                    .fold(Complex64::default(), |sum, (col, &v)| {
                        sum + entry(row, col) * v
                    });
                assert!((hv - element * (actual / scale)).abs() < 1e-12);
            }
            for j in 0..5 {
                let other = eigensystem.eigenvector(j).expect("valid band index");
                let inner = vector
                    .iter()
                    .zip(other)
                    .fold(Complex64::default(), |sum, (&u, &v)| sum + u.conj() * v);
                assert!((inner - f64::from(i == j).into()).abs() < 1e-12);
            }
        }
    }
    Ok(())
}

#[test]
fn qwz_phases_have_expected_oriented_chern_index() -> Result<(), DiscreteTopologyError> {
    for (mass, expected) in [(-3.0, 0), (-1.0, 1), (1.0, -1), (3.0, 0)] {
        let bands = OccupiedBands::sample([16, 19], 1, |k| pauli_model(qwz(k, mass)))?;
        assert_eq!(bands.chern_number()?, expected, "mass = {mass}");
    }
    Ok(())
}

#[test]
fn haldane_chern_changes_across_the_valley_mass_transition() -> Result<(), DiscreteTopologyError> {
    for (mass, circulation, expected) in [(0.0, 0.3, -1), (0.0, -0.3, 1), (1.0, 0.3, 0)] {
        let bands = OccupiedBands::sample([21, 21], 1, |[x, y]| {
            pauli_model([
                1.0 + x.cos() + y.cos(),
                x.sin() + y.sin(),
                mass - circulation * (x.sin() - y.sin() + (y - x).sin()),
            ])
        })?;
        assert_eq!(
            bands.chern_number()?,
            expected,
            "mass = {mass}, circulation = {circulation}"
        );
    }
    Ok(())
}

#[test]
fn rank_two_chern_and_wilson_spectra_are_invariant_under_local_unitary_gauge()
-> Result<(), DiscreteTopologyError> {
    let mut bands = OccupiedBands::sample([15, 17], 2, |k| {
        let d = qwz(k, -1.0);
        BlochHamiltonian::from_fn(4, |i, j| {
            if i / 2 == j / 2 {
                pauli_entry(d, i % 2, j % 2)
            } else {
                Complex64::default()
            }
        })
    })?;
    assert_eq!(bands.chern_number()?, 2);
    let initial_wilson = bands.wilson_x()?;
    for (index, frame) in bands.frames.iter_mut().enumerate() {
        let [x, y] = bands.mesh.point(index);
        let (s, c) = (0.13 * (x + 2 * y) as f64).sin_cos();
        let (i, r) = (0.19 * (2 * x + y) as f64).sin_cos();
        let phase = Complex64::new(r, i);
        let (gauge_im, gauge_re) = (0.43 * (3 * x + 5 * y) as f64).sin_cos();
        let global_phase = Complex64::new(gauge_re, gauge_im);
        let gauge = Matrix::from_fn(2, 2, |r, col| match (r, col) {
            (0, 0) => phase * c,
            (1, 0) => phase.conj() * s,
            (0, 1) => phase * -s,
            (1, 1) => phase.conj() * c,
            _ => unreachable!(),
        });
        *frame = frame.mul(&Matrix::from_fn(2, 2, |i, j| global_phase * gauge[(i, j)]));
    }
    assert_eq!(bands.chern_number()?, 2);
    for (before, after) in initial_wilson
        .iter()
        .flatten()
        .zip(bands.wilson_x()?.iter().flatten())
    {
        let delta = after - before;
        assert!((delta - delta.round()).abs() < 1e-10);
    }
    Ok(())
}

#[test]
fn ssh_wilson_center_is_half_or_zero_under_dimerization() -> Result<(), DiscreteTopologyError> {
    for (hopping, expected) in [(0.25, 0.5), (1.75, 0.0)] {
        let bands = OccupiedBands::sample([32, 1], 1, |[x, _]| {
            pauli_model([hopping + x.cos(), x.sin(), 0.0])
        })?;
        let rows = bands.wilson_x()?;
        assert_eq!(rows.len(), 1);
        assert!((rows[0][0].abs() - expected).abs() < 1e-12);
        assert!(matches!(
            bands.chern_number(),
            Err(DiscreteTopologyError::InvalidMesh([32, 1]))
        ));
    }
    Ok(())
}

#[test]
fn wilson_winding_agrees_with_oriented_fhs() -> Result<(), DiscreteTopologyError> {
    let bands = OccupiedBands::sample([16, 24], 1, |k| pauli_model(qwz(k, -1.0)))?;
    let rows = bands.wilson_x()?;
    let winding: f64 = (0..rows.len())
        .map(|y| {
            let change = rows[(y + 1) % rows.len()][0] - rows[y][0];
            change - change.round()
        })
        .sum();
    assert!((winding + bands.chern_number()? as f64).abs() < 1e-12);
    Ok(())
}

#[test]
fn polar_link_recovers_unitary_factor_of_nondiagonal_overlap() {
    let (sine, cosine) = (TAU * 0.19).sin_cos();
    let unitary = Matrix::from_fn(2, 2, |i, j| {
        if i == j {
            cosine
        } else if i > j {
            sine
        } else {
            -sine
        }
        .into()
    });
    let positive = Matrix::from_fn(2, 2, |i, j| match (i, j) {
        (0, 0) => 0.65.into(),
        (1, 1) => 0.35.into(),
        (0, 1) => Complex64::new(0.1, 0.2),
        (1, 0) => Complex64::new(0.1, -0.2),
        _ => unreachable!(),
    });
    let factor = polar_link(unitary.mul(&positive)).expect("nonsingular polar link");
    for i in 0..2 {
        for j in 0..2 {
            assert!((factor[(i, j)] - unitary[(i, j)]).abs() < 1e-12);
        }
    }
}

#[test]
fn wilson_spectrum_resolves_distinct_phases_with_the_same_cosine() {
    let (sine, cosine) = (TAU * 0.19).sin_cos();
    let unitary = Matrix::from_fn(3, 3, |i, j| {
        match (i, j) {
            (0, 0) | (1, 1) => cosine,
            (0, 1) => -sine,
            (1, 0) => sine,
            (2, 2) => -1.0,
            _ => 0.0,
        }
        .into()
    });
    let phases = wannier_centers(&unitary).expect("unitary with admissible eigenphases");
    for (actual, expected) in phases.into_iter().zip([-0.5, -0.19, 0.19]) {
        assert!((actual - expected).abs() < 1e-12);
    }
}

#[test]
fn bhz_z2_detects_band_inversion_and_rejects_broken_symmetries() -> Result<(), DiscreteTopologyError>
{
    let mesh = [17, 18];
    assert_eq!(
        verify_spin_conserved_z2(mesh, 1, |k| bhz(k, 2.0, 0.0, 0.0))?,
        Z2Index::Nontrivial
    );
    assert_eq!(
        verify_spin_conserved_z2(mesh, 1, |k| bhz(k, -2.0, 0.0, 0.0))?,
        Z2Index::Trivial
    );
    assert_momentum_failure(
        verify_spin_conserved_z2(mesh, 1, |k| bhz(k, 2.0, 0.1, 0.0)),
        |err| matches!(err, DiscreteTopologyError::SpinMixing),
    );
    assert_momentum_failure(
        verify_spin_conserved_z2(mesh, 1, |k| bhz(k, 2.0, 0.0, 0.1)),
        |err| matches!(err, DiscreteTopologyError::TimeReversalViolation),
    );
    Ok(())
}

#[test]
fn unresolved_gap_overlap_and_plaquette_cut_are_rejected() -> Result<(), DiscreteTopologyError> {
    assert_momentum_failure(
        OccupiedBands::sample([16, 16], 1, |k| pauli_model(qwz(k, -2.0))),
        |err| matches!(err, DiscreteTopologyError::GapClosed),
    );
    let singular = OccupiedBands::sample([2, 1], 1, |[x, _]| pauli_model([x.cos(), x.sin(), 0.0]))?;
    assert!(matches!(
        singular.wilson_x(),
        Err(DiscreteTopologyError::UnresolvedOverlap {
            from: [0, 0],
            to: [1, 0]
        })
    ));
    let branch = OccupiedBands::sample([2, 2], 1, |[x, y]| {
        let phase = if y > FRAC_PI_2 {
            3.0 * FRAC_PI_2 - x / 2.0
        } else {
            x / 2.0
        };
        pauli_model([phase.cos(), phase.sin(), 0.0])
    })?;
    assert!(matches!(
        branch.chern_number(),
        Err(DiscreteTopologyError::PlaquetteBranchCut([0, 0]))
    ));
    Ok(())
}

#[test]
fn hamiltonian_rejects_nonfinite_and_nonhermitian_entries() {
    assert!(matches!(
        BlochHamiltonian::from_fn(1, |_, _| f64::NAN),
        Err(DiscreteTopologyError::NonFiniteEntry { .. })
    ));
    assert!(matches!(
        BlochHamiltonian::from_fn(2, |i, j| f64::from(i < j)),
        Err(DiscreteTopologyError::NotHermitian { .. })
    ));
}

fn assert_momentum_failure<T: std::fmt::Debug>(
    result: Result<T, DiscreteTopologyError>,
    check: impl FnOnce(DiscreteTopologyError) -> bool,
) {
    match result {
        Err(DiscreteTopologyError::AtMomentum {
            point: [0, 0],
            source,
        }) => assert!(check(*source)),
        other => panic!("expected rejection at k = 0, got {other:?}"),
    }
}

fn qwz([x, y]: [f64; 2], mass: f64) -> [f64; 3] {
    [x.sin(), y.sin(), mass + x.cos() + y.cos()]
}

fn bhz(
    [x, y]: [f64; 2],
    mass: f64,
    mixing: f64,
    broken_tr: f64,
) -> Result<BlochHamiltonian, DiscreteTopologyError> {
    let dz = mass - 2.0 * (2.0 - x.cos() - y.cos());
    let up = [x.sin(), y.sin(), dz];
    let reversed = [(-x).sin(), (-y).sin(), dz + broken_tr];
    BlochHamiltonian::from_fn(4, |i, j| match (i / 2, j / 2) {
        (0, 0) => pauli_entry(up, i % 2, j % 2),
        (1, 1) => pauli_entry(reversed, i % 2, j % 2).conj(),
        _ if i % 2 == j % 2 => mixing.into(),
        _ => Complex64::default(),
    })
}

fn pauli_model(d: [f64; 3]) -> Result<BlochHamiltonian, DiscreteTopologyError> {
    BlochHamiltonian::from_fn(2, |i, j| pauli_entry(d, i, j))
}

fn pauli_entry([x, y, z]: [f64; 3], i: usize, j: usize) -> Complex64 {
    match (i, j) {
        (0, 0) => z.into(),
        (1, 1) => (-z).into(),
        (0, 1) => Complex64::new(x, -y),
        (1, 0) => Complex64::new(x, y),
        _ => unreachable!(),
    }
}
