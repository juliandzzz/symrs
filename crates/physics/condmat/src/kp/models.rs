//! Exact symmetry generators for canonical low-energy band models.
//!
//! Pass these generators to [`super::invariant_basis`] to derive the allowed
//! Hermitian terms. They specify symmetry and basis conventions, not material
//! parameters, a lattice regularization, or a topological phase.
//!
//! ```
//! use symrs_condmat::kp::{invariant_basis, models::{SurfaceSymmetry, surface_spin_orbit_generators}};
//! use symrs_condmat::kp::KpError;
//!
//! # fn main() -> Result<(), KpError> {
//! let generators = surface_spin_orbit_generators(SurfaceSymmetry::C4v)?;
//! let terms = invariant_basis(2, 2, 2, &generators)?;
//! assert_eq!(terms.len(), 3); // scalar, linear Rashba, quadratic scalar
//! # Ok(())
//! # }
//! ```

use num_rational::BigRational;

use super::{GaussianRational as G, KpError, SymmetryConstraint, SymmetryKind};
use SymmetryKind::{Antiunitary, Unitary};

/// Point group of the spin-orbit model in Cartesian in-plane coordinates.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SurfaceSymmetry {
    /// Fourfold axis with vertical mirrors.
    C4v,
    /// Twofold axis with the [110] and [1̄10] vertical mirrors.
    C2v,
}

/// Generators for a spinful 2D band with time reversal and the given point group.
///
/// `C4v` permits the linear Rashba term; `C2v` also permits linear
/// Dresselhaus in the same `[100], [010]` momentum and spin axes.
pub fn surface_spin_orbit_generators(
    symmetry: SurfaceSymmetry,
) -> Result<Vec<SymmetryConstraint>, KpError> {
    let (rotation, spin_rotation, mirror, spin_mirror) = match symmetry {
        SurfaceSymmetry::C4v => (
            C4_PLANE,
            diagonal([G::one(), G::imaginary_unit()]),
            [[-1, 0], [0, 1]],
            pauli([1, 0, 0]),
        ),
        SurfaceSymmetry::C2v => (
            INVERT_PLANE,
            pauli([0, 0, 1]),
            [[0, 1], [1, 0]],
            pauli([1, -1, 0]),
        ),
    };
    Ok(vec![
        generator(Unitary, rotation, 1, spin_rotation)?,
        generator(Unitary, mirror, 1, spin_mirror)?,
        generator(Antiunitary, INVERT_PLANE, 1, spin_time_reversal())?,
    ])
}

/// Generators for the centrosymmetric 2D BHZ Dirac model.
///
/// The four states are `(E+, E−, H+, H−)` with opposite orbital parities
/// and angular momenta `(1/2, −1/2, 3/2, −3/2)`. The spatial generators are
/// a fourfold rotation, a vertical mirror, and inversion. The model omits
/// bulk/structural inversion asymmetry; it is not the general quantum well.
pub fn bhz_generators() -> Result<Vec<SymmetryConstraint>, KpError> {
    let i = G::imaginary_unit();
    let parity = pauli([0, 0, 1]);
    let time_reversal = spin_time_reversal();
    Ok(vec![
        generator(
            Unitary,
            C4_PLANE,
            1,
            diagonal([G::one(), i.clone(), -i, -G::one()]),
        )?,
        generator(Unitary, [[1, 0], [0, -1]], 1, kron(&parity, &time_reversal))?,
        generator(Unitary, INVERT_PLANE, 1, kron(&parity, &identity_2()))?,
        generator(
            Antiunitary,
            INVERT_PLANE,
            1,
            kron(&identity_2(), &time_reversal),
        )?,
    ])
}

/// Generators for the intrinsic Kane–Mele Dirac model about both valleys.
///
/// The band order is valley × sublattice doublet × spin. Exact valley
/// preservation is expressed by the commutant of the valley sign; this is
/// equivalent to that of a primitive translation with distinct valley
/// phases, not a choice of rational Bloch phases. Inversion forbids the
/// staggered mass and the horizontal mirror forbids Rashba coupling.
///
/// As in [`bi2se3_generators`], the local displacement is `q = a x + b y`
/// with `a = (1, −2, 1)` and `b = (1, 0, −1)`. Orbital Pauli axes in `K`
/// are rotated to `a/√6`, `b/√2`, `n/√3` (`n = (1, 1, 1)`). The `K′`
/// orbital basis is its complex conjugate; spin uses ambient Cartesian
/// Pauli axes in both valleys. In these coordinates the lifts and their
/// adjoint actions are Gaussian rational without phase approximations.
pub fn kane_mele_generators() -> Result<Vec<SymmetryConstraint>, KpError> {
    let c3 = spin_cycle();
    let sx = pauli([1, 0, 0]);
    let sy = pauli([0, 1, 0]);
    let sz = pauli([0, 0, 1]);
    let mirror_x = multiply(&pauli(PLANE_Y), &sy);
    let inversion = multiply(&pauli(PLANE_X), &mirror_x);
    let spin_normal = pauli(PLANE_NORMAL);
    let id = identity_2();
    let orbital_identity = kron(&id, &id);
    Ok(vec![
        generator(
            Unitary,
            C3_PLANE_NUMERATOR,
            2,
            kron(&valley_blocks(&c3, ValleyAction::Preserve), &c3),
        )?,
        generator(
            Unitary,
            [[-1, 0], [0, 1]],
            1,
            kron(
                &valley_blocks(&mirror_x, ValleyAction::Exchange),
                &pauli(PLANE_X),
            ),
        )?,
        generator(
            Unitary,
            INVERT_PLANE,
            1,
            kron(&valley_blocks(&inversion, ValleyAction::Exchange), &id),
        )?,
        generator(
            Unitary,
            KEEP_PLANE,
            1,
            kron(&orbital_identity, &spin_normal),
        )?,
        generator(Unitary, KEEP_PLANE, 1, kron(&sz, &orbital_identity))?,
        generator(
            Antiunitary,
            INVERT_PLANE,
            1,
            kron(&kron(&sx, &id), &spin_time_reversal()),
        )?,
    ])
}

/// Generators for the 3D Bi₂Se₃-family Dirac model at Γ with point group D₃d.
///
/// Band order is parity × spin for two opposite-parity `|j_z| = 1/2`
/// doublets. The physical momentum is `k = a x + b y + n z`, where
/// `a = (1, −2, 1)`, `b = (1, 0, −1)`, and `n = (1, 1, 1)`. These axis
/// vectors are orthogonal but not normalized. The trigonal rotation is the
/// cyclic permutation of the ambient Cartesian spin axes, so neither the
/// momentum matrix nor the spin lift needs a `√3` entry.
pub fn bi2se3_generators() -> Result<Vec<SymmetryConstraint>, KpError> {
    let id = identity_2();
    let parity = pauli([0, 0, 1]);
    let [[a, b], [c, d]] = C3_PLANE_NUMERATOR;
    Ok(vec![
        generator(
            Unitary,
            [[a, b, 0], [c, d, 0], [0, 0, 2]],
            2,
            kron(&id, &spin_cycle()),
        )?,
        generator(
            Unitary,
            [[1, 0, 0], [0, -1, 0], [0, 0, -1]],
            1,
            kron(&parity, &pauli(PLANE_X)),
        )?,
        generator(Unitary, INVERT_SPACE, 1, kron(&parity, &id))?,
        generator(
            Antiunitary,
            INVERT_SPACE,
            1,
            kron(&id, &spin_time_reversal()),
        )?,
    ])
}

/// Generators for the cubic Luttinger model of an isolated spin-3/2 quartet.
///
/// Momentum uses cubic Cartesian axes. The electronic basis is orthonormal
/// in the symmetric cube of a spin-1/2 doublet. If `v1, v2` are the
/// unnormalized sums of tensors with one and two down spins, respectively,
/// the middle columns are `((1+i) v1 − v2)/3` and `(v1 + (1−i) v2)/3`.
/// This mixing avoids the `√3` of the usual angular-momentum eigenbasis.
/// The `m = ±3/2` columns are unchanged. Inversion acts uniformly on the
/// quartet; cubic rotations and spinful time reversal determine the
/// remaining constraints.
pub fn luttinger_generators() -> Result<Vec<SymmetryConstraint>, KpError> {
    let embedding = spin_three_halves_embedding()?;
    let c4 = diagonal([G::one(), G::imaginary_unit()]);
    Ok(vec![
        generator(
            Unitary,
            [[0, -1, 0], [1, 0, 0], [0, 0, 1]],
            1,
            symmetric_cube(&embedding, &c4, Unitary),
        )?,
        generator(
            Unitary,
            [[0, 0, 1], [1, 0, 0], [0, 1, 0]],
            1,
            symmetric_cube(&embedding, &spin_cycle(), Unitary),
        )?,
        generator(
            Unitary,
            INVERT_SPACE,
            1,
            diagonal([G::one(), G::one(), G::one(), G::one()]),
        )?,
        generator(
            Antiunitary,
            INVERT_SPACE,
            1,
            symmetric_cube(&embedding, &spin_time_reversal(), Antiunitary),
        )?,
    ])
}

const C4_PLANE: [[i64; 2]; 2] = [[0, -1], [1, 0]];
const C3_PLANE_NUMERATOR: [[i64; 2]; 2] = [[-1, -1], [3, -1]];
const KEEP_PLANE: [[i64; 2]; 2] = [[1, 0], [0, 1]];
const INVERT_PLANE: [[i64; 2]; 2] = [[-1, 0], [0, -1]];
const INVERT_SPACE: [[i64; 3]; 3] = [[-1, 0, 0], [0, -1, 0], [0, 0, -1]];
const PLANE_X: [i64; 3] = [1, -2, 1];
const PLANE_Y: [i64; 3] = [1, 0, -1];
const PLANE_NORMAL: [i64; 3] = [1, 1, 1];

type Matrix = Vec<Vec<G>>;

fn generator<const N: usize>(
    kind: SymmetryKind,
    numerator: [[i64; N]; N],
    denominator: i64,
    electronic: Matrix,
) -> Result<SymmetryConstraint, KpError> {
    let momentum = numerator
        .into_iter()
        .map(|row| {
            row.map(|n| BigRational::new(n.into(), denominator.into()))
                .into()
        })
        .collect();
    SymmetryConstraint::new(kind, momentum, electronic)
}

fn pauli([x, y, z]: [i64; 3]) -> Matrix {
    let offdiag = G::from_integer(x) + G::imaginary_unit() * G::from_integer(y);
    vec![
        vec![G::from_integer(z), offdiag.conjugate()],
        vec![offdiag, G::from_integer(-z)],
    ]
}

fn diagonal<const N: usize>(entries: [G; N]) -> Matrix {
    entries
        .into_iter()
        .enumerate()
        .map(|(index, entry)| {
            let mut row = vec![G::zero(); N];
            row[index] = entry;
            row
        })
        .collect()
}

fn identity_2() -> Matrix {
    diagonal([G::one(), G::one()])
}

fn spin_time_reversal() -> Matrix {
    vec![vec![G::zero(), G::one()], vec![-G::one(), G::zero()]]
}

fn spin_cycle() -> Matrix {
    // I − i(σx + σy + σz), projectively the 120° rotation about [111].
    let i = G::imaginary_unit();
    let one_minus_i = G::one() - i.clone();
    vec![
        vec![one_minus_i.clone(), -G::one() - i.clone()],
        vec![one_minus_i, G::one() + i],
    ]
}

enum ValleyAction {
    Preserve,
    Exchange,
}

fn valley_blocks(plus: &[Vec<G>], action: ValleyAction) -> Matrix {
    let zero = vec![vec![G::zero(); 2]; 2];
    let minus;
    let blocks = match action {
        ValleyAction::Preserve => {
            minus = conjugate(plus);
            [(plus, zero.as_slice()), (zero.as_slice(), minus.as_slice())]
        }
        ValleyAction::Exchange => {
            minus = adjoint(plus);
            [(zero.as_slice(), plus), (minus.as_slice(), zero.as_slice())]
        }
    };
    blocks
        .into_iter()
        .flat_map(|(left, right)| {
            left.iter()
                .zip(right)
                .map(|(a, b)| a.iter().chain(b).cloned().collect())
        })
        .collect()
}

fn spin_three_halves_embedding() -> Result<Matrix, KpError> {
    // The weight-one and weight-two tensor sums each have norm squared
    // three. The two middle columns use a 2×2 Gaussian matrix A with
    // A† A = 3I; their amplitudes in those tensor sums are A/3.
    let third = G::from_rational(BigRational::new(1.into(), 3.into()))?;
    let zero = G::zero();
    let low = vec![
        zero.clone(),
        (G::one() + G::imaginary_unit()) * third.clone(),
        third.clone(),
        zero.clone(),
    ];
    let high = vec![
        zero.clone(),
        -third.clone(),
        (G::one() - G::imaginary_unit()) * third,
        zero.clone(),
    ];
    Ok(vec![
        vec![G::one(), zero.clone(), zero.clone(), zero.clone()],
        low.clone(),
        low.clone(),
        high.clone(),
        low,
        high.clone(),
        high,
        vec![zero.clone(), zero.clone(), zero, G::one()],
    ])
}

fn symmetric_cube(embedding: &[Vec<G>], lift: &[Vec<G>], kind: SymmetryKind) -> Matrix {
    let action = kron(&kron(lift, lift), lift);
    let left = adjoint(embedding);
    if matches!(kind, Antiunitary) {
        multiply(&left, &multiply(&action, &conjugate(embedding)))
    } else {
        multiply(&left, &multiply(&action, embedding))
    }
}

fn conjugate(matrix: &[Vec<G>]) -> Matrix {
    matrix
        .iter()
        .map(|row| row.iter().map(G::conjugate).collect())
        .collect()
}

fn adjoint(matrix: &[Vec<G>]) -> Matrix {
    (0..matrix[0].len())
        .map(|index| matrix.iter().map(|row| row[index].conjugate()).collect())
        .collect()
}

fn kron(left: &[Vec<G>], right: &[Vec<G>]) -> Matrix {
    left.iter()
        .flat_map(|left_row| {
            right.iter().map(move |right_row| {
                left_row
                    .iter()
                    .flat_map(|a| right_row.iter().map(move |b| a.clone() * b.clone()))
                    .collect()
            })
        })
        .collect()
}

fn multiply(left: &[Vec<G>], right: &[Vec<G>]) -> Matrix {
    left.iter()
        .map(|row| {
            (0..right[0].len())
                .map(|column| {
                    row.iter()
                        .zip(right)
                        .filter(|(a, r)| !a.is_zero() && !r[column].is_zero())
                        .fold(G::zero(), |sum, (a, r)| sum + a.clone() * r[column].clone())
                })
                .collect()
        })
        .collect()
}
