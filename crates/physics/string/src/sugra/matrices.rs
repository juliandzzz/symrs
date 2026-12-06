//! Exact real Clifford representatives with mostly-plus Lorentz signature.

use std::{array::from_fn, sync::LazyLock};

use num_bigint::{BigInt, BigUint};
use num_rational::BigRational;
use num_traits::Zero;
use symrs_algebra::{RationalFunction, SparseMatrixError, SparseRationalFunctionMatrix};
use thiserror::Error;

const D10_SPINOR_DIM: usize = 16;
const D11_SPINOR_DIM: usize = 32;
const D10_VECTOR_DIM: usize = 10;
const D11_VECTOR_DIM: usize = 11;
const D5_RHO: [u32; 5] = [4, 3, 2, 1, 0];
const HILBERT_DENOMINATOR_POWER: usize = 1 + D5_RHO.len() * (D5_RHO.len() - 1) / 2;
const QUADRATIC_MONOMIALS: usize = D10_SPINOR_DIM * (D10_SPINOR_DIM + 1) / 2;
const CUBIC_MONOMIALS: usize = QUADRATIC_MONOMIALS * (D10_SPINOR_DIM + 2) / 3;

/// The two real chiral blocks of the D10 Clifford generators.
#[derive(Debug)]
pub struct D10SigmaMatrices {
    sigma: [Matrix<D10_SPINOR_DIM>; D10_VECTOR_DIM],
    sigma_tilde: [Matrix<D10_SPINOR_DIM>; D10_VECTOR_DIM],
}

impl D10SigmaMatrices {
    /// The symmetric upper-right chiral blocks, with time component `+I`.
    #[must_use]
    pub const fn sigma(&self) -> &[[[i8; 16]; 16]; 10] {
        &self.sigma
    }

    /// The symmetric lower-left chiral blocks, with time component `-I`.
    #[must_use]
    pub const fn sigma_tilde(&self) -> &[[[i8; 16]; 16]; 10] {
        &self.sigma_tilde
    }
}

/// Real D11 Majorana generators in signature `(-,+,...,+)`.
#[derive(Debug)]
pub struct D11MajoranaMatrices {
    gamma: [Matrix<D11_SPINOR_DIM>; D11_VECTOR_DIM],
}

impl D11MajoranaMatrices {
    /// The matrices Γ^a, in coordinate order starting at the time axis.
    #[must_use]
    pub const fn gamma(&self) -> &[[[i8; 32]; 32]; 11] {
        &self.gamma
    }

    /// The antisymmetric charge conjugation matrix `C = Γ^0`.
    #[must_use]
    pub const fn charge_conjugation(&self) -> &[[i8; 32]; 32] {
        &self.gamma[0]
    }
}

/// A nonzero component of a symmetrized Fierz contraction.
#[derive(Debug, Error, PartialEq, Eq)]
pub enum FierzIdentityError {
    #[error("D10 fundamental Fierz residual {residual} at spinor indices {spinor:?}")]
    D10Fundamental { spinor: [usize; 4], residual: i32 },
    #[error(
        "D11 M2 Fierz residual {residual} at vector index {vector} and spinor indices {spinor:?}"
    )]
    D11M2 {
        vector: usize,
        spinor: [usize; 4],
        residual: i32,
    },
}

/// Exact dimensions computed from the D10 quadratic constraints.
#[derive(Debug, PartialEq, Eq)]
pub struct PureSpinorVerification {
    quadratic_relations: usize,
    cubic_syzygies: usize,
    hilbert_dimensions: [usize; 4],
}

impl PureSpinorVerification {
    /// Dimension of the degree-two part of the constraint ideal.
    #[must_use]
    pub const fn quadratic_relations(&self) -> usize {
        self.quadratic_relations
    }

    /// Dimension of the space of linear-coefficient relations among the quadrics.
    #[must_use]
    pub const fn cubic_syzygies(&self) -> usize {
        self.cubic_syzygies
    }

    /// Dimensions of the quotient ring in degrees zero through three.
    #[must_use]
    pub const fn hilbert_dimensions(&self) -> [usize; 4] {
        self.hilbert_dimensions
    }
}

/// Failure to certify the D10 Hilbert function from its matrix constraints.
#[derive(Debug, Error)]
pub enum PureSpinorVerificationError {
    #[error(transparent)]
    LinearAlgebra(#[from] SparseMatrixError),
    #[error("degree {degree} has matrix-derived dimension {matrix}, but Weyl dimension {weyl}")]
    HilbertMismatch {
        degree: usize,
        matrix: usize,
        weyl: BigUint,
    },
}

/// The paired real D10 chiral Clifford blocks, with vector indices starting at time.
#[must_use]
pub fn d10_sigma_matrices() -> &'static D10SigmaMatrices {
    static MATRICES: LazyLock<D10SigmaMatrices> = LazyLock::new(build_d10_sigma);
    &MATRICES
}

/// The real D11 Majorana generators and charge conjugation matrix.
#[must_use]
pub fn d11_majorana_matrices() -> &'static D11MajoranaMatrices {
    static MATRICES: LazyLock<D11MajoranaMatrices> = LazyLock::new(build_d11_majorana);
    &MATRICES
}

/// Check σ^a_(αβ σ_a,γδ) = 0 by summing the three pairings exactly.
pub fn verify_d10_fundamental_fierz() -> Result<(), FierzIdentityError> {
    let sigma = d10_sigma_matrices().sigma();
    let contract = |alpha: usize, beta: usize, gamma_index: usize, delta: usize| {
        sigma
            .iter()
            .enumerate()
            .map(|(a, s)| {
                metric_sign(a) * i32::from(s[alpha][beta]) * i32::from(s[gamma_index][delta])
            })
            .sum::<i32>()
    };
    if let Some((spinor, residual)) =
        first_quartic_residual::<D10_SPINOR_DIM>(|[alpha, beta, gamma_index, delta]| {
            contract(alpha, beta, gamma_index, delta)
                + contract(alpha, gamma_index, beta, delta)
                + contract(alpha, delta, beta, gamma_index)
        })
    {
        return Err(FierzIdentityError::D10Fundamental { spinor, residual });
    }
    Ok(())
}

/// Check (CΓ^a)_(αβ (CΓ_ab)_γδ) = 0 against all independent components.
///
/// The symmetrization is over the four spinor indices. For distinct vector indices,
/// Γ_ab = Γ_a Γ_b by anticommutation; Γ_aa = 0 by antisymmetry.
pub fn verify_d11_m2_fierz() -> Result<(), FierzIdentityError> {
    let matrices = d11_majorana_matrices();
    let gamma = matrices.gamma();
    let c = matrices.charge_conjugation().map(|row| row.map(i32::from));
    let vectors = gamma.each_ref().map(|g| multiply_32(&c, g));
    for (b, gamma_b) in gamma.iter().enumerate() {
        let two_forms: [_; D11_VECTOR_DIM] = from_fn(|a| {
            if a == b {
                [[0; D11_SPINOR_DIM]; D11_SPINOR_DIM]
            } else {
                let sign = metric_sign(a) * metric_sign(b);
                multiply_32(&vectors[a], gamma_b).map(|row| row.map(|entry| sign * entry))
            }
        });
        let contract = |alpha: usize, beta: usize, gamma_index: usize, delta: usize| {
            vectors
                .iter()
                .zip(&two_forms)
                .map(|(v, t)| v[alpha][beta] * t[gamma_index][delta])
                .sum::<i32>()
        };
        if let Some((spinor, residual)) =
            first_quartic_residual::<D11_SPINOR_DIM>(|[alpha, beta, gamma_index, delta]| {
                contract(alpha, beta, gamma_index, delta)
                    + contract(gamma_index, delta, alpha, beta)
                    + contract(alpha, gamma_index, beta, delta)
                    + contract(beta, delta, alpha, gamma_index)
                    + contract(alpha, delta, beta, gamma_index)
                    + contract(beta, gamma_index, alpha, delta)
            })
        {
            return Err(FierzIdentityError::D11M2 {
                vector: b,
                spinor,
                residual,
            });
        }
    }
    Ok(())
}

/// Sparse coefficients of the ten pure-spinor quadrics `λᵀσ^aλ` in vector order.
/// Each `([i, j], c)` denotes `c λ_i λ_j` with `i <= j`.
/// The pure-spinor cone is taken over ℂ; the positive-definite time
/// quadric excludes nonzero real solutions in this basis.
#[must_use]
pub fn d10_pure_spinor_quadrics() -> [Vec<([usize; 2], i8)>; 10] {
    d10_sigma_matrices().sigma().each_ref().map(|matrix| {
        let mut terms = Vec::new();
        for (i, row) in matrix.iter().enumerate() {
            for (j, &entry) in row.iter().enumerate().skip(i) {
                if entry != 0 {
                    terms.push(([i, j], if i == j { entry } else { 2 * entry }));
                }
            }
        }
        terms
    })
}

/// The degree-`degree` Hilbert dimension of the complex D10 pure-spinor cone.
///
/// This is the Weyl dimension of the Cartan power of a D5 chiral spin weight.
/// For λ = (degree/2,…,degree/2) and ρ = (4,3,2,1,0), the difference-root
/// factors cancel; only the ten sum roots e_i + e_j contribute.
#[must_use]
pub fn d10_pure_spinor_hilbert_dimension(degree: usize) -> BigUint {
    let degree = BigUint::from(degree);
    let mut numerator = BigUint::from(1u8);
    let mut denominator = 1u32;
    for (i, &left) in D5_RHO.iter().enumerate() {
        for &right in &D5_RHO[i + 1..] {
            let shift = left + right;
            numerator *= &degree + shift;
            denominator *= shift;
        }
    }
    numerator / denominator
}

/// The D10 pure-spinor Hilbert series as `(numerator, denominator_power)`.
///
/// Numerator coefficients are in ascending degree; the denominator is
/// `(1 - t)^denominator_power`.
#[must_use]
pub fn d10_pure_spinor_hilbert_series() -> (Vec<BigInt>, usize) {
    let power = HILBERT_DENOMINATOR_POWER;
    let mut numerator: Vec<_> = (0..power)
        .map(|degree| BigInt::from(d10_pure_spinor_hilbert_dimension(degree)))
        .collect();
    // The power-th backward difference is zero wherever every argument
    // lies in the degree-(power - 1) Weyl polynomial, i.e. from `power` on.
    for _ in 0..power {
        for degree in (1..power).rev() {
            let (earlier, current) = numerator.split_at_mut(degree);
            current[0] -= &earlier[degree - 1];
        }
    }
    while numerator.last().is_some_and(Zero::is_zero) {
        numerator.pop();
    }
    (numerator, power)
}

/// Independently certify the degree-two and degree-three Hilbert dimensions.
///
/// Computes exact rational ranks of the quadrics and of their products with the
/// sixteen linear coordinate functions. The latter map's nullity counts cubic
/// syzygies. The ranks are independent of the Cartan-power dimension formula.
pub fn verify_d10_pure_spinor_hilbert()
-> Result<PureSpinorVerification, PureSpinorVerificationError> {
    let quadrics = d10_pure_spinor_quadrics();
    let quadratic_relations = quadratic_rank(&quadrics)?;
    let cubic_rank = cubic_multiplication_rank(&quadrics)?;
    let hilbert_dimensions = [
        1,
        D10_SPINOR_DIM,
        QUADRATIC_MONOMIALS - quadratic_relations,
        CUBIC_MONOMIALS - cubic_rank,
    ];
    for (degree, matrix) in hilbert_dimensions.into_iter().enumerate() {
        let weyl = d10_pure_spinor_hilbert_dimension(degree);
        if weyl != BigUint::from(matrix) {
            return Err(PureSpinorVerificationError::HilbertMismatch {
                degree,
                matrix,
                weyl,
            });
        }
    }
    Ok(PureSpinorVerification {
        quadratic_relations,
        cubic_syzygies: D10_VECTOR_DIM * D10_SPINOR_DIM - cubic_rank,
        hilbert_dimensions,
    })
}

type Matrix<const N: usize> = [[i8; N]; N];
type Quadrics = [Vec<([usize; 2], i8)>; D10_VECTOR_DIM];

fn build_d10_sigma() -> D10SigmaMatrices {
    let octonions = octonion_left_units();
    let sigma = from_fn(|axis| {
        from_fn(|i| {
            from_fn(|j| match axis {
                0 => i8::from(i == j),
                9 => {
                    if i == j {
                        if i < 8 { 1 } else { -1 }
                    } else {
                        0
                    }
                }
                8 => i8::from(i.abs_diff(j) == 8),
                _ if i < 8 && j >= 8 => octonions[axis - 1][i][j - 8],
                _ if i >= 8 && j < 8 => -octonions[axis - 1][i - 8][j],
                _ => 0,
            })
        })
    });
    let mut sigma_tilde = sigma;
    for (i, row) in sigma_tilde[0].iter_mut().enumerate() {
        row[i] = -1;
    }
    D10SigmaMatrices { sigma, sigma_tilde }
}

fn octonion_left_units() -> [Matrix<8>; 7] {
    let mut left = [[[0; 8]; 8]; 7];
    for (i, unit) in (1..=7).zip(&mut left) {
        unit[i][0] = 1;
        unit[0][i] = -1;
    }
    // Oriented Fano lines encode e_a e_b = e_c and its cyclic rotations.
    for [a, b, c] in [
        [1, 2, 3],
        [1, 4, 5],
        [1, 7, 6],
        [2, 4, 6],
        [2, 5, 7],
        [3, 4, 7],
        [3, 6, 5],
    ] {
        for (x, y, z) in [(a, b, c), (b, c, a), (c, a, b)] {
            left[x - 1][z][y] = 1;
            left[x - 1][y][z] = -1;
        }
    }
    left
}

fn build_d11_majorana() -> D11MajoranaMatrices {
    let matrices = d10_sigma_matrices();
    let gamma = from_fn(|axis| {
        from_fn(|i| {
            from_fn(|j| match (i < D10_SPINOR_DIM, j < D10_SPINOR_DIM) {
                (true, false) if axis < D10_VECTOR_DIM => {
                    matrices.sigma()[axis][i][j - D10_SPINOR_DIM]
                }
                (false, true) if axis < D10_VECTOR_DIM => {
                    matrices.sigma_tilde()[axis][i - D10_SPINOR_DIM][j]
                }
                (_, _) if axis == D10_VECTOR_DIM && i == j => {
                    if i < D10_SPINOR_DIM {
                        1
                    } else {
                        -1
                    }
                }
                _ => 0,
            })
        })
    });
    D11MajoranaMatrices { gamma }
}

const fn metric_sign(axis: usize) -> i32 {
    if axis == 0 { -1 } else { 1 }
}

fn first_quartic_residual<const N: usize>(
    residual: impl Fn([usize; 4]) -> i32,
) -> Option<([usize; 4], i32)> {
    for a in 0..N {
        for b in a..N {
            for c in b..N {
                for d in c..N {
                    let indices = [a, b, c, d];
                    let value = residual(indices);
                    if value != 0 {
                        return Some((indices, value));
                    }
                }
            }
        }
    }
    None
}

fn multiply_32(left: &[[i32; 32]; 32], right: &Matrix<32>) -> [[i32; 32]; 32] {
    let mut product = [[0; 32]; 32];
    for (target, row) in product.iter_mut().zip(left) {
        for (&coefficient, right_row) in row.iter().zip(right) {
            if coefficient != 0 {
                for (entry, &rhs) in target.iter_mut().zip(right_row) {
                    *entry += coefficient * i32::from(rhs);
                }
            }
        }
    }
    product
}

fn quadratic_rank(quadrics: &Quadrics) -> Result<usize, SparseMatrixError> {
    let entries = quadrics.iter().enumerate().flat_map(|(column, terms)| {
        terms.iter().map(move |&([i, j], coefficient)| {
            (quadratic_index(i, j), column, rational(coefficient))
        })
    });
    SparseRationalFunctionMatrix::from_triplets(QUADRATIC_MONOMIALS, D10_VECTOR_DIM, entries)?
        .rank()
}

fn cubic_multiplication_rank(quadrics: &Quadrics) -> Result<usize, SparseMatrixError> {
    let entries = quadrics.iter().enumerate().flat_map(|(a, terms)| {
        (0..D10_SPINOR_DIM).flat_map(move |variable| {
            let column = a * D10_SPINOR_DIM + variable;
            terms.iter().map(move |&([i, j], coefficient)| {
                let mut factors = [i, j, variable];
                factors.sort_unstable();
                let [i, j, k] = factors;
                let row = quadratic_index(i, j) + k * (k + 1) * (k + 2) / 6;
                (row, column, rational(coefficient))
            })
        })
    });
    SparseRationalFunctionMatrix::from_triplets(
        CUBIC_MONOMIALS,
        D10_VECTOR_DIM * D10_SPINOR_DIM,
        entries,
    )?
    .rank()
}

const fn quadratic_index(i: usize, j: usize) -> usize {
    // There are j(j + 1)/2 monomials whose largest index is strictly below j.
    i + j * (j + 1) / 2
}

fn rational(coefficient: i8) -> RationalFunction {
    RationalFunction::from_rational(BigRational::from_integer(BigInt::from(coefficient)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn d10_chiral_blocks_are_symmetric_and_satisfy_clifford_relations() {
        let matrices = d10_sigma_matrices();
        for sigma in matrices.sigma().iter().chain(matrices.sigma_tilde()) {
            assert_symmetric(&sigma.map(|row| row.map(i32::from)));
        }
        let upper = matrices.sigma().map(|m| m.map(|row| row.map(i32::from)));
        let lower = matrices
            .sigma_tilde()
            .map(|m| m.map(|row| row.map(i32::from)));
        for (a, sigma_a) in upper.iter().enumerate() {
            for (b, sigma_b) in upper.iter().enumerate() {
                assert_clifford_pair(
                    a,
                    b,
                    &multiply(sigma_a, &lower[b]),
                    &multiply(sigma_b, &lower[a]),
                );
                assert_clifford_pair(
                    a,
                    b,
                    &multiply(&lower[a], sigma_b),
                    &multiply(&lower[b], sigma_a),
                );
            }
        }
    }

    #[test]
    fn d11_majorana_clifford_and_bilinear_symmetries_hold() {
        let matrices = d11_majorana_matrices();
        let charge = matrices.charge_conjugation().map(|row| row.map(i32::from));
        let gamma = matrices.gamma().map(|m| m.map(|row| row.map(i32::from)));
        for (i, row) in charge.iter().enumerate() {
            for (j, &entry) in row.iter().enumerate() {
                assert_eq!(entry, -charge[j][i], "C at ({i},{j})");
            }
        }
        let vectors = gamma.each_ref().map(|g| multiply(&charge, g));
        for (a, gamma_a) in gamma.iter().enumerate() {
            assert_symmetric(&vectors[a]);
            for (b, gamma_b) in gamma.iter().enumerate().skip(a) {
                assert_clifford_pair(
                    a,
                    b,
                    &multiply(gamma_a, gamma_b),
                    &multiply(gamma_b, gamma_a),
                );
                let forward = multiply(&vectors[a], gamma_b);
                let reverse = multiply(&vectors[b], gamma_a);
                assert_symmetric::<32>(&from_fn(|i| from_fn(|j| forward[i][j] - reverse[i][j])));
            }
        }
    }

    #[test]
    fn d10_fundamental_fierz_identity_holds() {
        assert_eq!(verify_d10_fundamental_fierz(), Ok(()));
    }

    #[test]
    fn d11_m2_fierz_identity_holds() {
        assert_eq!(verify_d11_m2_fierz(), Ok(()));
    }

    #[test]
    fn pure_spinor_quadrics_equal_the_matrix_bilinears() {
        let lambda = [-3, 5, 2, -1, 7, 0, 4, 12, 9, -5, 3, 3, -6, -2, 1, 2];
        let quadrics = d10_pure_spinor_quadrics();
        for (quadric, sigma) in quadrics.iter().zip(d10_sigma_matrices().sigma()) {
            let mut direct = 0;
            for (i, row) in sigma.iter().enumerate() {
                for (j, &coefficient) in row.iter().enumerate() {
                    direct += lambda[i] * i32::from(coefficient) * lambda[j];
                }
            }
            let sparse = quadric
                .iter()
                .map(|&([i, j], c)| lambda[i] * i32::from(c) * lambda[j])
                .sum::<i32>();
            assert_eq!(sparse, direct);
        }
    }

    #[test]
    fn pure_spinor_hilbert_coefficients_and_syzygies_are_certified() {
        let checked = verify_d10_pure_spinor_hilbert()
            .expect("matrix-derived ranks should agree with Weyl dimensions");
        assert_eq!(checked.hilbert_dimensions(), [1, 16, 126, 672]);
        assert_eq!(checked.quadratic_relations(), 10);
        assert_eq!(checked.cubic_syzygies(), 16);
        for (offset, expected) in [2772u32, 9504, 28314].into_iter().enumerate() {
            assert_eq!(
                d10_pure_spinor_hilbert_dimension(offset + 4),
                BigUint::from(expected)
            );
        }
        let previous = usize::MAX - 1;
        let n = BigUint::from(previous);
        assert_eq!(
            d10_pure_spinor_hilbert_dimension(usize::MAX) * (&n + 1u32) * (&n + 3u32),
            d10_pure_spinor_hilbert_dimension(previous) * (&n + 6u32) * (&n + 8u32),
        );
    }

    #[test]
    fn d10_hilbert_series_has_the_pure_spinor_numerator_and_pole_order() {
        let (numerator, power) = d10_pure_spinor_hilbert_series();
        assert_eq!(numerator, [1, 5, 5, 1].map(BigInt::from));
        assert_eq!(power, 11);
    }

    fn assert_symmetric<const N: usize>(matrix: &[[i32; N]; N]) {
        for (i, row) in matrix.iter().enumerate() {
            for (j, &entry) in row.iter().enumerate() {
                assert_eq!(entry, matrix[j][i], "at ({i},{j})");
            }
        }
    }

    fn assert_clifford_pair<const N: usize>(
        a: usize,
        b: usize,
        forward: &[[i32; N]; N],
        reverse: &[[i32; N]; N],
    ) {
        for (i, row) in forward.iter().enumerate() {
            for (j, &entry) in row.iter().enumerate() {
                let expected = if a == b && i == j {
                    if a == 0 { -2 } else { 2 }
                } else {
                    0
                };
                assert_eq!(
                    entry + reverse[i][j],
                    expected,
                    "Clifford pair ({a},{b}) at ({i},{j})"
                );
            }
        }
    }

    fn multiply<const N: usize>(left: &[[i32; N]; N], right: &[[i32; N]; N]) -> [[i32; N]; N] {
        from_fn(|i| from_fn(|j| (0..N).map(|k| left[i][k] * right[k][j]).sum()))
    }
}
