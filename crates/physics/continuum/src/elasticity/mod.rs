//! Exact linear elasticity in three Cartesian dimensions.
//!
//! The Voigt pair order is `(xx, yy, zz, yz, xz, xy)`. Engineering coordinates
//! double the off-diagonal strains and leave the stresses unscaled. Kelvin–Mandel
//! coordinates instead scale both off-diagonal stresses and strains by `√2`,
//! so the usual dot product represents the tensor double contraction.

use std::array;
use std::collections::BTreeMap;

use num_rational::BigRational;
use symrs::DifferentiationError;
use symrs_core::{Expr, Symbol};
use thiserror::Error;

use crate::symbolic::{diff, integer, is_zero, normalize, ratio};

mod materials;

pub use materials::{
    AcousticMode, CubicDirection, CubicElasticity, LameParameters, OrthotropicElasticity,
    TransverselyIsotropicElasticity, YoungPoissonParameters,
};

/// A second-order Cartesian tensor, indexed as `[i][j]`.
pub type Tensor2 = [[Expr; 3]; 3];

/// A fourth-order Cartesian tensor, indexed as `[i][j][k][l]`.
pub type Tensor4 = [[[[Expr; 3]; 3]; 3]; 3];

/// A six-by-six matrix in the pair order `(xx, yy, zz, yz, xz, xy)`.
pub type VoigtMatrix = [[Expr; 6]; 6];

/// An elasticity operation could not be completed.
#[derive(Clone, Debug, Error, PartialEq, Eq)]
#[non_exhaustive]
pub enum ElasticityError {
    /// A fourth-order tensor component did not match its symmetry representative.
    #[error(
        "could not establish elastic symmetry between tensor components {indices:?} and {representative:?}"
    )]
    TensorSymmetry {
        /// Indices of the supplied component.
        indices: [usize; 4],
        /// Indices of the representative of its symmetry orbit.
        representative: [usize; 4],
    },
    /// The supplied Voigt or Kelvin–Mandel matrix could not be proved symmetric.
    #[error(
        "could not establish symmetry between matrix entries ({row}, {column}) and ({column}, {row})"
    )]
    MatrixSymmetry {
        /// Upper-triangle row index.
        row: usize,
        /// Upper-triangle column index.
        column: usize,
    },
    /// The stiffness has an identically zero determinant.
    #[error("the stiffness matrix is singular")]
    SingularStiffness,
    /// An isotropic parameter conversion has a zero denominator.
    #[error("the isotropic parameter conversion has a zero denominator")]
    SingularIsotropicParameters,
    /// The three spatial coordinates and time must be distinct symbols.
    #[error("the three spatial coordinates and time must be distinct symbols")]
    RepeatedCoordinates,
    /// The three stress-compatibility coordinates must be distinct symbols.
    #[error("the three stress-compatibility coordinates must be distinct symbols")]
    RepeatedCompatibilityCoordinates,
    /// The Beltrami–Michell formula requires a Poisson ratio different from `-1`.
    #[error("the Beltrami–Michell formula requires a Poisson ratio different from -1")]
    SingularPoissonRatio,
    /// The symbolic derivative could not be computed.
    #[error(transparent)]
    Differentiate(#[from] DifferentiationError),
}

/// A stiffness tensor satisfying both minor symmetries and the major symmetry.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Stiffness {
    voigt: VoigtMatrix,
}

/// A compliance tensor satisfying both minor symmetries and the major symmetry.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Compliance {
    numerator: VoigtMatrix,
    denominator: Expr,
}

impl Stiffness {
    /// Compresses `C_ijkl = C_jikl = C_ijlk = C_klij` into engineering Voigt form.
    /// All input domain conditions are preserved.
    ///
    /// # Errors
    /// Returns [`ElasticityError::TensorSymmetry`] if a required equality cannot be proved.
    pub fn from_tensor(tensor: &Tensor4) -> Result<Self, ElasticityError> {
        let mut voigt = symmetric_matrix(|row, column| {
            let (i, j) = PAIRS[row];
            let (k, l) = PAIRS[column];
            tensor[i][j][k][l].clone()
        });
        for (i, first) in tensor.iter().enumerate() {
            for (j, second) in first.iter().enumerate() {
                for (k, third) in second.iter().enumerate() {
                    for (l, value) in third.iter().enumerate() {
                        let row = pair_index(i, j);
                        let column = pair_index(k, l);
                        if !same_value(value, &voigt[row][column]) {
                            let (a, b) = PAIRS[row.min(column)];
                            let (c, d) = PAIRS[row.max(column)];
                            return Err(ElasticityError::TensorSymmetry {
                                indices: [i, j, k, l],
                                representative: [a, b, c, d],
                            });
                        }
                    }
                }
            }
        }
        let conditions = tensor
            .iter()
            .flatten()
            .flatten()
            .flatten()
            .flat_map(|value| value.domain_conditions().iter().cloned());
        for value in voigt.iter_mut().flatten() {
            *value = value.with_conditions(conditions.clone());
        }
        Ok(Self { voigt })
    }

    /// Constructs stiffness from a symmetric engineering Voigt matrix.
    ///
    /// # Errors
    /// Returns [`ElasticityError::MatrixSymmetry`] if symmetry cannot be proved.
    pub fn from_voigt(voigt: VoigtMatrix) -> Result<Self, ElasticityError> {
        Ok(Self {
            voigt: checked_symmetric_matrix(&voigt)?,
        })
    }

    /// Constructs stiffness from a symmetric Kelvin–Mandel matrix.
    ///
    /// # Errors
    /// Returns [`ElasticityError::MatrixSymmetry`] if symmetry cannot be proved.
    pub fn from_kelvin_mandel(kelvin: VoigtMatrix) -> Result<Self, ElasticityError> {
        let kelvin = checked_symmetric_matrix(&kelvin)?;
        Ok(Self {
            voigt: scale_shears(&kelvin, inverse_sqrt_two(), ratio(1, 2)),
        })
    }

    /// Borrows the engineering matrix mapping engineering strain to Voigt stress.
    pub fn voigt(&self) -> &VoigtMatrix {
        &self.voigt
    }

    /// Returns the stiffness matrix in the orthonormal Kelvin–Mandel basis.
    pub fn kelvin_mandel(&self) -> VoigtMatrix {
        scale_shears(&self.voigt, sqrt_two(), integer(2))
    }

    /// Expands the tensor into all Cartesian components.
    pub fn tensor(&self) -> Tensor4 {
        expand_pairs(|row, column| self.voigt[row][column].clone())
    }

    /// Returns the stress `C_ijkl ε_kl`; an antisymmetric input part contributes zero.
    pub fn stress(&self, strain: &Tensor2) -> Tensor2 {
        apply_tensor(|row, column| self.voigt[row][column].clone(), strain)
    }

    /// Inverts engineering stiffness without divisions by intermediate pivots.
    /// The result is exact on the input domain with the additional condition
    /// that the stiffness determinant is nonzero.
    ///
    /// # Errors
    /// Returns [`ElasticityError::SingularStiffness`] if the determinant is recognized as zero.
    pub fn compliance(&self) -> Result<Compliance, ElasticityError> {
        // An adjugate needs only det(C) ≠ 0, not the extra symbolic pivot
        // assumptions of generic elimination.
        let mut minors = BTreeMap::new();
        let determinant = normalize(&minor(&self.voigt, ALL_PAIRS, ALL_PAIRS, &mut minors));
        if determinant.is_zero() {
            return Err(ElasticityError::SingularStiffness);
        }
        let numerator = symmetric_matrix(|row, column| {
            let cofactor = minor(
                &self.voigt,
                ALL_PAIRS ^ (1 << column),
                ALL_PAIRS ^ (1 << row),
                &mut minors,
            );
            alternating_sign(row + column) * cofactor
        });
        Ok(Compliance {
            numerator,
            denominator: determinant,
        })
    }

    /// Returns the full tensor residual `C_ijmn S_mnkl − (δ_ik δ_jl + δ_il δ_jk)/2`.
    /// A zero residual certifies both inverse contractions by major symmetry.
    /// Nonzero-looking expressions can be inconclusive under bounded simplification.
    pub fn compliance_residual(&self, compliance: &Compliance) -> Tensor4 {
        let reciprocal = compliance.reciprocal();
        let residual: VoigtMatrix = matrix(|row, column| {
            let product =
                Expr::add((0..6).map(|p| &self.voigt[row][p] * &compliance.numerator[p][column]));
            let identity = if row == column {
                compliance.denominator.clone()
            } else {
                integer(0)
            };
            // Normalize the numerator before dividing so polynomial stiffnesses
            // require only polynomial cancellation, even at full anisotropy.
            let numerator = normalize(&(product - identity));
            Expr::mul([numerator, reciprocal.clone(), ratio(1, pair_weight(column))])
        });
        expand_pairs(|row, column| residual[row][column].clone())
    }

    /// Computes the Christoffel (acoustic) tensor `Γ_ik = C_ijkl n_j n_l`.
    /// Supply a unit direction for eigenvalues in units of density times speed squared.
    pub fn christoffel(&self, direction: &[Expr; 3]) -> Tensor2 {
        matrix(|i, k| {
            Expr::add(direction.iter().enumerate().flat_map(|(j, n_j)| {
                direction.iter().enumerate().map(move |(l, n_l)| {
                    Expr::mul([
                        self.voigt[pair_index(i, j)][pair_index(k, l)].clone(),
                        n_j.clone(),
                        n_l.clone(),
                    ])
                })
            }))
        })
    }

    /// Computes `ρ ∂²_t u − div(C : sym ∇u) − f` in Cartesian coordinates.
    ///
    /// `f` is a force per unit volume. For homogeneous isotropic stiffness this
    /// is the Navier–Cauchy residual `ρ u_tt − μ ∆u − (λ+μ) ∇div u − f`.
    /// Spatially varying stiffness coefficients are differentiated in the flux.
    ///
    /// # Errors
    /// Returns [`ElasticityError::RepeatedCoordinates`] for duplicate coordinates,
    /// or [`ElasticityError::Differentiate`] if a derivative is unsupported.
    pub fn navier_cauchy_residual(
        &self,
        displacement: &[Expr; 3],
        coordinates: &[Symbol; 3],
        time: &Symbol,
        density: &Expr,
        body_force: &[Expr; 3],
    ) -> Result<[Expr; 3], ElasticityError> {
        if coordinates
            .iter()
            .enumerate()
            .any(|(i, x)| x == time || coordinates[..i].contains(x))
        {
            return Err(ElasticityError::RepeatedCoordinates);
        }
        let stress = self.stress(&displacement_gradient(displacement, coordinates)?);
        let mut residual = array::from_fn(|_| integer(0));
        for (i, output) in residual.iter_mut().enumerate() {
            let divergence = stress[i].iter().zip(coordinates).try_fold(
                integer(0),
                |sum, (entry, coordinate)| {
                    Ok::<_, DifferentiationError>(sum + diff(entry, coordinate)?)
                },
            )?;
            let acceleration = diff(&diff(&displacement[i], time)?, time)?;
            *output = normalize(&(density * acceleration - divergence - &body_force[i]));
        }
        Ok(residual)
    }

    fn from_symmetric_voigt(voigt: VoigtMatrix) -> Self {
        let conditions = voigt
            .iter()
            .flatten()
            .flat_map(|value| value.domain_conditions().iter().cloned());
        Self {
            voigt: matrix(|row, column| voigt[row][column].with_conditions(conditions.clone())),
        }
    }
}

impl Compliance {
    /// Constructs compliance from a symmetric engineering Voigt matrix.
    ///
    /// # Errors
    /// Returns [`ElasticityError::MatrixSymmetry`] if symmetry cannot be proved.
    pub fn from_voigt(voigt: VoigtMatrix) -> Result<Self, ElasticityError> {
        Ok(Self {
            numerator: checked_symmetric_matrix(&voigt)?,
            denominator: integer(1),
        })
    }

    /// Returns the matrix mapping Voigt stress to engineering strain.
    pub fn voigt(&self) -> VoigtMatrix {
        let reciprocal = self.reciprocal();
        symmetric_matrix(|row, column| &self.numerator[row][column] * &reciprocal)
    }

    /// Returns the compliance matrix in the orthonormal Kelvin–Mandel basis.
    pub fn kelvin_mandel(&self) -> VoigtMatrix {
        scale_shears(&self.voigt(), inverse_sqrt_two(), ratio(1, 2))
    }

    /// Expands the compliance into all Cartesian components.
    /// Each engineering entry is divided by two for each shear index it carries.
    pub fn tensor(&self) -> Tensor4 {
        let reciprocal = self.reciprocal();
        expand_pairs(|row, column| self.tensor_numerator(row, column) * &reciprocal)
    }

    /// Returns the strain `S_ijkl σ_kl`; an antisymmetric input part contributes zero.
    pub fn strain(&self, stress: &Tensor2) -> Tensor2 {
        let reciprocal = self.reciprocal();
        apply_tensor(|row, column| self.tensor_numerator(row, column), stress)
            .map(|row| row.map(|entry| entry * &reciprocal))
    }

    fn reciprocal(&self) -> Expr {
        Expr::pow(self.denominator.clone(), -1).expect("compliance excludes zero denominators")
    }

    fn tensor_numerator(&self, row: usize, column: usize) -> Expr {
        &self.numerator[row][column] * ratio(1, pair_weight(row) * pair_weight(column))
    }
}

const PAIRS: [(usize, usize); 6] = [(0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1)];
const ALL_PAIRS: u8 = (1 << PAIRS.len()) - 1;

fn pair_index(i: usize, j: usize) -> usize {
    const INDEX: [[usize; 3]; 3] = [[0, 5, 4], [5, 1, 3], [4, 3, 2]];
    INDEX[i][j]
}

fn pair_weight(pair: usize) -> i64 {
    if pair < 3 { 1 } else { 2 }
}

fn matrix<const N: usize>(mut entry: impl FnMut(usize, usize) -> Expr) -> [[Expr; N]; N] {
    array::from_fn(|row| array::from_fn(|column| entry(row, column)))
}

fn symmetric_matrix(mut upper_entry: impl FnMut(usize, usize) -> Expr) -> VoigtMatrix {
    let mut result = matrix(|_, _| integer(0));
    for row in 0..6 {
        for column in row..6 {
            let value = upper_entry(row, column);
            result[row][column] = value.clone();
            result[column][row] = value;
        }
    }
    result
}

fn same_value(left: &Expr, right: &Expr) -> bool {
    left == right || is_zero(&(left - right))
}

fn checked_symmetric_matrix(input: &VoigtMatrix) -> Result<VoigtMatrix, ElasticityError> {
    for (row, entries) in input.iter().enumerate() {
        for (column, entry) in entries.iter().enumerate().skip(row + 1) {
            if !same_value(entry, &input[column][row]) {
                return Err(ElasticityError::MatrixSymmetry { row, column });
            }
        }
    }
    let conditions = input
        .iter()
        .flatten()
        .flat_map(|value| value.domain_conditions().iter().cloned());
    Ok(symmetric_matrix(|row, column| {
        input[row][column].with_conditions(conditions.clone())
    }))
}

fn sqrt_two() -> Expr {
    Expr::pow_rational(integer(2), BigRational::new(1.into(), 2.into()))
        .expect("the positive integer 2 has a real square root")
}

fn inverse_sqrt_two() -> Expr {
    sqrt_two() * ratio(1, 2)
}

fn scale_shears(voigt: &VoigtMatrix, one_shear: Expr, two_shears: Expr) -> VoigtMatrix {
    let factors = [integer(1), one_shear, two_shears];
    symmetric_matrix(|row, column| {
        let count = usize::from(row >= 3) + usize::from(column >= 3);
        &voigt[row][column] * &factors[count]
    })
}

fn expand_pairs(entry: impl Fn(usize, usize) -> Expr) -> Tensor4 {
    array::from_fn(|i| array::from_fn(|j| matrix(|k, l| entry(pair_index(i, j), pair_index(k, l)))))
}

fn apply_tensor(entry: impl Fn(usize, usize) -> Expr, input: &Tensor2) -> Tensor2 {
    let input_pairs = PAIRS.map(|(i, j)| {
        if i == j {
            input[i][j].clone()
        } else {
            &input[i][j] + &input[j][i]
        }
    });
    let output: [Expr; 6] = array::from_fn(|row| {
        Expr::add(
            input_pairs
                .iter()
                .enumerate()
                .map(|(column, value)| entry(row, column) * value),
        )
    });
    matrix(|i, j| output[pair_index(i, j)].clone())
}

fn minor(
    matrix: &VoigtMatrix,
    rows: u8,
    columns: u8,
    cache: &mut BTreeMap<(u8, u8), Expr>,
) -> Expr {
    if rows == 0 {
        return integer(1);
    }
    // The source is major-symmetric, so a minor and its transpose have the same determinant.
    let (rows, columns) = (rows.min(columns), rows.max(columns));
    if let Some(value) = cache.get(&(rows, columns)) {
        return value.clone();
    }
    let row = rows.trailing_zeros() as usize;
    let rest = rows ^ (1 << row);
    let determinant = Expr::add(
        (0..6)
            .filter(|column| columns & (1 << column) != 0)
            .enumerate()
            .filter_map(|(position, column)| {
                let entry = &matrix[row][column];
                if entry.is_zero() {
                    return None;
                }
                let subminor = minor(matrix, rest, columns ^ (1 << column), cache);
                Some(Expr::mul([
                    alternating_sign(position),
                    entry.clone(),
                    subminor,
                ]))
            }),
    );
    cache.insert((rows, columns), determinant.clone());
    determinant
}

fn alternating_sign(position: usize) -> Expr {
    integer(if position.is_multiple_of(2) { 1 } else { -1 })
}

fn displacement_gradient(
    displacement: &[Expr; 3],
    coordinates: &[Symbol; 3],
) -> Result<Tensor2, DifferentiationError> {
    let mut gradient = matrix(|_, _| integer(0));
    for (row, component) in gradient.iter_mut().zip(displacement) {
        for (entry, coordinate) in row.iter_mut().zip(coordinates) {
            *entry = diff(component, coordinate)?;
        }
    }
    Ok(gradient)
}

/// Computes the Beltrami–Michell compatibility residual of a stress field.
///
/// The result entry `(i, j)` is `Δσ_ij + ∂_i∂_j tr σ / (1 + ν)` for a
/// homogeneous isotropic solid with zero body force. The input stress must
/// already satisfy equilibrium separately; this routine tests compatibility
/// only. A zero tensor certifies compatibility on the source domain.
///
/// # Errors
///
/// Returns [`ElasticityError::RepeatedCompatibilityCoordinates`] unless the
/// three coordinates are pairwise distinct, and
/// [`ElasticityError::SingularPoissonRatio`] for `ν = -1`.
pub fn beltrami_michell_residual(
    stress: &Tensor2,
    coordinates: &[Symbol; 3],
    poisson_ratio: &Expr,
) -> Result<Tensor2, ElasticityError> {
    if coordinates
        .iter()
        .enumerate()
        .any(|(index, coordinate)| coordinates[..index].contains(coordinate))
    {
        return Err(ElasticityError::RepeatedCompatibilityCoordinates);
    }
    let trace = &stress[0][0] + &stress[1][1] + &stress[2][2];
    let reciprocal = Expr::pow(normalize(&(integer(1) + poisson_ratio)), -1)
        .map_err(|_| ElasticityError::SingularPoissonRatio)?;
    let mut residual = array::from_fn(|_| array::from_fn(|_| integer(0)));
    for (i, row) in residual.iter_mut().enumerate() {
        for (j, entry) in row.iter_mut().enumerate() {
            let laplacian = coordinates.iter().try_fold(integer(0), |sum, coordinate| {
                Ok::<_, DifferentiationError>(
                    sum + diff(&diff(&stress[i][j], coordinate)?, coordinate)?,
                )
            })?;
            let mixed = &reciprocal * diff(&diff(&trace, &coordinates[i])?, &coordinates[j])?;
            *entry = normalize(&(laplacian + mixed));
        }
    }
    Ok(residual)
}

#[cfg(test)]
mod tests {
    use symrs::PredicateDecision;
    use symrs_core::{DomainCondition, sym};

    use super::*;

    #[test]
    fn tensor_and_kelvin_round_trips_preserve_normal_shear_couplings() {
        let voigt = symmetric_matrix(|row, column| integer((1 + 6 * row + column) as i64));
        let stiffness = Stiffness::from_voigt(voigt.clone()).unwrap();
        let tensor = stiffness.tensor();
        assert_eq!(tensor[1][2][0][0], integer(4));
        assert_eq!(tensor[2][1][0][0], integer(4));
        assert_eq!(tensor[0][0][1][2], integer(4));
        assert_eq!(Stiffness::from_tensor(&tensor).unwrap(), stiffness);

        let kelvin = stiffness.kelvin_mandel();
        assert_eq!(kelvin[0][0], integer(1));
        assert_eq!(kelvin[0][3], integer(4) * sqrt_two());
        assert_eq!(kelvin[3][5], &voigt[3][5] * integer(2));
        assert_eq!(
            Stiffness::from_kelvin_mandel(kelvin.clone()).unwrap(),
            stiffness
        );

        let strain = [
            [integer(1), integer(0), integer(0)],
            [integer(0), integer(0), integer(2)],
            [integer(0), integer(2), integer(0)],
        ];
        let stress = stiffness.stress(&strain);
        assert_eq!(stress[0][0], integer(17));
        assert_eq!(stress[1][2], integer(92));
        let energy_from_tensors = &stress[0][0] + integer(4) * &stress[1][2];
        let kelvin_shear = integer(2) * sqrt_two();
        let energy_from_kelvin = &kelvin[0][0]
            + integer(2) * &kelvin_shear * &kelvin[0][3]
            + &kelvin_shear * &kelvin_shear * &kelvin[3][3];
        assert_eq!(energy_from_tensors, energy_from_kelvin);
    }

    #[test]
    fn rejects_non_symmetric_tensor_and_matrix_inputs() {
        let stiffness = diagonal_stiffness(1);
        for [i, j, k, l] in [[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0]] {
            let mut tensor = stiffness.tensor();
            tensor[i][j][k][l] = integer(42);
            assert!(matches!(
                Stiffness::from_tensor(&tensor),
                Err(ElasticityError::TensorSymmetry { .. })
            ));
        }
        let mut voigt = stiffness.voigt().clone();
        voigt[5][0] = integer(1);
        let error = ElasticityError::MatrixSymmetry { row: 0, column: 5 };
        assert_eq!(Stiffness::from_voigt(voigt.clone()), Err(error.clone()));
        assert_eq!(
            Stiffness::from_kelvin_mandel(voigt.clone()),
            Err(error.clone())
        );
        assert_eq!(Compliance::from_voigt(voigt), Err(error));
    }

    #[test]
    fn tensor_compression_proves_equal_values_and_keeps_source_guards() {
        let x = sym("x");
        let guard = DomainCondition::NonZero(sym("a"));
        let stiffness = CubicElasticity {
            c11: integer(2),
            c12: integer(1),
            c44: Expr::pow(&x + integer(1), 2).unwrap(),
        }
        .stiffness();
        let mut cartesian = stiffness.tensor();
        cartesian[1][0][1][0] =
            (&x * &x + integer(2) * &x + integer(1)).with_domain_condition(guard.clone());
        let result = Stiffness::from_tensor(&cartesian).unwrap();
        assert!(
            result
                .voigt()
                .iter()
                .flatten()
                .all(|entry| entry.domain_conditions() == [guard.clone()])
        );
        let compliance = result.compliance().unwrap();
        assert!(
            compliance
                .voigt()
                .iter()
                .flatten()
                .all(|entry| entry.domain_conditions().contains(&guard))
        );
    }

    #[test]
    fn inverse_handles_zero_pivot_without_excluding_a_nonsingular_fiber() {
        let a = sym("a");
        let stiffness =
            Stiffness::from_voigt(symmetric_matrix(|row, column| match (row, column) {
                (0, 0) => a.clone(),
                (0, 5) => integer(1),
                (5, 5) => integer(0),
                _ => integer(i64::from(row == column)),
            }))
            .unwrap();
        let compliance = stiffness.compliance().unwrap();
        assert_eq!(compliance.voigt()[0][0], integer(0));
        assert_eq!(compliance.voigt()[5][0], integer(1));
        assert_eq!(compliance.voigt()[5][5], -&a);
        assert_eq!(compliance.tensor()[0][1][0][0], ratio(1, 2));
        assert_eq!(compliance.tensor()[0][1][1][0], -&a * ratio(1, 4));
        assert_eq!(compliance.kelvin_mandel()[0][5], sqrt_two() * ratio(1, 2));
        assert_eq!(compliance.kelvin_mandel()[5][5], -&a * ratio(1, 2));
        assert_inverse_contraction(&stiffness, &compliance);
        let strain = matrix(|i, j| integer((i + j + 1) as i64));
        let recovered = compliance.strain(&stiffness.stress(&strain));
        for (actual, expected) in recovered.iter().flatten().zip(strain.iter().flatten()) {
            assert!(is_zero(&(actual - expected)));
        }
    }

    #[test]
    fn dense_coupled_stiffness_inverts_in_both_bases() {
        let voigt = symmetric_matrix(|row, column| {
            integer(if row == column {
                32
            } else {
                (1 + row + column) as i64
            })
        });
        let stiffness = Stiffness::from_voigt(voigt).unwrap();
        let compliance = stiffness.compliance().unwrap();
        assert_inverse_contraction(&stiffness, &compliance);
        let c = stiffness.kelvin_mandel();
        let s = compliance.kelvin_mandel();
        for (i, row) in c.iter().enumerate() {
            for j in 0..6 {
                assert_eq!(
                    Expr::add(row.iter().zip(&s).map(|(c, s)| c * &s[j])),
                    integer(i64::from(i == j)),
                );
            }
        }
    }

    #[test]
    fn full_anisotropic_symbolic_inverse_clears_the_common_denominator() {
        let voigt = symmetric_matrix(|row, column| sym(&format!("c_{row}_{column}")));
        let stiffness = Stiffness::from_voigt(voigt).unwrap();
        let compliance = stiffness.compliance().unwrap();
        let residual = stiffness.compliance_residual(&compliance);
        for entry in residual.iter().flatten().flatten().flatten() {
            assert!(entry.is_zero());
            assert!(matches!(
                entry.domain_conditions(),
                [DomainCondition::NonZero(_)]
            ));
        }
    }

    #[test]
    fn symbolic_inverse_has_guard_and_exact_tensor_contraction() {
        let cubic = CubicElasticity {
            c11: sym("a"),
            c12: sym("b"),
            c44: sym("g"),
        };
        let stiffness = cubic.stiffness();
        let compliance = stiffness.compliance().unwrap();
        for entry in compliance.voigt().iter().flatten() {
            assert!(
                entry
                    .domain_conditions()
                    .iter()
                    .any(|guard| matches!(guard, DomainCondition::NonZero(_)))
            );
        }
        assert_inverse_contraction(&stiffness, &compliance);
        let wrong = diagonal_stiffness(1).compliance().unwrap();
        assert_eq!(stiffness.compliance_residual(&wrong)[1][1][0][0], sym("b"));
    }

    #[test]
    fn rejects_symbolically_singular_stiffness_without_dividing_by_zero() {
        let a = sym("a");
        let stiffness = CubicElasticity {
            c11: a.clone(),
            c12: a,
            c44: integer(1),
        }
        .stiffness();
        assert_eq!(
            stiffness.compliance(),
            Err(ElasticityError::SingularStiffness)
        );
    }

    #[test]
    fn isotropic_conversions_are_exact_and_singular_values_are_rejected() {
        let lame = LameParameters {
            lambda: integer(2),
            mu: integer(3),
        };
        let engineering = lame.to_young_poisson().unwrap();
        assert_eq!(engineering.young_modulus, ratio(36, 5));
        assert_eq!(engineering.poisson_ratio, ratio(1, 5));
        assert_eq!(engineering.to_lame().unwrap(), lame);
        let symbolic = LameParameters {
            lambda: sym("lambda"),
            mu: sym("mu"),
        };
        let round_trip = symbolic.to_young_poisson().unwrap().to_lame().unwrap();
        assert!(is_zero(&(round_trip.lambda - symbolic.lambda)));
        assert!(is_zero(&(round_trip.mu - symbolic.mu)));
        for nu in [ratio(1, 2), integer(-1)] {
            let engineering = YoungPoissonParameters {
                young_modulus: integer(3),
                poisson_ratio: nu,
            };
            assert_eq!(
                engineering.to_lame(),
                Err(ElasticityError::SingularIsotropicParameters)
            );
        }
        let degenerate = LameParameters {
            lambda: integer(2),
            mu: integer(-2),
        };
        assert_eq!(
            degenerate.to_young_poisson(),
            Err(ElasticityError::SingularIsotropicParameters)
        );
    }

    #[test]
    fn cubic_born_criteria_are_strict_and_do_not_guess_symbolic_signs() {
        let stable = CubicElasticity {
            c11: integer(4),
            c12: integer(1),
            c44: integer(2),
        };
        assert_eq!(stable.born_margins(), [integer(2), integer(3), integer(6)]);
        assert_eq!(stable.born_stability(), PredicateDecision::True);
        for (a, b, g) in [(4, 1, 0), (1, 1, 1), (2, -1, 1), (1, -2, 1)] {
            let cubic = CubicElasticity {
                c11: integer(a),
                c12: integer(b),
                c44: integer(g),
            };
            assert_eq!(cubic.born_stability(), PredicateDecision::False);
        }
        assert_eq!(
            CubicElasticity {
                c11: sym("a"),
                ..stable
            }
            .born_stability(),
            PredicateDecision::Unknown
        );
    }

    #[test]
    fn cubic_born_stability_uses_positive_symbol_guards() {
        let a = sym("a");
        let guarded = a.clone().with_domain_condition(DomainCondition::predicate(
            symrs::REAL_POSITIVE_DOMAIN_PREDICATE,
            [a],
        ));
        let cubic = CubicElasticity {
            c11: integer(2) * &guarded,
            c12: guarded,
            c44: integer(1),
        };
        assert_eq!(cubic.born_stability(), PredicateDecision::True);
        assert_eq!(cubic.born_margin_decisions(), [PredicateDecision::True; 3]);
    }

    #[test]
    fn crystal_constructors_fix_crystallographic_ordering() {
        let transverse = TransverselyIsotropicElasticity {
            c11: integer(9),
            c12: integer(3),
            c13: integer(2),
            c33: integer(8),
            c44: integer(4),
        }
        .stiffness();
        let v = transverse.voigt();
        assert_eq!(v[0][0], v[1][1]);
        assert_eq!(v[0][2], v[1][2]);
        assert_eq!(v[2][2], integer(8));
        assert_eq!(v[3][3], v[4][4]);
        assert_eq!(v[5][5], integer(3));
        let zh = transverse.christoffel(&[integer(0), integer(0), integer(1)]);
        assert_eq!(
            zh,
            matrix(|i, j| if i == j {
                integer([4, 4, 8][i])
            } else {
                integer(0)
            })
        );

        let orthotropic = OrthotropicElasticity {
            c11: integer(10),
            c22: integer(11),
            c33: integer(12),
            c12: integer(1),
            c13: integer(2),
            c23: integer(3),
            c44: integer(4),
            c55: integer(5),
            c66: integer(6),
        }
        .stiffness();
        let expected = [
            [10, 1, 2, 0, 0, 0],
            [1, 11, 3, 0, 0, 0],
            [2, 3, 12, 0, 0, 0],
            [0, 0, 0, 4, 0, 0],
            [0, 0, 0, 0, 5, 0],
            [0, 0, 0, 0, 0, 6],
        ];
        assert_eq!(*orthotropic.voigt(), expected.map(|row| row.map(integer)));
    }

    #[test]
    fn cubic_acoustic_modes_are_symbolic_eigenpairs_in_all_three_directions() {
        let cubic = CubicElasticity {
            c11: sym("a"),
            c12: sym("b"),
            c44: sym("g"),
        };
        let stiffness = cubic.stiffness();
        for direction in [
            CubicDirection::D100,
            CubicDirection::D110,
            CubicDirection::D111,
        ] {
            let n = direction.miller_indices();
            let squared_length = n.iter().map(|component| component * component).sum::<i64>();
            let christoffel = stiffness.christoffel(&n.map(integer));
            let modes = cubic.acoustic_modes(direction);
            assert_eq!(modes[0].polarization, n);
            for (index, mode) in modes.iter().enumerate() {
                assert_ne!(mode.polarization, [0; 3]);
                for previous in &modes[..index] {
                    assert_eq!(
                        mode.polarization
                            .iter()
                            .zip(previous.polarization)
                            .map(|(a, b)| a * b)
                            .sum::<i64>(),
                        0
                    );
                }
                for (row, &p_i) in christoffel.iter().zip(&mode.polarization) {
                    let on_mode = Expr::add(
                        row.iter()
                            .zip(mode.polarization)
                            .map(|(g, p)| g * integer(p)),
                    );
                    assert!(is_zero(
                        &(on_mode - &mode.eigenvalue * integer(squared_length * p_i))
                    ));
                }
            }
        }
    }

    #[test]
    fn navier_cauchy_residual_matches_cartesian_form_and_force_sign() {
        let [x, y, z, t] = ["x", "y", "z", "t"].map(sym);
        let coordinates = ["x", "y", "z"].map(Symbol::new);
        let time = Symbol::new("t");
        let rho = sym("rho");
        let displacement = [
            &x * &x + &y * &y + &z * &z + &t * &t,
            &x * &y + &t * &t,
            &x * &z,
        ];
        let body_force = [x.clone(), y.clone(), z.clone()];
        let lame = LameParameters {
            lambda: sym("lambda"),
            mu: sym("mu"),
        };
        let stiffness = lame.stiffness();
        let residual = stiffness
            .navier_cauchy_residual(&displacement, &coordinates, &time, &rho, &body_force)
            .unwrap();
        assert_eq!(
            residual,
            [
                integer(2) * &rho - integer(4) * lame.lambda - integer(10) * lame.mu - x,
                integer(2) * &rho - y,
                -z
            ]
        );
        assert_eq!(
            stiffness.navier_cauchy_residual(
                &displacement,
                &coordinates,
                &coordinates[1],
                &rho,
                &body_force
            ),
            Err(ElasticityError::RepeatedCoordinates)
        );
    }

    #[test]
    fn navier_cauchy_differentiates_inhomogeneous_stress_flux() {
        let stiffness = LameParameters {
            lambda: sym("x"),
            mu: integer(0),
        }
        .stiffness();
        let coordinates = ["x", "y", "z"].map(Symbol::new);
        let force = array::from_fn(|_| integer(0));
        let residual = stiffness
            .navier_cauchy_residual(
                &[sym("x"), integer(0), integer(0)],
                &coordinates,
                &Symbol::new("t"),
                &integer(1),
                &force,
            )
            .unwrap();
        assert_eq!(residual, [integer(-1), integer(0), integer(0)]);
    }

    #[test]
    fn beltrami_michell_residual_certifies_only_compatible_stress_fields() {
        let [_, _, y, _] = ["t", "x", "y", "z"].map(sym);
        let coordinates = ["x", "y", "z"].map(Symbol::new);
        let stress = [
            [&y * &y, integer(0), integer(0)],
            [integer(0), integer(0), integer(0)],
            [integer(0), integer(0), integer(0)],
        ];
        let residual = beltrami_michell_residual(&stress, &coordinates, &ratio(1, 4))
            .expect("distinct coordinates and a regular Poisson ratio");
        assert_eq!(residual[0][0], integer(2));
        assert_eq!(residual[1][1], ratio(8, 5));
        for (i, j) in [(0, 1), (0, 2), (1, 2), (2, 2)] {
            assert_eq!(residual[i][j], integer(0));
        }

        let uniform = [
            [integer(3), integer(0), integer(0)],
            [integer(0), integer(3), integer(0)],
            [integer(0), integer(0), integer(3)],
        ];
        assert_eq!(
            beltrami_michell_residual(&uniform, &coordinates, &ratio(1, 4)).unwrap(),
            matrix(|_, _| integer(0))
        );
        assert_eq!(
            beltrami_michell_residual(
                &stress,
                &[
                    coordinates[0].clone(),
                    coordinates[0].clone(),
                    Symbol::new("z")
                ],
                &ratio(1, 4),
            ),
            Err(ElasticityError::RepeatedCompatibilityCoordinates)
        );
        assert_eq!(
            beltrami_michell_residual(&stress, &coordinates, &integer(-1)),
            Err(ElasticityError::SingularPoissonRatio)
        );
    }

    fn diagonal_stiffness(diagonal: i64) -> Stiffness {
        Stiffness::from_voigt(matrix(|i, j| integer(if i == j { diagonal } else { 0 }))).unwrap()
    }

    fn assert_inverse_contraction(stiffness: &Stiffness, compliance: &Compliance) {
        let residual = stiffness.compliance_residual(compliance);
        assert!(
            residual
                .iter()
                .flatten()
                .flatten()
                .flatten()
                .all(Expr::is_zero)
        );
        let c = stiffness.tensor();
        let s = compliance.tensor();
        for (i, j) in [(0, 0), (0, 1)] {
            for (k, l) in [(0, 0), (1, 1), (0, 1), (1, 0)] {
                let product = Expr::add((0..3).flat_map(|m| {
                    let c = &c;
                    let s = &s;
                    (0..3).map(move |n| &s[i][j][m][n] * &c[m][n][k][l])
                }));
                let identity = ratio(i64::from(i == k && j == l) + i64::from(i == l && j == k), 2);
                assert!(is_zero(&(product - identity)));
            }
        }
    }
}
