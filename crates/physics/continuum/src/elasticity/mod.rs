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

#[cfg(test)]
mod tests;
