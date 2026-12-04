//! Exact polynomial k·p Hamiltonians constrained by symmetry generators.
//!
//! Momentum acts by a real rational linear substitution. Electronic matrices
//! have Gaussian-rational entries and may be specified projectively. The
//! solver works over the rational coordinates of Hermitian matrices; its
//! output also spans all real-coefficient solutions after extending scalars.

use std::{alloc::Layout, collections::BTreeMap};

use num_bigint::BigUint;
use num_rational::BigRational;
use num_traits::ToPrimitive;
use num_traits::{Signed, Zero};
use rayon::prelude::*;
use symrs_algebra::complex_exact::GaussianRationalError;
use thiserror::Error;

pub use symrs_algebra::complex_exact::GaussianRational;

pub mod models;

mod hermitian;
mod linear;
mod polynomial;

use hermitian::Matrix;
use linear::{Echelon, Row, add_to_row};
use polynomial::{MomentumMap, Powers, evaluate_monomial, monomials, substitute};

/// The conjugation and energy sign of a symmetry action.
///
/// These variants do not change the supplied momentum map. For example,
/// time reversal with `k -> -k` is `Antiunitary` with momentum map `-I`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SymmetryKind {
    /// Preserves the energy and does not conjugate the Hamiltonian.
    Unitary,
    /// Preserves the energy and conjugates the Hamiltonian entrywise.
    Antiunitary,
    /// Reverses the energy without conjugating the Hamiltonian.
    Chiral,
    /// Reverses the energy and conjugates the Hamiltonian entrywise.
    ParticleHole,
}

/// One symmetry constraint `U H^(*) (k) U† = η λ H(R k)`.
///
/// `λ` is the positive rational number in `U U† = λ I`; for antiunitary
/// and particle-hole actions `H^(*)` denotes entrywise conjugation.
#[derive(Clone, Debug)]
pub struct SymmetryConstraint {
    momentum: MomentumMap,
    electronic: Matrix,
    conjugate: bool,
    signed_norm: BigRational,
}

/// A polynomial with Hermitian Gaussian-rational coefficient matrices.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Hamiltonian {
    momentum_dim: usize,
    bands: usize,
    terms: BTreeMap<Powers, Matrix>,
}

/// Invalid input or an unrepresentably large k·p basis.
#[derive(Clone, Debug, Error, Eq, PartialEq)]
#[non_exhaustive]
pub enum KpError {
    /// Momentum must be transformed by a square matrix.
    #[error("momentum matrix must be square")]
    MomentumShape,
    /// A symmetry must act invertibly on momentum.
    #[error("momentum matrix must be nonsingular")]
    SingularMomentum,
    /// The electronic matrix must be nonempty and square.
    #[error("electronic matrix must be nonempty and square")]
    ElectronicShape,
    /// The electronic matrix is not a representative of a unitary action.
    #[error("electronic matrix must satisfy U U† = λ I for positive rational λ")]
    NonUnitaryElectronic,
    /// The momentum point, exponent vector, or symmetry has incompatible dimension.
    #[error("expected {expected} momentum coordinates, got {found}")]
    MomentumDimension { expected: usize, found: usize },
    /// The symmetry has incompatible electronic dimension.
    #[error("expected {expected} electronic bands, got {found}")]
    BandDimension { expected: usize, found: usize },
    /// A Hamiltonian requires at least one band.
    #[error("a Hamiltonian must have at least one band")]
    ZeroBands,
    /// The coefficient matrix does not match the specified band count.
    #[error("coefficient at {powers:?} must have shape {bands} × {bands}")]
    CoefficientShape { powers: Vec<usize>, bands: usize },
    /// The coefficient matrix is not Hermitian.
    #[error("coefficient at {powers:?} is not Hermitian")]
    NonHermitian { powers: Vec<usize> },
    /// A momentum coordinate or matrix entry has a zero denominator.
    #[error("rational momentum entries must have nonzero denominators")]
    InvalidRational,
    /// The degree or basis dimensions exceed representable sizes.
    #[error("polynomial degree or basis dimensions exceed addressable size")]
    BasisTooLarge,
    /// Invalid Gaussian-rational arithmetic or construction.
    #[error(transparent)]
    GaussianRational(#[from] GaussianRationalError),
}

/// Returns a deterministic basis of all Hermitian solutions of degree at most `max_degree`.
///
/// Each returned polynomial is homogeneous. Constraints are imposed exactly
/// on its coefficients, with no sampling or group enumeration. An empty
/// generator list leaves the full Hermitian polynomial space. Zero momentum
/// dimensions are permitted and give constant Hamiltonians only.
/// Exact elimination can grow in time and memory with the number of
/// monomials and electronic bands.
///
/// # Errors
/// Returns an error for zero bands, incompatible generator dimensions, or
/// a degree or basis size that cannot be represented.
pub fn invariant_basis(
    momentum_dim: usize,
    bands: usize,
    max_degree: usize,
    generators: &[SymmetryConstraint],
) -> Result<Vec<Hamiltonian>, KpError> {
    let max_degree = if momentum_dim == 0 { 0 } else { max_degree };
    let variables = validate_basis_size(momentum_dim, bands, max_degree)?;
    for generator in generators {
        generator.check_dimensions(momentum_dim, bands)?;
    }
    let actions: Vec<_> = generators.iter().map(ConstraintAction::new).collect();
    let solve = |degree| solve_degree(momentum_dim, bands, degree, &actions);
    let degrees = 0..=max_degree;
    const PARALLEL_VARIABLES: usize = 1024;
    if max_degree >= 2 && variables >= PARALLEL_VARIABLES {
        let homogeneous: Result<Vec<_>, _> = degrees.into_par_iter().map(solve).collect();
        return Ok(homogeneous?.into_iter().flatten().collect());
    }
    let mut basis = Vec::new();
    for degree in degrees {
        basis.extend(solve(degree)?);
    }
    Ok(basis)
}

impl SymmetryConstraint {
    /// Validates and constructs a symmetry acting on the supplied coordinates.
    ///
    /// A momentum row defines the corresponding component of `R k`.
    /// The electronic matrix can be multiplied by any nonzero Gaussian
    /// rational without changing the constraint.
    ///
    /// # Errors
    /// Rejects malformed or singular momentum matrices, invalid rationals,
    /// and electronic matrices not unitary up to a nonzero scalar.
    pub fn new(
        kind: SymmetryKind,
        momentum: Vec<Vec<BigRational>>,
        electronic: Vec<Vec<GaussianRational>>,
    ) -> Result<Self, KpError> {
        if electronic.is_empty() || electronic.iter().any(|row| row.len() != electronic.len()) {
            return Err(KpError::ElectronicShape);
        }
        let norm =
            hermitian::scalar_unitary_norm(&electronic).ok_or(KpError::NonUnitaryElectronic)?;
        let (conjugate, signed_norm) = match kind {
            SymmetryKind::Unitary => (false, norm),
            SymmetryKind::Antiunitary => (true, norm),
            SymmetryKind::Chiral => (false, -norm),
            SymmetryKind::ParticleHole => (true, -norm),
        };
        Ok(Self {
            momentum: validate_momentum(momentum)?,
            electronic,
            conjugate,
            signed_norm,
        })
    }

    /// Conjugation and energy-sign class of the action.
    #[must_use]
    pub fn kind(&self) -> SymmetryKind {
        match (self.conjugate, self.signed_norm.is_negative()) {
            (false, false) => SymmetryKind::Unitary,
            (true, false) => SymmetryKind::Antiunitary,
            (false, true) => SymmetryKind::Chiral,
            (true, true) => SymmetryKind::ParticleHole,
        }
    }

    /// Number of momentum coordinates and electronic bands, respectively.
    #[must_use]
    pub fn dimensions(&self) -> (usize, usize) {
        (self.momentum.len(), self.electronic.len())
    }

    fn check_dimensions(&self, momentum_dim: usize, bands: usize) -> Result<(), KpError> {
        check_momentum_dimension(momentum_dim, self.momentum.len())?;
        if self.electronic.len() != bands {
            return Err(KpError::BandDimension {
                expected: bands,
                found: self.electronic.len(),
            });
        }
        Ok(())
    }
}

impl Hamiltonian {
    /// Constructs a polynomial from exponent vectors and coefficient matrices.
    ///
    /// All-zero coefficient matrices are removed from the stored terms.
    ///
    /// # Errors
    /// Rejects zero bands, incorrectly sized exponent vectors or matrices,
    /// overflowing total degrees, and non-Hermitian coefficients.
    pub fn new(
        momentum_dim: usize,
        bands: usize,
        mut terms: BTreeMap<Vec<usize>, Vec<Vec<GaussianRational>>>,
    ) -> Result<Self, KpError> {
        coordinate_count(bands)?;
        for (powers, matrix) in &terms {
            check_momentum_dimension(momentum_dim, powers.len())?;
            powers
                .iter()
                .try_fold(0usize, |sum, &power| sum.checked_add(power))
                .ok_or(KpError::BasisTooLarge)?;
            validate_coefficient(matrix, powers, bands)?;
        }
        terms.retain(|_, matrix| !matrix_is_zero(matrix));
        Ok(Self {
            momentum_dim,
            bands,
            terms,
        })
    }

    /// The nonzero coefficient matrices, keyed by their monomial exponents.
    pub fn terms(&self) -> &BTreeMap<Vec<usize>, Vec<Vec<GaussianRational>>> {
        &self.terms
    }

    /// Evaluates this polynomial at the given rational momentum.
    ///
    /// # Errors
    /// Rejects a point of the wrong dimension or containing invalid rationals.
    pub fn evaluate(
        &self,
        momentum: &[BigRational],
    ) -> Result<Vec<Vec<GaussianRational>>, KpError> {
        check_momentum_dimension(self.momentum_dim, momentum.len())?;
        let point = momentum
            .iter()
            .map(canonical_rational)
            .collect::<Result<Vec<_>, _>>()?;
        let mut result = hermitian::zero_matrix(self.bands);
        for (powers, matrix) in &self.terms {
            let factor = GaussianRational::from_rational(evaluate_monomial(powers, &point))?;
            hermitian::add_scaled(&mut result, matrix, &factor);
        }
        Ok(result)
    }

    /// Checks the symmetry equation as a polynomial identity.
    ///
    /// # Errors
    /// Rejects a constraint of incompatible momentum or electronic dimension.
    pub fn is_covariant_under(&self, symmetry: &SymmetryConstraint) -> Result<bool, KpError> {
        symmetry.check_dimensions(self.momentum_dim, self.bands)?;
        let electronic = self
            .terms
            .iter()
            .map(|(powers, matrix)| {
                let image = hermitian::similarity(&symmetry.electronic, matrix, symmetry.conjugate);
                (powers.clone(), image)
            })
            .collect::<BTreeMap<_, _>>();
        Ok(electronic == self.substituted_terms(symmetry)?)
    }

    fn substituted_terms(
        &self,
        symmetry: &SymmetryConstraint,
    ) -> Result<BTreeMap<Powers, Matrix>, KpError> {
        let mut substituted = BTreeMap::new();
        for (powers, matrix) in &self.terms {
            for (image, weight) in substitute(powers, &symmetry.momentum) {
                let coefficient = GaussianRational::from_rational(&symmetry.signed_norm * weight)?;
                let total = substituted
                    .entry(image)
                    .or_insert_with(|| hermitian::zero_matrix(self.bands));
                hermitian::add_scaled(total, matrix, &coefficient);
            }
        }
        substituted.retain(|_, matrix| !matrix_is_zero(matrix));
        Ok(substituted)
    }
}

struct ConstraintAction<'a> {
    symmetry: &'a SymmetryConstraint,
    electronic_rows: Vec<Row>,
}

impl<'a> ConstraintAction<'a> {
    fn new(symmetry: &'a SymmetryConstraint) -> Self {
        let electronic_rows = hermitian::electronic_rows(&symmetry.electronic, symmetry.conjugate);
        Self {
            symmetry,
            electronic_rows,
        }
    }
}

fn validate_basis_size(
    momentum_dim: usize,
    bands: usize,
    max_degree: usize,
) -> Result<usize, KpError> {
    Layout::array::<usize>(momentum_dim).map_err(|_| KpError::BasisTooLarge)?;
    let coordinates = coordinate_count(bands)?;
    let mut coefficients = BigUint::from(coordinates);
    let wider = BigUint::from(momentum_dim.max(max_degree));
    for i in 1..=momentum_dim.min(max_degree) {
        coefficients *= &wider + i;
        coefficients /= i;
        if coefficients.bits() > u64::from(usize::BITS) {
            return Err(KpError::BasisTooLarge);
        }
    }
    coefficients.to_usize().ok_or(KpError::BasisTooLarge)
}

fn solve_degree(
    momentum_dim: usize,
    bands: usize,
    degree: usize,
    actions: &[ConstraintAction<'_>],
) -> Result<Vec<Hamiltonian>, KpError> {
    let monomials: Vec<_> = monomials(momentum_dim, degree).collect();
    let coordinates = bands * bands;
    let variables = monomials.len() * coordinates;
    let echelon = constraint_system(&monomials, coordinates, actions)?;
    echelon
        .nullspace(variables)
        .map(|vector| {
            Ok(Hamiltonian {
                momentum_dim,
                bands,
                terms: decode_vector(vector, &monomials, bands)?,
            })
        })
        .collect()
}

fn coordinate_count(bands: usize) -> Result<usize, KpError> {
    if bands == 0 {
        return Err(KpError::ZeroBands);
    }
    let count = bands.checked_mul(bands).ok_or(KpError::BasisTooLarge)?;
    Layout::array::<BigRational>(count).map_err(|_| KpError::BasisTooLarge)?;
    Ok(count)
}

fn constraint_system(
    monomials: &[Powers],
    coordinates: usize,
    actions: &[ConstraintAction<'_>],
) -> Result<Echelon, KpError> {
    let positions: BTreeMap<_, _> = monomials
        .iter()
        .enumerate()
        .map(|(index, powers)| (powers.as_slice(), index))
        .collect();
    let variables = monomials.len() * coordinates;
    let mut echelon = Echelon::default();
    for action in actions {
        let mut rows = Vec::new();
        rows.try_reserve_exact(variables)
            .map_err(|_| KpError::BasisTooLarge)?;
        rows.resize_with(variables, Row::new);
        for (source, powers) in monomials.iter().enumerate() {
            let offset = source * coordinates;
            for (target_coordinate, electronic_row) in action.electronic_rows.iter().enumerate() {
                for (&source_coordinate, coefficient) in electronic_row {
                    add_to_row(
                        &mut rows[offset + target_coordinate],
                        offset + source_coordinate,
                        coefficient.clone(),
                    );
                }
            }
            for (image, weight) in substitute(powers, &action.symmetry.momentum) {
                let target = positions[image.as_slice()] * coordinates;
                let coefficient = -(&action.symmetry.signed_norm * weight);
                for coordinate in 0..coordinates {
                    add_to_row(
                        &mut rows[target + coordinate],
                        offset + coordinate,
                        coefficient.clone(),
                    );
                }
            }
        }
        for row in rows {
            echelon.insert(row);
        }
    }
    Ok(echelon)
}

fn decode_vector(
    vector: Row,
    monomials: &[Powers],
    bands: usize,
) -> Result<BTreeMap<Powers, Matrix>, KpError> {
    let coordinates = bands * bands;
    let mut variables = vector.into_iter().peekable();
    let mut terms = BTreeMap::new();
    while let Some(&(index, _)) = variables.peek() {
        let monomial = index / coordinates;
        let mut coefficient = vec![BigRational::zero(); coordinates];
        while let Some((index, value)) =
            variables.next_if(|(index, _)| index / coordinates == monomial)
        {
            coefficient[index % coordinates] = value;
        }
        terms.insert(
            monomials[monomial].clone(),
            hermitian::from_coordinates(&coefficient, bands)?,
        );
    }
    Ok(terms)
}

fn validate_momentum(momentum: Vec<Vec<BigRational>>) -> Result<MomentumMap, KpError> {
    if momentum.iter().any(|row| row.len() != momentum.len()) {
        return Err(KpError::MomentumShape);
    }
    let mut echelon = Echelon::default();
    let mut map = Vec::with_capacity(momentum.len());
    for row in momentum {
        let mut coefficients = Vec::new();
        for (index, value) in row.iter().enumerate() {
            let value = canonical_rational(value)?;
            if !value.is_zero() {
                coefficients.push((index, value));
            }
        }
        echelon.insert(coefficients.iter().cloned().collect());
        map.push(coefficients);
    }
    if echelon.rank() != map.len() {
        return Err(KpError::SingularMomentum);
    }
    Ok(map)
}

fn canonical_rational(value: &BigRational) -> Result<BigRational, KpError> {
    if value.denom().is_zero() {
        return Err(KpError::InvalidRational);
    }
    Ok(BigRational::new(
        value.numer().clone(),
        value.denom().clone(),
    ))
}

fn check_momentum_dimension(expected: usize, found: usize) -> Result<(), KpError> {
    if expected != found {
        return Err(KpError::MomentumDimension { expected, found });
    }
    Ok(())
}

fn validate_coefficient(matrix: &Matrix, powers: &[usize], bands: usize) -> Result<(), KpError> {
    if matrix.len() != bands || matrix.iter().any(|row| row.len() != bands) {
        return Err(KpError::CoefficientShape {
            powers: powers.to_vec(),
            bands,
        });
    }
    for (i, row) in matrix.iter().enumerate() {
        if !row[i].is_real()
            || row[..i]
                .iter()
                .enumerate()
                .any(|(j, value)| value != &matrix[j][i].conjugate())
        {
            return Err(KpError::NonHermitian {
                powers: powers.to_vec(),
            });
        }
    }
    Ok(())
}

fn matrix_is_zero(matrix: &Matrix) -> bool {
    matrix.iter().flatten().all(GaussianRational::is_zero)
}

#[cfg(test)]
mod model_tests;
#[cfg(test)]
mod tests;
