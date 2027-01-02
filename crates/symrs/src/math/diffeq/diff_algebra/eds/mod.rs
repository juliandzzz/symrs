//! Polynomial exterior differential ideals and exact Cartan tests at rational flags.

mod cartan;
mod forms;
pub mod models;
mod tableau;

#[cfg(test)]
mod tests;

pub use cartan::{CartanReport, CartanVerdict};
pub use forms::PolynomialForm;
pub use tableau::{CartanKahlerReport, PdeTableau, TableauReport};

use std::collections::BTreeMap;

use num_rational::BigRational;
use num_traits::Zero;
use symrs_algebra::{
    PolynomialError, RationalFunction, RationalFunctionMatrix, RationalFunctionMatrixError,
};
use symrs_core::WorkGuard;
use thiserror::Error;

use crate::Symbol;

use self::forms::PointForm;

#[derive(Clone, Debug, Eq, Error, PartialEq)]
#[non_exhaustive]
pub enum EdsError {
    #[error(transparent)]
    Cancelled(#[from] symrs_core::Cancelled),
    #[error("the ambient coordinates must be nonempty and distinct")]
    Coordinates,
    #[error("invalid coordinate wedge for a form of degree {degree}: {wedge:?}")]
    Wedge { degree: usize, wedge: Vec<usize> },
    #[error("form coefficient uses undeclared coordinate {0}")]
    UnknownCoordinate(Symbol),
    #[error("point or tangent vector has the wrong ambient dimension")]
    Dimension,
    #[error("the given flag vectors are not linearly independent")]
    DependentFlag,
    #[error(
        "the independence axes must be distinct, declared, and span a nonempty chart on the given plane"
    )]
    Independence,
    #[error("the point and flag do not define an integral element")]
    NotIntegral,
    #[error("exterior differential analysis exceeded its work limit ({0})")]
    WorkLimit(usize),
    #[error(transparent)]
    Polynomial(#[from] PolynomialError),
    #[error(transparent)]
    Matrix(#[from] RationalFunctionMatrixError),
    #[error(transparent)]
    Differential(#[from] super::DiffAlgebraError),
    #[error("a PDE tableau requires equations of order at most one")]
    NotFirstOrder,
}

pub type Result<T> = std::result::Result<T, EdsError>;

/// Bounds for polar rows, contractions and integral-graph matrix construction.
#[derive(Clone, Copy, Debug)]
pub struct EdsLimits {
    max_work: usize,
}

impl Default for EdsLimits {
    fn default() -> Self {
        Self::unbounded()
    }
}

impl EdsLimits {
    #[must_use]
    pub const fn unbounded() -> Self {
        Self {
            max_work: usize::MAX,
        }
    }

    #[must_use]
    pub const fn with_max_work(mut self, max_work: usize) -> Self {
        self.max_work = max_work;
        self
    }
}

/// Differential ideal generated algebraically by the supplied forms and their exterior
/// derivatives. The graded Leibniz rule and `d² = 0` guarantee `dI ⊂ I`.
#[derive(Clone, Debug)]
pub struct ExteriorDifferentialSystem {
    coordinates: Vec<Symbol>,
    generators: Vec<PolynomialForm>,
}

impl ExteriorDifferentialSystem {
    /// Validates the coordinates and closes the generators under exterior differentiation.
    pub fn new(coordinates: Vec<Symbol>, mut generators: Vec<PolynomialForm>) -> Result<Self> {
        let positions: BTreeMap<_, _> = coordinates
            .iter()
            .enumerate()
            .map(|(i, s)| (s.clone(), i))
            .collect();
        if positions.is_empty() || positions.len() != coordinates.len() {
            return Err(EdsError::Coordinates);
        }
        generators.retain(|f| !f.is_zero());
        let mut derivatives = Vec::new();
        for form in &generators {
            form.validate(&positions)?;
            let derivative = form.exterior_derivative(&positions);
            if !derivative.is_zero() {
                derivatives.push(derivative);
            }
        }
        generators.extend(derivatives);
        Ok(Self {
            coordinates,
            generators,
        })
    }

    pub fn coordinates(&self) -> &[Symbol] {
        &self.coordinates
    }

    /// Exterior-differentially closed generating list, including nonzero derivatives.
    pub fn generators(&self) -> &[PolynomialForm] {
        &self.generators
    }

    /// Computes the exact polar space of the given integral plane, including a basis.
    /// The listed vectors are in ambient coordinate order and must be independent.
    pub fn polar_space(
        &self,
        point: &[BigRational],
        flag: &[Vec<BigRational>],
        limits: EdsLimits,
    ) -> Result<PolarSpace> {
        let mut work = symrs_core::WorkGuard::with_limit(Some(limits.max_work));
        let forms = self.point_forms(point, flag, &mut work)?;
        if matrix(flag.len(), self.coordinates.len(), flag.iter().flatten())?.rank()? != flag.len()
        {
            return Err(EdsError::DependentFlag);
        }
        flag_codimensions(&forms, flag, self.coordinates.len(), &mut work)?;
        let rows = polar_rows(&forms, flag, self.coordinates.len(), &mut work)?;
        let matrix = matrix(rows.len(), self.coordinates.len(), rows.iter().flatten())?;
        let nullspace = matrix.nullspace_basis()?;
        let basis = (0..nullspace.columns())
            .map(|column| {
                nullspace
                    .iter_rows()
                    .map(|row| row[column].as_rational().expect("rational input"))
                    .collect()
            })
            .collect();
        Ok(PolarSpace {
            codimension: self.coordinates.len() - nullspace.columns(),
            basis,
        })
    }

    fn point_forms(
        &self,
        point: &[BigRational],
        flag: &[Vec<BigRational>],
        work: &mut WorkGuard,
    ) -> Result<Vec<PointForm>> {
        let dimension = self.coordinates.len();
        if point.len() != dimension || flag.iter().any(|vector| vector.len() != dimension) {
            return Err(EdsError::Dimension);
        }
        work.charge(flag.len().saturating_mul(dimension))?;
        let values = self.coordinates.iter().cloned().zip(point).collect();
        let mut forms = Vec::new();
        for form in &self.generators {
            if form.degree() > flag.len().saturating_add(1) {
                continue;
            }
            work.charge(form.coefficients().len())?;
            let form = form.at(&values);
            if form.degree == 0 {
                if !form.terms.is_empty() {
                    return Err(EdsError::NotIntegral);
                }
            } else if !form.terms.is_empty() {
                forms.push(form);
            }
        }
        Ok(forms)
    }
}

/// Polar space `H(E)`, as a rational basis in ambient coordinates.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PolarSpace {
    pub codimension: usize,
    pub basis: Vec<Vec<BigRational>>,
}

fn flag_codimensions(
    forms: &[PointForm],
    flag: &[Vec<BigRational>],
    dimension: usize,
    work: &mut WorkGuard,
) -> Result<Vec<usize>> {
    let mut codimensions = Vec::new();
    for (length, extension) in flag.iter().enumerate() {
        let polar = polar_rows(forms, &flag[..length], dimension, work)?;
        if polar.iter().any(|row| {
            row.iter()
                .zip(extension)
                .map(|(a, b)| a * b)
                .sum::<BigRational>()
                != BigRational::zero()
        }) {
            return Err(EdsError::NotIntegral);
        }
        codimensions.push(matrix(polar.len(), dimension, polar.iter().flatten())?.rank()?);
    }
    Ok(codimensions)
}

fn polar_rows(
    forms: &[PointForm],
    plane: &[Vec<BigRational>],
    dimension: usize,
    work: &mut WorkGuard,
) -> Result<Vec<Vec<BigRational>>> {
    let mut rows = Vec::new();
    for form in forms {
        combinations(plane.len(), form.degree - 1, |indices| {
            work.charge(dimension)?;
            let row = form.polar_row(indices, plane, dimension, work)?;
            if row.iter().any(|v| !v.is_zero()) {
                rows.push(row);
            }
            Ok(())
        })?;
    }
    Ok(rows)
}

fn combinations(n: usize, k: usize, mut apply: impl FnMut(&[usize]) -> Result<()>) -> Result<()> {
    if k > n {
        return Ok(());
    }
    let mut indices: Vec<_> = (0..k).collect();
    loop {
        apply(&indices)?;
        let Some(i) = (0..k).rev().find(|&i| indices[i] < n - k + i) else {
            return Ok(());
        };
        indices[i] += 1;
        for j in i + 1..k {
            indices[j] = indices[j - 1] + 1;
        }
    }
}

fn matrix<'a>(
    rows: usize,
    columns: usize,
    values: impl IntoIterator<Item = &'a BigRational>,
) -> Result<RationalFunctionMatrix> {
    Ok(RationalFunctionMatrix::new(
        rows,
        columns,
        values
            .into_iter()
            .cloned()
            .map(RationalFunction::from_rational)
            .collect(),
    )?)
}

impl From<symrs_core::BudgetExceeded> for EdsError {
    fn from(error: symrs_core::BudgetExceeded) -> Self {
        error.into_error(Self::WorkLimit)
    }
}
