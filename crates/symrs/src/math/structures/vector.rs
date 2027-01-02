//! Exact finite-dimensional vectors over the scalar expression domain.

use num_traits::Zero;
use thiserror::Error;

use crate::{Expr, ExprError};

/// Maximum number of coordinates accepted by geometry points and vectors.
pub const MAX_GEOMETRY_DIMENSION: usize = 256;

/// Errors for exact affine and Euclidean coordinate operations.
#[derive(Clone, Debug, Error, Eq, PartialEq)]
pub enum GeometryError {
    /// A point or vector exceeds the supported coordinate-count limit.
    #[error("coordinate dimension {actual} exceeds geometry limit {maximum}")]
    DimensionTooLarge { actual: usize, maximum: usize },
    /// An operation needs equal dimensions, but its operands differ.
    #[error("coordinate dimensions differ: {left} and {right}")]
    DimensionMismatch { left: usize, right: usize },
    /// An operation requires an exact coordinate dimension.
    #[error("operation requires dimension {expected}, got {actual}")]
    UnexpectedDimension { expected: usize, actual: usize },
    /// A line needs a direction with at least one known nonzero component.
    #[error("line direction must contain a provably nonzero rational component")]
    DirectionNotProvenNonzero,
    /// A scalar expression operation failed.
    #[error(transparent)]
    Expression(#[from] ExprError),
}

/// A finite tuple of exact scalar coordinates interpreted as a vector.
///
/// Coordinates are elements of the existing commutative expression DAG.
/// Construction is limited to MAX_GEOMETRY_DIMENSION coordinates.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Vector {
    coordinates: Box<[Expr]>,
}

impl Vector {
    /// Creates a vector from its exact scalar coordinates.
    ///
    /// # Errors
    /// Returns GeometryError::DimensionTooLarge when the coordinate count is
    /// greater than MAX_GEOMETRY_DIMENSION.
    pub fn new(coordinates: Vec<Expr>) -> Result<Self, GeometryError> {
        validate_dimension(coordinates.len())?;
        Ok(Self {
            coordinates: coordinates.into_boxed_slice(),
        })
    }

    /// Creates the zero vector in the requested dimension.
    ///
    /// # Errors
    /// Returns GeometryError::DimensionTooLarge when the requested dimension
    /// is greater than MAX_GEOMETRY_DIMENSION.
    pub fn zero(dimension: usize) -> Result<Self, GeometryError> {
        validate_dimension(dimension)?;
        Ok(Self {
            coordinates: vec![Expr::integer(0); dimension].into_boxed_slice(),
        })
    }

    /// Returns the coordinate dimension.
    pub fn dimension(&self) -> usize {
        self.coordinates.len()
    }

    /// Returns the exact scalar coordinates.
    pub fn coordinates(&self) -> &[Expr] {
        &self.coordinates
    }

    /// Adds two vectors coordinate-wise.
    ///
    /// # Errors
    /// Returns GeometryError::DimensionMismatch when the dimensions differ.
    pub fn add(&self, other: &Self) -> Result<Self, GeometryError> {
        self.require_same_dimension(other)?;
        Self::new(
            self.coordinates
                .iter()
                .zip(other.coordinates.iter())
                .map(|(left, right)| add_scalars(left, right))
                .collect(),
        )
    }

    /// Subtracts another vector coordinate-wise.
    ///
    /// # Errors
    /// Returns GeometryError::DimensionMismatch when the dimensions differ.
    pub fn subtract(&self, other: &Self) -> Result<Self, GeometryError> {
        self.require_same_dimension(other)?;
        Self::new(
            self.coordinates
                .iter()
                .zip(other.coordinates.iter())
                .map(|(left, right)| subtract_scalars(left, right))
                .collect(),
        )
    }

    /// Multiplies every coordinate by an exact scalar expression.
    pub fn scale(&self, scalar: &Expr) -> Self {
        Self {
            coordinates: self
                .coordinates
                .iter()
                .map(|coordinate| Expr::mul([scalar.clone(), coordinate.clone()]))
                .collect(),
        }
    }

    /// Computes the Euclidean dot product of two equal-dimensional vectors.
    ///
    /// # Errors
    /// Returns GeometryError::DimensionMismatch when the dimensions differ.
    pub fn dot(&self, other: &Self) -> Result<Expr, GeometryError> {
        self.require_same_dimension(other)?;
        Ok(Expr::add(
            self.coordinates
                .iter()
                .zip(other.coordinates.iter())
                .map(|(left, right)| Expr::mul([left.clone(), right.clone()])),
        ))
    }

    /// Computes the squared Euclidean norm without introducing a square root.
    pub fn squared_norm(&self) -> Expr {
        Expr::add(
            self.coordinates
                .iter()
                .map(|coordinate| Expr::mul([coordinate.clone(), coordinate.clone()])),
        )
    }

    /// Computes the signed two-dimensional scalar cross product.
    ///
    /// The result is x1*y2 - y1*x2, positive for counterclockwise orientation.
    ///
    /// # Errors
    /// Returns GeometryError::UnexpectedDimension if either vector is not 2D.
    pub fn cross_2d(&self, other: &Self) -> Result<Expr, GeometryError> {
        require_dimension(self.dimension(), 2)?;
        require_dimension(other.dimension(), 2)?;
        Ok(subtract_scalars(
            &Expr::mul([self.coordinates[0].clone(), other.coordinates[1].clone()]),
            &Expr::mul([self.coordinates[1].clone(), other.coordinates[0].clone()]),
        ))
    }

    fn require_same_dimension(&self, other: &Self) -> Result<(), GeometryError> {
        if self.dimension() == other.dimension() {
            Ok(())
        } else {
            Err(GeometryError::DimensionMismatch {
                left: self.dimension(),
                right: other.dimension(),
            })
        }
    }
}

pub(super) fn validate_dimension(dimension: usize) -> Result<(), GeometryError> {
    if dimension > MAX_GEOMETRY_DIMENSION {
        Err(GeometryError::DimensionTooLarge {
            actual: dimension,
            maximum: MAX_GEOMETRY_DIMENSION,
        })
    } else {
        Ok(())
    }
}

pub(super) fn require_dimension(actual: usize, expected: usize) -> Result<(), GeometryError> {
    if actual == expected {
        Ok(())
    } else {
        Err(GeometryError::UnexpectedDimension { expected, actual })
    }
}

pub(super) fn add_scalars(left: &Expr, right: &Expr) -> Expr {
    Expr::add([left.clone(), right.clone()])
}

pub(super) fn subtract_scalars(left: &Expr, right: &Expr) -> Expr {
    Expr::add([left.clone(), Expr::mul([Expr::integer(-1), right.clone()])])
}

pub(super) fn known_zero(expression: &Expr) -> Option<bool> {
    expression.as_rational().map(|rational| rational.is_zero())
}

#[cfg(test)]
mod tests {
    use super::{GeometryError, MAX_GEOMETRY_DIMENSION, Vector};
    use crate::{DomainCondition, Expr};
    use num_traits::One;

    #[test]
    fn vector_operations_preserve_exact_coordinates() {
        let x = Expr::symbol("x");
        let y = Expr::symbol("y");
        let vector = Vector::new(vec![x.clone(), Expr::integer(2)]).expect("2D vector");
        let other = Vector::new(vec![Expr::integer(3), y.clone()]).expect("2D vector");

        assert_eq!(
            vector.dot(&other).expect("matching dimensions"),
            Expr::add([
                Expr::mul([Expr::integer(3), x.clone()]),
                Expr::mul([Expr::integer(2), y.clone()]),
            ])
        );
        assert_eq!(
            vector.squared_norm(),
            Expr::add([Expr::mul([x.clone(), x.clone()]), Expr::integer(4),])
        );
        assert_eq!(
            vector.cross_2d(&other).expect("2D vectors"),
            Expr::add([Expr::mul([x, y]), Expr::integer(-6),])
        );
    }

    #[test]
    fn vector_operations_report_shape_and_resource_errors() {
        let one = Vector::new(vec![Expr::integer(1)]).expect("1D vector");
        let two = Vector::new(vec![Expr::integer(1), Expr::integer(2)]).expect("2D vector");
        assert_eq!(
            one.dot(&two),
            Err(GeometryError::DimensionMismatch { left: 1, right: 2 })
        );
        assert_eq!(
            one.cross_2d(&two),
            Err(GeometryError::UnexpectedDimension {
                expected: 2,
                actual: 1,
            })
        );
        assert_eq!(
            Vector::zero(MAX_GEOMETRY_DIMENSION + 1),
            Err(GeometryError::DimensionTooLarge {
                actual: MAX_GEOMETRY_DIMENSION + 1,
                maximum: MAX_GEOMETRY_DIMENSION,
            })
        );
    }

    #[test]
    fn scalar_domain_conditions_survive_vector_arithmetic() {
        let x = Expr::symbol("x");
        let reciprocal = Expr::pow(x.clone(), -1).expect("symbolic reciprocal");
        let vector = Vector::new(vec![reciprocal]).expect("1D vector");
        let scaled = vector.scale(&x);

        assert!(
            scaled.coordinates()[0]
                .as_rational()
                .is_some_and(|rational| rational.is_one())
        );
        assert!(
            scaled.coordinates()[0]
                .domain_conditions()
                .contains(&DomainCondition::NonZero(x))
        );
    }
}
