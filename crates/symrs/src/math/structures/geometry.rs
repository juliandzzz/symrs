//! Exact points and affine lines over the scalar expression domain.

use num_traits::Zero;

use crate::Expr;

use crate::math::vector::{
    GeometryError, Vector, add_scalars, known_zero, require_dimension, subtract_scalars,
    validate_dimension,
};

/// A point in a finite-dimensional affine coordinate space.
///
/// Points store exact scalar expressions and are intentionally distinct from
/// vectors: subtracting two points yields a displacement vector, while adding
/// a vector to a point yields another point.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Point {
    coordinates: Box<[Expr]>,
}

impl Point {
    /// Creates a point from exact scalar coordinates.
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

    /// Returns the coordinate dimension.
    pub fn dimension(&self) -> usize {
        self.coordinates.len()
    }

    /// Returns the exact scalar coordinates.
    pub fn coordinates(&self) -> &[Expr] {
        &self.coordinates
    }

    /// Returns the displacement vector from this point to another point.
    ///
    /// # Errors
    /// Returns GeometryError::DimensionMismatch when the dimensions differ.
    pub fn vector_to(&self, other: &Self) -> Result<Vector, GeometryError> {
        self.require_same_dimension(other)?;
        Vector::new(
            other
                .coordinates
                .iter()
                .zip(self.coordinates.iter())
                .map(|(end, start)| subtract_scalars(end, start))
                .collect(),
        )
    }

    /// Translates this point by a vector of the same dimension.
    ///
    /// # Errors
    /// Returns GeometryError::DimensionMismatch when the dimensions differ.
    pub fn translated_by(&self, displacement: &Vector) -> Result<Self, GeometryError> {
        if self.dimension() != displacement.dimension() {
            return Err(GeometryError::DimensionMismatch {
                left: self.dimension(),
                right: displacement.dimension(),
            });
        }
        Self::new(
            self.coordinates
                .iter()
                .zip(displacement.coordinates().iter())
                .map(|(point, vector)| add_scalars(point, vector))
                .collect(),
        )
    }

    /// Computes the squared Euclidean distance to another point.
    ///
    /// This avoids choosing a square-root branch and remains an exact scalar
    /// expression.
    ///
    /// # Errors
    /// Returns GeometryError::DimensionMismatch when the dimensions differ.
    pub fn squared_distance(&self, other: &Self) -> Result<Expr, GeometryError> {
        Ok(self.vector_to(other)?.squared_norm())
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

/// A strict affine parametric line in two-dimensional space.
///
/// The line is origin + t * direction. Construction requires a rational
/// nonzero direction component, so its direction cannot degenerate for any
/// assignment of the remaining symbolic coordinates.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Line2 {
    origin: Point,
    direction: Vector,
}

impl Line2 {
    /// Creates a 2D line from an origin and a certified nonzero direction.
    ///
    /// At least one direction coordinate must be a known nonzero rational;
    /// symbolic coordinates are permitted in the other component.
    ///
    /// # Errors
    /// Returns GeometryError::UnexpectedDimension unless both arguments are
    /// two-dimensional, or DirectionNotProvenNonzero if the direction cannot
    /// be certified as nonzero from a rational coordinate.
    pub fn new(origin: Point, direction: Vector) -> Result<Self, GeometryError> {
        require_dimension(origin.dimension(), 2)?;
        require_dimension(direction.dimension(), 2)?;
        if !direction.coordinates().iter().any(|component| {
            component
                .as_rational()
                .is_some_and(|rational| !rational.is_zero())
        }) {
            return Err(GeometryError::DirectionNotProvenNonzero);
        }
        Ok(Self { origin, direction })
    }

    /// Returns the line's origin point.
    pub fn origin(&self) -> &Point {
        &self.origin
    }

    /// Returns the line's direction vector.
    pub fn direction(&self) -> &Vector {
        &self.direction
    }

    /// Returns the point origin + parameter * direction.
    pub fn point_at(&self, parameter: &Expr) -> Result<Point, GeometryError> {
        self.origin.translated_by(&self.direction.scale(parameter))
    }

    /// Classifies the exact intersection of two 2D affine lines.
    ///
    /// Exact rational determinants are classified immediately. When the
    /// determinant or collinearity test is symbolic, the returned conditional
    /// records the exact branch expressions instead of guessing their zero
    /// status. A generic intersection point carries the scalar DAG's
    /// nonzero-determinant domain condition.
    pub fn intersection(&self, other: &Self) -> Result<LineIntersection, GeometryError> {
        let displacement = self.origin.vector_to(&other.origin)?;
        let determinant = self.direction.cross_2d(&other.direction)?;
        let collinearity = displacement.cross_2d(&self.direction)?;

        if known_zero(&determinant) == Some(true) {
            return Ok(match known_zero(&collinearity) {
                Some(true) => LineIntersection::Coincident,
                Some(false) => LineIntersection::Parallel,
                None => LineIntersection::Conditional {
                    determinant,
                    collinearity,
                    point_if_unique: None,
                },
            });
        }

        let numerator = displacement.cross_2d(&other.direction)?;
        let parameter = Expr::mul([numerator, Expr::pow(determinant.clone(), -1)?]);
        let point = self.point_at(&parameter)?;

        if known_zero(&determinant) == Some(false) {
            Ok(LineIntersection::Unique(point))
        } else {
            Ok(LineIntersection::Conditional {
                determinant,
                collinearity,
                point_if_unique: Some(point),
            })
        }
    }
}

/// Exact classification of a pair of 2D affine lines.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum LineIntersection {
    /// The determinant is a known nonzero rational and the unique point is
    /// unconditional within the source expressions' domains.
    Unique(Point),
    /// The lines have a known zero determinant and nonzero offset cross product.
    Parallel,
    /// The lines have a known zero determinant and zero offset cross product.
    Coincident,
    /// Zero status depends on symbolic parameters and is not guessed.
    ///
    /// The point is present exactly when the determinant is not known zero;
    /// that point is valid where determinant is nonzero. In every conditional
    /// result, determinant != 0 selects the unique-point branch. When the
    /// determinant is zero, collinearity == 0 selects Coincident and
    /// collinearity != 0 selects Parallel.
    Conditional {
        /// Cross product of the two direction vectors.
        determinant: Expr,
        /// Cross product of the origin displacement with the first direction.
        collinearity: Expr,
        /// Generic intersection point, if a nonzero determinant remains possible.
        point_if_unique: Option<Point>,
    },
}

#[cfg(test)]
mod tests {
    use super::{Line2, LineIntersection, Point};
    use crate::math::{GeometryError, Vector};
    use crate::{DomainCondition, Expr};
    use num_traits::Zero;

    fn point(x: i64, y: i64) -> Point {
        Point::new(vec![Expr::integer(x), Expr::integer(y)]).expect("2D point")
    }

    fn vector(x: i64, y: i64) -> Vector {
        Vector::new(vec![Expr::integer(x), Expr::integer(y)]).expect("2D vector")
    }

    fn line(origin: Point, direction: Vector) -> Line2 {
        Line2::new(origin, direction).expect("strict 2D line")
    }

    #[test]
    fn affine_point_difference_translation_and_distance_are_invariant() {
        let first = point(1, 2);
        let second = point(4, 6);
        let displacement = first.vector_to(&second).expect("same dimension");

        assert_eq!(
            displacement.coordinates(),
            &[Expr::integer(3), Expr::integer(4)]
        );
        assert_eq!(
            first.translated_by(&displacement).expect("same dimension"),
            second
        );
        assert_eq!(first.squared_distance(&second), Ok(Expr::integer(25)));
    }

    #[test]
    fn line_intersections_cover_unique_parallel_and_coincident_cases() {
        let diagonal = line(point(0, 0), vector(1, 1));
        let opposite = line(point(0, 1), vector(1, -1));
        let intersection = diagonal
            .intersection(&opposite)
            .expect("exact line intersection");
        assert_eq!(
            intersection,
            LineIntersection::Unique(
                Point::new(vec![
                    Expr::rational(1, 2).expect("nonzero denominator"),
                    Expr::rational(1, 2).expect("nonzero denominator"),
                ])
                .expect("2D point")
            )
        );

        let horizontal = line(point(0, 0), vector(1, 0));
        let distinct_parallel = line(point(0, 1), vector(2, 0));
        assert_eq!(
            horizontal.intersection(&distinct_parallel),
            Ok(LineIntersection::Parallel)
        );

        let same_line = line(point(2, 2), vector(3, 3));
        assert_eq!(
            diagonal.intersection(&same_line),
            Ok(LineIntersection::Coincident)
        );
    }

    #[test]
    fn symbolic_determinants_return_guarded_conditional_intersections() {
        let t = Expr::symbol("t");
        let horizontal = line(point(0, 0), vector(1, 0));
        let sloped = Line2::new(
            point(0, 1),
            Vector::new(vec![Expr::integer(1), t.clone()]).expect("2D vector"),
        )
        .expect("direction has a nonzero rational component");

        let result = horizontal
            .intersection(&sloped)
            .expect("conditional intersection");
        let LineIntersection::Conditional {
            determinant,
            collinearity,
            point_if_unique: Some(point),
        } = result
        else {
            panic!("symbolic determinant must retain its conditional branches");
        };
        assert_eq!(determinant, t.clone());
        assert_eq!(collinearity, Expr::integer(-1));
        assert_eq!(
            point.coordinates()[0],
            Expr::mul([
                Expr::integer(-1),
                Expr::pow(t.clone(), -1).expect("symbolic reciprocal"),
            ])
        );
        assert!(
            point.coordinates()[1]
                .as_rational()
                .is_some_and(|rational| rational.is_zero())
        );
        assert!(
            point.coordinates()[0]
                .domain_conditions()
                .contains(&DomainCondition::NonZero(t.clone()))
        );
        assert!(
            point.coordinates()[1]
                .domain_conditions()
                .contains(&DomainCondition::NonZero(t))
        );
    }

    #[test]
    fn symbolic_parallel_case_is_conditional_and_zero_directions_are_rejected() {
        let y = Expr::symbol("y");
        let first = line(point(0, 0), vector(1, 0));
        let offset = Point::new(vec![Expr::integer(0), y.clone()]).expect("2D point");
        let second = line(offset, vector(2, 0));
        assert_eq!(
            first.intersection(&second),
            Ok(LineIntersection::Conditional {
                determinant: Expr::integer(0),
                collinearity: Expr::mul([Expr::integer(-1), y]),
                point_if_unique: None,
            })
        );

        assert_eq!(
            Line2::new(point(0, 0), vector(0, 0)),
            Err(GeometryError::DirectionNotProvenNonzero)
        );
        assert_eq!(
            Line2::new(
                point(0, 0),
                Vector::new(vec![Expr::symbol("u"), Expr::symbol("v")]).expect("2D vector"),
            ),
            Err(GeometryError::DirectionNotProvenNonzero)
        );
    }

    #[test]
    fn point_operations_reject_dimension_mismatch() {
        let planar = point(1, 2);
        let spatial = Point::new(vec![Expr::integer(1), Expr::integer(2), Expr::integer(3)])
            .expect("3D point");
        assert_eq!(
            planar.vector_to(&spatial),
            Err(GeometryError::DimensionMismatch { left: 2, right: 3 })
        );
    }
}
