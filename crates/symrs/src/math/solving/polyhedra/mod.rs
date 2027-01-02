//! Exact rational polyhedra in halfspace and generator representations.
//!
//! The represented sets are closed real polyhedra, with exact rational input
//! and generator data. No geometric predicate uses floating point.

mod description;
mod ehrhart;
mod faces;
mod generators;
mod limits;

use num_rational::BigRational;
use num_traits::{Signed, Zero};
use thiserror::Error;

use super::linear_program::LinearProgramError;
use limits::Work;

pub use ehrhart::EhrhartQuasiPolynomial;
pub use faces::{Face, FaceLattice};
pub use generators::{HPolyhedron, VPolyhedron};
pub use limits::{PolyhedronLimits, PolyhedronResource};

/// An inequality `normal · x <= bound` in rational coordinates.
#[derive(Clone, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub struct Halfspace {
    normal: Vec<BigRational>,
    bound: BigRational,
}

impl Halfspace {
    /// Forms an inequality. Its dimension and coefficients are validated by the polyhedron.
    #[must_use]
    pub const fn new(normal: Vec<BigRational>, bound: BigRational) -> Self {
        Self { normal, bound }
    }

    /// The left-hand-side coefficients in ambient coordinate order.
    #[must_use]
    pub fn normal(&self) -> &[BigRational] {
        &self.normal
    }

    /// The right-hand side of the inequality.
    #[must_use]
    pub const fn bound(&self) -> &BigRational {
        &self.bound
    }

    fn contradiction(dimension: usize) -> Self {
        Self::new(
            vec![BigRational::zero(); dimension],
            BigRational::from_integer((-1).into()),
        )
    }
}

/// Invalid input or an exhausted exact computation budget.
#[derive(Clone, Debug, Eq, Error, PartialEq)]
#[non_exhaustive]
pub enum PolyhedronError {
    /// The caller requested cancellation or a deadline expired.
    #[error(transparent)]
    Cancelled(#[from] crate::Cancelled),
    /// The requested polyhedral workspace does not fit in memory.
    #[error("cannot allocate the polyhedral workspace")]
    Allocation,
    /// A coordinate vector or operand has a different ambient dimension.
    #[error("expected ambient dimension {expected}, got {actual}")]
    DimensionMismatch { expected: usize, actual: usize },
    /// A coordinate index is out of range or occurs twice in a projection.
    #[error("invalid or duplicate projection coordinate {0}")]
    InvalidCoordinate(usize),
    /// Recession directions cannot describe a nonempty polyhedron without a point.
    #[error("recession generators require at least one point")]
    MissingPoint,
    /// Raw rational inputs must have positive denominators.
    #[error("invalid rational denominator")]
    InvalidRational,
    /// The operation requires a bounded set.
    #[error("the polyhedron is unbounded")]
    Unbounded,
    /// Relative-interior reciprocity is defined here for positive dilations.
    #[error("relative-interior counting requires a positive dilation")]
    NonPositiveDilation,
    /// The specified finite limit was exhausted.
    #[error("polyhedron exceeded the {resource} resource limit ({limit})")]
    ResourceLimit {
        resource: PolyhedronResource,
        limit: u64,
    },
    /// Exact simplex failed or exceeded its configured budget.
    #[error(transparent)]
    LinearProgram(#[from] LinearProgramError),
    /// Exact rational matrix elimination failed.
    #[error(transparent)]
    LinearAlgebra(#[from] symrs_algebra::linear::matrix::RationalFunctionMatrixError),
}

fn validate_vector(
    values: &[BigRational],
    dimension: usize,
    work: &Work,
) -> Result<(), PolyhedronError> {
    check_dimension(dimension, values.len())?;
    for value in values {
        validate_rational(value, work)?;
    }
    Ok(())
}

fn check_dimension(expected: usize, actual: usize) -> Result<(), PolyhedronError> {
    if expected != actual {
        return Err(PolyhedronError::DimensionMismatch { expected, actual });
    }
    Ok(())
}

fn validate_rational(value: &BigRational, work: &Work) -> Result<(), PolyhedronError> {
    if !value.denom().is_positive() {
        return Err(PolyhedronError::InvalidRational);
    }
    work.check_value(value)
}

#[cfg(test)]
mod tests {
    use num_bigint::BigInt;
    use num_rational::BigRational;
    use num_traits::{One, Zero};

    use super::{
        HPolyhedron, Halfspace, PolyhedronError, PolyhedronLimits, PolyhedronResource, VPolyhedron,
    };

    fn q(n: i64) -> BigRational {
        BigRational::from_integer(n.into())
    }

    fn vector(values: &[i64]) -> Vec<BigRational> {
        values.iter().copied().map(q).collect()
    }

    fn half(normal: &[i64], bound: i64) -> Halfspace {
        Halfspace::new(vector(normal), q(bound))
    }

    #[test]
    fn simplex_round_trip_has_exact_vertices() {
        let limits = PolyhedronLimits::default();
        let simplex = HPolyhedron::new(
            2,
            vec![half(&[-1, 0], 0), half(&[0, -1], 0), half(&[1, 1], 1)],
            limits,
        )
        .unwrap();
        let vertices = simplex.to_v(limits).unwrap();
        assert_eq!(
            vertices.points(),
            &[vector(&[0, 0]), vector(&[0, 1]), vector(&[1, 0])]
        );
        assert!(vertices.is_bounded());
        let facets = vertices.to_h(limits).unwrap();
        assert_eq!(facets.inequalities().len(), 3);
        assert_eq!(facets.to_v(limits).unwrap(), vertices);
        assert_lattice_ehrhart(&vertices, [1, 3, 6, 10, 15], [0, 0, 1, 3]);
    }

    #[test]
    fn cube_and_cross_polytope_are_polar() {
        let limits = PolyhedronLimits::default();
        let axis = [
            vector(&[-1, 0, 0]),
            vector(&[0, -1, 0]),
            vector(&[0, 0, -1]),
            vector(&[0, 0, 1]),
            vector(&[0, 1, 0]),
            vector(&[1, 0, 0]),
        ];
        let cube = HPolyhedron::new(
            3,
            axis.iter()
                .cloned()
                .map(|normal| Halfspace::new(normal, q(1)))
                .collect(),
            limits,
        )
        .unwrap()
        .to_v(limits)
        .unwrap();
        assert_eq!(cube.points().len(), 8);
        let cross = cube.polar(limits).unwrap().to_v(limits).unwrap();
        assert_eq!(cross.points(), &axis);
        assert_eq!(cross.to_h(limits).unwrap().inequalities().len(), 8);
        assert_eq!(cross.polar(limits).unwrap().to_v(limits).unwrap(), cube);
        assert_lattice_ehrhart(&cross, [1, 7, 25, 63, 129], [1, 7, 25, 63]);
        let unit_vertices = cube
            .points()
            .iter()
            .map(|point| point.iter().map(|x| (x + q(1)) / q(2)).collect())
            .collect();
        let unit_cube = bounded(unit_vertices, limits);
        assert_lattice_ehrhart(&unit_cube, [1, 8, 27, 64, 125], [0, 1, 8, 27]);
    }

    fn assert_lattice_ehrhart(polytope: &VPolyhedron, counts: [i64; 5], interiors: [i64; 4]) {
        let polynomial = polytope.ehrhart(PolyhedronLimits::default()).unwrap();
        assert_eq!(polynomial.period(), 1);
        for ((dilation, closed), interior) in (1..=4).zip(counts[1..].iter()).zip(interiors) {
            assert_eq!(polynomial.evaluate(dilation), BigInt::from(*closed));
            assert_eq!(
                polynomial.relative_interior(dilation),
                Ok(BigInt::from(interior))
            );
        }
        assert_eq!(polynomial.evaluate(0), BigInt::from(counts[0]));
    }

    #[test]
    fn cone_description_checks_adjacency_before_pairing() {
        let limits = PolyhedronLimits::default();
        let cone = HPolyhedron::new(
            3,
            vec![
                half(&[1, 0, -1], 0),
                half(&[-1, 0, -1], 0),
                half(&[0, 1, -1], 0),
                half(&[0, -1, -1], 0),
                half(&[-1, 0, 0], 0),
            ],
            limits,
        )
        .unwrap()
        .to_v(limits)
        .unwrap();
        assert_eq!(cone.points(), &[vector(&[0, 0, 0])]);
        assert_eq!(
            cone.rays(),
            &[
                vector(&[0, -1, 1]),
                vector(&[0, 1, 1]),
                vector(&[1, -1, 1]),
                vector(&[1, 1, 1])
            ]
        );
        assert!(cone.lineality().is_empty());
    }

    #[test]
    fn lineality_survives_homogenization_and_conic_biduality() {
        let limits = PolyhedronLimits::default();
        let half_plane = HPolyhedron::new(2, vec![half(&[0, -1], -2)], limits)
            .unwrap()
            .to_v(limits)
            .unwrap();
        assert_eq!(half_plane.points(), &[vector(&[0, 2])]);
        assert_eq!(half_plane.rays(), &[vector(&[0, 1])]);
        assert_eq!(half_plane.lineality(), &[vector(&[1, 0])]);
        assert_eq!(
            half_plane.to_h(limits).unwrap().to_v(limits).unwrap(),
            half_plane
        );
        assert!(!half_plane.is_bounded());
        let dual = half_plane.dual_cone(limits).unwrap().to_v(limits).unwrap();
        assert_eq!(dual.points(), &[vector(&[0, 0])]);
        assert_eq!(dual.rays(), &[vector(&[0, 1])]);
        assert!(dual.lineality().is_empty());
        let bidual = dual.dual_cone(limits).unwrap().to_v(limits).unwrap();
        assert_eq!(bidual.points(), &[vector(&[0, 0])]);
        assert_eq!(bidual.rays(), half_plane.rays());
        assert_eq!(bidual.lineality(), half_plane.lineality());
    }

    #[test]
    fn empty_and_zero_dimensional_polyhedra_remain_distinct() {
        let limits = PolyhedronLimits::default();
        let empty =
            HPolyhedron::new(2, vec![half(&[1, 0], 0), half(&[-1, 0], -1)], limits).unwrap();
        let v = empty.to_v(limits).unwrap();
        assert!(v.is_empty());
        assert!(v.rays().is_empty() && v.lineality().is_empty());
        assert!(v.to_h(limits).unwrap().to_v(limits).unwrap().is_empty());
        assert!(
            empty
                .project(&[], limits)
                .unwrap()
                .to_v(limits)
                .unwrap()
                .is_empty()
        );
        let whole = HPolyhedron::new(2, Vec::new(), limits).unwrap();
        assert_eq!(whole.to_v(limits).unwrap().lineality().len(), 2);
        let point = whole.project(&[], limits).unwrap().to_v(limits).unwrap();
        assert_eq!(point.points(), &[Vec::<BigRational>::new()]);
        assert!(!point.is_empty() && point.is_bounded());
        assert_eq!(v.polar(limits).unwrap(), whole);
    }

    #[test]
    fn projection_eliminates_coordinates_and_prunes_implied_rows() {
        let limits = PolyhedronLimits::default();
        let h = HPolyhedron::new(
            2,
            vec![
                half(&[1, 0], 2),
                half(&[-1, 1], 0),
                half(&[0, -1], 0),
                half(&[1, -2], 3),
            ],
            limits,
        )
        .unwrap();
        assert_eq!(h.remove_redundancy(limits).unwrap().inequalities().len(), 3);
        let projected = h.project(&[1], limits).unwrap();
        assert_eq!(projected.inequalities(), &[half(&[-1], 0), half(&[1], 2)]);
        let reversed = h.project(&[1, 0], limits).unwrap().to_v(limits).unwrap();
        assert_eq!(
            reversed.points(),
            &[vector(&[0, 0]), vector(&[0, 2]), vector(&[2, 2])]
        );
        assert_eq!(
            h.project(&[1, 1], limits),
            Err(PolyhedronError::InvalidCoordinate(1))
        );
    }

    #[test]
    fn minkowski_sum_quotients_new_lineality_and_discards_redundant_points() {
        let limits = PolyhedronLimits::default();
        let left = VPolyhedron::new(
            2,
            vec![vector(&[0, 0]), vector(&[0, 2]), vector(&[0, 1])],
            vec![vector(&[1, 0])],
            Vec::new(),
            limits,
        )
        .unwrap();
        let right = VPolyhedron::new(
            2,
            vec![vector(&[0, 0]), vector(&[0, 3])],
            vec![vector(&[-1, 0])],
            Vec::new(),
            limits,
        )
        .unwrap();
        let sum = left.minkowski_sum(&right, limits).unwrap();
        assert_eq!(sum.points(), &[vector(&[0, 0]), vector(&[0, 5])]);
        assert!(sum.rays().is_empty());
        assert_eq!(sum.lineality(), &[vector(&[1, 0])]);
    }

    #[test]
    fn conversion_above_sixteen_dimensions_observes_bounds_and_cancellation() {
        const LIMITS: PolyhedronLimits = PolyhedronLimits::unbounded();
        let h = HPolyhedron::new(24, vec![], PolyhedronLimits::default()).unwrap();
        let v = h.to_v(PolyhedronLimits::default()).unwrap();
        assert_eq!(v.lineality().len(), 24);
        assert_eq!(v.to_h(LIMITS).unwrap(), h);
        assert!(matches!(
            h.to_v(LIMITS.with_max_dimension(16)),
            Err(PolyhedronError::ResourceLimit {
                resource: PolyhedronResource::Dimension,
                limit: 16
            })
        ));
        assert_eq!(
            HPolyhedron::new(usize::MAX, vec![], LIMITS),
            Err(PolyhedronError::Allocation)
        );
        let token = crate::CancellationToken::new();
        token.cancel();
        assert_eq!(
            crate::with_cancellation(&token, || h.to_v(LIMITS)),
            Err(PolyhedronError::Cancelled(crate::Cancelled::requested()))
        );
    }

    #[test]
    fn redundancy_uses_independent_simplex_precision() {
        use crate::math::solving::linear_program::{
            LinearProgramError, LinearProgramLimits, LinearProgramResource,
        };
        let limits = PolyhedronLimits::unbounded().with_max_coefficient_bits(2);
        let h = HPolyhedron::new(1, vec![half(&[3], 2), half(&[2], 3)], limits).unwrap();
        // The primitive inputs fit in two bits, but the dual bound 4/3 does not.
        assert_eq!(
            h.remove_redundancy(limits).unwrap().inequalities(),
            &[half(&[3], 2)]
        );
        let tight = limits
            .with_linear_program(LinearProgramLimits::unbounded().with_max_coefficient_bits(2));
        assert!(matches!(
            h.remove_redundancy(tight),
            Err(PolyhedronError::LinearProgram(
                LinearProgramError::ResourceLimit {
                    resource: LinearProgramResource::CoefficientBits,
                    limit: 2
                }
            ))
        ));
    }

    #[test]
    fn invalid_inputs_and_resource_limits_are_typed() {
        let limits = PolyhedronLimits::default();
        let malformed = Halfspace::new(
            vector(&[1]),
            BigRational::new_raw(BigInt::from(1), BigInt::from(0)),
        );
        assert_eq!(
            HPolyhedron::new(1, vec![malformed], limits),
            Err(PolyhedronError::InvalidRational)
        );
        assert_eq!(
            HPolyhedron::new(2, vec![half(&[1], 0)], limits),
            Err(PolyhedronError::DimensionMismatch {
                expected: 2,
                actual: 1
            })
        );
        assert_eq!(
            VPolyhedron::new(1, vec![], vec![vector(&[1])], vec![], limits),
            Err(PolyhedronError::MissingPoint)
        );
        let h = HPolyhedron::new(1, vec![half(&[1], 8)], limits).unwrap();
        assert_eq!(
            h.to_v(limits.with_max_operations(0)),
            Err(PolyhedronError::ResourceLimit {
                resource: PolyhedronResource::Operations,
                limit: 0,
            })
        );
        assert_eq!(
            h.to_v(limits.with_max_coefficient_bits(3)),
            Err(PolyhedronError::ResourceLimit {
                resource: PolyhedronResource::CoefficientBits,
                limit: 3,
            })
        );
    }

    #[test]
    fn square_face_lattice_and_zero_dimensional_volume_have_exact_conventions() {
        let limits = PolyhedronLimits::default();
        let square = VPolyhedron::new(
            2,
            vec![
                vector(&[0, 0]),
                vector(&[0, 1]),
                vector(&[1, 0]),
                vector(&[1, 1]),
            ],
            vec![],
            vec![],
            limits,
        )
        .unwrap();
        let lattice = square.face_lattice(limits).unwrap();
        let dimensions = lattice
            .faces()
            .iter()
            .map(super::Face::dimension)
            .collect::<Vec<_>>();
        assert_eq!(
            dimensions,
            [
                None,
                Some(0),
                Some(0),
                Some(0),
                Some(0),
                Some(1),
                Some(1),
                Some(1),
                Some(1),
                Some(2)
            ]
        );
        assert_eq!(lattice.covers().len(), 16);
        assert_eq!(square.volume(limits).unwrap(), q(1));
        assert_eq!(
            VPolyhedron::new(0, vec![], vec![], vec![], limits)
                .unwrap()
                .volume(limits)
                .unwrap(),
            q(0)
        );
        let point = VPolyhedron::new(0, vec![vec![]], vec![], vec![], limits).unwrap();
        assert_eq!(point.volume(limits).unwrap(), q(1));
        assert_eq!(point.face_lattice(limits).unwrap().covers(), &[(0, 1)]);
        assert!(matches!(
            point.face_lattice(limits.with_max_faces(1)),
            Err(PolyhedronError::ResourceLimit {
                resource: PolyhedronResource::Faces,
                ..
            })
        ));
    }

    fn fraction(numerator: i32, denominator: i32) -> BigRational {
        BigRational::new(numerator.into(), denominator.into())
    }

    fn bounded(points: Vec<Vec<BigRational>>, limits: PolyhedronLimits) -> VPolyhedron {
        VPolyhedron::new(points[0].len(), points, vec![], vec![], limits).unwrap()
    }

    #[test]
    fn affine_cyclic_polytopes_round_trip_with_small_coefficients() {
        let defaults = PolyhedronLimits::default();
        let tight = defaults.with_max_coefficient_bits(128);
        for (count, f_vector) in [
            (9, &[9, 36, 54, 27][..]),
            (9, &[9, 36, 74, 75, 30][..]),
            (10, &[10, 45, 70, 35][..]),
        ] {
            let dimension = f_vector.len();
            // A nonsingular rational affine image of (t, t², ..., tᵈ).
            let points = (1_i64..=count)
                .map(|t| {
                    let mut power = 1;
                    (1..=dimension)
                        .map(|k| {
                            power *= t;
                            let k = i64::try_from(k).unwrap();
                            q(power + k * t - 3) / q(k + 1)
                        })
                        .collect()
                })
                .collect::<Vec<_>>();
            let polytope = bounded(points.clone(), defaults);
            assert_eq!(polytope.points(), points);
            assert!(polytope.is_bounded());
            let facets = polytope.to_h(tight).unwrap();
            assert_eq!(facets.inequalities().len(), f_vector[dimension - 1]);
            assert_eq!(facets.to_v(tight).unwrap(), polytope);
            let lattice = polytope.face_lattice(tight).unwrap();
            for (dim, &expected) in f_vector.iter().enumerate() {
                let faces = lattice
                    .faces()
                    .iter()
                    .filter(|face| face.dimension() == Some(dim));
                assert_eq!(faces.count(), expected);
            }
        }
    }

    #[test]
    fn projection_reduces_the_whole_affine_row_after_each_elimination() {
        let limits = PolyhedronLimits::default();
        let h = HPolyhedron::new(
            3,
            vec![
                half(&[2, 1, 7], 3),
                half(&[2, 1, -7], 3),
                half(&[0, -2, 0], 0),
                Halfspace::new(vec![q(1), fraction(1, 2), fraction(7, 2)], fraction(3, 2)),
            ],
            limits,
        )
        .unwrap();
        let projected = h.project(&[0], limits).unwrap();
        assert_eq!(projected.inequalities(), &[half(&[2], 3)]);
        let generators = projected.to_v(limits).unwrap();
        assert_eq!(generators.points(), &[vec![fraction(3, 2)]]);
        assert_eq!(generators.rays(), &[vector(&[-1])]);
    }

    #[test]
    fn explicit_coefficient_limit_accepts_exactly_65536_bits() {
        let limits = PolyhedronLimits::default();
        let row = |shift: usize| {
            Halfspace::new(
                vector(&[1]),
                BigRational::from_integer(BigInt::one() << shift),
            )
        };
        HPolyhedron::new(1, vec![row(65_536)], limits).unwrap();
        let limits = limits.with_max_coefficient_bits(65_536);
        HPolyhedron::new(1, vec![row(65_535)], limits).unwrap();
        assert_eq!(
            HPolyhedron::new(1, vec![row(65_536)], limits),
            Err(PolyhedronError::ResourceLimit {
                resource: PolyhedronResource::CoefficientBits,
                limit: 65_536,
            })
        );
    }

    #[test]
    fn rational_interval_has_three_distinct_residues_and_negative_residue_reciprocity() {
        let limits = PolyhedronLimits::default();
        let interval = bounded(vec![vec![fraction(1, 3)], vec![fraction(2, 3)]], limits);
        let ehrhart = interval.ehrhart(limits).unwrap();
        assert_eq!(ehrhart.period(), 3);
        for (residue, constant) in [
            (0, fraction(1, 1)),
            (1, fraction(-1, 3)),
            (2, fraction(1, 3)),
        ] {
            assert_eq!(
                ehrhart.coefficients(residue),
                Some([constant, fraction(1, 3)].as_slice())
            );
        }
        assert_eq!(ehrhart.coefficients(3), None);
        assert_eq!(ehrhart.evaluate(-2), BigInt::from(-1));
        assert_eq!(ehrhart.evaluate(7), BigInt::from(2));
        assert_eq!(ehrhart.relative_interior(1), Ok(BigInt::zero()));
        assert_eq!(ehrhart.relative_interior(2), Ok(BigInt::one()));
        for n in [-1, 0] {
            assert_eq!(
                ehrhart.relative_interior(n),
                Err(PolyhedronError::NonPositiveDilation)
            );
        }
        assert_eq!(
            interval.ehrhart(limits.with_max_period(2)),
            Err(PolyhedronError::ResourceLimit {
                resource: PolyhedronResource::Period,
                limit: 2
            })
        );
    }

    #[test]
    fn projection_tests_integrality_of_the_dilate_in_dependent_coordinates() {
        let limits = PolyhedronLimits::default();
        let segment = bounded(
            vec![
                vec![fraction(0, 1), fraction(1, 2)],
                vec![fraction(2, 1), fraction(3, 2)],
            ],
            limits,
        );
        let ehrhart = segment.ehrhart(limits).unwrap();
        for (dilation, closed, interior) in [(1, 1, 1), (2, 3, 1), (3, 3, 3), (4, 5, 3)] {
            assert_eq!(ehrhart.evaluate(dilation), BigInt::from(closed));
            assert_eq!(
                ehrhart.relative_interior(dilation),
                Ok(BigInt::from(interior))
            );
        }
    }

    #[test]
    fn birkhoff_b3_counts_within_its_four_dimensional_projected_box_budget() {
        let permutations = [
            [0, 1, 2],
            [0, 2, 1],
            [1, 0, 2],
            [1, 2, 0],
            [2, 0, 1],
            [2, 1, 0],
        ];
        let vertices = permutations
            .into_iter()
            .map(|columns| {
                let mut point = vec![BigRational::zero(); 9];
                for (row, column) in columns.into_iter().enumerate() {
                    point[3 * row + column] = BigRational::one();
                }
                point
            })
            .collect();
        let limits = PolyhedronLimits::default().with_max_lattice_candidates(1_000);
        let birkhoff = bounded(vertices, limits);
        let ehrhart = birkhoff.ehrhart(limits).unwrap();
        assert_eq!(ehrhart.period(), 1);
        for (dilation, expected) in [(0, 1), (1, 6), (2, 21), (3, 55), (4, 120), (5, 231)] {
            assert_eq!(ehrhart.evaluate(dilation), BigInt::from(expected));
        }
        assert_eq!(ehrhart.relative_interior(2), Ok(BigInt::zero()));
        assert_eq!(ehrhart.relative_interior(3), Ok(BigInt::one()));
        assert_eq!(
            birkhoff.ehrhart(limits.with_max_lattice_candidates(978)),
            Err(PolyhedronError::ResourceLimit {
                resource: PolyhedronResource::LatticeCandidates,
                limit: 978
            })
        );
    }

    #[test]
    fn empty_polyhedra_count_zero_and_unbounded_polyhedra_are_rejected() {
        let limits = PolyhedronLimits::default();
        let empty = VPolyhedron::new(1, vec![], vec![], vec![], limits).unwrap();
        let ehrhart = empty.ehrhart(limits).unwrap();
        assert_eq!(ehrhart.period(), 1);
        assert_eq!(ehrhart.evaluate(0), BigInt::zero());
        assert_eq!(ehrhart.evaluate(3), BigInt::zero());
        assert_eq!(ehrhart.relative_interior(3), Ok(BigInt::zero()));
        let ray = VPolyhedron::new(
            1,
            vec![vec![fraction(0, 1)]],
            vec![vec![fraction(1, 1)]],
            vec![],
            limits,
        )
        .unwrap();
        assert_eq!(ray.ehrhart(limits), Err(PolyhedronError::Unbounded));
    }
}
