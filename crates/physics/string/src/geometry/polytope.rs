//! Exact lattice polytopes and anticanonical toric hypersurface invariants.
//!
//! Facets use primitive inward normals. The polar convention is
//! `P* = {v : <m, v> >= -1 for all m in P}`.

use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet};

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Signed, Zero};
use symrs_algebra::integer_gcd;
use symrs_algebra::linear::{dense_modular, normal_forms::DenseMatrix};
use thiserror::Error;

/// A full-dimensional convex lattice polytope in ambient dimensions 0 through 4.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct LatticePolytope {
    vertices: Vec<Vec<BigInt>>,
    facets: Vec<Facet>,
}

/// A facet supporting inequality `<normal, x> >= offset`.
#[derive(Clone, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub struct Facet {
    normal: Vec<BigInt>,
    offset: BigInt,
}

/// A nonempty face, including the polytope itself.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Face {
    dimension: usize,
    active_facets: Vec<usize>,
    interior_lattice_points: Vec<Vec<BigInt>>,
}

/// Hodge and Euler invariants of a generic toric Calabi–Yau hypersurface
/// after maximal projective crepant partial resolution of the ambient variety.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CalabiYauInvariants {
    h11: BigInt,
    h21: BigInt,
    euler: BigInt,
}

/// Invalid input or an unsupported operation on a lattice polytope.
#[derive(Debug, Error, Eq, PartialEq)]
#[non_exhaustive]
pub enum PolytopeError {
    #[error(transparent)]
    Cancelled(#[from] symrs_core::Cancelled),
    #[error("could not certify exact lattice matrix computation")]
    MatrixFailure,
    #[error("a lattice polytope requires at least one point")]
    EmptyInput,
    #[error("unsupported ambient dimension {0}; expected 0 through 4")]
    UnsupportedDimension(usize),
    #[error("point {point} has dimension {found}; expected {expected}")]
    InconsistentDimension {
        point: usize,
        expected: usize,
        found: usize,
    },
    #[error("the points do not span their ambient space")]
    NotFullDimensional,
    #[error(
        "hull of {points} distinct points in dimension {dimension} exceeds the facet search budget"
    )]
    HullBudgetExceeded { points: usize, dimension: usize },
    #[error("a bounded polar requires the origin to be strictly interior")]
    OriginNotInterior,
    #[error("the lattice polytope is not reflexive")]
    NotReflexive,
    #[error("Calabi–Yau hypersurface invariants require dimension 3 or 4, not {0}")]
    UnsupportedHypersurfaceDimension(usize),
}

impl LatticePolytope {
    /// Constructs the convex hull of integer points, discarding duplicates and nonvertices.
    ///
    /// The small-dimensional hull algorithm tests the supporting hyperplanes
    /// spanned by sets of `d` input points in dimension `d`.
    ///
    /// # Errors
    /// Returns an error for empty input, ambient dimension above 4,
    /// inconsistent coordinate lengths, a lower-dimensional hull, or a search exceeding
    /// 100,000 candidate subsets or 4,000,000 worst-case point tests after deduplication.
    pub fn new<T: Into<BigInt>>(
        points: impl IntoIterator<Item = impl IntoIterator<Item = T>>,
    ) -> Result<Self, PolytopeError> {
        let mut points = points
            .into_iter()
            .map(|point| point.into_iter().map(Into::into).collect::<Vec<BigInt>>())
            .collect::<Vec<_>>();
        let first = points.first().ok_or(PolytopeError::EmptyInput)?;
        let dimension = first.len();
        if dimension > 4 {
            return Err(PolytopeError::UnsupportedDimension(dimension));
        }
        for (index, point) in points.iter().enumerate().skip(1) {
            if point.len() != dimension {
                return Err(PolytopeError::InconsistentDimension {
                    point: index,
                    expected: dimension,
                    found: point.len(),
                });
            }
        }
        points.sort_unstable();
        points.dedup();
        let facets = hull_facets(&points, dimension)?;
        let mut vertices = Vec::new();
        for point in points {
            let normals = facets
                .iter()
                .filter(|facet| facet.evaluate(&point) == facet.offset)
                .map(|facet| facet.normal.clone())
                .collect();
            if rank(normals, dimension)? == dimension {
                vertices.push(point);
            }
        }
        Ok(Self { vertices, facets })
    }

    /// Returns the ambient dimension, which is also the dimension of the hull.
    #[must_use]
    pub fn dimension(&self) -> usize {
        self.vertices[0].len()
    }

    /// Returns the distinct hull vertices in lexicographic order.
    #[must_use]
    pub fn vertices(&self) -> &[Vec<BigInt>] {
        &self.vertices
    }

    /// Returns the facets sorted lexicographically by `(normal, offset)`.
    #[must_use]
    pub fn facets(&self) -> &[Facet] {
        &self.facets
    }

    /// Tests membership in the closed polytope. A mismatched dimension returns `false`.
    #[must_use]
    pub fn contains(&self, point: &[BigInt]) -> bool {
        point.len() == self.dimension()
            && self
                .facets
                .iter()
                .all(|facet| facet.evaluate(point) >= facet.offset)
    }

    /// Tests whether the origin is strictly interior and the polar is integral.
    #[must_use]
    pub fn is_reflexive(&self) -> bool {
        let minus_one = -BigInt::one();
        self.facets.iter().all(|facet| facet.offset == minus_one)
    }

    /// Returns the polar vertices in lexicographic order, including rational vertices.
    ///
    /// # Errors
    /// Returns [`PolytopeError::OriginNotInterior`] if the polar is unbounded.
    pub fn polar_vertices(&self) -> Result<Vec<Vec<BigRational>>, PolytopeError> {
        if self.dimension() == 0 {
            return Ok(vec![vec![]]);
        }
        if self.facets.iter().any(|facet| !facet.offset.is_negative()) {
            return Err(PolytopeError::OriginNotInterior);
        }
        let mut vertices: Vec<_> = self
            .facets
            .iter()
            .map(|facet| {
                let denominator = -&facet.offset;
                facet
                    .normal
                    .iter()
                    .map(|coordinate| BigRational::new(coordinate.clone(), denominator.clone()))
                    .collect::<Vec<_>>()
            })
            .collect();
        vertices.sort_unstable();
        Ok(vertices)
    }

    /// Returns the polar as a lattice polytope.
    ///
    /// # Errors
    /// Returns [`PolytopeError::NotReflexive`] if the origin is not strictly
    /// interior or the polar has nonintegral vertices.
    pub fn polar_dual(&self) -> Result<Self, PolytopeError> {
        if !self.is_reflexive() {
            return Err(PolytopeError::NotReflexive);
        }
        Ok(self.reflexive_polar())
    }

    /// Enumerates the lattice points of the closed polytope in lexicographic order.
    /// The enumeration is bounded by the coordinate box of the vertices and
    /// prunes coordinate prefixes using the supporting inequalities.
    #[must_use]
    pub fn lattice_points(&self) -> Vec<Vec<BigInt>> {
        let mut points = Vec::new();
        self.visit_lattice_points(|point, _| points.push(point.to_vec()));
        points
    }

    /// Lists the nonempty faces, ordered by active facet indices, with the lattice
    /// points in each relative interior. A face may have no interior lattice points.
    ///
    /// # Errors
    /// Returns an error if computing the ranks of the active normals is interrupted
    /// or cannot be certified.
    pub fn faces(&self) -> Result<Vec<Face>, PolytopeError> {
        let mut interiors: BTreeMap<_, Vec<_>> = self
            .face_supports()
            .into_iter()
            .map(|support| (support, Vec::new()))
            .collect();
        self.visit_lattice_points(|point, residuals| {
            let support: Vec<_> = active_facets(residuals).collect();
            interiors
                .get_mut(&support)
                .expect("the active facets of a lattice point determine a face")
                .push(point.to_vec());
        });
        let dimension = self.dimension();
        interiors
            .into_iter()
            .map(|(active_facets, interior_lattice_points)| {
                let normals = active_facets
                    .iter()
                    .map(|&index| self.facets[index].normal.clone())
                    .collect();
                Ok(Face {
                    dimension: dimension - rank(normals, dimension)?,
                    active_facets,
                    interior_lattice_points,
                })
            })
            .collect()
    }

    /// Computes the invariants with `self` as the **Newton polytope** of the
    /// hypersurface. In dimension four this is Batyrev’s hypersurface formula;
    /// using the polar as input interchanges the threefold Hodge numbers.
    /// For dimension three the resolved generic hypersurface is a K3 surface.
    ///
    /// # Errors
    /// Returns an error if the ambient dimension is not 3 or 4 or if the
    /// polytope is not reflexive.
    pub fn calabi_yau_invariants(&self) -> Result<CalabiYauInvariants, PolytopeError> {
        let dimension = self.dimension();
        if !matches!(dimension, 3 | 4) {
            return Err(PolytopeError::UnsupportedHypersurfaceDimension(dimension));
        }
        if !self.is_reflexive() {
            return Err(PolytopeError::NotReflexive);
        }
        if dimension == 3 {
            return Ok(CalabiYauInvariants {
                h11: 20.into(),
                h21: 0.into(),
                euler: 24.into(),
            });
        }
        let h21 = self.batyrev_hodge();
        let h11 = self.reflexive_polar().batyrev_hodge();
        let euler = 2 * (&h11 - &h21);
        Ok(CalabiYauInvariants { h11, h21, euler })
    }

    fn reflexive_polar(&self) -> Self {
        if self.dimension() == 0 {
            return self.clone();
        }
        // Polarity interchanges facets and vertices; <m, v> = -1 on incidence
        // implies each primal vertex is already primitive as a dual normal.
        let mut vertices: Vec<_> = self
            .facets
            .iter()
            .map(|facet| facet.normal.clone())
            .collect();
        vertices.sort_unstable();
        let facets = self
            .vertices
            .iter()
            .map(|normal| Facet {
                normal: normal.clone(),
                offset: -BigInt::one(),
            })
            .collect();
        Self { vertices, facets }
    }

    fn visit_lattice_points(&self, mut visit: impl FnMut(&[BigInt], &[BigInt])) {
        let bounds: Vec<_> = (0..self.dimension())
            .map(|axis| {
                let (mut low, mut high) = (&self.vertices[0][axis], &self.vertices[0][axis]);
                for vertex in &self.vertices[1..] {
                    low = low.min(&vertex[axis]);
                    high = high.max(&vertex[axis]);
                }
                (low, high)
            })
            .collect();
        let mut suffix_max = vec![vec![BigInt::zero(); self.facets.len()]; bounds.len() + 1];
        for (axis, &(low, high)) in bounds.iter().enumerate().rev() {
            for (index, facet) in self.facets.iter().enumerate() {
                let coefficient = &facet.normal[axis];
                let extremum = if coefficient.is_negative() { low } else { high };
                suffix_max[axis][index] = &suffix_max[axis + 1][index] + coefficient * extremum;
            }
        }
        let offsets: Vec<_> = self
            .facets
            .iter()
            .map(|facet| facet.offset.clone())
            .collect();
        self.scan_lattice_points(
            &bounds,
            &suffix_max,
            &mut Vec::with_capacity(bounds.len()),
            &offsets,
            &mut visit,
        );
    }

    fn scan_lattice_points(
        &self,
        bounds: &[(&BigInt, &BigInt)],
        suffix_max: &[Vec<BigInt>],
        point: &mut Vec<BigInt>,
        residuals: &[BigInt],
        visit: &mut impl FnMut(&[BigInt], &[BigInt]),
    ) {
        let axis = point.len();
        if axis == bounds.len() {
            visit(point, residuals);
            return;
        }
        let (low, high) = bounds[axis];
        let (mut low, mut high) = (low.clone(), high.clone());
        for ((facet, residual), tail) in
            self.facets.iter().zip(residuals).zip(&suffix_max[axis + 1])
        {
            let coefficient = &facet.normal[axis];
            let required = residual - tail;
            match coefficient.sign() {
                num_bigint::Sign::Plus => {
                    low = low.max(
                        BigRational::new(required, coefficient.clone())
                            .ceil()
                            .to_integer(),
                    );
                }
                num_bigint::Sign::Minus => {
                    high = high.min(
                        BigRational::new(required, coefficient.clone())
                            .floor()
                            .to_integer(),
                    );
                }
                num_bigint::Sign::NoSign if required.is_positive() => return,
                num_bigint::Sign::NoSign => {}
            }
        }
        while low <= high {
            let next_residuals = self
                .facets
                .iter()
                .zip(residuals)
                .map(|(facet, residual)| residual - &facet.normal[axis] * &low)
                .collect::<Vec<_>>();
            point.push(low.clone());
            self.scan_lattice_points(bounds, suffix_max, point, &next_residuals, visit);
            point.pop();
            low += 1;
        }
    }

    fn face_supports(&self) -> BTreeSet<Vec<usize>> {
        // Intersect vertex supports to get the support of the smallest face
        // containing those vertices; this also works for nonsimple faces.
        let mut supports = BTreeSet::from([Vec::<usize>::new()]);
        for vertex in &self.vertices {
            let support: Vec<_> = self
                .facets
                .iter()
                .enumerate()
                .filter_map(|(index, facet)| {
                    (facet.evaluate(vertex) == facet.offset).then_some(index)
                })
                .collect();
            let intersections = supports
                .iter()
                .map(|existing| {
                    existing
                        .iter()
                        .copied()
                        .filter(|index| support.binary_search(index).is_ok())
                        .collect::<Vec<_>>()
                })
                .collect::<Vec<_>>();
            supports.extend(intersections);
            supports.insert(support);
        }
        supports
    }

    fn batyrev_hodge(&self) -> BigInt {
        let mut value = -BigInt::from(self.dimension() + 1);
        self.visit_lattice_points(|_, residuals| {
            let mut active = active_facets(residuals);
            match (active.next(), active.next(), active.next()) {
                (Some(_), None, None) => {}
                (Some(left), Some(right), None) => {
                    // A ridge has exactly two incident facets. Their normals
                    // bound its dual edge. The base point count plus the
                    // correction l*(dual edge) is the edge’s lattice length.
                    let edge = difference(&self.facets[left].normal, &self.facets[right].normal);
                    value += coordinate_gcd(&edge);
                }
                _ => value += 1,
            }
        });
        value
    }
}

impl Facet {
    /// Returns the primitive inward normal.
    #[must_use]
    pub fn normal(&self) -> &[BigInt] {
        &self.normal
    }

    /// Returns the supporting plane offset.
    #[must_use]
    pub fn offset(&self) -> &BigInt {
        &self.offset
    }

    /// Tests equality in the supporting plane, not membership in the bounded face.
    /// A mismatched coordinate dimension returns `false`.
    #[must_use]
    pub fn contains(&self, point: &[BigInt]) -> bool {
        point.len() == self.normal.len() && self.evaluate(point) == self.offset
    }

    fn evaluate(&self, point: &[BigInt]) -> BigInt {
        dot(&self.normal, point)
    }
}

impl Face {
    /// The dimension of this face in its affine span.
    #[must_use]
    pub fn dimension(&self) -> usize {
        self.dimension
    }

    /// The indices of the containing facets in [`LatticePolytope::facets`].
    #[must_use]
    pub fn active_facets(&self) -> &[usize] {
        &self.active_facets
    }

    /// The relative-interior lattice points in lexicographic order.
    #[must_use]
    pub fn interior_lattice_points(&self) -> &[Vec<BigInt>] {
        &self.interior_lattice_points
    }
}

impl CalabiYauInvariants {
    /// The Hodge number `h^(1,1)`.
    #[must_use]
    pub fn h11(&self) -> &BigInt {
        &self.h11
    }

    /// The Hodge number `h^(2,1)`, zero for a K3 surface.
    #[must_use]
    pub fn h21(&self) -> &BigInt {
        &self.h21
    }

    /// The topological Euler characteristic.
    #[must_use]
    pub fn euler_characteristic(&self) -> &BigInt {
        &self.euler
    }
}

const MAX_HULL_SUBSETS: usize = 100_000;
const MAX_HULL_POINT_TESTS: usize = 4_000_000;

fn hull_facets(points: &[Vec<BigInt>], dimension: usize) -> Result<Vec<Facet>, PolytopeError> {
    if dimension == 0 {
        return Ok(Vec::new());
    }
    let count = points.len();
    if count <= dimension {
        return Err(PolytopeError::NotFullDimensional);
    }
    // Each of C(count, dimension) candidate planes may need every point.
    let subsets = (0..dimension).fold(1_usize, |n, i| n.saturating_mul(count - i) / (i + 1));
    if subsets > MAX_HULL_SUBSETS || subsets.saturating_mul(count) > MAX_HULL_POINT_TESTS {
        return Err(PolytopeError::HullBudgetExceeded {
            points: count,
            dimension,
        });
    }
    let differences = points[1..]
        .iter()
        .map(|point| difference(point, &points[0]))
        .collect();
    if rank(differences, dimension)? != dimension {
        return Err(PolytopeError::NotFullDimensional);
    }
    let mut facets = BTreeSet::new();
    let mut basis = (0..dimension).collect::<Vec<_>>();
    loop {
        if let Some(facet) = supporting_facet(points, &basis)? {
            facets.insert(facet);
        }
        let Some(pivot) = (0..dimension)
            .rev()
            .find(|&index| basis[index] < points.len() - dimension + index)
        else {
            break;
        };
        basis[pivot] += 1;
        for index in pivot + 1..dimension {
            basis[index] = basis[index - 1] + 1;
        }
    }
    Ok(facets.into_iter().collect())
}

fn supporting_facet(
    points: &[Vec<BigInt>],
    basis: &[usize],
) -> Result<Option<Facet>, PolytopeError> {
    let anchor = &points[basis[0]];
    let differences: Vec<_> = basis[1..]
        .iter()
        .map(|&index| difference(&points[index], anchor))
        .collect();
    let mut normal: Vec<_> = (0..basis.len())
        .map(|axis| {
            let minor = differences
                .iter()
                .map(|row| {
                    row.iter()
                        .enumerate()
                        .filter_map(|(j, value)| (j != axis).then_some(value).cloned())
                        .collect()
                })
                .collect();
            let value = determinant(minor)?;
            Ok(if axis % 2 == 0 { value } else { -value })
        })
        .collect::<Result<_, PolytopeError>>()?;
    if normal.iter().all(Zero::is_zero) {
        return Ok(None);
    }
    let offset = dot(&normal, anchor);
    let mut side = Ordering::Equal;
    for point in points {
        let position = dot(&normal, point).cmp(&offset);
        if position == Ordering::Equal {
            continue;
        }
        if side != Ordering::Equal && side != position {
            return Ok(None);
        }
        side = position;
    }
    let divisor = coordinate_gcd(&normal);
    let scale = if side == Ordering::Less {
        -divisor
    } else {
        divisor
    };
    for coordinate in &mut normal {
        *coordinate /= &scale;
    }
    Ok(Some(Facet {
        normal,
        offset: offset / scale,
    }))
}

fn dense(rows: Vec<Vec<BigInt>>, columns: usize) -> Result<DenseMatrix<BigInt>, PolytopeError> {
    DenseMatrix::new(rows.len(), columns, rows.into_iter().flatten().collect())
        .map_err(|_| PolytopeError::MatrixFailure)
}

fn determinant(rows: Vec<Vec<BigInt>>) -> Result<BigInt, PolytopeError> {
    let n = rows.len();
    dense_modular::determinant(&dense(rows, n)?)?.ok_or(PolytopeError::MatrixFailure)
}

fn rank(rows: Vec<Vec<BigInt>>, columns: usize) -> Result<usize, PolytopeError> {
    let reduced =
        dense_modular::rref(&dense(rows, columns)?)?.ok_or(PolytopeError::MatrixFailure)?;
    Ok(reduced.pivots.len())
}

fn active_facets(residuals: &[BigInt]) -> impl Iterator<Item = usize> + '_ {
    residuals
        .iter()
        .enumerate()
        .filter_map(|(index, residual)| residual.is_zero().then_some(index))
}

fn coordinate_gcd(coordinates: &[BigInt]) -> BigInt {
    coordinates.iter().fold(BigInt::zero(), |gcd, coordinate| {
        integer_gcd(&gcd, coordinate)
    })
}

fn dot(left: &[BigInt], right: &[BigInt]) -> BigInt {
    left.iter().zip(right).map(|(a, b)| a * b).sum()
}

fn difference(left: &[BigInt], right: &[BigInt]) -> Vec<BigInt> {
    left.iter().zip(right).map(|(a, b)| a - b).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hull_limits_bound_subsets_and_point_tests_after_deduplication() {
        let points = (0..50).map(|x: i32| [x, x.pow(2), x.pow(3), x.pow(4)]);
        assert_eq!(
            LatticePolytope::new(points),
            Err(PolytopeError::HullBudgetExceeded {
                points: 50,
                dimension: 4
            })
        );
        assert_eq!(
            LatticePolytope::new((0..250).map(|x| [x, x * x])),
            Err(PolytopeError::HullBudgetExceeded {
                points: 250,
                dimension: 2
            })
        );
        let repeated = [[0, 0], [1, 0], [0, 1]].into_iter().cycle().take(300);
        assert_eq!(LatticePolytope::new(repeated).unwrap().vertices().len(), 3);
    }

    #[test]
    fn cancelled_face_rank_is_not_a_dimension() {
        let interval = LatticePolytope::new([[-1], [1]]).unwrap();
        let token = symrs_core::CancellationToken::new();
        token.cancel();
        symrs_core::with_cancellation(&token, || {
            assert!(matches!(interval.faces(), Err(PolytopeError::Cancelled(_))));
            assert!(matches!(
                LatticePolytope::new([[-1], [1]]),
                Err(PolytopeError::Cancelled(_))
            ));
        });
    }

    #[test]
    fn rejects_invalid_hull_input() {
        assert_eq!(
            LatticePolytope::new(Vec::<Vec<i64>>::new()),
            Err(PolytopeError::EmptyInput)
        );
        assert_eq!(
            LatticePolytope::new([[0; 5]]),
            Err(PolytopeError::UnsupportedDimension(5))
        );
        assert_eq!(
            LatticePolytope::new([vec![0, 0], vec![1]]),
            Err(PolytopeError::InconsistentDimension {
                point: 1,
                expected: 2,
                found: 1
            })
        );
        assert_eq!(
            LatticePolytope::new([[0, 0], [1, 1], [2, 2], [1, 1]]),
            Err(PolytopeError::NotFullDimensional)
        );
    }

    #[test]
    fn zero_dimensional_polytope_is_a_self_dual_point() {
        let point = LatticePolytope::new([[] as [i64; 0], []]).expect("zero-dimensional hull");
        assert_eq!(point.dimension(), 0);
        assert_eq!(point.vertices(), &[Vec::<BigInt>::new()]);
        assert!(point.facets().is_empty());
        assert!(point.is_reflexive());
        assert_eq!(point.polar_dual().expect("zero-dimensional polar"), point);
        assert_eq!(
            point.polar_vertices().expect("polar vertices"),
            vec![Vec::<BigRational>::new()]
        );
        assert_eq!(point.lattice_points(), vec![Vec::<BigInt>::new()]);
        let faces = point.faces().unwrap();
        assert_eq!(faces.len(), 1);
        assert_eq!(faces[0].dimension(), 0);
        assert!(faces[0].active_facets().is_empty());
        assert_eq!(faces[0].interior_lattice_points(), point.vertices());
    }

    #[test]
    fn hull_is_canonical_and_facets_are_primitive_supporting_planes() {
        let hull =
            LatticePolytope::new([[1, 1], [-1, 1], [1, -1], [0, -1], [0, 0], [-1, -1], [1, 1]])
                .expect("a square hull");
        let square =
            LatticePolytope::new([[-1, -1], [-1, 1], [1, -1], [1, 1]]).expect("square corners");
        assert_eq!(hull, square);
        assert_eq!(hull.dimension(), 2);
        assert_eq!(
            hull.vertices(),
            &integer_points([[-1, -1], [-1, 1], [1, -1], [1, 1]])
        );
        assert_eq!(hull.facets().len(), 4);
        assert_eq!(
            hull.facets().iter().map(Facet::normal).collect::<Vec<_>>(),
            integer_points([[-1, 0], [0, -1], [0, 1], [1, 0]])
        );
        assert!(
            hull.facets()
                .iter()
                .all(|facet| facet.offset() == &BigInt::from(-1))
        );
        assert!(hull.is_reflexive());
        let outside = integers([1, 2]);
        assert!(hull.facets()[0].contains(&outside));
        assert!(!hull.contains(&outside));
        assert!(!hull.facets()[0].contains(&integers([1])));
        assert!(!hull.contains(&integers([1])));
        assert_eq!(
            hull.calabi_yau_invariants(),
            Err(PolytopeError::UnsupportedHypersurfaceDimension(2))
        );
    }

    #[test]
    fn polar_respects_origin_and_lattice_requirements() {
        let interval = LatticePolytope::new([[-2], [1]]).expect("a nonreflexive interval");
        assert!(!interval.is_reflexive());
        assert_eq!(
            interval.lattice_points(),
            integer_points([[-2], [-1], [0], [1]])
        );
        assert_eq!(
            interval.polar_vertices().expect("bounded rational polar"),
            vec![
                vec![BigRational::from_integer((-1).into())],
                vec![BigRational::new(1.into(), 2.into())],
            ]
        );
        assert_eq!(interval.polar_dual(), Err(PolytopeError::NotReflexive));
        for lower in [0, 1] {
            let displaced = LatticePolytope::new([[lower], [2]]).expect("a displaced interval");
            assert!(!displaced.is_reflexive());
            assert_eq!(
                displaced.polar_vertices(),
                Err(PolytopeError::OriginNotInterior)
            );
        }
        let symmetric = LatticePolytope::new([[-1], [1]]).expect("the reflexive interval");
        assert_eq!(symmetric.polar_dual().expect("integral polar"), symmetric);
    }

    #[test]
    fn lattice_enumeration_is_exact_beyond_machine_integer_coordinates() {
        let shift = BigInt::one() << 150usize;
        let translate = |[x, y]: [i32; 2]| vec![&shift + x, y - &shift];
        let triangle =
            LatticePolytope::new([[0, 0], [1, 3], [3, 1]].map(translate)).expect("triangle hull");
        assert_eq!(
            triangle.lattice_points(),
            [[0, 0], [1, 1], [1, 2], [1, 3], [2, 1], [2, 2], [3, 1]].map(translate)
        );
        let faces = triangle.faces().unwrap();
        assert_eq!(faces.len(), 7);
        assert_eq!(faces[0].dimension(), 2);
        assert_eq!(
            faces[0].interior_lattice_points(),
            &[[1, 1], [1, 2], [2, 1]].map(translate)
        );
        assert!(
            faces.iter().any(|face| face.dimension() == 1
                && face.interior_lattice_points() == [translate([2, 2])])
        );
    }

    #[test]
    fn face_partition_handles_nonsimple_vertices_and_empty_relative_interiors() {
        let octahedron = LatticePolytope::new([
            [-1, 0, 0],
            [0, -1, 0],
            [0, 0, -1],
            [0, 0, 1],
            [0, 1, 0],
            [1, 0, 0],
        ])
        .expect("an octahedron");
        let faces = octahedron.faces().unwrap();
        let dimensions = |dimension| {
            faces
                .iter()
                .filter(move |face| face.dimension() == dimension)
        };
        assert_eq!(faces.len(), 27);
        assert_eq!(dimensions(0).count(), 6);
        assert_eq!(dimensions(1).count(), 12);
        assert_eq!(dimensions(2).count(), 8);
        assert_eq!(dimensions(3).count(), 1);
        assert!(dimensions(0).all(
            |face| face.active_facets().len() == 4 && face.interior_lattice_points().len() == 1
        ));
        assert!(dimensions(1).all(
            |face| face.active_facets().len() == 2 && face.interior_lattice_points().is_empty()
        ));
        assert!(dimensions(2).all(
            |face| face.active_facets().len() == 1 && face.interior_lattice_points().is_empty()
        ));
        assert_eq!(
            faces[0].interior_lattice_points(),
            &integer_points([[0, 0, 0]])
        );
        assert_eq!(
            faces
                .iter()
                .map(|face| face.interior_lattice_points().len())
                .sum::<usize>(),
            octahedron.lattice_points().len()
        );
        let points = octahedron.lattice_points();
        for face in &faces {
            let expected = points
                .iter()
                .filter(|point| {
                    (0..octahedron.facets().len())
                        .filter(|&i| octahedron.facets()[i].contains(point))
                        .eq(face.active_facets().iter().copied())
                })
                .collect::<Vec<_>>();
            assert_eq!(
                face.interior_lattice_points().iter().collect::<Vec<_>>(),
                expected
            );
        }
    }

    #[test]
    fn quintic_and_mirror_have_reversed_hodge_numbers() {
        let rays = LatticePolytope::new([
            [-1, -1, -1, -1],
            [0, 0, 0, 1],
            [0, 0, 1, 0],
            [0, 1, 0, 0],
            [1, 0, 0, 0],
        ])
        .expect("the fan simplex of projective four-space");
        let newton = rays.polar_dual().expect("the quintic Newton simplex");
        assert_eq!(newton.lattice_points().len(), 126);
        assert_eq!(rays.lattice_points().len(), 6);
        assert_eq!(newton.polar_dual().expect("the polar of the polar"), rays);
        assert_eq!(
            LatticePolytope::new(newton.vertices().to_vec()).expect("reconstructed hull"),
            newton
        );
        assert_invariants(&newton, 1, 101, -200);
        assert_invariants(&rays, 101, 1, 200);
    }

    #[test]
    fn weighted_octic_has_hodge_numbers_two_and_eighty_six() {
        // The rays satisfy v0 + v1 + 2*v2 + 2*v3 + 2*v4 = 0.
        let rays = LatticePolytope::new([
            [-1, -2, -2, -2],
            [1, 0, 0, 0],
            [0, 1, 0, 0],
            [0, 0, 1, 0],
            [0, 0, 0, 1],
        ])
        .expect("the weighted projective fan simplex");
        let newton = rays
            .polar_dual()
            .expect("the weighted octic Newton simplex");
        assert_eq!(newton.lattice_points().len(), 105);
        assert_invariants(&newton, 2, 86, -168);
    }

    #[test]
    fn bicubic_in_product_of_projective_planes() {
        let newton = product_of_polygons([[-1, -1], [-1, 2], [2, -1]]);
        assert_eq!(newton.lattice_points().len(), 100);
        assert_invariants(&newton, 2, 83, -162);
    }

    #[test]
    fn batyrev_includes_dual_edge_corrections() {
        // Each of the eight vertex-times-diamond ridges has one relative-interior
        // point; its dual edge in a square has lattice length two.
        let newton = product_of_polygons([[-1, 0], [0, -1], [0, 1], [1, 0]]);
        assert_eq!(newton.lattice_points().len(), 25);
        assert_invariants(&newton, 12, 28, -32);
        assert_invariants(&newton.polar_dual().expect("reflexive product"), 28, 12, 32);
    }

    #[test]
    fn reflexive_k3_invariants_require_reflexivity() {
        let rays = LatticePolytope::new([[-1, -1, -1], [0, 0, 1], [0, 1, 0], [1, 0, 0]])
            .expect("the fan simplex of projective three-space");
        let newton = rays.polar_dual().expect("the quartic Newton simplex");
        assert_eq!(newton.lattice_points().len(), 35);
        assert_invariants(&newton, 20, 0, 24);
        assert_invariants(&rays, 20, 0, 24);
        let nonreflexive = LatticePolytope::new([[-2, -2, -2], [0, 0, 2], [0, 2, 0], [2, 0, 0]])
            .expect("dilated simplex");
        assert_eq!(
            nonreflexive.calabi_yau_invariants(),
            Err(PolytopeError::NotReflexive)
        );
    }

    fn integers<const D: usize>(point: [i32; D]) -> Vec<BigInt> {
        point.into_iter().map(BigInt::from).collect()
    }

    fn integer_points<const D: usize, const N: usize>(points: [[i32; D]; N]) -> Vec<Vec<BigInt>> {
        points.into_iter().map(integers).collect()
    }

    fn product_of_polygons<const N: usize>(vertices: [[i32; 2]; N]) -> LatticePolytope {
        LatticePolytope::new(
            vertices
                .into_iter()
                .flat_map(|[x, y]| vertices.into_iter().map(move |[z, w]| [x, y, z, w])),
        )
        .expect("product of reflexive polygons")
    }

    fn assert_invariants(polytope: &LatticePolytope, h11: i32, h21: i32, euler: i32) {
        assert!(polytope.is_reflexive());
        let invariants = polytope
            .calabi_yau_invariants()
            .expect("reflexive hypersurface invariants");
        assert_eq!(invariants.h11(), &BigInt::from(h11));
        assert_eq!(invariants.h21(), &BigInt::from(h21));
        assert_eq!(invariants.euler_characteristic(), &BigInt::from(euler));
    }
}
