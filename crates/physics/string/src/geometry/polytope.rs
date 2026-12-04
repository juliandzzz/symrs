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
    /// inconsistent coordinate lengths, or a lower-dimensional hull.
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
        let differences = points[1..]
            .iter()
            .map(|point| difference(point, &points[0]))
            .collect();
        if rank(differences, dimension) != dimension {
            return Err(PolytopeError::NotFullDimensional);
        }
        let facets = hull_facets(&points, dimension);
        points.retain(|point| {
            let normals = facets
                .iter()
                .filter(|facet| facet.evaluate(point) == facet.offset)
                .map(|facet| facet.normal.clone())
                .collect();
            rank(normals, dimension) == dimension
        });
        Ok(Self {
            vertices: points,
            facets,
        })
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
    #[must_use]
    pub fn faces(&self) -> Vec<Face> {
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
                Face {
                    dimension: dimension - rank(normals, dimension),
                    active_facets,
                    interior_lattice_points,
                }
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

fn hull_facets(points: &[Vec<BigInt>], dimension: usize) -> Vec<Facet> {
    if dimension == 0 {
        return Vec::new();
    }
    let mut facets = BTreeSet::new();
    let mut basis = (0..dimension).collect::<Vec<_>>();
    loop {
        if let Some(facet) = supporting_facet(points, &basis) {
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
    facets.into_iter().collect()
}

fn supporting_facet(points: &[Vec<BigInt>], basis: &[usize]) -> Option<Facet> {
    let anchor = &points[basis[0]];
    let differences: Vec<_> = basis[1..]
        .iter()
        .map(|&index| difference(&points[index], anchor))
        .collect();
    let mut normal: Vec<_> = (0..basis.len())
        .map(|axis| {
            let minor: Vec<Vec<&BigInt>> = differences
                .iter()
                .map(|row| {
                    row.iter()
                        .enumerate()
                        .filter_map(|(j, value)| (j != axis).then_some(value))
                        .collect()
                })
                .collect();
            let value = determinant(&minor);
            if axis % 2 == 0 { value } else { -value }
        })
        .collect();
    if normal.iter().all(Zero::is_zero) {
        return None;
    }
    let offset = dot(&normal, anchor);
    let mut side = Ordering::Equal;
    for point in points {
        let position = dot(&normal, point).cmp(&offset);
        if position == Ordering::Equal {
            continue;
        }
        if side != Ordering::Equal && side != position {
            return None;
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
    Some(Facet {
        normal,
        offset: offset / scale,
    })
}

fn determinant(matrix: &[Vec<&BigInt>]) -> BigInt {
    let Some((first, rest)) = matrix.split_first() else {
        return BigInt::one();
    };
    first
        .iter()
        .enumerate()
        .fold(BigInt::zero(), |value, (column, entry)| {
            let minor: Vec<Vec<&BigInt>> = rest
                .iter()
                .map(|row| {
                    row.iter()
                        .enumerate()
                        .filter_map(|(j, &x)| (j != column).then_some(x))
                        .collect()
                })
                .collect();
            let term = *entry * determinant(&minor);
            if column % 2 == 0 {
                value + term
            } else {
                value - term
            }
        })
}

fn rank(mut rows: Vec<Vec<BigInt>>, columns: usize) -> usize {
    let mut rank = 0;
    for column in 0..columns {
        let Some(pivot) = (rank..rows.len()).find(|&row| !rows[row][column].is_zero()) else {
            continue;
        };
        rows.swap(rank, pivot);
        let (basis, remaining) = rows.split_at_mut(rank + 1);
        let pivot = &basis[rank];
        for row in remaining {
            let factor = std::mem::take(&mut row[column]);
            if !factor.is_zero() {
                for (entry, leading) in row[column + 1..].iter_mut().zip(&pivot[column + 1..]) {
                    *entry = &pivot[column] * &*entry - &factor * leading;
                }
            }
        }
        rank += 1;
    }
    rank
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
mod tests;
