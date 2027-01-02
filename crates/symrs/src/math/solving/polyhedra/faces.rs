//! Face incidence and exact volume of bounded rational polyhedra.

use std::cmp::Reverse;
use std::collections::{BTreeMap, BTreeSet, btree_map::Entry};

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Signed, Zero};
use symrs_algebra::linear::matrix::RationalFunctionMatrix;

use super::{Halfspace, PolyhedronError, PolyhedronLimits, PolyhedronResource, VPolyhedron, Work};

/// A face identified by the indices of its vertices in [`VPolyhedron::points`].
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Face {
    vertices: Vec<usize>,
    dimension: Option<usize>,
}

impl Face {
    /// Sorted indices of the vertices lying in this face.
    pub fn vertex_indices(&self) -> &[usize] {
        &self.vertices
    }

    /// The affine dimension, or `None` for the empty face.
    pub const fn dimension(&self) -> Option<usize> {
        self.dimension
    }
}

/// The faces of a bounded polyhedron ordered by inclusion.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct FaceLattice {
    faces: Vec<Face>,
    covers: Vec<(usize, usize)>,
}

impl FaceLattice {
    /// Faces by increasing dimension, with the empty face first and full face last.
    /// For an empty polyhedron, these are the same face.
    pub fn faces(&self) -> &[Face] {
        &self.faces
    }

    /// The cover relation as `(lower, upper)` indices into [`Self::faces`].
    pub fn covers(&self) -> &[(usize, usize)] {
        &self.covers
    }
}

impl VPolyhedron {
    /// Enumerates faces and their immediate inclusions, including empty and full faces.
    ///
    /// # Errors
    ///
    /// Returns an error for an unbounded polyhedron or if a resource limit is exceeded.
    pub fn face_lattice(&self, limits: PolyhedronLimits) -> Result<FaceLattice, PolyhedronError> {
        crate::check_cancelled()?;
        if !self.is_bounded() {
            return Err(PolyhedronError::Unbounded);
        }
        let mut work = Work::new(limits);
        work.check_size(PolyhedronResource::Faces, 1)?;
        let rank = self.affine_dimension_with(&mut work)?;
        let incidences = if rank.is_some_and(|rank| rank > 0) {
            facet_incidence(&self.halfspaces_with(&mut work)?, self.points(), &mut work)?
        } else {
            Vec::new()
        };
        face_lattice(self.points().len(), rank, &incidences, &mut work)
    }

    /// Returns the ordinary volume in the ambient space.
    ///
    /// The empty polyhedron and lower-dimensional polyhedra have volume zero.
    /// The nonempty polyhedron in zero-dimensional ambient space has volume one.
    ///
    /// # Errors
    ///
    /// Returns an error for an unbounded polyhedron or if a resource limit is exceeded.
    pub fn volume(&self, limits: PolyhedronLimits) -> Result<BigRational, PolyhedronError> {
        crate::check_cancelled()?;
        if !self.is_bounded() {
            return Err(PolyhedronError::Unbounded);
        }
        let mut work = Work::new(limits);
        if self.affine_dimension_with(&mut work)? != Some(self.dimension()) {
            return Ok(BigRational::zero());
        }
        self.projected_volume(&(0..self.dimension()).collect::<Vec<_>>(), &mut work)
    }

    /// Returns the volume in a deterministic rational affine chart.
    ///
    /// The chart projects onto the lexicographically first increasing sequence of
    /// ambient coordinate indices whose restriction to the affine hull is bijective
    /// onto the coordinate space. This uses ordinary Lebesgue measure in those
    /// coordinates, not Euclidean measure induced on the affine hull, nor in
    /// general the measure normalized by its integer lattice. The empty polyhedron
    /// has volume zero; any nonempty zero-dimensional polyhedron has volume one.
    ///
    /// # Errors
    ///
    /// Returns an error for an unbounded polyhedron or if a resource limit is exceeded.
    pub fn affine_volume(&self, limits: PolyhedronLimits) -> Result<BigRational, PolyhedronError> {
        crate::check_cancelled()?;
        if !self.is_bounded() {
            return Err(PolyhedronError::Unbounded);
        }
        let mut work = Work::new(limits);
        let Some(axes) = self.affine_axes_with(&mut work)? else {
            return Ok(BigRational::zero());
        };
        self.projected_volume(&axes, &mut work)
    }

    /// Returns the affine dimension, or `None` if the polyhedron is empty.
    ///
    /// # Errors
    ///
    /// Returns an error if a resource limit is exceeded.
    pub fn affine_dimension(
        &self,
        limits: PolyhedronLimits,
    ) -> Result<Option<usize>, PolyhedronError> {
        self.affine_dimension_with(&mut Work::new(limits))
    }

    pub(super) fn affine_dimension_with(
        &self,
        work: &mut Work,
    ) -> Result<Option<usize>, PolyhedronError> {
        self.affine_directions(work)?
            .map(|rows| projection_rank(&rows, &(0..self.dimension()).collect::<Vec<_>>(), work))
            .transpose()
    }

    pub(super) fn affine_axes_with(
        &self,
        work: &mut Work,
    ) -> Result<Option<Vec<usize>>, PolyhedronError> {
        let Some(rows) = self.affine_directions(work)? else {
            return Ok(None);
        };
        let columns = (0..self.dimension()).collect::<Vec<_>>();
        let rank = projection_rank(&rows, &columns, work)?;
        if rank == columns.len() {
            return Ok(Some(columns));
        }
        let mut axes = Vec::with_capacity(rank);
        for column in columns {
            if axes.len() == rank {
                break;
            }
            axes.push(column);
            if projection_rank(&rows, &axes, work)? < axes.len() {
                axes.pop();
            }
        }
        Ok(Some(axes))
    }

    fn affine_directions(
        &self,
        work: &mut Work,
    ) -> Result<Option<Vec<Vec<BigRational>>>, PolyhedronError> {
        self.check_limits(work)?;
        let Some((origin, points)) = self.points().split_first() else {
            return Ok(None);
        };
        let generators = self.rays().iter().chain(self.lineality());
        let count = points.len() + self.rays().len() + self.lineality().len();
        work.charge(count.saturating_mul(self.dimension()))?;
        let mut rows = Vec::with_capacity(count);
        for point in points {
            let row = point
                .iter()
                .zip(origin)
                .map(|(x, base)| x - base)
                .collect::<Vec<_>>();
            for value in &row {
                work.check_value(value)?;
            }
            rows.push(row);
        }
        rows.extend(generators.cloned());
        Ok(Some(rows))
    }

    fn projected_volume(
        &self,
        axes: &[usize],
        work: &mut Work,
    ) -> Result<BigRational, PolyhedronError> {
        let dim = axes.len();
        if dim == 0 {
            let volume = BigRational::one();
            work.check_value(&volume)?;
            return Ok(volume);
        }
        let vertices = (0..self.points().len()).collect::<Vec<_>>();
        let incidences = if vertices.len() == dim + 1 {
            Vec::new()
        } else {
            facet_incidence(&self.halfspaces_with(work)?, self.points(), work)?
        };
        let scaled_volume = pulling_determinants(self.points(), axes, &incidences, vertices, work)?;
        work.charge(dim)?;
        let mut factorial = BigRational::one();
        for factor in 2..=dim {
            factorial *= BigInt::from(factor);
            work.check_value(&factorial)?;
        }
        let volume = scaled_volume / factorial;
        work.check_value(&volume)?;
        Ok(volume)
    }
}

fn face_lattice(
    vertices: usize,
    rank: Option<usize>,
    incidences: &[Vec<usize>],
    work: &mut Work,
) -> Result<FaceLattice, PolyhedronError> {
    let mut faces = vec![Face {
        vertices: (0..vertices).collect(),
        dimension: rank,
    }];
    let mut covers = Vec::new();
    let mut level_start = 0;
    if let Some(rank) = rank {
        for dimension in (0..=rank).rev() {
            crate::check_cancelled()?;
            let mut next = BTreeMap::<Vec<usize>, Vec<usize>>::new();
            let mut count = faces.len();
            for (upper, face) in faces.iter().enumerate().skip(level_start) {
                let lower = if dimension == 0 {
                    vec![Vec::new()]
                } else {
                    lower_faces(&face.vertices, incidences, work)?
                };
                for vertices in lower {
                    work.charge(1)?;
                    match next.entry(vertices) {
                        Entry::Occupied(mut entry) => entry.get_mut().push(upper),
                        Entry::Vacant(entry) => {
                            count += 1;
                            work.check_size(PolyhedronResource::Faces, count)?;
                            entry.insert(vec![upper]);
                        }
                    }
                }
            }
            level_start = faces.len();
            for (vertices, uppers) in next {
                let lower = faces.len();
                faces.push(Face {
                    vertices,
                    dimension: dimension.checked_sub(1),
                });
                covers.extend(uppers.into_iter().map(|upper| (lower, upper)));
            }
        }
    }
    faces.reverse();
    let last = faces.len() - 1;
    for (lower, upper) in &mut covers {
        (*lower, *upper) = (last - *lower, last - *upper);
    }
    Ok(FaceLattice { faces, covers })
}

fn facet_incidence(
    inequalities: &[Halfspace],
    points: &[Vec<BigRational>],
    work: &mut Work,
) -> Result<Vec<Vec<usize>>, PolyhedronError> {
    let mut incidence = BTreeSet::new();
    for row in inequalities {
        let mut tight = Vec::new();
        for (index, point) in points.iter().enumerate() {
            if &work.dot(row.normal(), point)? == row.bound() {
                tight.push(index);
            }
        }
        if !tight.is_empty() && tight.len() < points.len() {
            incidence.insert(tight);
        }
    }
    Ok(incidence.into_iter().collect())
}

fn lower_faces(
    face: &[usize],
    incidences: &[Vec<usize>],
    work: &mut Work,
) -> Result<Vec<Vec<usize>>, PolyhedronError> {
    let mut intersections = Vec::new();
    for incident_vertices in incidences {
        work.charge(membership_work(face.len(), incident_vertices.len()))?;
        let cut = face
            .iter()
            .copied()
            .filter(|vertex| incident_vertices.binary_search(vertex).is_ok())
            .collect::<Vec<_>>();
        if !cut.is_empty() && cut.len() < face.len() {
            intersections.push(cut);
        }
    }
    intersections.sort_unstable_by_key(|cut| Reverse(cut.len()));
    // The maximal proper intersections are the facets of this face, even when
    // multiple supporting rows induce the same subface or a redundant smaller one.
    let mut facets: Vec<Vec<usize>> = Vec::new();
    'cuts: for cut in intersections {
        for facet in &facets {
            work.charge(membership_work(cut.len(), facet.len()))?;
            if cut.iter().all(|vertex| facet.binary_search(vertex).is_ok()) {
                continue 'cuts;
            }
        }
        facets.push(cut);
    }
    Ok(facets)
}

fn membership_work(queries: usize, haystack_len: usize) -> usize {
    queries.saturating_mul(haystack_len.ilog2() as usize + 1)
}

fn pulling_determinants(
    points: &[Vec<BigRational>],
    axes: &[usize],
    incidences: &[Vec<usize>],
    vertices: Vec<usize>,
    work: &mut Work,
) -> Result<BigRational, PolyhedronError> {
    // Each pending facet shares the first `depth` apexes of the current path.
    let mut pending = vec![(0, vertices)];
    let mut prefix = Vec::with_capacity(axes.len());
    let mut sum = BigRational::zero();
    while let Some((depth, face)) = pending.pop() {
        crate::check_cancelled()?;
        prefix.truncate(depth);
        if depth + face.len() == axes.len() + 1 {
            sum += simplex_determinant(points, axes, prefix.iter().copied().chain(face), work)?;
            work.check_value(&sum)?;
            continue;
        }
        let apex = face[0];
        prefix.push(apex);
        for facet in lower_faces(&face, incidences, work)?.into_iter().rev() {
            if facet.binary_search(&apex).is_err() {
                pending.push((prefix.len(), facet));
            }
        }
    }
    Ok(sum)
}

// Precharge dense elimination; the coefficient limit is checked at its rational
// input/output boundary, not on internal rational-function temporaries.
fn projection_rank(
    rows: &[Vec<BigRational>],
    axes: &[usize],
    work: &mut Work,
) -> Result<usize, PolyhedronError> {
    let (m, n) = (rows.len(), axes.len());
    work.charge(m.saturating_mul(n).saturating_mul(1 + 2 * m.min(n)))?;
    let entries = rows
        .iter()
        .flat_map(|row| axes.iter().map(|&axis| row[axis].clone().into()))
        .collect();
    Ok(RationalFunctionMatrix::new(m, n, entries)?.rank()?)
}

fn simplex_determinant(
    points: &[Vec<BigRational>],
    axes: &[usize],
    mut vertices: impl Iterator<Item = usize>,
    work: &mut Work,
) -> Result<BigRational, PolyhedronError> {
    let n = axes.len();
    let cells = n.saturating_mul(n);
    work.charge(cells.saturating_mul(1 + 4 * n))?;
    let origin = &points[vertices.next().expect("a simplex has an apex")];
    let mut entries = Vec::with_capacity(cells);
    for vertex in vertices {
        for &axis in axes {
            let value = &points[vertex][axis] - &origin[axis];
            work.check_value(&value)?;
            entries.push(value.into());
        }
    }
    let magnitude = RationalFunctionMatrix::new(n, n, entries)?
        .determinant()?
        .as_rational()
        .expect("a rational matrix has a rational determinant")
        .abs();
    work.check_value(&magnitude)?;
    Ok(magnitude)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn birkhoff_volume_uses_independent_coordinate_measure() {
        let permutations = [
            [0, 1, 2],
            [0, 2, 1],
            [1, 0, 2],
            [1, 2, 0],
            [2, 0, 1],
            [2, 1, 0],
        ];
        let points = permutations
            .into_iter()
            .map(|permutation| {
                (0..9)
                    .map(|k| {
                        if permutation[k / 3] == k % 3 {
                            BigRational::one()
                        } else {
                            BigRational::zero()
                        }
                    })
                    .collect()
            })
            .collect();
        let limits = PolyhedronLimits::default();
        let polytope = VPolyhedron::new(9, points, vec![], vec![], limits).unwrap();
        assert_eq!(
            polytope.affine_axes_with(&mut Work::new(limits)).unwrap(),
            Some(vec![0, 1, 3, 4])
        );
        assert_eq!(polytope.volume(limits).unwrap(), BigRational::zero());
        assert_eq!(
            polytope.affine_volume(limits).unwrap(),
            BigRational::new(1.into(), 8.into())
        );
    }
}
