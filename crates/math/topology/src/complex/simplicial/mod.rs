use std::alloc::Layout;
use std::collections::BTreeSet;

use super::CellularChains;
use super::canonical::{CP2, DUNCE, KLEIN, RP2};
use super::chains::{alternating_faces, boundary_from_incidence};
use crate::{Result, TopologyError};

/// A finite abstract simplicial complex. Nonempty simplices have the orientation
/// of their increasing vertex order and are listed lexicographically per degree.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct SimplicialComplex {
    by_degree: Vec<Vec<Vec<usize>>>,
}

impl SimplicialComplex {
    /// Takes the downward closure of the given nonempty simplices. Input order
    /// and repeated facets do not matter; repeated vertices in a facet are invalid.
    ///
    /// # Errors
    /// Rejects empty facets, repeated vertices, or sizes exceeding the address space.
    pub fn new(facets: impl IntoIterator<Item = Vec<usize>>) -> Result<Self> {
        let mut sets = Vec::<BTreeSet<Vec<usize>>>::new();
        for facet in facets {
            symrs_core::check_cancelled()?;
            let facet = normalize(facet)?;
            check_face_capacity(facet.len())?;
            if sets.len() < facet.len() {
                sets.resize_with(facet.len(), BTreeSet::new);
            }
            sets[facet.len() - 1].insert(facet);
        }
        for degree in (1..sets.len()).rev() {
            let (lower, upper) = sets.split_at_mut(degree);
            for simplex in &upper[0] {
                symrs_core::check_cancelled()?;
                lower[degree - 1].extend(
                    (0..simplex.len()).map(|i| without_vertex(simplex, i).copied().collect()),
                );
            }
        }
        let by_degree = sets
            .into_iter()
            .map(|set| set.into_iter().collect())
            .collect();
        Ok(Self { by_degree })
    }

    /// The boundary of an `(n + 1)`-simplex: a sphere of dimension `n`.
    ///
    /// # Errors
    /// Returns [`TopologyError::SizeOverflow`] if the dimension or simplex count overflows.
    pub fn sphere(dimension: usize) -> Result<Self> {
        let vertices = dimension
            .checked_add(2)
            .ok_or(TopologyError::SizeOverflow)?;
        check_face_capacity(vertices)?;
        Self::new((0..vertices).map(|omitted| (0..vertices).filter(|v| *v != omitted).collect()))
    }

    /// The seven-vertex torus (the Császár triangulation).
    pub fn torus() -> Result<Self> {
        Self::new((0..7).flat_map(|i| {
            [
                vec![i, (i + 1) % 7, (i + 3) % 7],
                vec![i, (i + 2) % 7, (i + 3) % 7],
            ]
        }))
    }

    /// An eight-vertex Klein bottle from Frank Lutz’s library of triangulations
    /// (the `kleinBottleComplex` example in the Macaulay2 documentation).
    pub fn klein_bottle() -> Result<Self> {
        Self::new(KLEIN.map(Vec::from))
    }

    /// The six-vertex triangulation of the real projective plane.
    pub fn real_projective_plane() -> Result<Self> {
        Self::new(RP2.map(Vec::from))
    }

    /// Kühnel’s minimal nine-vertex triangulation of the complex projective plane.
    pub fn complex_projective_plane() -> Result<Self> {
        Self::new(CP2.map(Vec::from))
    }

    /// The eight-vertex, non-collapsible triangulation of the dunce hat by
    /// Benedetti and Lutz (arXiv:0912.3723, Figures 6–7).
    pub fn dunce_hat() -> Result<Self> {
        Self::new(DUNCE.map(Vec::from))
    }

    /// The simplices in the given degree, or an empty slice outside the range.
    #[must_use]
    pub fn simplices(&self, degree: usize) -> &[Vec<usize>] {
        self.by_degree.get(degree).map_or(&[], Vec::as_slice)
    }

    /// The largest degree of a nonempty simplex, or `None` for the empty complex.
    #[must_use]
    pub fn dimension(&self) -> Option<usize> {
        self.by_degree.len().checked_sub(1)
    }

    /// Simplex counts in increasing degree.
    #[must_use]
    pub fn f_vector(&self) -> Vec<usize> {
        self.by_degree.iter().map(Vec::len).collect()
    }

    /// The unreduced Euler characteristic.
    #[must_use]
    pub fn euler_characteristic(&self) -> i128 {
        self.by_degree
            .iter()
            .enumerate()
            .map(|(degree, cells)| {
                let count = cells.len() as i128;
                if degree % 2 == 0 { count } else { -count }
            })
            .sum()
    }

    /// The oriented integral chains, with the same basis order as `simplices`.
    ///
    /// # Errors
    /// Returns an error if the boundary matrices exceed the address space.
    pub fn cellular_chains(&self) -> Result<CellularChains> {
        let counts = self.f_vector();
        let boundaries = counts
            .windows(2)
            .enumerate()
            .map(|(i, counts)| {
                boundary_from_incidence(counts[0], counts[1], |col| self.facets_of(i + 1, col))
            })
            .collect::<Result<_>>()?;
        CellularChains::from_sparse(counts, boundaries)
    }

    /// Constructs the quotient chains `C_*(self) / C_*(subcomplex)`.
    ///
    /// # Errors
    /// Returns an error if `subcomplex` is not included by vertex labels or the
    /// quotient boundary matrices exceed the address space.
    pub fn relative_chains(&self, subcomplex: &Self) -> Result<CellularChains> {
        subcomplex.validate_inclusion(self)?;
        let bases: Vec<Vec<_>> = self
            .by_degree
            .iter()
            .enumerate()
            .map(|(degree, simplices)| {
                simplices
                    .iter()
                    .enumerate()
                    .filter(|(_, s)| subcomplex.simplices(degree).binary_search(s).is_err())
                    .map(|(index, _)| index)
                    .collect()
            })
            .collect();
        let boundaries = bases
            .windows(2)
            .enumerate()
            .map(|(i, bases)| {
                let (rows, cols) = (&bases[0], &bases[1]);
                boundary_from_incidence(rows.len(), cols.len(), |col| {
                    self.facets_of(i + 1, cols[col])
                        .filter_map(|(face, negative)| {
                            rows.binary_search(&face).ok().map(|row| (row, negative))
                        })
                })
            })
            .collect::<Result<_>>()?;
        CellularChains::from_sparse(bases.iter().map(Vec::len).collect(), boundaries)
    }

    pub(crate) fn validate_inclusion(&self, ambient: &Self) -> Result<()> {
        for (degree, simplices) in self.by_degree.iter().enumerate() {
            if let Some(simplex) = simplices
                .iter()
                .find(|s| ambient.simplices(degree).binary_search(s).is_err())
            {
                return Err(TopologyError::NotSubcomplex {
                    simplex: simplex.clone(),
                });
            }
        }
        Ok(())
    }

    /// The link of a nonempty simplex of this complex.
    ///
    /// # Errors
    /// Returns [`TopologyError::InvalidSimplex`] if the simplex is not in the complex.
    pub fn link(&self, simplex: &[usize]) -> Result<Self> {
        let simplex = self.checked_simplex(simplex)?;
        let facets = self
            .maximal_simplices()
            .into_iter()
            .filter(|facet| contains(facet, &simplex) && facet.len() > simplex.len())
            .map(|facet| {
                facet
                    .iter()
                    .copied()
                    .filter(|v| simplex.binary_search(v).is_err())
                    .collect()
            });
        Self::new(facets)
    }

    /// The closed star of a nonempty simplex of this complex.
    ///
    /// # Errors
    /// Returns [`TopologyError::InvalidSimplex`] if the simplex is not in the complex.
    pub fn star(&self, simplex: &[usize]) -> Result<Self> {
        let simplex = self.checked_simplex(simplex)?;
        let facets = self
            .maximal_simplices()
            .into_iter()
            .filter(|facet| contains(facet, &simplex))
            .map(<[usize]>::to_vec);
        Self::new(facets)
    }

    /// The order complex of nonempty faces. Its vertex labels enumerate the
    /// original simplices in increasing degree, then lexicographically.
    ///
    /// # Errors
    /// Returns [`TopologyError::SizeOverflow`] if the number of maximal chains overflows.
    pub fn barycentric_subdivision(&self) -> Result<Self> {
        let facets = self.maximal_simplices();
        let mut facet_count = 0usize;
        for facet in &facets {
            let n = (1..=facet.len())
                .try_fold(1usize, usize::checked_mul)
                .ok_or(TopologyError::SizeOverflow)?;
            facet_count = facet_count
                .checked_add(n)
                .ok_or(TopologyError::SizeOverflow)?;
        }
        Layout::array::<Vec<usize>>(facet_count).map_err(|_| TopologyError::SizeOverflow)?;
        let offsets: Vec<_> = self
            .by_degree
            .iter()
            .scan(0usize, |total, group| {
                let offset = *total;
                *total += group.len();
                Some(offset)
            })
            .collect();
        let mut subdivided = Vec::new();
        for facet in facets {
            self.subdivide_facet(&mut facet.to_vec(), 0, &offsets, &mut subdivided);
        }
        Self::new(subdivided)
    }

    /// Staircase triangulation of the geometric product. Vertex pairs are labeled
    /// in lexicographic order of the two complexes’ vertex labels.
    ///
    /// # Errors
    /// Returns [`TopologyError::SizeOverflow`] if the vertex labels or face counts overflow.
    pub fn product(&self, other: &Self) -> Result<Self> {
        let width = other.simplices(0).len();
        self.simplices(0)
            .len()
            .checked_mul(width)
            .ok_or(TopologyError::SizeOverflow)?;
        let right: Vec<_> = other
            .maximal_simplices()
            .into_iter()
            .map(|facet| other.vertex_indices(facet))
            .collect();
        let mut facets = Vec::new();
        for left in self.maximal_simplices() {
            let left: Vec<_> = self
                .vertex_indices(left)
                .into_iter()
                .map(|i| i * width)
                .collect();
            for right in &right {
                check_face_capacity(left.len() + right.len() - 1)?;
                triangulate_grid(&left, right, &mut Vec::new(), &mut facets);
            }
        }
        Self::new(facets)
    }

    /// Codimension-one faces in deleted-vertex order, with `true` for a negative
    /// orientation. The degree must be positive and the simplex index valid.
    pub(crate) fn facets_of(
        &self,
        degree: usize,
        index: usize,
    ) -> impl Iterator<Item = (usize, bool)> + '_ {
        let simplex = &self.by_degree[degree][index];
        let lower = &self.by_degree[degree - 1];
        alternating_faces((0..simplex.len()).map(move |i| {
            lower
                .binary_search_by(|face| face.iter().cmp(without_vertex(simplex, i)))
                .expect("codimension-one face belongs to the downward closure")
        }))
    }

    fn checked_simplex(&self, simplex: &[usize]) -> Result<Vec<usize>> {
        let vertices = normalize(simplex.to_vec())?;
        if self
            .simplices(vertices.len() - 1)
            .binary_search(&vertices)
            .is_err()
        {
            return Err(TopologyError::InvalidSimplex { vertices });
        }
        Ok(vertices)
    }

    fn maximal_simplices(&self) -> Vec<&[usize]> {
        let mut maximal: Vec<_> = self
            .by_degree
            .iter()
            .map(|cells| vec![true; cells.len()])
            .collect();
        for (degree, cells) in self.by_degree.iter().enumerate().skip(1) {
            for index in 0..cells.len() {
                for (face, _) in self.facets_of(degree, index) {
                    maximal[degree - 1][face] = false;
                }
            }
        }
        self.by_degree
            .iter()
            .zip(maximal)
            .flat_map(|(cells, maximal)| {
                cells
                    .iter()
                    .zip(maximal)
                    .filter(|(_, keep)| *keep)
                    .map(|(cell, _)| cell.as_slice())
            })
            .collect()
    }

    fn subdivide_facet(
        &self,
        vertices: &mut [usize],
        next: usize,
        offsets: &[usize],
        out: &mut Vec<Vec<usize>>,
    ) {
        if next == vertices.len() {
            let mut face = Vec::with_capacity(vertices.len());
            out.push(
                vertices
                    .iter()
                    .zip(offsets)
                    .enumerate()
                    .map(|(degree, (&vertex, offset))| {
                        face.insert(face.partition_point(|v| *v < vertex), vertex);
                        offset
                            + self.by_degree[degree]
                                .binary_search(&face)
                                .expect("initial segment is a face")
                    })
                    .collect(),
            );
            return;
        }
        for i in next..vertices.len() {
            vertices.swap(next, i);
            self.subdivide_facet(vertices, next + 1, offsets, out);
            vertices.swap(next, i);
        }
    }

    fn vertex_indices(&self, facet: &[usize]) -> Vec<usize> {
        facet
            .iter()
            .map(|vertex| {
                self.by_degree[0]
                    .binary_search_by_key(vertex, |v| v[0])
                    .expect("vertex belongs to facet")
            })
            .collect()
    }
}

fn check_face_capacity(vertices: usize) -> Result<()> {
    let exponent = u32::try_from(vertices).map_err(|_| TopologyError::SizeOverflow)?;
    let count = 1usize
        .checked_shl(exponent)
        .ok_or(TopologyError::SizeOverflow)?
        - 1;
    Layout::array::<Vec<usize>>(count).map_err(|_| TopologyError::SizeOverflow)?;
    Ok(())
}

fn normalize(mut vertices: Vec<usize>) -> Result<Vec<usize>> {
    vertices.sort_unstable();
    if vertices.is_empty() || vertices.windows(2).any(|p| p[0] == p[1]) {
        return Err(TopologyError::InvalidSimplex { vertices });
    }
    Ok(vertices)
}

fn without_vertex(simplex: &[usize], i: usize) -> impl Iterator<Item = &usize> {
    simplex[..i].iter().chain(&simplex[i + 1..])
}

fn contains(facet: &[usize], face: &[usize]) -> bool {
    face.iter().all(|v| facet.binary_search(v).is_ok())
}

fn triangulate_grid(
    left: &[usize],
    right: &[usize],
    path: &mut Vec<usize>,
    out: &mut Vec<Vec<usize>>,
) {
    path.push(left[0] + right[0]);
    if left.len() == 1 && right.len() == 1 {
        out.push(path.clone());
    } else {
        if left.len() > 1 {
            triangulate_grid(&left[1..], right, path, out);
        }
        if right.len() > 1 {
            triangulate_grid(left, &right[1..], path, out);
        }
    }
    path.pop();
}
