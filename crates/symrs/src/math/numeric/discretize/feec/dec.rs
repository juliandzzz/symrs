//! Signed circumcentric Hodge stars and cochain Laplacians on planar triangle meshes.

use std::collections::{BTreeMap, BTreeSet};

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{Signed, Zero};

use super::FeecError;

/// Vertex order is supplied, edges are oriented by increasing vertex index,
/// and triangles must be supplied counterclockwise.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CircumcentricMesh {
    edges: Vec<[usize; 2]>,
    boundary: [Vec<Vec<i8>>; 2],
    star: [Vec<BigRational>; 3],
}

impl CircumcentricMesh {
    pub fn from_triangles(
        vertices: &[[BigRational; 2]],
        triangles: &[[usize; 3]],
    ) -> Result<Self, FeecError> {
        if vertices.is_empty() || triangles.is_empty() {
            return Err(FeecError::Parameters);
        }
        let mut seen = BTreeSet::new();
        let mut edge_data = BTreeMap::<[usize; 2], Vec<(usize, i8, BigRational)>>::new();
        let mut areas = Vec::with_capacity(triangles.len());
        let mut used = vec![false; vertices.len()];
        for (face, &[i, j, k]) in triangles.iter().enumerate() {
            let mut sorted = [i, j, k];
            sorted.sort_unstable();
            if sorted[2] >= vertices.len() || !seen.insert(sorted) {
                return Err(FeecError::Parameters);
            }
            let [a, b, c] = [i, j, k].map(|v| &vertices[v]);
            let double_area = cross(&difference(b, a), &difference(c, a));
            if !double_area.is_positive() {
                return Err(FeecError::Parameters);
            }
            areas.push(&double_area / BigInt::from(2));
            for [start, end, opposite] in [[i, j, k], [j, k, i], [k, i, j]] {
                used[start] = true;
                let origin = &vertices[opposite];
                let cotangent = dot(
                    &difference(&vertices[start], origin),
                    &difference(&vertices[end], origin),
                ) / &double_area;
                let (edge, orientation) = if start < end {
                    ([start, end], 1)
                } else {
                    ([end, start], -1)
                };
                edge_data
                    .entry(edge)
                    .or_default()
                    .push((face, orientation, cotangent));
            }
        }
        if used.iter().any(|&v| !v)
            || edge_data
                .values()
                .any(|uses| uses.len() > 2 || (uses.len() == 2 && uses[0].1 == uses[1].1))
        {
            return Err(FeecError::Parameters);
        }
        let mut d0 = Vec::with_capacity(edge_data.len());
        let mut d1 = vec![vec![0; edge_data.len()]; triangles.len()];
        let mut star0 = vec![BigRational::zero(); vertices.len()];
        let mut star1 = Vec::with_capacity(edge_data.len());
        let mut edges = Vec::with_capacity(edge_data.len());
        for (e, (edge @ [a, b], uses)) in edge_data.into_iter().enumerate() {
            edges.push(edge);
            let mut row = vec![0; vertices.len()];
            row[a] = -1;
            row[b] = 1;
            d0.push(row);
            let mut weight = BigRational::zero();
            for (face, orientation, cotangent) in uses {
                d1[face][e] = orientation;
                weight += cotangent / BigInt::from(2);
            }
            let extent = difference(&vertices[b], &vertices[a]);
            let signed_area = dot(&extent, &extent) * &weight / BigInt::from(4);
            star0[a] += &signed_area;
            star0[b] += signed_area;
            star1.push(weight);
        }
        let star2 = areas.iter().map(BigRational::recip).collect();
        Ok(Self {
            edges,
            boundary: [d0, d1],
            star: [star0, star1, star2],
        })
    }

    pub fn edges(&self) -> &[[usize; 2]] {
        &self.edges
    }

    pub fn coboundary(&self, degree: usize) -> Option<&[Vec<i8>]> {
        self.boundary.get(degree).map(Vec::as_slice)
    }

    /// Signed dual/primal measures. Circumcentric weights vanish on some meshes.
    pub fn hodge_star(&self, degree: usize) -> Option<&[BigRational]> {
        self.star.get(degree).map(Vec::as_slice)
    }

    /// Applies `δ_k = (*_(k-1))⁻¹ d_(k-1)^T *_k` for k=1,2.
    pub fn codifferential(
        &self,
        degree: usize,
        cochain: &[BigRational],
    ) -> Result<Vec<BigRational>, FeecError> {
        if !(1..=2).contains(&degree) || self.star[degree].len() != cochain.len() {
            return Err(FeecError::Parameters);
        }
        let target = &self.star[degree - 1];
        if target.iter().any(Zero::is_zero) {
            return Err(FeecError::SingularHodge);
        }
        let mut values = vec![BigRational::zero(); target.len()];
        for ((row, value), weight) in self.boundary[degree - 1]
            .iter()
            .zip(cochain)
            .zip(&self.star[degree])
        {
            let scaled = value * weight;
            for (sum, &incidence) in values.iter_mut().zip(row) {
                add_incidence(sum, &scaled, incidence);
            }
        }
        values.iter_mut().zip(target).for_each(|(v, w)| *v /= w);
        Ok(values)
    }

    /// Applies the discrete Laplacian `dδ + δd`, omitting absent boundary terms.
    pub fn laplacian(
        &self,
        degree: usize,
        cochain: &[BigRational],
    ) -> Result<Vec<BigRational>, FeecError> {
        if self
            .star
            .get(degree)
            .is_none_or(|star| star.len() != cochain.len())
        {
            return Err(FeecError::Parameters);
        }
        let mut values = if degree == 0 {
            vec![BigRational::zero(); cochain.len()]
        } else {
            apply(
                &self.boundary[degree - 1],
                &self.codifferential(degree, cochain)?,
            )
        };
        if degree < 2 {
            let term = self.codifferential(degree + 1, &apply(&self.boundary[degree], cochain))?;
            values.iter_mut().zip(term).for_each(|(v, t)| *v += t);
        }
        Ok(values)
    }
}

fn apply(matrix: &[Vec<i8>], cochain: &[BigRational]) -> Vec<BigRational> {
    matrix
        .iter()
        .map(|row| {
            row.iter()
                .zip(cochain)
                .fold(BigRational::zero(), |mut sum, (&incidence, value)| {
                    add_incidence(&mut sum, value, incidence);
                    sum
                })
        })
        .collect()
}

fn add_incidence(sum: &mut BigRational, value: &BigRational, incidence: i8) {
    match incidence {
        -1 => *sum -= value,
        1 => *sum += value,
        _ => {}
    }
}

fn difference(a: &[BigRational; 2], b: &[BigRational; 2]) -> [BigRational; 2] {
    [&a[0] - &b[0], &a[1] - &b[1]]
}

fn dot(a: &[BigRational; 2], b: &[BigRational; 2]) -> BigRational {
    &a[0] * &b[0] + &a[1] * &b[1]
}
fn cross(a: &[BigRational; 2], b: &[BigRational; 2]) -> BigRational {
    &a[0] * &b[1] - &a[1] * &b[0]
}

#[cfg(test)]
mod tests {
    use super::*;

    fn q(a: i64, b: i64) -> BigRational {
        BigRational::new(a.into(), b.into())
    }

    #[test]
    fn rational_circumcentric_stars_and_boundary_squared_on_a_right_triangle() {
        let vertices = [[q(0, 1), q(0, 1)], [q(1, 1), q(0, 1)], [q(0, 1), q(1, 1)]];
        let mesh = CircumcentricMesh::from_triangles(&vertices, &[[0, 1, 2]]).unwrap();
        assert_eq!(mesh.hodge_star(0).unwrap(), &[q(1, 4), q(1, 8), q(1, 8)]);
        assert_eq!(mesh.hodge_star(1).unwrap(), &[q(1, 2), q(1, 2), q(0, 1)]);
        assert_eq!(mesh.hodge_star(2).unwrap(), &[q(2, 1)]);
        let dx = apply(mesh.coboundary(0).unwrap(), &[q(2, 1), q(3, 1), q(5, 1)]);
        assert_eq!(apply(mesh.coboundary(1).unwrap(), &dx), vec![q(0, 1)]);
        let constants = vec![q(7, 1); 3];
        assert_eq!(mesh.laplacian(0, &constants), Ok(vec![q(0, 1); 3]));
        assert_eq!(mesh.laplacian(2, &[q(1, 1)]), Err(FeecError::SingularHodge));
    }

    #[test]
    fn hodge_codifferential_is_adjoint_and_laplacian_commutes_with_d() {
        let vertices = [[q(0, 1), q(0, 1)], [q(2, 1), q(0, 1)], [q(1, 1), q(2, 1)]];
        let mesh = CircumcentricMesh::from_triangles(&vertices, &[[0, 1, 2]]).unwrap();
        let x = vec![q(5, 2), q(1, 1), q(2, 1)];
        let y = vec![q(0, 1), q(1, 1), q(-2, 1)];
        let d0 = mesh.coboundary(0).unwrap();
        let inner = |a: &[BigRational], b: &[BigRational], k| {
            a.iter()
                .zip(b)
                .zip(mesh.hodge_star(k).unwrap())
                .map(|((a, b), w)| a * b * w)
                .sum::<BigRational>()
        };
        assert_eq!(
            inner(&apply(d0, &x), &y, 1),
            inner(&x, &mesh.codifferential(1, &y).unwrap(), 0)
        );
        assert_eq!(
            mesh.laplacian(1, &apply(d0, &x)).unwrap(),
            apply(d0, &mesh.laplacian(0, &x).unwrap())
        );
    }
}
