//! Homogeneous canonical forms of projective simplices and convex polygons.

use std::collections::HashMap;

use num_rational::BigRational;
use num_traits::{Signed, Zero};
use symrs_algebra::{RationalFunction, linear::matrix::RationalFunctionMatrix};
use symrs_core::Symbol;

use super::PositiveGeometryError;

/// A simplex in the positive orientation of the affine chart `Y₀ = 1`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ProjectiveSimplex {
    determinant_abs: BigRational,
    facets: Vec<Vec<BigRational>>,
}

impl ProjectiveSimplex {
    pub fn from_affine_vertices(
        vertices: &[Vec<BigRational>],
    ) -> Result<Self, PositiveGeometryError> {
        let n = vertices.len();
        if n == 0 || vertices.iter().any(|v| v.len() != n - 1) {
            return Err(PositiveGeometryError::Parameters);
        }
        let mut entries = vec![RationalFunction::one(); n];
        for i in 0..n - 1 {
            entries.extend(
                vertices
                    .iter()
                    .map(|v| RationalFunction::from(v[i].clone())),
            );
        }
        let frame = RationalFunctionMatrix::new(n, n, entries)?;
        let determinant = frame.determinant()?;
        if determinant.is_zero() {
            return Err(PositiveGeometryError::Degenerate);
        }
        let facets = frame
            .inverse()?
            .iter_rows()
            .map(|row| {
                row.iter()
                    .map(|q| {
                        q.as_rational()
                            .expect("inverse of an exact constant matrix is constant")
                    })
                    .collect()
            })
            .collect();
        Ok(Self {
            determinant_abs: determinant.as_rational().unwrap().abs(),
            facets,
        })
    }

    /// Coefficient of the projective measure `<Y d^mY>` with the usual affine normalization.
    /// The denominator is the product of the barycentric facet linear forms.
    pub fn canonical_form(
        &self,
        coordinates: &[RationalFunction],
    ) -> Result<RationalFunction, PositiveGeometryError> {
        if coordinates.len() != self.facets.len() {
            return Err(PositiveGeometryError::Parameters);
        }
        let mut denominator = RationalFunction::from(self.determinant_abs.clone());
        for facet in &self.facets {
            denominator = denominator.mul(&linear(facet, coordinates)?)?;
        }
        Ok(denominator.reciprocal()?)
    }
}

/// Sums a caller-supplied triangulation with pairwise disjoint simplex interiors.
pub fn triangulated_canonical_form(
    simplices: &[ProjectiveSimplex],
    coordinates: &[RationalFunction],
) -> Result<RationalFunction, PositiveGeometryError> {
    in_formal_coordinates(coordinates, |formal| {
        simplices
            .iter()
            .try_fold(RationalFunction::zero(), |sum, simplex| {
                Ok(sum.add(&simplex.canonical_form(formal)?)?)
            })
    })
}

/// A strictly convex counterclockwise polygon in the chart `Y₀ = 1`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ProjectivePolygon {
    vertices: Vec<[BigRational; 2]>,
    facets: Vec<[BigRational; 3]>,
}

impl ProjectivePolygon {
    pub fn new(vertices: Vec<[BigRational; 2]>) -> Result<Self, PositiveGeometryError> {
        let n = vertices.len();
        if n < 3 {
            return Err(PositiveGeometryError::Parameters);
        }
        let mut facets = Vec::with_capacity(n);
        for (i, a) in vertices.iter().enumerate() {
            let b = &vertices[(i + 1) % n];
            let dx = &b[0] - &a[0];
            let dy = &b[1] - &a[1];
            let facet = [&dy * &a[0] - &dx * &a[1], -dy, dx];
            if vertices
                .iter()
                .enumerate()
                .any(|(j, p)| j != i && j != (i + 1) % n && !facet_value(&facet, p).is_positive())
            {
                return Err(PositiveGeometryError::Parameters);
            }
            facets.push(facet);
        }
        Ok(Self { vertices, facets })
    }

    /// Uses a fan triangulation with the selected starting vertex.
    pub fn canonical_form_by_fan(
        &self,
        anchor: usize,
        coordinates: &[RationalFunction; 3],
    ) -> Result<RationalFunction, PositiveGeometryError> {
        let n = self.vertices.len();
        if anchor >= n {
            return Err(PositiveGeometryError::Parameters);
        }
        let triangles = (1..n - 1)
            .map(|i| {
                let vertices = [anchor, (anchor + i) % n, (anchor + i + 1) % n]
                    .map(|v| self.vertices[v].to_vec());
                ProjectiveSimplex::from_affine_vertices(&vertices)
            })
            .collect::<Result<Vec<_>, _>>()?;
        triangulated_canonical_form(&triangles, coordinates)
    }

    /// Twice the polar polygon area in the dual affine slice `W·Y = 1`.
    /// The homogenizing factor makes the coefficient homogeneous of degree −3.
    pub fn canonical_form_by_dual(
        &self,
        coordinates: &[RationalFunction; 3],
    ) -> Result<RationalFunction, PositiveGeometryError> {
        let facets: Vec<_> = self.facets.iter().map(|f| f.to_vec()).collect();
        let n = facets.len();
        let boundary = (0..n).map(|i| vec![i, (i + 1) % n]).collect::<Vec<_>>();
        polar_volume_canonical_form(&facets, &boundary, coordinates)
    }

    /// Residue along edge `a→b`, in the transverse-last convention
    /// `dx∧dy = du∧dv`, with `x(u,0) = a + u(b−a)` and `v = facet(x)`.
    pub fn edge_residue(
        &self,
        edge: usize,
        u: &RationalFunction,
    ) -> Result<RationalFunction, PositiveGeometryError> {
        let n = self.vertices.len();
        if edge >= n {
            return Err(PositiveGeometryError::Parameters);
        }
        let (previous, next) = ((edge + n - 1) % n, (edge + 1) % n);
        let a = &self.vertices[edge];
        let b = &self.vertices[next];
        let mut residue = RationalFunction::zero();
        for (i, j, restricted) in [(previous, edge, previous), (edge, next, next)] {
            let f = &self.facets[restricted];
            let start = facet_value(f, a);
            let delta = facet_value(f, b) - &start;
            let denominator =
                RationalFunction::from(start).add(&RationalFunction::from(delta).mul(u)?)?;
            let contribution =
                RationalFunction::from(normal_wedge(&self.facets[i], &self.facets[j]))
                    .div(&denominator)?;
            residue = residue.add(&contribution)?;
        }
        Ok(residue)
    }
}

/// General polar-volume canonical coefficient for a bounded full-dimensional
/// affine polytope. Supply inward facet forms `[constant, normal…]` and a
/// triangulation of the boundary of the polar, indexed by those facets.
pub fn polar_volume_canonical_form(
    inward_facets: &[Vec<BigRational>],
    dual_boundary_simplices: &[Vec<usize>],
    coordinates: &[RationalFunction],
) -> Result<RationalFunction, PositiveGeometryError> {
    if coordinates.len() < 2
        || inward_facets.iter().any(|f| f.len() != coordinates.len())
        || dual_boundary_simplices.is_empty()
    {
        return Err(PositiveGeometryError::Parameters);
    }
    let dimension = coordinates.len() - 1;
    let mut cones = Vec::with_capacity(dual_boundary_simplices.len());
    for simplex in dual_boundary_simplices {
        if simplex.len() != dimension || simplex.iter().any(|&i| i >= inward_facets.len()) {
            return Err(PositiveGeometryError::Parameters);
        }
        let entries = simplex
            .iter()
            .flat_map(|&i| {
                inward_facets[i][1..]
                    .iter()
                    .cloned()
                    .map(RationalFunction::from)
            })
            .collect();
        let matrix = RationalFunctionMatrix::new(dimension, dimension, entries)?;
        let jacobian = matrix.determinant()?.as_rational().unwrap().abs();
        if jacobian.is_zero() {
            return Err(PositiveGeometryError::Degenerate);
        }
        cones.push((simplex, jacobian));
    }
    in_formal_coordinates(coordinates, |formal| {
        let forms = inward_facets
            .iter()
            .map(|f| linear(f, formal))
            .collect::<Result<Vec<_>, _>>()?;
        let mut volume = RationalFunction::zero();
        for (simplex, jacobian) in &cones {
            let denominator = simplex
                .iter()
                .try_fold(RationalFunction::one(), |product, &i| {
                    product.mul(&forms[i])
                })?;
            volume = volume.add(&RationalFunction::from(jacobian.clone()).div(&denominator)?)?;
        }
        Ok(volume.div(&formal[0])?)
    })
}

fn in_formal_coordinates(
    coordinates: &[RationalFunction],
    construct: impl FnOnce(&[RationalFunction]) -> Result<RationalFunction, PositiveGeometryError>,
) -> Result<RationalFunction, PositiveGeometryError> {
    let symbols = (0..coordinates.len())
        .map(|i| Symbol::new(format!("__canonical_Y{i}")))
        .collect::<Vec<_>>();
    let formal = symbols
        .iter()
        .cloned()
        .map(RationalFunction::variable)
        .collect::<Vec<_>>();
    let form = construct(&formal)?;
    let replacements: HashMap<_, _> = symbols
        .into_iter()
        .zip(coordinates.iter().cloned())
        .collect();
    Ok(form.substitute(&replacements)?)
}

fn linear(
    form: &[BigRational],
    coordinates: &[RationalFunction],
) -> Result<RationalFunction, PositiveGeometryError> {
    form.iter()
        .zip(coordinates)
        .try_fold(RationalFunction::zero(), |sum, (a, x)| {
            Ok(sum.add(&RationalFunction::from(a.clone()).mul(x)?)?)
        })
}

fn facet_value(f: &[BigRational; 3], a: &[BigRational; 2]) -> BigRational {
    &f[0] + &f[1] * &a[0] + &f[2] * &a[1]
}

fn normal_wedge(a: &[BigRational; 3], b: &[BigRational; 3]) -> BigRational {
    &a[1] * &b[2] - &a[2] * &b[1]
}

#[cfg(test)]
mod tests {
    use super::*;
    use num_traits::One;

    #[test]
    fn square_dual_and_both_diagonals_give_one_form_with_interval_residues() {
        let square = ProjectivePolygon::new(
            vec![[0, 0], [1, 0], [1, 1], [0, 1]]
                .into_iter()
                .map(|v| v.map(|c| BigRational::from_integer(c.into())))
                .collect(),
        )
        .unwrap();
        let [y0, x, y] = ["y0", "x", "y"].map(|s| RationalFunction::variable(Symbol::new(s)));
        let inverse_factor = x
            .mul(&y)
            .unwrap()
            .mul(&y0.sub(&x).unwrap())
            .unwrap()
            .mul(&y0.sub(&y).unwrap())
            .unwrap();
        let expected = y0.div(&inverse_factor).unwrap();
        let coords = [y0, x.clone(), y];
        let half = RationalFunction::from(BigRational::new(1.into(), 2.into()));
        let center = [RationalFunction::one(), half.clone(), half];
        let expected_center = RationalFunction::from(BigRational::from_integer(16.into()));
        assert_eq!(
            square.canonical_form_by_fan(0, &center).unwrap(),
            expected_center
        );
        assert_eq!(
            square.canonical_form_by_fan(1, &center).unwrap(),
            expected_center
        );
        for anchor in 0..4 {
            assert!(
                square
                    .canonical_form_by_fan(anchor, &coords)
                    .unwrap()
                    .sub(&expected)
                    .unwrap()
                    .is_zero()
            );
            let interval = ProjectiveSimplex::from_affine_vertices(&[
                vec![BigRational::default()],
                vec![BigRational::one()],
            ])
            .unwrap();
            let form = interval
                .canonical_form(&[RationalFunction::one(), x.clone()])
                .unwrap();
            assert!(
                square
                    .edge_residue(anchor, &x)
                    .unwrap()
                    .sub(&form)
                    .unwrap()
                    .is_zero()
            );
        }
        assert!(
            square
                .canonical_form_by_dual(&coords)
                .unwrap()
                .sub(&expected)
                .unwrap()
                .is_zero()
        );
    }

    #[test]
    fn three_dimensional_cube_polar_is_an_octahedron() {
        let facets = [
            [0, 1, 0, 0],
            [1, -1, 0, 0],
            [0, 0, 1, 0],
            [1, 0, -1, 0],
            [0, 0, 0, 1],
            [1, 0, 0, -1],
        ]
        .into_iter()
        .map(|f| f.map(|c| BigRational::from_integer(c.into())).to_vec())
        .collect::<Vec<_>>();
        let boundary = (0..8)
            .map(|i| vec![i & 1, 2 + ((i >> 1) & 1), 4 + (i >> 2)])
            .collect::<Vec<_>>();
        let [y0, x, y, z] =
            ["y0", "x", "y", "z"].map(|s| RationalFunction::variable(Symbol::new(s)));
        let mut denominator = RationalFunction::one();
        for v in [&x, &y, &z] {
            denominator = denominator
                .mul(v)
                .unwrap()
                .mul(&y0.sub(v).unwrap())
                .unwrap();
        }
        let expected = y0.pow(2).unwrap().div(&denominator).unwrap();
        let actual = polar_volume_canonical_form(&facets, &boundary, &[y0, x, y, z]).unwrap();
        assert!(actual.sub(&expected).unwrap().is_zero());
    }
}
