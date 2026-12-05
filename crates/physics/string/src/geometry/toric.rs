//! Exact regular star fans and toric anticanonical hypersurface intersections.

use std::collections::{BTreeMap, BTreeSet};

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Signed, Zero};
use rayon::prelude::*;
use symrs_algebra::integer_gcd;
use thiserror::Error;

use super::polytope::LatticePolytope;

/// A complete simplicial fan obtained by lifting the boundary lattice points
/// of a reflexive ray polytope and coning their induced triangulation to zero.
#[derive(Clone, Debug)]
pub struct StarTriangulation {
    dimension: usize,
    rays: Vec<Vec<BigInt>>,
    cones: Vec<Cone>,
}

/// Anticanonical CY3 intersections in a toric divisor presentation.
/// A divisor is a slice of integral coefficients in fan ray order.
#[derive(Clone, Debug)]
pub struct CalabiYauThreefold {
    ray_count: usize,
    localization: Vec<FixedPoint>,
}

#[derive(Debug, Error, PartialEq, Eq)]
pub enum ToricError {
    #[error("the ray polytope must be reflexive")]
    NonReflexive,
    #[error("a CY3 hypersurface requires a four-dimensional fan")]
    NotFourDimensional,
    #[error("lifting weights must be positive, one for each lattice coordinate")]
    InvalidLiftingWeights,
    #[error("expected {expected} divisor coefficients, got {actual}")]
    DivisorLength { expected: usize, actual: usize },
}

impl StarTriangulation {
    /// Triangulate with squared-norm lifting and deterministic infinitesimal
    /// tie-breaking. Use the *ray* polytope in N, not its Newton dual in M.
    /// This enumerates candidate simplices on each facet separately.
    ///
    /// # Errors
    /// Returns [`ToricError::NonReflexive`] if the ray polytope is not reflexive.
    pub fn regular(polytope: &LatticePolytope) -> Result<Self, ToricError> {
        Self::with_lifting_weights(polytope, &vec![BigInt::one(); polytope.dimension()])
    }

    /// Regular triangulation with height Σ weights[i] × point[i]² plus a
    /// lexicographic infinitesimal. Strictly positive weights make every
    /// boundary lattice point a vertex of the triangulation.
    ///
    /// # Errors
    /// Returns an error if the ray polytope is not reflexive or there is not
    /// exactly one positive weight per lattice coordinate.
    pub fn with_lifting_weights(
        polytope: &LatticePolytope,
        weights: &[BigInt],
    ) -> Result<Self, ToricError> {
        if !polytope.is_reflexive() {
            return Err(ToricError::NonReflexive);
        }
        let dimension = polytope.dimension();
        if weights.len() != dimension || weights.iter().any(|w| !w.is_positive()) {
            return Err(ToricError::InvalidLiftingWeights);
        }
        let mut facet_rays = vec![vec![]; polytope.facets().len()];
        let mut rays = Vec::new();
        for point in polytope.lattice_points() {
            if point.iter().all(Zero::is_zero) {
                continue; // The origin is the unique interior lattice point.
            }
            for (facet, facet_rays) in polytope.facets().iter().zip(&mut facet_rays) {
                if facet.contains(&point) {
                    facet_rays.push(rays.len());
                }
            }
            rays.push(point);
        }
        let heights: Vec<_> = rays
            .iter()
            .map(|point| {
                BigRational::from_integer(point.iter().zip(weights).map(|(x, w)| x * x * w).sum())
            })
            .collect();
        let triangulate = |facet: &[usize]| {
            let mut simplices = Vec::new();
            for_each_combination(facet, dimension, &mut |simplex| {
                if let Some(cone) = lower_cone(simplex, facet, &rays, &heights) {
                    simplices.push(cone);
                }
            });
            simplices
        };
        let mut cones: Vec<_> = if dimension == 0 {
            triangulate(&[])
        } else if facet_rays.iter().any(|facet| facet.len() >= 16) {
            facet_rays
                .par_iter()
                .flat_map_iter(|facet| triangulate(facet))
                .collect()
        } else {
            facet_rays
                .iter()
                .flat_map(|facet| triangulate(facet))
                .collect()
        };
        cones.sort_unstable_by(|a, b| a.rays.cmp(&b.rays));
        Ok(Self {
            dimension,
            rays,
            cones,
        })
    }

    /// Primitive ray generators in lexicographic lattice order.
    pub fn rays(&self) -> &[Vec<BigInt>] {
        &self.rays
    }

    /// Maximal cones as sorted indices into [`Self::rays`].
    pub fn maximal_cones(&self) -> impl ExactSizeIterator<Item = &[usize]> {
        self.cones.iter().map(|cone| cone.rays.as_slice())
    }

    /// Minimal square-free generators of the Stanley–Reisner ideal, given
    /// as sorted ray index sets.
    pub fn stanley_reisner_generators(&self) -> Vec<Vec<usize>> {
        let faces = self.faces();
        let mut generators = Vec::new();
        for face in &faces {
            let start = face.last().map_or(0, |i| i + 1);
            let mut candidate = face.clone();
            for ray in start..self.rays.len() {
                candidate.push(ray);
                if !faces.contains(&candidate)
                    && (0..face.len()).all(|i| faces.contains(&without(&candidate, i)))
                {
                    generators.push(candidate.clone());
                }
                candidate.pop();
            }
        }
        generators.sort_unstable();
        generators
    }

    /// Primitive wall relations with positive coefficients on the two
    /// off-wall rays. They generate the ambient Mori cone, not necessarily
    /// the intrinsic hypersurface Mori cone, and may be non-extremal.
    pub fn mori_cone_generators(&self) -> Vec<Vec<BigInt>> {
        let mut walls = BTreeMap::new();
        let mut relations = BTreeSet::new();
        for cone in &self.cones {
            for i in 0..self.dimension {
                let wall = without(&cone.rays, i);
                if let Some(neighbor) = walls.remove(&wall) {
                    relations.insert(wall_relation(neighbor, &self.rays, cone.rays[i]));
                } else {
                    walls.insert(wall, cone);
                }
            }
        }
        debug_assert!(walls.is_empty(), "the triangulated boundary is closed");
        relations.into_iter().collect()
    }

    /// Construct intersection data for a smooth generic anticanonical
    /// hypersurface.
    ///
    /// The fine triangulation makes all proper cones smooth (a lattice
    /// triangle with no additional lattice points is unimodular). Any
    /// remaining ambient singularities are fixed points, which a generic
    /// anticanonical section avoids.
    pub fn calabi_yau_threefold(&self) -> Result<CalabiYauThreefold, ToricError> {
        if self.dimension != 4 {
            return Err(ToricError::NotFourDimensional);
        }
        Ok(CalabiYauThreefold {
            ray_count: self.rays.len(),
            localization: localize(&self.cones),
        })
    }

    fn faces(&self) -> BTreeSet<Vec<usize>> {
        self.cones
            .iter()
            .flat_map(|cone| (0..1 << self.dimension).map(|mask| face_with_mask(&cone.rays, mask)))
            .collect()
    }
}

impl CalabiYauThreefold {
    /// Integrate D₁D₂D₃ on X. Divisor classes are specified by their
    /// coefficients on the fan rays, and the result is basis independent.
    pub fn triple_intersection(
        &self,
        first: &[BigInt],
        second: &[BigInt],
        third: &[BigInt],
    ) -> Result<BigRational, ToricError> {
        for divisor in [first, second, third] {
            self.check_divisor(divisor)?;
        }
        Ok(self
            .localization
            .iter()
            .map(|point| {
                &point.hypersurface_measure
                    * point.restrict(first)
                    * point.restrict(second)
                    * point.restrict(third)
            })
            .sum())
    }

    /// Integrate c₂(TX) · D, using c₂(TX) = c₂(TV)|X by anticanonical adjunction.
    pub fn second_chern_pairing(&self, divisor: &[BigInt]) -> Result<BigRational, ToricError> {
        self.check_divisor(divisor)?;
        Ok(self
            .localization
            .iter()
            .map(|point| {
                &point.hypersurface_measure * &point.second_chern * point.restrict(divisor)
            })
            .sum())
    }

    fn check_divisor(&self, divisor: &[BigInt]) -> Result<(), ToricError> {
        if divisor.len() != self.ray_count {
            return Err(ToricError::DivisorLength {
                expected: self.ray_count,
                actual: divisor.len(),
            });
        }
        Ok(())
    }
}

#[derive(Clone, Debug)]
struct Cone {
    rays: Vec<usize>,
    dual_basis: Vec<Vec<BigRational>>,
    index: BigInt,
}

#[derive(Clone, Debug)]
struct FixedPoint {
    divisors: Vec<(usize, BigRational)>,
    hypersurface_measure: BigRational,
    second_chern: BigRational,
}

impl FixedPoint {
    fn restrict(&self, divisor: &[BigInt]) -> BigRational {
        self.divisors
            .iter()
            .map(|(ray, weight)| weight * &divisor[*ray])
            .sum()
    }
}

fn lower_cone(
    simplex: &[usize],
    facet: &[usize],
    rays: &[Vec<BigInt>],
    heights: &[BigRational],
) -> Option<Cone> {
    let dimension = simplex.len();
    let matrix = (0..dimension)
        .map(|i| {
            simplex
                .iter()
                .map(|&ray| BigRational::from_integer(rays[ray][i].clone()))
                .collect()
        })
        .collect();
    let (dual_basis, index) = reduce_matrix(matrix)?;
    let is_lower = facet
        .iter()
        .filter(|ray| simplex.binary_search(ray).is_err())
        .all(|&ray| {
            let barycentric = coordinates(&dual_basis, &rays[ray]);
            let height: BigRational = simplex
                .iter()
                .zip(&barycentric)
                .map(|(&vertex, coefficient)| coefficient * &heights[vertex])
                .sum();
            match heights[ray].cmp(&height) {
                std::cmp::Ordering::Greater => true,
                std::cmp::Ordering::Less => false,
                // Coefficient of the first nonzero ε^(id+1) in the height residual.
                std::cmp::Ordering::Equal => simplex
                    .iter()
                    .zip(&barycentric)
                    .take_while(|(vertex, _)| **vertex < ray)
                    .find(|(_, coefficient)| !coefficient.is_zero())
                    .is_none_or(|(_, coefficient)| coefficient.is_negative()),
            }
        });
    is_lower.then(|| Cone {
        rays: simplex.to_vec(),
        dual_basis,
        index,
    })
}

fn wall_relation(cone: &Cone, rays: &[Vec<BigInt>], other: usize) -> Vec<BigInt> {
    let coefficients = coordinates(&cone.dual_basis, &rays[other]);
    let mut relation = vec![BigInt::zero(); rays.len()];
    relation[other] = cone.index.clone();
    for (&ray, c) in cone.rays.iter().zip(coefficients) {
        relation[ray] = -c.numer() * (&cone.index / c.denom());
    }
    let divisor = relation
        .iter()
        .fold(cone.index.clone(), |d, c| integer_gcd(&d, c));
    relation.iter_mut().for_each(|c| *c /= &divisor);
    relation
}

fn localize(cones: &[Cone]) -> Vec<FixedPoint> {
    // A degree-three moment curve meets each of finitely many wall
    // hyperplanes finitely often, so a regular one-parameter weight exists.
    let mut t = BigInt::zero();
    loop {
        let direction: Vec<_> = (0..4).map(|degree| t.pow(degree)).collect();
        let fixed_points: Option<Vec<_>> = cones
            .iter()
            .map(|cone| {
                let weights = coordinates(&cone.dual_basis, &direction);
                if weights.iter().any(Zero::is_zero) {
                    return None;
                }
                let product: BigRational = weights.iter().product();
                let anticanonical: BigRational = weights.iter().sum();
                let second_chern = weights
                    .iter()
                    .enumerate()
                    .flat_map(|(i, a)| weights[i + 1..].iter().map(move |b| a * b))
                    .sum();
                Some(FixedPoint {
                    divisors: cone.rays.iter().copied().zip(weights).collect(),
                    hypersurface_measure: anticanonical / (product * &cone.index),
                    second_chern,
                })
            })
            .collect();
        if let Some(points) = fixed_points {
            return points;
        }
        t += 1;
    }
}

fn coordinates(basis: &[Vec<BigRational>], point: &[BigInt]) -> Vec<BigRational> {
    basis
        .iter()
        .map(|row| row.iter().zip(point).map(|(x, y)| x * y).sum())
        .collect()
}

// Square integer matrix in rational storage; return its inverse and |det|.
fn reduce_matrix(mut matrix: Vec<Vec<BigRational>>) -> Option<(Vec<Vec<BigRational>>, BigInt)> {
    let size = matrix.len();
    for (i, row) in matrix.iter_mut().enumerate() {
        row.extend((0..size).map(|j| {
            if i == j {
                BigRational::one()
            } else {
                BigRational::zero()
            }
        }));
    }
    let mut determinant = BigRational::one();
    for col in 0..size {
        let pivot_row = (col..size).find(|&r| !matrix[r][col].is_zero())?;
        matrix.swap(col, pivot_row);
        let pivot = matrix[col][col].clone();
        for x in &mut matrix[col][col..] {
            *x /= &pivot;
        }
        determinant *= pivot;
        let pivot_values = matrix[col][col..].to_vec();
        for (i, row) in matrix.iter_mut().enumerate() {
            if i != col && !row[col].is_zero() {
                let factor = row[col].clone();
                for (x, y) in row[col..].iter_mut().zip(&pivot_values) {
                    *x -= &factor * y;
                }
            }
        }
    }
    debug_assert!(determinant.is_integer());
    Some((
        matrix
            .into_iter()
            .map(|mut row| row.split_off(size))
            .collect(),
        determinant.to_integer().abs(),
    ))
}
fn face_with_mask(simplex: &[usize], mask: usize) -> Vec<usize> {
    simplex
        .iter()
        .enumerate()
        .filter_map(|(i, &v)| (mask & (1 << i) != 0).then_some(v))
        .collect()
}

fn without(set: &[usize], index: usize) -> Vec<usize> {
    set[..index]
        .iter()
        .chain(&set[index + 1..])
        .copied()
        .collect()
}

fn for_each_combination<T: Copy>(items: &[T], count: usize, visit: &mut impl FnMut(&[T])) {
    fn extend<T: Copy>(
        items: &[T],
        left: usize,
        buffer: &mut Vec<T>,
        visit: &mut impl FnMut(&[T]),
    ) {
        if left == 0 {
            visit(buffer);
        } else if items.len() >= left {
            for i in 0..=items.len() - left {
                buffer.push(items[i]);
                extend(&items[i + 1..], left - 1, buffer, visit);
                buffer.pop();
            }
        }
    }
    extend(items, count, &mut Vec::with_capacity(count), visit);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn integer(n: i64) -> BigRational {
        BigRational::from_integer(n.into())
    }

    fn fan(weights: [i64; 4]) -> StarTriangulation {
        // The omitted first weight is one. The other four coordinate rays
        // form the standard lattice basis.
        let vertices = vec![
            weights.map(|w| -w),
            [1, 0, 0, 0],
            [0, 1, 0, 0],
            [0, 0, 1, 0],
            [0, 0, 0, 1],
        ];
        let polytope = LatticePolytope::new(vertices).unwrap();
        StarTriangulation::regular(&polytope).unwrap()
    }

    fn divisor(fan: &StarTriangulation, ray: [i64; 4]) -> Vec<BigInt> {
        let coordinates = ray.map(BigInt::from);
        assert!(fan.rays().iter().any(|v| v.as_slice() == coordinates));
        fan.rays()
            .iter()
            .map(|r| BigInt::from(r.as_slice() == coordinates))
            .collect()
    }

    #[test]
    fn quintic_intersection_and_chern_class() {
        let fan = fan([1, 1, 1, 1]);
        assert_eq!(fan.maximal_cones().len(), 5);
        assert_eq!(fan.stanley_reisner_generators(), [vec![0, 1, 2, 3, 4]]);
        assert_eq!(fan.mori_cone_generators(), [vec![BigInt::one(); 5]]);
        let h = divisor(&fan, [1, 0, 0, 0]);
        let x = fan.calabi_yau_threefold().unwrap();
        assert_eq!(x.triple_intersection(&h, &h, &h).unwrap(), integer(5));
        assert_eq!(x.second_chern_pairing(&h).unwrap(), integer(50));
        assert_eq!(
            x.second_chern_pairing(&[]),
            Err(ToricError::DivisorLength {
                expected: 5,
                actual: 0
            })
        );
    }

    #[test]
    fn resolved_octic_intersection_ring() {
        let fan = fan([1, 2, 2, 2]);
        assert_eq!(fan.rays().len(), 6);
        assert_eq!(fan.maximal_cones().len(), 8);
        let stanley_reisner = fan.stanley_reisner_generators();
        assert_eq!(
            stanley_reisner
                .iter()
                .map(Vec::len)
                .collect::<BTreeSet<_>>(),
            BTreeSet::from([2, 4])
        );
        assert_eq!(stanley_reisner.len(), 2);
        // The original weighted-projective relation is the sum of the
        // exceptional wall relation and twice the other extremal relation.
        let expected = [[0, 1, 1, 1, 1, 0], [1, -2, 0, 0, 0, 1], [1, 0, 2, 2, 2, 1]]
            .map(|relation| relation.into_iter().map(BigInt::from).collect::<Vec<_>>());
        assert_eq!(fan.mori_cone_generators(), expected);
        // H is the class of a weight-two coordinate; L is the class of
        // either weight-one coordinate on the crepant resolution.
        let h = divisor(&fan, [0, 1, 0, 0]);
        let l = divisor(&fan, [1, 0, 0, 0]);
        let x = fan.calabi_yau_threefold().unwrap();
        assert_eq!(x.triple_intersection(&h, &h, &h).unwrap(), integer(8));
        assert_eq!(x.triple_intersection(&h, &h, &l).unwrap(), integer(4));
        assert_eq!(x.triple_intersection(&h, &l, &l).unwrap(), integer(0));
        assert_eq!(x.triple_intersection(&l, &l, &l).unwrap(), integer(0));
        assert_eq!(x.second_chern_pairing(&h).unwrap(), integer(56));
        assert_eq!(x.second_chern_pairing(&l).unwrap(), integer(24));
        let principal: Vec<_> = fan.rays().iter().map(|r| r[1].clone()).collect();
        assert_eq!(
            x.triple_intersection(&principal, &h, &l).unwrap(),
            integer(0)
        );
        assert_eq!(x.second_chern_pairing(&principal).unwrap(), integer(0));
    }

    #[test]
    fn sextic_avoids_the_singular_ambient_point() {
        let fan = fan([1, 1, 1, 2]);
        assert!(fan.cones.iter().any(|cone| !cone.index.is_one()));
        let h = divisor(&fan, [1, 0, 0, 0]);
        let x = fan.calabi_yau_threefold().unwrap();
        assert_eq!(x.triple_intersection(&h, &h, &h).unwrap(), integer(3));
        assert_eq!(x.second_chern_pairing(&h).unwrap(), integer(42));
    }

    #[test]
    fn lifting_triangulates_tied_facets_consistently() {
        let mut vertices = Vec::new();
        for x in [-1, 1] {
            for y in [-1, 1] {
                for z in [-1, 1] {
                    vertices.push(vec![x, y, z]);
                }
            }
        }
        let cube = LatticePolytope::new(vertices).unwrap();
        let fan = StarTriangulation::regular(&cube).unwrap();
        assert_eq!(fan.rays().len(), 26);
        assert_eq!(fan.maximal_cones().len(), 48);
        assert_eq!(
            fan.faces().iter().filter(|face| face.len() == 2).count(),
            72
        );
        assert!(fan.cones.iter().all(|cone| cone.index.is_one()));
        assert!(matches!(
            fan.calabi_yau_threefold(),
            Err(ToricError::NotFourDimensional)
        ));
        assert!(matches!(
            StarTriangulation::with_lifting_weights(&cube, &[]),
            Err(ToricError::InvalidLiftingWeights)
        ));
    }

    #[test]
    fn point_polytope_has_one_zero_cone() {
        let point = LatticePolytope::new([[] as [i64; 0]]).unwrap();
        let fan = StarTriangulation::regular(&point).unwrap();
        assert!(fan.rays().is_empty());
        assert_eq!(fan.maximal_cones().collect::<Vec<_>>(), [&[] as &[usize]]);
        assert!(fan.stanley_reisner_generators().is_empty());
        assert!(fan.mori_cone_generators().is_empty());
    }

    #[test]
    fn large_facet_triangulations_are_deterministic() {
        let polytope =
            LatticePolytope::new([[-1, -1, -1], [5, -1, -1], [-1, 5, -1], [-1, -1, 1]]).unwrap();
        let make_fan = |threads| {
            rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap()
                .install(|| StarTriangulation::regular(&polytope).unwrap())
        };
        let serial = make_fan(1);
        let parallel = make_fan(3);
        assert_eq!(parallel.rays(), serial.rays());
        assert_eq!(parallel.rays().len(), 38);
        assert_eq!(parallel.maximal_cones().len(), 72);
        assert!(parallel.maximal_cones().eq(serial.maximal_cones()));
    }
}
