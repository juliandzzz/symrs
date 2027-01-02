//! Normal fan of a Minkowski sum, and exact logarithmic face localization.

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Signed, Zero};
use symrs::math::solving::{homotopy::newton_polytope, polyhedra::PolyhedronLimits};
use symrs_algebra::{
    linear::{
        DenseMatrix,
        exact_field::{determinant, rref},
    },
    modular::number_theory::{integer_gcd, integer_lcm},
};
use symrs_core::{Expr, Symbol, check_cancelled};

use super::{Factor, Result, TropicalError};

/// `Trop(ρ) = degree + slope ε` for the primitive outward normal `ρ`.
/// Negative, zero and positive degrees mean convergence, logarithmic and
/// power divergence respectively. Coordinates follow the input variables.
#[derive(Clone, Debug)]
pub struct Facet {
    pub normal: Vec<BigInt>,
    pub degree: BigInt,
    pub slope: BigInt,
    levels: Vec<BigInt>,
    terms: Vec<Vec<usize>>,
}

pub(super) fn analyze(factors: &[Factor], shift: &[BigInt]) -> Result<Vec<Facet>> {
    if shift.is_empty() {
        return Ok(Vec::new());
    }
    // A monomial only translates the Minkowski sum. Full massive one-loop
    // charts have dilated standard simplices for U and F, even at unequal masses.
    let supports: Vec<_> = factors
        .iter()
        .filter(|p| p.support.len() > 1)
        .map(|p| p.support.as_slice())
        .collect();
    if supports.is_empty() {
        return Err(TropicalError::Scaleless);
    }
    let n = shift.len();
    let mut normals = if supports.iter().all(|support| is_simplex(support, n)) {
        let mut rays = vec![vec![BigInt::one(); n]];
        for i in 0..n {
            check_cancelled()?;
            let mut ray = vec![BigInt::zero(); n];
            ray[i] = -BigInt::one();
            rays.push(ray);
        }
        rays
    } else {
        hull_normals(&supports, n)?
    };
    normals.sort_unstable();
    normals
        .into_iter()
        .map(|normal| Facet::new(normal, factors, shift))
        .collect()
}

fn is_simplex(support: &[Vec<u32>], n: usize) -> bool {
    let Some(k) = support.iter().flatten().copied().max() else {
        return false;
    };
    let mut vertices = vec![false; n];
    let mut origin = false;
    for point in support {
        let Some(degree) = point.iter().copied().try_fold(0u32, u32::checked_add) else {
            return false;
        };
        if degree > k {
            return false;
        }
        origin |= degree == 0;
        if let Some(i) = point.iter().position(|&x| x == k) {
            vertices[i] = true;
        }
    }
    origin && vertices.into_iter().all(|seen| seen)
}

pub(super) fn hull_normals(supports: &[&[Vec<u32>]], n: usize) -> Result<Vec<Vec<BigInt>>> {
    let limits = PolyhedronLimits::unbounded();
    let mut hull = newton_polytope(supports[0], limits)?;
    for support in &supports[1..] {
        hull = hull.minkowski_sum(&newton_polytope(support, limits)?, limits)?;
    }
    if hull.affine_dimension(limits)? != Some(n) {
        return Err(TropicalError::Scaleless);
    }
    let mut normals = Vec::new();
    for inequality in hull.to_h(limits)?.inequalities() {
        check_cancelled()?;
        let row = inequality.normal();
        let denominator = row
            .iter()
            .fold(BigInt::one(), |lcm, x| integer_lcm(&lcm, x.denom()));
        let mut ray: Vec<_> = row
            .iter()
            .map(|x| x.numer() * (&denominator / x.denom()))
            .collect();
        let content = ray
            .iter()
            .fold(BigInt::zero(), |gcd, x| integer_gcd(&gcd, x));
        for x in &mut ray {
            *x /= &content;
        }
        normals.push(ray);
    }
    Ok(normals)
}

impl Facet {
    fn new(normal: Vec<BigInt>, factors: &[Factor], shift: &[BigInt]) -> Result<Self> {
        let mut degree = normal.iter().zip(shift).map(|(r, x)| r * x).sum::<BigInt>();
        let mut slope = BigInt::zero();
        let mut levels = Vec::new();
        let mut terms = Vec::new();
        for factor in factors {
            let mut indices = Vec::new();
            let mut level = BigInt::zero();
            for (i, point) in factor.support.iter().enumerate() {
                check_cancelled()?;
                let value = dot(&normal, point);
                if indices.is_empty() || value > level {
                    level = value;
                    indices.clear();
                    indices.push(i);
                } else if value == level {
                    indices.push(i);
                }
            }
            degree += &factor.power * &level;
            slope += &factor.slope * &level;
            levels.push(level);
            terms.push(indices);
        }
        Ok(Self {
            normal,
            degree,
            slope,
            levels,
            terms,
        })
    }

    pub(super) fn gap(&self, factor: usize, monomial: &[u32]) -> BigInt {
        &self.levels[factor] - dot(&self.normal, monomial)
    }
}

fn dot(normal: &[BigInt], point: &[u32]) -> BigInt {
    normal
        .iter()
        .zip(point)
        .filter(|(_, x)| **x != 0)
        .map(|(r, &x)| r * x)
        .sum()
}

pub(super) enum Fan {
    Continue(usize),
    Subtract {
        faces: Vec<Face>,
        duals: Vec<Vec<BigInt>>,
    },
}

impl Fan {
    pub(super) fn build(
        facets: &[Facet],
        degrees: &[BigInt],
        factors: &[Factor],
        minimum: usize,
    ) -> Result<Self> {
        if let Some(i) = degrees.iter().position(Signed::is_positive) {
            return Ok(Self::Continue(i));
        }
        let divergent: Vec<_> = degrees
            .iter()
            .enumerate()
            .filter_map(|(i, d)| d.is_zero().then_some(i))
            .collect();
        let mut duals = vec![Vec::new(); facets.len()];
        for &i in divergent.iter().rev() {
            check_cancelled()?;
            if facets[i].slope.is_zero() {
                return Err(TropicalError::Unregulated(facets[i].normal.clone()));
            }
            let Some(dual) = dual_vector(facets, &divergent, i)? else {
                return Ok(Self::Continue(i));
            };
            duals[i] = dual;
        }
        // Terms of pole order below `minimum` cannot contribute. Their
        // supersets can, so prune only after accounting for unvisited rays.
        if minimum > divergent.len() {
            return Ok(Self::Subtract {
                faces: Vec::new(),
                duals,
            });
        }
        let mut faces = vec![Face {
            rays: Vec::new(),
            terms: factors
                .iter()
                .map(|p| (0..p.support.len()).collect())
                .collect(),
        }];
        for (index, &i) in divergent.iter().enumerate() {
            for j in 0..faces.len() {
                check_cancelled()?;
                if let Some(next) = faces[j].intersect(i, &facets[i]) {
                    faces.try_reserve(1).map_err(|_| TropicalError::Capacity)?;
                    faces.push(next);
                }
            }
            let remaining = divergent.len() - index - 1;
            faces.retain(|face| face.rays.len() >= minimum.saturating_sub(remaining));
        }
        Ok(Self::Subtract { faces, duals })
    }
}

// Solve wρ · ρ′ = −δρρ′ only for compatible divergent rays. A fractional
// solution would introduce roots in a rational hyperlog chart; continue instead.
fn dual_vector(facets: &[Facet], divergent: &[usize], ray: usize) -> Result<Option<Vec<BigInt>>> {
    let facet = &facets[ray];
    let n = facet.normal.len();
    let mut adjacent = Vec::new();
    for &i in divergent {
        check_cancelled()?;
        if facet
            .terms
            .iter()
            .zip(&facets[i].terms)
            .all(|(a, b)| a.iter().any(|k| b.binary_search(k).is_ok()))
        {
            adjacent.push(i);
        }
    }
    // Prefer a coordinate dual to avoid introducing algebraic letters when
    // the first nonzero entry of a primitive ray is not a unit.
    for (col, entry) in facet.normal.iter().enumerate() {
        if entry.abs().is_one()
            && adjacent
                .iter()
                .all(|&i| i == ray || facets[i].normal[col].is_zero())
        {
            let mut dual = vec![BigInt::zero(); n];
            dual[col] = -entry;
            return Ok(Some(dual));
        }
    }
    let rows = DenseMatrix::from_fn(
        adjacent.len(),
        n.checked_add(1).ok_or(TropicalError::Capacity)?,
        |i, j| {
            let k = adjacent[i];
            let value = if j == n {
                BigInt::from(-i32::from(k == ray))
            } else {
                facets[k].normal[j].clone()
            };
            BigRational::from_integer(value)
        },
    )?;
    let reduced = rref(&rows)?;
    let mut dual = vec![BigInt::zero(); n];
    for (row, &col) in reduced.pivots.iter().enumerate() {
        let value = &reduced.matrix[(row, n)];
        if col == n || !value.is_integer() {
            return Ok(None);
        }
        dual[col] = value.to_integer();
    }
    Ok(Some(dual))
}

pub(super) struct Face {
    pub(super) rays: Vec<usize>,
    pub(super) terms: Vec<Vec<usize>>,
}

impl Face {
    // A common exposed vertex must exist in *each* summand of the Minkowski
    // sum. Pairwise compatibility alone cannot certify a higher intersection.
    fn intersect(&self, ray: usize, facet: &Facet) -> Option<Self> {
        let mut terms = Vec::new();
        for (indices, on_facet) in self.terms.iter().zip(&facet.terms) {
            let shared: Vec<_> = indices
                .iter()
                .copied()
                .filter(|i| on_facet.binary_search(i).is_ok())
                .collect();
            if shared.is_empty() {
                return None;
            }
            terms.push(shared);
        }
        let mut rays = self.rays.clone();
        rays.push(ray);
        Some(Self { rays, terms })
    }

    pub(super) fn contains(&self, other: &Self) -> bool {
        self.rays
            .iter()
            .all(|i| other.rays.binary_search(i).is_ok())
    }
}

pub(super) struct Projection {
    pub(super) coordinates: Vec<Expr>,
    pub(super) variables: Vec<Symbol>,
    pub(super) volume: BigRational,
    pub(super) correction: Vec<BigInt>,
}

impl Projection {
    pub(super) fn new(
        face: &Face,
        facets: &[Facet],
        duals: &[Vec<BigInt>],
        variables: &[Symbol],
    ) -> Result<Self> {
        let n = variables.len();
        let m = face.rays.len();
        let mut coordinates: Vec<_> = variables.iter().map(Expr::from).collect();
        let mut correction = vec![BigInt::zero(); n];
        let mut volume = BigRational::one();
        if m != 0 {
            // Non-pivot coordinate vectors complete the normals to a basis.
            let rows = DenseMatrix::from_fn(m, n, |i, j| {
                BigRational::from_integer(facets[face.rays[i]].normal[j].clone())
            })?;
            let pivots = rref(&rows)?.pivots;
            let minor = DenseMatrix::from_fn(m, m, |i, j| rows[(i, pivots[j])].clone())?;
            volume = determinant(&minor)?.expect("square minor").abs();
            for pivot in pivots {
                coordinates[pivot] = Expr::integer(1);
            }
            for &i in &face.rays {
                volume /= -&facets[i].slope;
                for (u, w) in correction.iter_mut().zip(&duals[i]) {
                    *u += &facets[i].slope * w;
                }
            }
        }
        let variables = variables
            .iter()
            .zip(&coordinates)
            .filter(|(_, x)| x.as_rational().is_none())
            .map(|(v, _)| v.clone())
            .collect();
        Ok(Self {
            coordinates,
            variables,
            volume,
            correction,
        })
    }
}
