//! Exact singularities and genera of plane curves over the rationals.

mod integrality;
mod model;
mod projection;
mod resolution;

use num_rational::BigRational;
use num_traits::One;

use crate::Symbol;
use crate::polynomial::Polynomial;
use crate::rational::univariate::UniPolynomial;

use super::CurveError;
use super::closed_points::{ClosedPoint, ClosedPointLimits, closed_points};
use model::{Terms, chart, degree, in_coordinates, partial, to_polynomial, variables};
use resolution::Germ;

/// Bounds for exact point solving and resolution of plane singularities.
#[derive(Clone, Copy, Debug)]
pub struct GenusLimits {
    max_degree: u32,
    max_local_degree: u32,
    max_blowups: usize,
    closed_points: ClosedPointLimits,
}

impl Default for GenusLimits {
    fn default() -> Self {
        Self {
            max_degree: 12,
            max_local_degree: 64,
            max_blowups: 64,
            closed_points: ClosedPointLimits::default(),
        }
    }
}

impl GenusLimits {
    #[must_use]
    pub const fn with_max_degree(mut self, degree: u32) -> Self {
        self.max_degree = degree;
        self
    }

    #[must_use]
    pub const fn with_max_local_degree(mut self, degree: u32) -> Self {
        self.max_local_degree = degree;
        self
    }

    #[must_use]
    pub const fn with_max_blowups(mut self, blowups: usize) -> Self {
        self.max_blowups = blowups;
        self
    }

    #[must_use]
    pub const fn with_closed_points(mut self, limits: ClosedPointLimits) -> Self {
        self.closed_points = limits;
        self
    }
}

/// A closed point represented by coordinates in one exact residue field.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ClosedPlanePoint<const N: usize> {
    modulus: UniPolynomial,
    coordinates: [UniPolynomial; N],
}

impl<const N: usize> ClosedPlanePoint<N> {
    /// The monic irreducible polynomial of the common coordinate generator.
    pub fn modulus(&self) -> &UniPolynomial {
        &self.modulus
    }

    /// Coordinates in caller order, represented modulo the generator polynomial.
    pub fn coordinates(&self) -> &[UniPolynomial; N] {
        &self.coordinates
    }

    /// Number of conjugate geometric points represented by this point.
    pub fn residue_degree(&self) -> usize {
        self.modulus
            .degree()
            .expect("closed point has positive degree")
    }
}

/// A closed singular point, with invariants per geometric point in its Galois orbit.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PlaneSingularity<const N: usize> {
    point: ClosedPlanePoint<N>,
    multiplicity: u32,
    delta: usize,
    branches: usize,
    ordinary: bool,
}

impl<const N: usize> PlaneSingularity<N> {
    /// The closed singular point; projective coordinates use the last nonzero coordinate as 1.
    pub fn point(&self) -> &ClosedPlanePoint<N> {
        &self.point
    }

    pub fn multiplicity(&self) -> u32 {
        self.multiplicity
    }

    pub fn delta(&self) -> usize {
        self.delta
    }

    pub fn geometric_branches(&self) -> usize {
        self.branches
    }

    /// Whether the tangent cone consists of distinct geometric lines.
    pub fn is_ordinary(&self) -> bool {
        self.ordinary
    }
}

/// Exact Riemann–Hurwitz data for projection from a rational off-curve center.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct RiemannHurwitzReport {
    /// Coordinates in the order of the input homogeneous variables.
    pub center: [BigRational; 3],
    pub degree: u32,
    pub finite_ramification: usize,
    pub infinite_ramification: usize,
    /// Closed points where the plane-model fiber is multiple, including points at infinity.
    /// Branches over all other source points have index one.
    pub polar_points: Vec<ProjectionFiberPoint>,
    pub genus: usize,
}

/// Normalization branches over one closed point in the polar support.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ProjectionFiberPoint {
    /// Projective source point in the order of the input homogeneous variables.
    pub point: ClosedPlanePoint<3>,
    /// The branch indices, including index one, ordered by increasing index.
    pub indices: Vec<BranchRamification>,
}

/// Multiplicity of a ramification index over each geometric source point in an orbit.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct BranchRamification {
    pub index: usize,
    pub branches: usize,
}

/// Lists closed singular points of a reduced affine plane curve.
pub fn affine_singularities(
    equation: &Polynomial,
    axes: [&Symbol; 2],
) -> Result<Vec<PlaneSingularity<2>>, CurveError> {
    affine_singularities_with_limits(equation, axes, GenusLimits::default())
}

/// Lists closed affine singular points with explicit resource limits.
pub fn affine_singularities_with_limits(
    equation: &Polynomial,
    axes: [&Symbol; 2],
    limits: GenusLimits,
) -> Result<Vec<PlaneSingularity<2>>, CurveError> {
    let terms = in_coordinates(equation, axes, limits)?;
    singular_support(&terms, false, limits)?
        .into_iter()
        .map(|point| {
            singularity(
                &terms,
                point.modulus(),
                point.coordinates().clone(),
                point.coordinates(),
                limits,
            )
        })
        .collect()
}

/// Lists closed singular points of a reduced homogeneous plane curve, including infinity.
pub fn projective_singularities(
    equation: &Polynomial,
    axes: [&Symbol; 3],
) -> Result<Vec<PlaneSingularity<3>>, CurveError> {
    projective_singularities_with_limits(equation, axes, GenusLimits::default())
}

/// Lists closed projective singular points with explicit resource limits.
pub fn projective_singularities_with_limits(
    equation: &Polynomial,
    axes: [&Symbol; 3],
    limits: GenusLimits,
) -> Result<Vec<PlaneSingularity<3>>, CurveError> {
    let (terms, _) = model::homogeneous(equation, axes, limits)?;
    projective_support(&terms, limits)
}

/// Arithmetic genus of a projective plane curve of positive degree.
pub fn arithmetic_genus(degree: u32) -> Result<usize, CurveError> {
    let n = degree.checked_sub(1).ok_or(CurveError::InvalidInput(
        "plane curve degree must be positive",
    ))?;
    choose_two(n)
}

/// Genus of the normalization of a geometrically integral projective plane curve.
pub fn geometric_genus(equation: &Polynomial, axes: [&Symbol; 3]) -> Result<usize, CurveError> {
    geometric_genus_with_limits(equation, axes, GenusLimits::default())
}

/// Computes the geometric genus by subtracting residue-weighted local deltas.
pub fn geometric_genus_with_limits(
    equation: &Polynomial,
    axes: [&Symbol; 3],
    limits: GenusLimits,
) -> Result<usize, CurveError> {
    let (terms, d) = model::homogeneous(equation, axes, limits)?;
    let singularities = projective_support(&terms, limits)?;
    if !singularities.is_empty() {
        integrality::certify(&chart(&terms, [0, 1]), d)?;
    }
    let arithmetic = arithmetic_genus(d)?;
    let total_delta = singularities.iter().try_fold(0usize, |total, point| {
        let correction = point
            .delta()
            .checked_mul(point.point().residue_degree())
            .ok_or(CurveError::LimitExceeded("total delta"))?;
        total
            .checked_add(correction)
            .ok_or(CurveError::LimitExceeded("total delta"))
    })?;
    arithmetic
        .checked_sub(total_delta)
        .ok_or(CurveError::Arithmetic("delta exceeds arithmetic genus"))
}

/// Independently computes the genus using ramification on the normalization.
///
/// Unlike [`geometric_genus`], this sums fiber multiplicities minus local branch
/// counts and does not use delta invariants or the degree–genus formula.
pub fn riemann_hurwitz_genus(
    equation: &Polynomial,
    axes: [&Symbol; 3],
) -> Result<RiemannHurwitzReport, CurveError> {
    riemann_hurwitz_genus_with_limits(equation, axes, GenusLimits::default())
}

/// Computes projection ramification with explicit resource limits.
pub fn riemann_hurwitz_genus_with_limits(
    equation: &Polynomial,
    axes: [&Symbol; 3],
    limits: GenusLimits,
) -> Result<RiemannHurwitzReport, CurveError> {
    let (terms, d) = model::homogeneous(equation, axes, limits)?;
    projection::ramification(&terms, d, limits)
}

fn projective_support(
    terms: &Terms<3>,
    limits: GenusLimits,
) -> Result<Vec<PlaneSingularity<3>>, CurveError> {
    let mut result = Vec::new();
    let affine = chart(terms, [0, 1]);
    for point in singular_support(&affine, false, limits)? {
        let [x, y] = point.coordinates().clone();
        result.push(singularity(
            &affine,
            point.modulus(),
            [x, y, UniPolynomial::one()],
            point.coordinates(),
            limits,
        )?);
    }
    let infinity = chart(terms, [0, 2]);
    for point in singular_support(&infinity, true, limits)? {
        let [x, z] = point.coordinates().clone();
        result.push(singularity(
            &infinity,
            point.modulus(),
            [x, UniPolynomial::one(), z],
            point.coordinates(),
            limits,
        )?);
    }
    let last = chart(terms, [1, 2]);
    if !last.keys().any(|e| degree(e) <= 1) {
        result.push(singularity(
            &last,
            &UniPolynomial::monomial(1, BigRational::one()),
            [
                UniPolynomial::one(),
                UniPolynomial::zero(),
                UniPolynomial::zero(),
            ],
            &[UniPolynomial::zero(), UniPolynomial::zero()],
            limits,
        )?);
    }
    Ok(result)
}

fn singular_support(
    terms: &Terms<2>,
    at_infinity: bool,
    limits: GenusLimits,
) -> Result<Vec<ClosedPoint>, CurveError> {
    let vars = variables();
    let mut generators = vec![
        to_polynomial(terms, &vars),
        to_polynomial(&partial(terms, 0), &vars),
        to_polynomial(&partial(terms, 1), &vars),
    ];
    if at_infinity {
        generators.push(UniPolynomial::monomial(1, BigRational::one()).to_polynomial(&vars[1]));
    }
    closed_points(&generators, &vars, limits.closed_points)
}

fn singularity<const N: usize>(
    terms: &Terms<2>,
    modulus: &UniPolynomial,
    coordinates: [UniPolynomial; N],
    local_origin: &[UniPolynomial; 2],
    limits: GenusLimits,
) -> Result<PlaneSingularity<N>, CurveError> {
    let germ = Germ::at(terms, modulus, local_origin, limits)?;
    let resolution = germ.resolve(limits)?;
    Ok(PlaneSingularity {
        point: ClosedPlanePoint {
            modulus: modulus.clone(),
            coordinates,
        },
        multiplicity: resolution.multiplicity,
        delta: resolution.delta,
        branches: resolution.branches,
        ordinary: resolution.ordinary,
    })
}

fn choose_two(n: u32) -> Result<usize, CurveError> {
    usize::try_from(u64::from(n) * u64::from(n.saturating_sub(1)) / 2)
        .map_err(|_| CurveError::LimitExceeded("binomial coefficient"))
}

#[cfg(test)]
mod tests;
