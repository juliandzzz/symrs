//! Exact affine singularities over number fields and projective genera over Q.

mod integrality;
mod model;
mod projection;
mod resolution;

use num_rational::BigRational;
use num_traits::One;

use super::plane::{FieldEquation, field_error};
use crate::extension::ExtPoly;
use crate::linear::sparse_matrix::SparseMatrixLimits;
use crate::polynomial::Polynomial;
use crate::rational::univariate::UniPolynomial;
use crate::{Expr, Symbol};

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
    matrix: SparseMatrixLimits,
}

impl Default for GenusLimits {
    fn default() -> Self {
        Self {
            max_degree: 256,
            max_local_degree: 4_096,
            max_blowups: 65_536,
            closed_points: ClosedPointLimits::default(),
            matrix: SparseMatrixLimits::default(),
        }
    }
}

impl GenusLimits {
    /// Removes work budgets, subject to representation and allocation limits.
    #[must_use]
    pub const fn unbounded() -> Self {
        Self {
            max_degree: u32::MAX,
            max_local_degree: u32::MAX,
            max_blowups: usize::MAX,
            closed_points: ClosedPointLimits::unbounded(),
            matrix: SparseMatrixLimits::unbounded(),
        }
    }

    /// Configures the sparse integrality rank computation.
    #[must_use]
    pub const fn with_matrix_limits(mut self, limits: SparseMatrixLimits) -> Self {
        self.matrix = limits;
        self
    }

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
    relative: Option<(ExtPoly, [ExtPoly; N])>,
}

impl<const N: usize> ClosedPlanePoint<N> {
    /// The absolute monic irreducible polynomial of the residue generator over Q.
    pub fn modulus(&self) -> &UniPolynomial {
        &self.modulus
    }

    /// Coordinates in caller order, represented modulo the generator polynomial.
    pub fn coordinates(&self) -> &[UniPolynomial; N] {
        &self.coordinates
    }

    /// The modulus and coordinate residues over the selected coefficient field.
    /// Use this rather than the absolute Q-modulus to exclude conjugate curves.
    pub fn residue_representation(&self, variable: &Symbol) -> (Expr, [Expr; N]) {
        if let Some((modulus, coordinates)) = &self.relative {
            return (
                modulus.to_expr(variable),
                coordinates.each_ref().map(|p| p.to_expr(variable)),
            );
        }
        let render = |p: &UniPolynomial| p.to_polynomial(variable).to_expr();
        (
            render(&self.modulus),
            self.coordinates.each_ref().map(render),
        )
    }

    /// Number of conjugate geometric points over the coefficient field.
    pub fn residue_degree(&self) -> usize {
        match &self.relative {
            Some((modulus, _)) => modulus.degree(),
            None => self.modulus.degree(),
        }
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

pub(super) fn field_singularities(
    equation: &FieldEquation,
    limits: GenusLimits,
) -> Result<Vec<PlaneSingularity<2>>, CurveError> {
    equation.check_degree(limits.max_degree)?;
    let [fx, fy] = equation.partials();
    let system = [equation.polynomial.clone(), fx, fy, equation.modulus()];
    let points = closed_points(&system, &FieldEquation::variables(), limits.closed_points)?;
    points
        .into_iter()
        .map(|point| {
            let [x, y, alpha] = point.coordinates().clone();
            let coordinates = [x, y];
            let modulus = point.modulus();
            let germ = Germ::at_field(equation, modulus, &coordinates, &alpha, limits)?;
            // The absolute separator also distinguishes conjugates of the base.
            // Intersect with alpha(t) = alpha to retain exactly our embedding.
            let field = &equation.field;
            let embed = |p: &UniPolynomial| {
                ExtPoly::from_rationals(field, p.coefficients().iter().cloned())
            };
            let relation = embed(&alpha)
                .sub(&ExtPoly::constant(field.generator()))
                .map_err(field_error)?;
            let relative = embed(modulus).gcd(&relation).map_err(field_error)?;
            if relative
                .degree()
                .and_then(|d| d.checked_mul(field.degree()))
                != modulus.degree()
            {
                return Err(CurveError::Arithmetic("incorrect relative point degree"));
            }
            let [x, y] = coordinates.each_ref().map(|p| {
                embed(p)
                    .div_rem(&relative)
                    .map(|(_, r)| r)
                    .map_err(field_error)
            });
            let point = ClosedPlanePoint {
                modulus: modulus.clone(),
                coordinates,
                relative: Some((relative, [x?, y?])),
            };
            resolved(point, germ, limits)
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
        integrality::certify(&chart(&terms, [0, 1]), d, limits.matrix)?;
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
    let point = ClosedPlanePoint {
        modulus: modulus.clone(),
        coordinates,
        relative: None,
    };
    resolved(point, germ, limits)
}

fn resolved<const N: usize>(
    point: ClosedPlanePoint<N>,
    germ: Germ,
    limits: GenusLimits,
) -> Result<PlaneSingularity<N>, CurveError> {
    let resolution = germ.resolve(limits)?;
    Ok(PlaneSingularity {
        point,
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
mod tests {
    use super::*;
    use crate::Expr;

    #[test]
    fn arithmetic_genus_depends_only_on_positive_plane_degree() {
        assert_eq!(arithmetic_genus(1).unwrap(), 0);
        assert_eq!(arithmetic_genus(2).unwrap(), 0);
        assert_eq!(arithmetic_genus(4).unwrap(), 3);
        assert!(matches!(
            arithmetic_genus(0),
            Err(CurveError::InvalidInput(_))
        ));
    }

    #[test]
    fn degree_and_nested_closed_point_limits_are_independent() {
        let [x, y, _] = axes();
        let curve = polynomial(v(&y) - p(&x, 13));
        assert!(affine_singularities(&curve, [&x, &y]).unwrap().is_empty());
        let limits = GenusLimits::unbounded()
            .with_closed_points(ClosedPointLimits::unbounded().with_max_input_degree(12));
        assert!(matches!(
            affine_singularities_with_limits(&curve, [&x, &y], limits),
            Err(CurveError::LimitExceeded("closed point input degree"))
        ));
    }

    #[test]
    fn cusp_and_node_have_delta_one_but_different_branch_counts() {
        let [x, y, z] = axes();
        let affine_case = |curve| affine_singularities(&polynomial(curve), [&x, &y]).unwrap();
        let quad = p(&y, 2);
        let cube = p(&x, 3);
        for (curve, ordinary, branches) in [
            (quad.clone() - cube.clone(), false, 1),
            (quad.clone() - cube.clone() - p(&x, 2), true, 2),
        ] {
            let points = affine_case(curve);
            assert_eq!(points.len(), 1);
            assert_eq!(
                points[0].point().coordinates(),
                &[UniPolynomial::zero(), UniPolynomial::zero()]
            );
            assert_eq!(points[0].multiplicity(), 2);
            assert_eq!(points[0].is_ordinary(), ordinary);
            assert_eq!(points[0].geometric_branches(), branches);
            assert_eq!(points[0].delta(), 1);
        }
        let cusp = quad * v(&z) - cube;
        assert_genera(cusp.clone(), [&x, &y, &z], 0);
        assert_genera(cusp - p(&x, 2) * v(&z), [&x, &y, &z], 0);
    }

    #[test]
    fn tacnode_requires_branch_resolution_in_a_quartic() {
        let [x, y, z] = axes();
        let curve = p(&y, 2) * p(&z, 2) - p(&x, 4) - p(&y, 4);
        let points = projective_singularities(&polynomial(curve.clone()), [&x, &y, &z]).unwrap();
        assert_eq!(points.len(), 1);
        assert!(!points[0].is_ordinary());
        assert_eq!(points[0].multiplicity(), 2);
        assert_eq!(points[0].geometric_branches(), 2);
        assert_eq!(points[0].delta(), 2);
        assert_genera(curve, [&x, &y, &z], 1);
    }

    #[test]
    fn resolves_repeated_nonrational_tangents_with_relative_degrees() {
        let [x, y, _] = axes();
        let equation = polynomial(Expr::pow(p(&y, 2) + p(&x, 2), 2).unwrap() - p(&x, 7));
        let points = affine_singularities(&equation, [&x, &y]).unwrap();
        assert_eq!(points.len(), 1);
        assert_eq!(points[0].multiplicity(), 4);
        assert_eq!(points[0].geometric_branches(), 2);
        assert_eq!(points[0].delta(), 8);
        assert!(matches!(
            affine_singularities_with_limits(
                &equation,
                [&x, &y],
                GenusLimits::default().with_max_blowups(0)
            ),
            Err(CurveError::LimitExceeded("local curve blowups"))
        ));
    }

    #[test]
    fn conjugate_nodes_count_twice_in_geometric_genus() {
        let [x, y, z] = axes();
        let curve = p(&y, 2) * p(&z, 2) - Expr::pow(p(&x, 2) + p(&z, 2), 2).unwrap() - p(&y, 4);
        let points = projective_singularities(&polynomial(curve.clone()), [&x, &y, &z]).unwrap();
        assert_eq!(points.len(), 1);
        assert_eq!(points[0].point().residue_degree(), 2);
        assert!(points[0].is_ordinary());
        assert_eq!(points[0].delta(), 1);
        assert_genera(curve, [&x, &y, &z], 1);
    }

    #[test]
    fn smooth_cubic_has_exact_ramification_at_infinity() {
        let [x, y, z] = axes();
        let curve = polynomial(p(&y, 2) * v(&z) - p(&x, 3) - p(&z, 3));
        assert!(
            projective_singularities(&curve, [&x, &y, &z])
                .unwrap()
                .is_empty()
        );
        assert_eq!(geometric_genus(&curve, [&x, &y, &z]).unwrap(), 1);
        let report = riemann_hurwitz_genus(&curve, [&x, &y, &z]).unwrap();
        assert_eq!(
            report.center,
            [
                BigRational::one(),
                BigRational::one(),
                BigRational::from_integer(0.into())
            ]
        );
        assert_eq!(
            (
                report.degree,
                report.finite_ramification,
                report.infinite_ramification,
                report.genus
            ),
            (3, 4, 2, 1)
        );
    }

    #[test]
    fn singularity_at_infinity_is_found_once_in_each_coordinate_order() {
        let [x, y, z] = axes();
        let curve = polynomial(p(&y, 2) * v(&x) - p(&z, 3));
        let points = projective_singularities(&curve, [&x, &y, &z]).unwrap();
        assert_eq!(points.len(), 1);
        assert_eq!(
            points[0].point().coordinates(),
            &[
                UniPolynomial::one(),
                UniPolynomial::zero(),
                UniPolynomial::zero()
            ]
        );
        assert_eq!((points[0].delta(), points[0].geometric_branches()), (1, 1));
        let points = projective_singularities(&curve, [&y, &x, &z]).unwrap();
        assert_eq!(points.len(), 1);
        assert_eq!(
            points[0].point().coordinates(),
            &[
                UniPolynomial::zero(),
                UniPolynomial::one(),
                UniPolynomial::zero()
            ]
        );
        assert_eq!(
            riemann_hurwitz_genus(&curve, [&x, &y, &z]).unwrap().genus,
            0
        );
    }

    #[test]
    fn rejects_nonintegral_genus_inputs_but_classifies_reduced_curves() {
        let [x, y, z] = axes();
        let reducible = polynomial(p(&x, 2) + p(&y, 2));
        let points = projective_singularities(&reducible, [&x, &y, &z]).unwrap();
        assert_eq!(points.len(), 1);
        assert!(points[0].is_ordinary());
        assert!(matches!(
            geometric_genus(&reducible, [&x, &y, &z]),
            Err(CurveError::InvalidInput(_))
        ));
        assert!(matches!(
            riemann_hurwitz_genus(&reducible, [&x, &y, &z]),
            Err(CurveError::InvalidInput(_))
        ));
        let repeated = polynomial(p(&z, 2));
        assert!(projective_singularities(&repeated, [&x, &y, &z]).is_err());
        let line_at_infinity = v(&z);
        assert_genera(line_at_infinity, [&x, &y, &z], 0);
    }

    #[test]
    fn ordinary_node_can_have_one_ramified_and_one_unramified_branch() {
        let [x, y, z] = axes();
        let curve = polynomial(v(&x) * v(&y) * v(&z) + p(&y, 3) - p(&x, 3));
        let report = riemann_hurwitz_genus(&curve, [&x, &y, &z]).unwrap();
        assert_eq!(report.genus, 0);
        let node = report
            .polar_points
            .iter()
            .find(|f| {
                f.point.coordinates()[..2]
                    .iter()
                    .all(UniPolynomial::is_zero)
            })
            .unwrap();
        assert_eq!(
            node.indices,
            vec![
                BranchRamification {
                    index: 1,
                    branches: 1
                },
                BranchRamification {
                    index: 2,
                    branches: 1
                }
            ]
        );
    }

    fn assert_genera(curve: Expr, axes: [&Symbol; 3], expected: usize) {
        let curve = polynomial(curve);
        assert_eq!(geometric_genus(&curve, axes).unwrap(), expected);
        assert_eq!(riemann_hurwitz_genus(&curve, axes).unwrap().genus, expected);
    }

    fn axes() -> [Symbol; 3] {
        [Symbol::new("x"), Symbol::new("y"), Symbol::new("z")]
    }

    fn v(symbol: &Symbol) -> Expr {
        Expr::from(symbol.clone())
    }

    fn p(symbol: &Symbol, exponent: u32) -> Expr {
        Expr::pow(v(symbol), exponent).unwrap()
    }

    fn polynomial(expr: Expr) -> Polynomial {
        Polynomial::from_expr(&expr).unwrap()
    }
}
