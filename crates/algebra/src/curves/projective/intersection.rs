//! Certified closed-point intersection cycle of two projective plane curves.

use std::collections::BTreeMap;

use num_bigint::BigInt;
use num_traits::{One, Signed, Zero};
use symrs_core::Symbol;

use super::coordinates::{CoordinateOrder, homogeneous_degree};
use crate::curves::CurveError;
use crate::ideal::commutative::{
    CommutativeAlgebraError, HilbertLimits, PrimaryComponent, PrimaryDecompositionLimits,
    zero_dimensional_primary_decomposition_with_limits,
};
use crate::ideal::groebner::GroebnerBasisError;
use crate::ideal::ideals::{ModuleIdealError, ModuleIdealLimits, PolynomialIdeal};
use crate::polynomial::{Monomial, Polynomial};

/// Bounds the Gröbner, Hilbert series, and local decomposition computations.
#[derive(Clone, Copy, Debug, Default)]
pub struct IntersectionLimits {
    ideals: ModuleIdealLimits,
    hilbert: HilbertLimits,
    primary: PrimaryDecompositionLimits,
}

impl IntersectionLimits {
    /// Removes work budgets, subject to representation and allocation limits.
    #[must_use]
    pub const fn unbounded() -> Self {
        Self {
            ideals: ModuleIdealLimits::unbounded(),
            hilbert: HilbertLimits::unbounded(),
            primary: PrimaryDecompositionLimits::unbounded(),
        }
    }

    /// Sets the limits for constructing the homogeneous and chart ideals.
    #[must_use]
    pub const fn with_ideal_limits(mut self, limits: ModuleIdealLimits) -> Self {
        self.ideals = limits;
        self
    }

    /// Sets the limits for Hilbert series computations.
    #[must_use]
    pub const fn with_hilbert_limits(mut self, limits: HilbertLimits) -> Self {
        self.hilbert = limits;
        self
    }

    /// Sets the limits for computing the primary components of the chart ideals.
    #[must_use]
    pub const fn with_primary_limits(mut self, limits: PrimaryDecompositionLimits) -> Self {
        self.primary = limits;
        self
    }
}

/// The closed-point cycle of a proper intersection in the projective plane over Q.
#[derive(Clone, Debug)]
pub struct ProjectiveIntersection {
    points: Vec<ProjectiveIntersectionPoint>,
    bezout_number: BigInt,
}

impl ProjectiveIntersection {
    /// Returns each closed point once, in its first nonzero coordinate chart.
    pub fn points(&self) -> &[ProjectiveIntersectionPoint] {
        &self.points
    }

    /// Returns the product of the two curve degrees, verified against the sum of
    /// local multiplicities weighted by their residue degrees.
    pub fn bezout_number(&self) -> &BigInt {
        &self.bezout_number
    }
}

/// A rational or nonrational closed point, recorded by its chart primary component.
#[derive(Clone, Debug)]
pub struct ProjectiveIntersectionPoint {
    chart: usize,
    component: PrimaryComponent,
    residue_degree: BigInt,
    multiplicity: BigInt,
}

impl ProjectiveIntersectionPoint {
    /// Index in the caller’s coordinate list of the coordinate set to one.
    pub fn chart(&self) -> usize {
        self.chart
    }

    /// Primary ideal of the local intersection and associated prime of its support.
    /// The remaining coordinate symbols denote their ratios to the chart coordinate.
    pub fn component(&self) -> &PrimaryComponent {
        &self.component
    }

    /// Degree of the residue field over Q, or the number of geometric conjugates.
    pub fn residue_degree(&self) -> &BigInt {
        &self.residue_degree
    }

    /// Local length at each geometric point over this closed point.
    pub fn multiplicity(&self) -> &BigInt {
        &self.multiplicity
    }
}

/// Intersects two plane curves given by nonzero homogeneous forms of positive degree.
///
/// Each closed point is found in an affine chart and assigned to its first
/// nonzero homogeneous coordinate. Local lengths come from the full chart ideal,
/// not from imposing extra linear equations on its points at infinity.
///
/// # Errors
///
/// Rejects invalid forms, repeated or undeclared coordinates, and curves sharing
/// a component. Returns an error if an exact computation exceeds its bounds.
pub fn projective_intersection(
    forms: [&Polynomial; 2],
    variables: &[Symbol; 3],
) -> Result<ProjectiveIntersection, CurveError> {
    projective_intersection_with_limits(forms, variables, IntersectionLimits::default())
}

/// Computes [`projective_intersection`] with explicit work bounds.
///
/// # Errors
///
/// Returns the same errors as [`projective_intersection`].
pub fn projective_intersection_with_limits(
    forms: [&Polynomial; 2],
    variables: &[Symbol; 3],
    limits: IntersectionLimits,
) -> Result<ProjectiveIntersection, CurveError> {
    symrs_core::check_cancelled()?;
    let coordinates = CoordinateOrder::new(variables)?;
    let mut bezout_number = BigInt::from(1);
    for form in forms {
        coordinates.positions(form)?;
        bezout_number *= homogeneous_degree(form.terms().map(|(powers, _)| powers))?;
    }
    let homogeneous =
        PolynomialIdeal::new_with_limits(forms.map(Clone::clone), variables.clone(), limits.ideals)
            .map_err(ideal_error)?;
    let dimension = homogeneous
        .krull_dimension_with_limits(limits.hilbert)
        .map_err(commutative_error)?;
    if dimension != Some(1) {
        return Err(CurveError::InvalidInput(
            "plane curves must not share a component",
        ));
    }

    let mut points = Vec::new();
    let mut total_length = BigInt::zero();
    for chart in 0..variables.len() {
        symrs_core::check_cancelled()?;
        for point in chart_intersections(forms, variables, chart, limits)? {
            total_length += point.residue_degree() * point.multiplicity();
            points.push(point);
        }
    }
    if total_length != bezout_number {
        return Err(CurveError::Arithmetic(
            "projective local lengths fail Bézout verification",
        ));
    }
    Ok(ProjectiveIntersection {
        points,
        bezout_number,
    })
}

fn chart_intersections(
    forms: [&Polynomial; 2],
    variables: &[Symbol; 3],
    chart: usize,
    limits: IntersectionLimits,
) -> Result<Vec<ProjectiveIntersectionPoint>, CurveError> {
    let ideal = PolynomialIdeal::new_with_limits(
        forms.map(|form| dehomogenize(form, &variables[chart])),
        variables
            .iter()
            .enumerate()
            .filter(|(index, _)| *index != chart)
            .map(|(_, v)| v.clone()),
        limits.ideals,
    )
    .map_err(ideal_error)?;
    let components = zero_dimensional_primary_decomposition_with_limits(&ideal, limits.primary)
        .map_err(commutative_error)?;
    let earlier_coordinates = variables[..chart]
        .iter()
        .map(coordinate)
        .collect::<Vec<_>>();
    let mut points = Vec::new();
    for component in components {
        symrs_core::check_cancelled()?;
        if lies_in_earlier_chart(component.associated_prime(), &earlier_coordinates)? {
            continue;
        }
        let residue_degree = quotient_length(component.associated_prime(), limits.hilbert)?;
        let primary_length = quotient_length(component.primary(), limits.hilbert)?;
        if !residue_degree.is_positive()
            || !primary_length.is_positive()
            || &primary_length % &residue_degree != BigInt::zero()
        {
            return Err(CurveError::Arithmetic(
                "primary length is not a positive multiple of residue degree",
            ));
        }
        let multiplicity = primary_length / &residue_degree;
        points.push(ProjectiveIntersectionPoint {
            chart,
            component,
            residue_degree,
            multiplicity,
        });
    }
    Ok(points)
}

fn dehomogenize(form: &Polynomial, unit: &Symbol) -> Polynomial {
    let Ok(column) = form.variables().binary_search(unit) else {
        return form.clone();
    };
    let mut variables = form.variables().to_vec();
    variables.remove(column);
    // In a homogeneous form the remaining exponents determine the removed one.
    let terms = form
        .terms()
        .map(|(powers, coefficient)| {
            let new_powers = powers[..column]
                .iter()
                .chain(&powers[column + 1..])
                .copied()
                .collect();
            (Monomial(new_powers), coefficient.clone())
        })
        .collect();
    Polynomial { variables, terms }
}

fn coordinate(variable: &Symbol) -> Polynomial {
    Polynomial {
        variables: vec![variable.clone()],
        terms: BTreeMap::from([(Monomial(Box::new([1])), One::one())]),
    }
}

fn lies_in_earlier_chart(
    prime: &PolynomialIdeal,
    earlier: &[Polynomial],
) -> Result<bool, CurveError> {
    for coordinate in earlier {
        if !prime.contains(coordinate).map_err(ideal_error)? {
            return Ok(true);
        }
    }
    Ok(false)
}

fn quotient_length(ideal: &PolynomialIdeal, limits: HilbertLimits) -> Result<BigInt, CurveError> {
    let series = ideal
        .hilbert_series_with_limits(limits)
        .map_err(commutative_error)?;
    if series.krull_dimension() != Some(0) {
        return Err(CurveError::Arithmetic(
            "chart component is not zero-dimensional",
        ));
    }
    Ok(series.degree())
}

fn ideal_error(error: ModuleIdealError) -> CurveError {
    match error {
        ModuleIdealError::Cancelled(e)
        | ModuleIdealError::Groebner(GroebnerBasisError::Cancelled(e)) => e.into(),
        ModuleIdealError::ResourceLimit { .. }
        | ModuleIdealError::Groebner(GroebnerBasisError::ResourceLimit { .. }) => {
            CurveError::LimitExceeded("projective intersection ideal operations")
        }
        _ => CurveError::Arithmetic("projective intersection ideal operation failed"),
    }
}

fn commutative_error(error: CommutativeAlgebraError) -> CurveError {
    match error {
        CommutativeAlgebraError::Cancelled(e)
        | CommutativeAlgebraError::Groebner(GroebnerBasisError::Cancelled(e)) => e.into(),
        CommutativeAlgebraError::Ideal(error) => ideal_error(error),
        CommutativeAlgebraError::Limit { resource, .. } => CurveError::LimitExceeded(resource),
        CommutativeAlgebraError::Groebner(GroebnerBasisError::ResourceLimit { .. }) => {
            CurveError::LimitExceeded("projective intersection Gröbner computation")
        }
        _ => CurveError::Arithmetic(
            "projective intersection decomposition or Hilbert computation failed",
        ),
    }
}
