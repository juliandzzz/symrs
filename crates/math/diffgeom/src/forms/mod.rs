//! Sparse exterior forms and the metric operators in a coordinate chart.

use std::collections::{BTreeMap, BTreeSet};

use num_traits::Zero;
use symrs::{DomainCondition, Expr};
use thiserror::Error;

use crate::GeometryError;
use crate::metric::{Chart, MetricTensor, determinant};
use crate::scalar::{check_expression, negate, normalize, partial};

mod frame;
pub mod gauge;
pub mod symplectic;
#[cfg(test)]
mod tests;

pub use frame::{FrameSign, OrthonormalFrame};

const MAX_INPUT_TERMS: usize = 4_096;

/// The orientation used to identify the metric volume form.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Orientation {
    /// The order of the chart coordinates is positive.
    #[default]
    ChartOrder,
    /// The order of the chart coordinates is negative.
    Reversed,
}

/// Invalid exterior-calculus inputs or errors from exact scalar arithmetic.
#[derive(Debug, Error)]
pub enum FormError {
    #[error(transparent)]
    Geometry(#[from] GeometryError),
    #[error("a degree {degree} form cannot have a basis element with {arity} axes")]
    BasisDegree { degree: isize, arity: usize },
    #[error("cannot add degree {left} and degree {right} forms")]
    DegreeMismatch { left: isize, right: isize },
    #[error("exterior degree arithmetic overflowed")]
    DegreeOverflow,
    #[error("coframe element {index} must be a one-form, got degree {actual}")]
    CoframeDegree { index: usize, actual: isize },
    #[error("could not certify that the signed coframe reproduces metric entry ({row}, {column})")]
    CoframeMetricMismatch { row: usize, column: usize },
    #[error("Gaussian curvature requires a two-dimensional frame, got {0}")]
    GaussianDimension(usize),
}

/// A homogeneous coordinate differential form.
///
/// A basis element is a wedge of coordinate differentials in increasing order.
/// Only nonzero coefficients are stored; domain restrictions of canceled terms
/// are retained. The exterior powers of negative degree or degree greater than
/// the chart dimension contain only zero, so operations are graded even at the
/// boundaries (for example, contracting a scalar gives a zero of degree −1).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DifferentialForm {
    chart: Chart,
    degree: isize,
    terms: BTreeMap<Vec<usize>, Expr>,
    domain: BTreeSet<DomainCondition>,
}

impl DifferentialForm {
    /// Stored nonzero coefficients keyed by increasing coordinate axes.
    pub fn terms(&self) -> impl ExactSizeIterator<Item = (&[usize], &Expr)> {
        self.terms
            .iter()
            .map(|(axes, value)| (axes.as_slice(), value))
    }

    /// Constructs a form, sorting each wedge with its permutation sign and
    /// adding coefficients of equal basis elements. Repeated axes vanish.
    pub fn new(
        chart: Chart,
        degree: isize,
        terms: impl IntoIterator<Item = (Vec<usize>, Expr)>,
    ) -> Result<Self, FormError> {
        let mut result = Terms::default();
        for (index, (axes, coefficient)) in terms.into_iter().enumerate() {
            if index == MAX_INPUT_TERMS {
                return Err(GeometryError::Limit {
                    resource: "input form terms",
                    limit: MAX_INPUT_TERMS,
                }
                .into());
            }
            let blade = canonical_blade(&chart, degree, &axes)?;
            check_expression(&coefficient)?;
            result.include(coefficient.domain_conditions());
            if let Some((basis, odd)) = blade {
                result.push(basis, signed(coefficient, odd));
            }
        }
        result.finish(chart, degree)
    }

    /// Constructs a zero form of the given degree.
    pub fn zero(chart: Chart, degree: isize) -> Self {
        Self {
            chart,
            degree,
            terms: BTreeMap::new(),
            domain: BTreeSet::new(),
        }
    }

    /// The chart whose coordinate differentials constitute the basis.
    pub fn chart(&self) -> &Chart {
        &self.chart
    }

    /// Verify that this differential form lives on the same coordinate chart as `metric`.
    pub fn require_metric(&self, metric: &MetricTensor) -> Result<(), GeometryError> {
        metric.require_chart(&self.chart)
    }

    /// The exterior degree, including formal degrees of zero forms.
    pub fn degree(&self) -> isize {
        self.degree
    }

    /// Whether all coefficients have normalized to zero on the form’s domain.
    pub fn is_zero(&self) -> bool {
        self.terms.is_empty()
    }

    /// Returns the coefficient in increasing coordinate order, with the sign
    /// of the requested ordering. Absent or repeated axes give zero.
    pub fn coefficient(&self, axes: &[usize]) -> Result<Expr, FormError> {
        let coefficient = canonical_blade(&self.chart, self.degree, axes)?
            .and_then(|(basis, odd)| {
                self.terms
                    .get(&basis)
                    .map(|value| signed(value.clone(), odd))
            })
            .unwrap_or_else(|| Expr::integer(0));
        Ok(self.guard(coefficient))
    }

    /// Adds forms of the same degree on the same chart.
    pub fn add(&self, other: &Self) -> Result<Self, FormError> {
        self.require_chart(other.chart())?;
        if self.degree != other.degree {
            return Err(FormError::DegreeMismatch {
                left: self.degree,
                right: other.degree,
            });
        }
        let mut result = self.accumulator();
        result.include_form_domain(other);
        for (basis, coefficient) in self.terms.iter().chain(&other.terms) {
            result.push(basis.clone(), coefficient.clone());
        }
        result.finish(self.chart.clone(), self.degree)
    }

    /// Computes the alternating wedge product on this chart.
    pub fn wedge(&self, other: &Self) -> Result<Self, FormError> {
        self.require_chart(other.chart())?;
        let degree = self
            .degree
            .checked_add(other.degree)
            .ok_or(FormError::DegreeOverflow)?;
        let mut result = self.accumulator();
        result.include_form_domain(other);
        for (left, a) in &self.terms {
            for (right, b) in &other.terms {
                if let Some((basis, odd)) = wedge_blades(left, right) {
                    result.push(basis, signed(Expr::mul([a.clone(), b.clone()]), odd));
                }
            }
        }
        result.finish(self.chart.clone(), degree)
    }

    /// Computes the exterior derivative in the coordinate basis.
    pub fn exterior_derivative(&self) -> Result<Self, FormError> {
        self.exterior_derivative_with(|value, axis| partial(value, &self.chart.coordinates()[axis]))
    }

    /// Contracts with a vector field given by contravariant coordinate components.
    pub fn interior_product(&self, vector: &[Expr]) -> Result<Self, FormError> {
        self.validate_vector(vector)?;
        self.contract(vector)
    }

    /// Computes the Lie derivative along the vector field using Cartan’s formula.
    pub fn lie_derivative(&self, vector: &[Expr]) -> Result<Self, FormError> {
        self.validate_vector(vector)?;
        self.contract(vector)?
            .exterior_derivative()?
            .add(&self.exterior_derivative()?.contract(vector)?)
    }

    /// Applies the metric Hodge star for the specified orientation.
    ///
    /// This convention satisfies `α ∧ ⋆β = ⟨α, β⟩g vol_g` and
    /// `⋆⋆α = (−1)^(k(n−k)+q) α` for `k`-forms in signature `(n−q, q)`.
    pub fn hodge_star(
        &self,
        metric: &MetricTensor,
        orientation: Orientation,
    ) -> Result<Self, FormError> {
        metric.require_chart(self.chart())?;
        let volume = if self.is_zero() {
            Expr::integer(1)
        } else {
            metric.volume_density()?
        };
        self.star_with_weight(metric, &volume, orientation)
    }

    /// Computes the metric formal adjoint of the exterior derivative.
    ///
    /// In degree `k` and signature `(n−q, q)`, this is `δ = (−1)^(n(k+1)+q+1) ⋆d⋆`.
    pub fn codifferential(&self, metric: &MetricTensor) -> Result<Self, FormError> {
        metric.require_chart(self.chart())?;
        let n = self.chart.dimension();
        if self.degree <= 0 || self.is_zero() {
            let degree = self
                .degree
                .checked_sub(1)
                .ok_or(FormError::DegreeOverflow)?;
            return self
                .metric_accumulator(metric)
                .finish(self.chart.clone(), degree);
        }
        let unit = Expr::integer(1);
        let orientation = Orientation::ChartOrder;
        let raised = self.star_with_weight(metric, &unit, orientation)?;
        // Combine the two volume factors before differentiating: ρ² = |det g|
        // and ρ dρ = ½ d|det g|. The sign of det g cancels (−1)^q.
        let weighted = raised
            .exterior_derivative_with(|value, axis| metric.density_weighted_partial(value, axis))?;
        let odd = (n * (self.degree as usize + 1) + 1) % 2 == 1;
        Ok(weighted
            .star_with_weight(metric, &unit, orientation)?
            .with_sign(odd))
    }

    /// Computes `dδ + δd`, the Laplace–de Rham operator.
    pub fn laplace_de_rham(&self, metric: &MetricTensor) -> Result<Self, FormError> {
        self.codifferential(metric)?
            .exterior_derivative()?
            .add(&self.exterior_derivative()?.codifferential(metric)?)
    }

    fn exterior_derivative_with(
        &self,
        derivative: impl Fn(&Expr, usize) -> Result<Expr, GeometryError>,
    ) -> Result<Self, FormError> {
        let degree = self
            .degree
            .checked_add(1)
            .ok_or(FormError::DegreeOverflow)?;
        let mut result = self.accumulator();
        for (basis, coefficient) in &self.terms {
            for axis in 0..self.chart.dimension() {
                if let Err(position) = basis.binary_search(&axis) {
                    let mut differentiated = basis.clone();
                    differentiated.insert(position, axis);
                    result.push(
                        differentiated,
                        signed(derivative(coefficient, axis)?, position % 2 == 1),
                    );
                }
            }
        }
        result.finish(self.chart.clone(), degree)
    }

    fn with_sign(mut self, odd: bool) -> Self {
        if odd {
            for coefficient in self.terms.values_mut() {
                *coefficient = negate(coefficient.clone());
            }
        }
        self
    }

    fn star_with_weight(
        &self,
        metric: &MetricTensor,
        weight: &Expr,
        orientation: Orientation,
    ) -> Result<Self, FormError> {
        let n = self.chart.dimension();
        let degree = (n as isize)
            .checked_sub(self.degree)
            .ok_or(FormError::DegreeOverflow)?;
        let mut result = self.metric_accumulator(metric);
        result.include(weight.domain_conditions());
        if !self.is_zero() {
            let inverse = inverse_components(metric)?;
            self.star_terms(
                &inverse,
                weight,
                orientation,
                self.degree as usize,
                &mut result,
            )?;
        }
        result.finish(self.chart.clone(), degree)
    }

    fn star_terms(
        &self,
        inverse: &[Vec<Expr>],
        weight: &Expr,
        orientation: Orientation,
        degree: usize,
        result: &mut Terms,
    ) -> Result<(), FormError> {
        let n = self.chart.dimension();
        for mask in (0_usize..1 << n).filter(|mask| mask.count_ones() as usize == degree) {
            let (raised, complement): (Vec<_>, Vec<_>) =
                (0..n).partition(|axis| mask & (1 << axis) != 0);
            let inversions: usize = raised
                .iter()
                .enumerate()
                .map(|(index, axis)| axis - index)
                .sum();
            let odd = (inversions % 2 == 1) ^ (orientation == Orientation::Reversed);
            let value = self.raised_coefficient(inverse, &raised)?;
            result.push(complement, signed(Expr::mul([weight.clone(), value]), odd));
        }
        Ok(())
    }

    fn raised_coefficient(
        &self,
        inverse: &[Vec<Expr>],
        raised: &[usize],
    ) -> Result<Expr, FormError> {
        self.terms
            .iter()
            .map(|(basis, coefficient)| {
                let minor = raised
                    .iter()
                    .map(|&row| {
                        basis
                            .iter()
                            .map(|&column| inverse[row][column].clone())
                            .collect()
                    })
                    .collect::<Vec<_>>();
                Ok(Expr::mul([determinant(&minor)?, coefficient.clone()]))
            })
            .sum()
    }

    fn validate_vector(&self, vector: &[Expr]) -> Result<(), FormError> {
        let expected = self.chart.dimension();
        if vector.len() != expected {
            return Err(GeometryError::Shape {
                expected,
                actual: vector.len(),
            }
            .into());
        }
        for component in vector {
            check_expression(component)?;
        }
        Ok(())
    }

    fn contract(&self, vector: &[Expr]) -> Result<Self, FormError> {
        let degree = self
            .degree
            .checked_sub(1)
            .ok_or(FormError::DegreeOverflow)?;
        let mut result = self.accumulator();
        for component in vector {
            result.include(component.domain_conditions());
        }
        for (basis, coefficient) in &self.terms {
            for (position, &axis) in basis.iter().enumerate() {
                let mut contracted = basis.clone();
                contracted.remove(position);
                result.push(
                    contracted,
                    signed(
                        Expr::mul([vector[axis].clone(), coefficient.clone()]),
                        position % 2 == 1,
                    ),
                );
            }
        }
        result.finish(self.chart.clone(), degree)
    }

    fn evaluate_two(&self, left: &[Expr], right: &[Expr]) -> Expr {
        let value = Expr::add(self.terms.iter().map(|(basis, coefficient)| {
            let (i, j) = (basis[0], basis[1]);
            let alternating = Expr::add([
                Expr::mul([left[i].clone(), right[j].clone()]),
                negate(Expr::mul([left[j].clone(), right[i].clone()])),
            ]);
            Expr::mul([coefficient.clone(), alternating])
        }));
        self.guard(value)
    }

    fn require_chart(&self, chart: &Chart) -> Result<(), FormError> {
        if &self.chart != chart {
            return Err(GeometryError::ChartMismatch.into());
        }
        Ok(())
    }

    fn accumulator(&self) -> Terms {
        Terms {
            terms: BTreeMap::new(),
            domain: self.domain.clone(),
        }
    }

    fn metric_accumulator(&self, metric: &MetricTensor) -> Terms {
        let mut result = self.accumulator();
        result.include(metric.domain_conditions());
        result
    }

    fn guard(&self, value: Expr) -> Expr {
        value.with_conditions(self.domain.iter().cloned())
    }
}

#[derive(Default)]
struct Terms {
    terms: BTreeMap<Vec<usize>, Vec<Expr>>,
    domain: BTreeSet<DomainCondition>,
}

impl Terms {
    fn include(&mut self, conditions: &[DomainCondition]) {
        self.domain.extend(conditions.iter().cloned());
    }

    fn include_form_domain(&mut self, form: &DifferentialForm) {
        self.domain.extend(form.domain.iter().cloned());
    }

    fn push_scaled_form(&mut self, form: &DifferentialForm, factor: &Expr) {
        self.include_form_domain(form);
        self.include(factor.domain_conditions());
        for (basis, value) in &form.terms {
            self.push(basis.clone(), Expr::mul([factor.clone(), value.clone()]));
        }
    }

    fn push(&mut self, basis: Vec<usize>, value: Expr) {
        self.terms.entry(basis).or_default().push(value);
    }

    fn finish(self, chart: Chart, degree: isize) -> Result<DifferentialForm, FormError> {
        let Self {
            terms: pending,
            mut domain,
        } = self;
        let mut terms = BTreeMap::new();
        for (basis, summands) in pending {
            let sum = Expr::add(summands);
            domain.extend(sum.domain_conditions().iter().cloned());
            let coefficient = normalize(sum)?;
            domain.extend(coefficient.domain_conditions().iter().cloned());
            if !coefficient.as_rational().is_some_and(Zero::is_zero) {
                terms.insert(basis, coefficient);
            }
        }
        Ok(DifferentialForm {
            chart,
            degree,
            terms,
            domain,
        })
    }
}

fn canonical_blade(
    chart: &Chart,
    degree: isize,
    axes: &[usize],
) -> Result<Option<(Vec<usize>, bool)>, FormError> {
    if usize::try_from(degree) != Ok(axes.len()) {
        return Err(FormError::BasisDegree {
            degree,
            arity: axes.len(),
        });
    }
    let dimension = chart.dimension();
    for &axis in axes {
        if axis >= dimension {
            return Err(GeometryError::Index {
                index: axis,
                dimension,
            }
            .into());
        }
    }
    Ok(wedge_blades(&[], axes))
}

fn wedge_blades(left: &[usize], right: &[usize]) -> Option<(Vec<usize>, bool)> {
    let mut basis = left.to_vec();
    let mut odd = false;
    for &axis in right {
        let position = basis.binary_search(&axis).err()?;
        odd ^= (basis.len() - position) % 2 == 1;
        basis.insert(position, axis);
    }
    Some((basis, odd))
}

fn inverse_components(metric: &MetricTensor) -> Result<Vec<Vec<Expr>>, GeometryError> {
    let n = metric.dimension();
    (0..n)
        .map(|i| (0..n).map(|j| metric.inverse_component(i, j)).collect())
        .collect()
}

fn signed(value: Expr, odd: bool) -> Expr {
    if odd { negate(value) } else { value }
}
