//! Unilateral Z transforms, exact causal inversion, and digital-filter analysis.

use pyo3::prelude::*;
use symrs::math::REAL_POSITIVE_DOMAIN_PREDICATE;
use symrs::{DomainCondition, Expr, RationalFunction, Symbol};
use symrs_dsp::{self as zt, filter};

use crate::coerce::{Scalar, Variable, expressions, scalars};
use crate::core::PyExpr;
use crate::core::latex::{inline_math, latex, symbol_latex};
use crate::display::html;
use crate::support::symrs_error;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<CausalSequence>()?;
    module.add_class::<ZTransform>()?;
    module.add_class::<InverseZTransform>()?;
    module.add_class::<DigitalFilter>()?;
    module.add_function(wrap_pyfunction!(z_transform, module)?)?;
    module.add_function(wrap_pyfunction!(inverse_z_transform, module)?)?;
    Ok(())
}

/// Elementary causal sequence indexed from n=0.
#[pyclass(frozen, module = "symrs.systems")]
struct CausalSequence(zt::CausalSequence);

#[pymethods]
impl CausalSequence {
    #[staticmethod]
    #[pyo3(signature = (delay=0))]
    fn delta(delay: usize) -> Self {
        Self(zt::CausalSequence::Delta(delay))
    }

    #[staticmethod]
    fn step() -> Self {
        Self(zt::CausalSequence::Step)
    }

    #[staticmethod]
    fn ramp() -> Self {
        Self(zt::CausalSequence::Ramp)
    }

    #[staticmethod]
    fn geometric(ratio: Scalar) -> Self {
        Self(zt::CausalSequence::Geometric(ratio.0))
    }

    #[staticmethod]
    fn power_geometric(ratio: Scalar, power: usize) -> Self {
        Self(zt::CausalSequence::PowerGeometric {
            ratio: ratio.0,
            power,
        })
    }

    #[staticmethod]
    fn damped_cosine(ratio: Scalar, omega: Scalar) -> Self {
        Self(zt::CausalSequence::DampedCosine {
            ratio: ratio.0,
            omega: omega.0,
        })
    }

    #[staticmethod]
    fn damped_sine(ratio: Scalar, omega: Scalar) -> Self {
        Self(zt::CausalSequence::DampedSine {
            ratio: ratio.0,
            omega: omega.0,
        })
    }

    /// Sequence n * ratio**n * cos(n*omega).
    #[staticmethod]
    fn index_weighted_damped_cosine(ratio: Scalar, omega: Scalar) -> Self {
        Self(zt::CausalSequence::IndexWeightedDampedCosine {
            ratio: ratio.0,
            omega: omega.0,
        })
    }

    /// Sequence n * ratio**n * sin(n*omega).
    #[staticmethod]
    fn index_weighted_damped_sine(ratio: Scalar, omega: Scalar) -> Self {
        Self(zt::CausalSequence::IndexWeightedDampedSine {
            ratio: ratio.0,
            omega: omega.0,
        })
    }

    /// Compute the unilateral Z transform and its region of convergence.
    #[pyo3(signature = (variable=Variable(Symbol::new("z"))), text_signature = "($self, variable='z')")]
    fn z_transform(&self, py: Python<'_>, variable: Variable) -> PyResult<ZTransform> {
        py.detach(|| {
            zt::z_transform(variable.0, self.0.clone())
                .map(ZTransform)
                .map_err(symrs_error)
        })
    }
}

#[pyclass(frozen, module = "symrs.systems")]
struct ZTransform(zt::ZTransform);

#[pymethods]
impl ZTransform {
    #[getter]
    fn expression(&self) -> PyExpr {
        PyExpr::from_expr(self.0.expression().clone())
    }

    /// None means the entire plane; otherwise the ROC is the open exterior |z| > radius.
    #[getter]
    fn roc_radius(&self) -> Option<PyExpr> {
        roc_radius(self.0.roc())
    }
}

#[pyfunction]
#[pyo3(signature = (sequence, variable=None))]
fn z_transform(
    py: Python<'_>,
    sequence: &CausalSequence,
    variable: Option<Variable>,
) -> PyResult<ZTransform> {
    sequence.z_transform(py, variable.unwrap_or_else(|| Variable(Symbol::new("z"))))
}

#[pyclass(frozen, module = "symrs.systems")]
struct InverseZTransform(zt::InverseZTransform, Symbol);

#[pymethods]
impl InverseZTransform {
    #[getter]
    fn roc_radius(&self) -> Option<PyExpr> {
        match self.0.roc() {
            zt::RegionOfConvergence::EntirePlane => None,
            zt::RegionOfConvergence::Exterior(radius) => Some(PyExpr::from_expr(
                radius.with_conditions(self.0.conditions().iter().cloned()),
            )),
        }
    }

    fn partial_fractions(&self) -> PyExpr {
        PyExpr::from_expr(self.0.partial_fractions(&self.1))
    }

    fn sample(&self, py: Python<'_>, index: usize) -> PyResult<PyExpr> {
        py.detach(|| {
            self.0
                .sample(index)
                .map(PyExpr::from_expr)
                .map_err(symrs_error)
        })
    }
}

/// Interprets a proper rational transfer expression with causal unilateral semantics.
/// Symbolic coefficients are supported for a first-order denominator; parameter guards are retained.
#[pyfunction]
#[pyo3(signature = (transfer, variable=None))]
fn inverse_z_transform(
    py: Python<'_>,
    transfer: Scalar,
    variable: Option<Variable>,
) -> PyResult<InverseZTransform> {
    py.detach(|| {
        let variable = variable.map_or_else(|| Symbol::new("z"), |x| x.0);
        let result =
            zt::inverse_z_transform_expression(&transfer.0, &variable).map_err(symrs_error)?;
        Ok(InverseZTransform(result, variable))
    })
}

/// Exact digital filter, with numerator and denominator coefficients in ascending delay order.
#[pyclass(frozen, module = "symrs.systems")]
struct DigitalFilter(filter::DigitalFilter);

#[pymethods]
impl DigitalFilter {
    #[new]
    #[pyo3(signature = (feedforward, feedback, variable=None))]
    fn new(
        py: Python<'_>,
        feedforward: Vec<Scalar>,
        feedback: Vec<Scalar>,
        variable: Option<Variable>,
    ) -> PyResult<Self> {
        py.detach(|| {
            filter::DigitalFilter::from_coefficients(
                variable.map_or_else(|| Symbol::new("z"), |v| v.0),
                &scalars(feedforward),
                &scalars(feedback),
            )
            .map(Self)
            .map_err(symrs_error)
        })
    }

    fn _repr_html_(&self, py: Python<'_>) -> PyResult<String> {
        py.detach(|| {
            let variable = symbol_latex(self.0.variable().name());
            let card = html::card(
                "DigitalFilter",
                "Exact delay coefficients",
                &[("Transfer variable", inline_math(&variable))],
            );
            let (feedforward, feedback) = self.0.coefficients();
            let render = |coefficient: Option<&RationalFunction>| match coefficient {
                Some(coefficient) => coefficient
                    .to_expr()
                    .map(|expr| inline_math(&latex(&expr)))
                    .map_err(symrs_error),
                None => Ok(inline_math("0")),
            };
            let rows = (0..feedforward.len().max(feedback.len()))
                .map(|delay| {
                    Ok(vec![
                        delay.to_string(),
                        render(feedforward.get(delay))?,
                        render(feedback.get(delay))?,
                    ])
                })
                .collect::<PyResult<Vec<_>>>()?;
            let table = html::table(&["Delay", "Feedforward", "Feedback"], &rows);
            Ok(format!("{card}{table}"))
        })
    }

    fn _repr_latex_(&self, py: Python<'_>) -> PyResult<String> {
        py.detach(|| {
            let variable = symbol_latex(self.0.variable().name());
            let transfer = self.transfer_expression()?;
            Ok(inline_math(&format!(
                "H({variable}) = {}",
                latex(&transfer)
            )))
        })
    }

    fn transfer_function(&self, py: Python<'_>) -> PyResult<PyExpr> {
        py.detach(|| self.transfer_expression().map(PyExpr::from_expr))
    }

    fn jury_margins(&self, py: Python<'_>) -> PyResult<Vec<PyExpr>> {
        py.detach(|| self.0.jury_margins().map(expressions).map_err(symrs_error))
    }

    fn is_strictly_stable(&self, py: Python<'_>) -> PyResult<bool> {
        py.detach(|| self.0.is_strictly_stable().map_err(symrs_error))
    }

    fn poles(&self, py: Python<'_>) -> PyResult<Vec<(PyExpr, usize)>> {
        py.detach(|| {
            self.0
                .poles()
                .map(poles_with_multiplicities)
                .map_err(symrs_error)
        })
    }

    fn zeros(&self, py: Python<'_>) -> PyResult<Vec<(PyExpr, usize)>> {
        py.detach(|| {
            self.0
                .zeros()
                .map(poles_with_multiplicities)
                .map_err(symrs_error)
        })
    }

    fn impulse_response(&self, py: Python<'_>, count: usize) -> PyResult<Vec<PyExpr>> {
        py.detach(|| {
            self.0
                .impulse_series(count)
                .map_err(symrs_error)?
                .into_iter()
                .map(|value| {
                    Expr::from_rational(value)
                        .map(PyExpr::from_expr)
                        .map_err(symrs_error)
                })
                .collect()
        })
    }

    fn frequency_response(&self, py: Python<'_>, omega: Scalar) -> PyResult<PyExpr> {
        py.detach(|| {
            self.0
                .frequency_response(&omega.0)
                .map(PyExpr::from_expr)
                .map_err(symrs_error)
        })
    }

    /// Bilinear Tustin transform from an analog rational transfer function.
    /// The sample period may be a positive rational or a proven positive parameter.
    /// The analog expression is parsed algebraically; its own source conditions are not retained.
    #[staticmethod]
    fn from_analog(
        py: Python<'_>,
        transfer: Scalar,
        s: Variable,
        z: Variable,
        period: Scalar,
    ) -> PyResult<Self> {
        let period = certified_positive_period(&period.0)?;
        py.detach(|| {
            let transfer =
                RationalFunction::from_expr_algebraic(&transfer.0).map_err(symrs_error)?;
            filter::DigitalFilter::from_analog(&transfer, &s.0, z.0, &period)
                .map(Self)
                .map_err(symrs_error)
        })
    }

    /// Inverse bilinear Tustin transform. The supplied period guard is retained on the result;
    /// the analog expression itself carries the filter's algebraic coefficient domain only.
    fn to_analog(&self, py: Python<'_>, s: Variable, period: Scalar) -> PyResult<PyExpr> {
        let period = certified_positive_period(&period.0)?;
        py.detach(|| {
            let transfer = self.0.to_analog(s.0, &period).map_err(symrs_error)?;
            let mut conditions = self.0.coefficient_domain().to_vec();
            conditions.extend(period.domain_conditions().iter().cloned());
            conditions.sort_unstable();
            conditions.dedup();
            transfer
                .to_expr()
                .map(|expression| expression.with_conditions(conditions))
                .map(PyExpr::from_expr)
                .map_err(symrs_error)
        })
    }
}

impl DigitalFilter {
    fn transfer_expression(&self) -> PyResult<Expr> {
        let transfer = self.0.transfer().map_err(symrs_error)?;
        let expression = transfer.to_expr().map_err(symrs_error)?;
        Ok(expression.with_conditions(self.0.coefficient_domain().iter().cloned()))
    }
}

/// Attaches the generic positive-real guard when Python assumptions prove a symbolic period positive.
fn certified_positive_period(period: &Expr) -> PyResult<Expr> {
    if period.as_rational().is_some() {
        return Ok(period.clone());
    }
    match crate::core::assumptions::decide_property(period, "positive")? {
        Some(true) => {
            let bare = period.without_conditions();
            Ok(period
                .clone()
                .with_domain_condition(DomainCondition::predicate(
                    REAL_POSITIVE_DOMAIN_PREDICATE,
                    [bare],
                )))
        }
        Some(false) | None => Err(symrs_error(
            "sample period must be a proven positive parameter",
        )),
    }
}

fn roc_radius(roc: &zt::RegionOfConvergence) -> Option<PyExpr> {
    match roc {
        zt::RegionOfConvergence::EntirePlane => None,
        zt::RegionOfConvergence::Exterior(radius) => Some(PyExpr::from_expr(radius.clone())),
    }
}

fn poles_with_multiplicities(poles: Vec<zt::Pole>) -> Vec<(PyExpr, usize)> {
    poles
        .iter()
        .map(|pole| {
            (
                PyExpr::from_expr(pole.location().clone()),
                pole.multiplicity(),
            )
        })
        .collect()
}
