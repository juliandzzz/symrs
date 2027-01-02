//! Exact polynomial models, Markov moves, and generic algebraic inference.

use num_bigint::BigInt;
use pyo3::prelude::*;
use symrs::RationalFunction;
use symrs_stats::algebraic::{
    self, AlgebraicStatisticsLimits, ConditionalIndependence, GenericIdentifiability, RationalModel,
};

use super::super::commutative::PyPolynomialIdeal;
use crate::coerce::{self, Scalar, Variable};
use crate::core::latex::inline_math;
use crate::display::html;
use crate::support::symrs_error;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<IdentifiabilityResult>()?;
    module.add_function(wrap_pyfunction!(toric_ideal, module)?)?;
    module.add_function(wrap_pyfunction!(markov_basis, module)?)?;
    module.add_function(wrap_pyfunction!(conditional_independence_ideal, module)?)?;
    module.add_function(wrap_pyfunction!(latent_identifiability, module)?)?;
    module.add_function(wrap_pyfunction!(maximum_likelihood_degree, module)?)?;
    Ok(())
}

/// Return the kernel ideal of the Laurent monomial map defined by the design columns.
#[pyfunction]
fn toric_ideal(
    py: Python<'_>,
    design: Vec<Vec<BigInt>>,
    variables: Vec<Variable>,
) -> PyResult<PyPolynomialIdeal> {
    py.detach(move || {
        algebraic::toric_ideal(
            &design,
            &coerce::variables(variables),
            AlgebraicStatisticsLimits::default(),
        )
    })
    .map(PyPolynomialIdeal::from_ideal)
    .map_err(symrs_error)
}

/// Return integer moves connecting each nonnegative fiber, in design-column order.
#[pyfunction]
fn markov_basis(
    py: Python<'_>,
    design: Vec<Vec<BigInt>>,
    variables: Vec<Variable>,
) -> PyResult<Vec<Vec<i64>>> {
    py.detach(move || {
        algebraic::markov_basis(
            &design,
            &coerce::variables(variables),
            AlgebraicStatisticsLimits::default(),
        )
    })
    .map_err(symrs_error)
}

type AxisBlocks = (Vec<usize>, Vec<usize>, Vec<usize>);

/// Return the homogeneous ideal of categorical independence statements.
///
/// Supply cells in row-major order and each statement as a (left, right, given)
/// tuple of zero-based axis sequences. Axes not in the statement are marginalized.
#[pyfunction]
fn conditional_independence_ideal(
    py: Python<'_>,
    shape: Vec<usize>,
    cells: Vec<Variable>,
    statements: Vec<AxisBlocks>,
) -> PyResult<PyPolynomialIdeal> {
    py.detach(move || {
        let statements: Vec<_> = statements
            .iter()
            .map(|(left, right, given)| ConditionalIndependence { left, right, given })
            .collect();
        algebraic::conditional_independence_ideal(
            &shape,
            &coerce::variables(cells),
            &statements,
            AlgebraicStatisticsLimits::default(),
        )
    })
    .map(PyPolynomialIdeal::from_ideal)
    .map_err(symrs_error)
}

/// Analyze the generic complex fiber of a rational parameter-to-observable map.
///
/// Each observable is a (name, rational expression) pair. Degree one is
/// generic global identifiability; a positive-dimensional fiber has no finite point count.
#[pyfunction]
fn latent_identifiability(
    py: Python<'_>,
    parameters: Vec<Variable>,
    observables: Vec<(Variable, Scalar)>,
) -> PyResult<IdentifiabilityResult> {
    py.detach(move || {
        let observables = observables
            .into_iter()
            .map(|(name, function)| {
                RationalFunction::from_expr_algebraic(&function.0)
                    .map(|function| (name.0, function))
            })
            .collect::<Result<Vec<_>, _>>()?;
        RationalModel::new(coerce::variables(parameters), observables)?
            .identifiability(AlgebraicStatisticsLimits::default())
    })
    .map(IdentifiabilityResult)
    .map_err(symrs_error)
}

/// Count generic complex multinomial likelihood critical points on a model ideal.
#[pyfunction]
fn maximum_likelihood_degree(py: Python<'_>, model: &PyPolynomialIdeal) -> PyResult<usize> {
    let model = model.inner()?;
    py.detach(|| algebraic::maximum_likelihood_degree(model, AlgebraicStatisticsLimits::default()))
        .map_err(symrs_error)
}

/// Generic Jacobian rank, fiber dimension, and finite degree of a rational model.
#[pyclass(frozen, module = "symrs.stats")]
struct IdentifiabilityResult(GenericIdentifiability);

#[pymethods]
impl IdentifiabilityResult {
    /// Rank of the Jacobian over the parameter function field.
    #[getter]
    fn jacobian_rank(&self) -> usize {
        match self.0 {
            GenericIdentifiability::PositiveDimensional { jacobian_rank, .. }
            | GenericIdentifiability::Finite { jacobian_rank, .. } => jacobian_rank,
        }
    }

    /// Dimension of a generic fiber over the complex observable image.
    #[getter]
    fn fiber_dimension(&self) -> usize {
        match self.0 {
            GenericIdentifiability::PositiveDimensional {
                fiber_dimension, ..
            } => fiber_dimension,
            GenericIdentifiability::Finite { .. } => 0,
        }
    }

    /// Number of points in a finite generic fiber, or None for a family.
    #[getter]
    fn degree(&self) -> Option<usize> {
        match self.0 {
            GenericIdentifiability::Finite { degree, .. } => Some(degree),
            GenericIdentifiability::PositiveDimensional { .. } => None,
        }
    }

    fn _repr_latex_(&self) -> String {
        let mut body = format!(
            r"\operatorname{{rank}} J = {},\quad \dim F = {}",
            self.jacobian_rank(),
            self.fiber_dimension(),
        );
        if let Some(degree) = self.degree() {
            body.push_str(&format!(r",\quad \deg F = {degree}"));
        }
        inline_math(&body)
    }

    fn _repr_html_(&self) -> String {
        html::card(
            "Generic identifiability",
            "Complex fibers over the observable image",
            &[
                ("Jacobian rank", self.jacobian_rank().to_string()),
                ("Fiber dimension", self.fiber_dimension().to_string()),
                (
                    "Degree",
                    self.degree()
                        .map_or_else(|| "Not finite".to_owned(), |d| d.to_string()),
                ),
            ],
        )
    }
}
