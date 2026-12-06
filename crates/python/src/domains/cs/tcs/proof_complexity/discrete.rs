//! Resolution and integer Cutting Planes refutation checkers.

use num_bigint::BigInt;
use pyo3::prelude::*;
use symrs_tcs::proof_complexity as native;

use crate::coerce::items;
use crate::display::html;
use crate::support::type_error;

use super::super::{PyTcsLimits, limits_or_default, tcs_error};
use super::bounded_table;

/// One Resolution inference; axiom and proof-line indices are zero-based.
#[pyclass(
    frozen,
    from_py_object,
    name = "ResolutionStep",
    module = "symrs.tcs.proof_complexity"
)]
#[derive(Clone)]
pub(super) struct ResolutionStep(native::ResolutionStep);

#[pymethods]
impl ResolutionStep {
    /// Use the input clause at this index.
    #[staticmethod]
    fn axiom(index: usize) -> Self {
        Self(native::ResolutionStep::Axiom(index))
    }

    /// Delete `pivot` from `left` and its negation from `right`, then take the
    /// union of the remainders. Both premises must precede this line.
    #[staticmethod]
    fn resolve(left: usize, right: usize, pivot: isize) -> Self {
        Self(native::ResolutionStep::Resolve { left, right, pivot })
    }

    /// HTML summary for Jupyter/IPython rich display.
    fn _repr_html_(&self) -> String {
        let rows = match self.0 {
            native::ResolutionStep::Axiom(index) => vec![
                ("Kind", "axiom".to_owned()),
                ("Clause index", index.to_string()),
            ],
            native::ResolutionStep::Resolve { left, right, pivot } => vec![
                ("Kind", "resolve".to_owned()),
                ("Left premise", left.to_string()),
                ("Right premise", right.to_string()),
                ("Pivot literal", pivot.to_string()),
            ],
        };
        html::card("ResolutionStep", "Resolution inference", &rows)
    }
}

/// Measures of the supplied Resolution refutation, not minima over all proofs.
#[pyclass(
    frozen,
    from_py_object,
    name = "ResolutionStats",
    module = "symrs.tcs.proof_complexity"
)]
#[derive(Clone)]
pub(super) struct ResolutionStats(native::ResolutionStats);

#[pymethods]
impl ResolutionStats {
    /// Number of proof lines, including axiom uses.
    #[getter]
    fn size(&self) -> usize {
        self.0.size
    }

    /// Maximum number of distinct literals on a proof line.
    #[getter]
    fn width(&self) -> usize {
        self.0.width
    }

    /// HTML summary for Jupyter/IPython rich display.
    fn _repr_html_(&self) -> String {
        let rows = vec![
            ("Size", self.0.size.to_string()),
            ("Width", self.0.width.to_string()),
        ];
        html::card(
            "ResolutionStats",
            "Measures of the supplied refutation",
            &rows,
        )
    }
}

/// An inequality `coefficients * x >= rhs` over integer variables.
#[pyclass(
    frozen,
    from_py_object,
    name = "CuttingPlanesInequality",
    module = "symrs.tcs.proof_complexity"
)]
#[derive(Clone)]
pub(super) struct CuttingPlanesInequality(native::CuttingPlanesInequality);

#[pymethods]
impl CuttingPlanesInequality {
    /// Coefficients are in input variable order and may include zeros.
    #[new]
    fn new(coefficients: Vec<BigInt>, rhs: BigInt) -> Self {
        Self(native::CuttingPlanesInequality { coefficients, rhs })
    }

    /// Coefficients in input variable order.
    #[getter]
    fn coefficients(&self) -> Vec<BigInt> {
        self.0.coefficients.clone()
    }

    /// Integer right-hand side.
    #[getter]
    fn rhs(&self) -> BigInt {
        self.0.rhs.clone()
    }

    /// HTML summary for Jupyter/IPython rich display.
    fn _repr_html_(&self) -> String {
        let rows = vec![
            ("Coefficients", self.0.coefficients.len().to_string()),
            ("Right-hand side", self.0.rhs.to_string()),
        ];
        format!(
            "{}{}",
            html::card(
                "CuttingPlanesInequality",
                "Integer linear inequality",
                &rows
            ),
            html::details(
                &format!("Coefficients ({})", self.0.coefficients.len()),
                &bounded_table(
                    &["#", "Coefficient"],
                    &self.0.coefficients,
                    |index, coefficient| vec![index.to_string(), coefficient.to_string()],
                ),
            ),
        )
    }
}

/// One Cutting Planes inference; axiom and proof-line indices are zero-based.
#[pyclass(
    frozen,
    from_py_object,
    name = "CuttingPlanesStep",
    module = "symrs.tcs.proof_complexity"
)]
#[derive(Clone)]
pub(super) struct CuttingPlanesStep(native::CuttingPlanesStep);

#[pymethods]
impl CuttingPlanesStep {
    /// Use the input inequality at this index.
    #[staticmethod]
    fn axiom(index: usize) -> Self {
        Self(native::CuttingPlanesStep::Axiom(index))
    }

    /// Sum preceding lines with nonnegative integer multipliers.
    #[staticmethod]
    fn combine(terms: Vec<(usize, BigInt)>) -> Self {
        Self(native::CuttingPlanesStep::Combine { terms })
    }

    /// Divide a preceding line by a positive divisor of every left coefficient,
    /// rounding the right-hand side toward `+inf`.
    #[staticmethod]
    fn divide(line: usize, divisor: BigInt) -> Self {
        Self(native::CuttingPlanesStep::Divide { line, divisor })
    }

    /// HTML summary for Jupyter/IPython rich display.
    fn _repr_html_(&self) -> String {
        match &self.0 {
            native::CuttingPlanesStep::Axiom(index) => {
                let rows = vec![
                    ("Kind", "axiom".to_owned()),
                    ("Inequality index", index.to_string()),
                ];
                html::card("CuttingPlanesStep", "Cutting Planes inference", &rows)
            }
            native::CuttingPlanesStep::Combine { terms } => {
                let rows = vec![
                    ("Kind", "combine".to_owned()),
                    ("Terms", terms.len().to_string()),
                ];
                format!(
                    "{}{}",
                    html::card("CuttingPlanesStep", "Cutting Planes inference", &rows),
                    html::details(
                        &format!("Terms ({})", terms.len()),
                        &bounded_table(
                            &["#", "Line", "Multiplier"],
                            terms,
                            |index, (line, multiplier)| {
                                vec![index.to_string(), line.to_string(), multiplier.to_string()]
                            }
                        ),
                    ),
                )
            }
            native::CuttingPlanesStep::Divide { line, divisor } => {
                let rows = vec![
                    ("Kind", "divide".to_owned()),
                    ("Line", line.to_string()),
                    ("Divisor", divisor.to_string()),
                ];
                html::card("CuttingPlanesStep", "Cutting Planes inference", &rows)
            }
        }
    }
}

/// Measures of the supplied Cutting Planes refutation.
#[pyclass(
    frozen,
    from_py_object,
    name = "CuttingPlanesStats",
    module = "symrs.tcs.proof_complexity"
)]
#[derive(Clone)]
pub(super) struct CuttingPlanesStats(native::CuttingPlanesStats);

#[pymethods]
impl CuttingPlanesStats {
    /// Number of proof lines, including axiom uses.
    #[getter]
    fn size(&self) -> usize {
        self.0.size
    }

    /// Division depth of the final contradiction, not the minimum CG rank.
    #[getter]
    fn rank(&self) -> usize {
        self.0.rank
    }

    /// HTML summary for Jupyter/IPython rich display.
    fn _repr_html_(&self) -> String {
        let rows = vec![
            ("Size", self.0.size.to_string()),
            ("Rank", self.0.rank.to_string()),
        ];
        html::card(
            "CuttingPlanesStats",
            "Measures of the supplied refutation",
            &rows,
        )
    }
}

/// Replay Resolution and require an empty clause on the final line.
///
/// Axioms use signed DIMACS literals with absolute IDs in `1..=variable_count`.
/// Clauses are sets: order and repeated copies of a literal do not affect
/// inference or width. Tautologies are allowed and weakening is not applied.
///
/// Raises
/// ------
/// ValueError
///     Malformed axioms, invalid premises or pivots, or a missing final empty
///     clause, or an exhausted resource budget.
#[pyfunction]
#[pyo3(signature = (variable_count, axioms, proof, *, limits=None))]
pub(super) fn verify_resolution_refutation(
    py: Python<'_>,
    variable_count: usize,
    axioms: &Bound<'_, PyAny>,
    proof: &Bound<'_, PyAny>,
    limits: Option<&PyTcsLimits>,
) -> PyResult<ResolutionStats> {
    let axioms = read_clauses(axioms)?;
    let proof = read_resolution_steps(proof)?;
    let limits = limits_or_default(limits);
    py.detach(|| native::verify_resolution_refutation(variable_count, &axioms, &proof, &limits))
        .map(ResolutionStats)
        .map_err(tcs_error)
}

/// Replay Cutting Planes and require `0 >= b` with `b > 0` on the final line.
///
/// Variables range over all integers; for a Boolean encoding, supply variable
/// bounds explicitly as axioms. All arithmetic is arbitrary-precision.
///
/// Raises
/// ------
/// ValueError
///     Malformed axioms, invalid premises, negative weights, invalid division,
///     a missing final contradiction, or an exhausted resource budget.
#[pyfunction]
#[pyo3(signature = (variable_count, axioms, proof, *, limits=None))]
pub(super) fn verify_cutting_planes_refutation(
    py: Python<'_>,
    variable_count: usize,
    axioms: &Bound<'_, PyAny>,
    proof: &Bound<'_, PyAny>,
    limits: Option<&PyTcsLimits>,
) -> PyResult<CuttingPlanesStats> {
    let axioms = read_inequalities(axioms)?;
    let proof = read_cutting_planes_steps(proof)?;
    let limits = limits_or_default(limits);
    py.detach(|| native::verify_cutting_planes_refutation(variable_count, &axioms, &proof, &limits))
        .map(CuttingPlanesStats)
        .map_err(tcs_error)
}

fn read_clauses(values: &Bound<'_, PyAny>) -> PyResult<Vec<Vec<isize>>> {
    items(values)?
        .map(|clause| {
            let clause = clause?;
            clause
                .extract::<Vec<isize>>()
                .map_err(|_| type_error(&clause, "a sequence of signed DIMACS literals"))
        })
        .collect()
}

fn read_resolution_steps(values: &Bound<'_, PyAny>) -> PyResult<Vec<native::ResolutionStep>> {
    items(values)?
        .map(|step| {
            let step = step?;
            step.cast::<ResolutionStep>()
                .map(|step| step.borrow().0)
                .map_err(|_| type_error(&step, "ResolutionStep"))
        })
        .collect()
}

fn read_inequalities(values: &Bound<'_, PyAny>) -> PyResult<Vec<native::CuttingPlanesInequality>> {
    items(values)?
        .map(|inequality| {
            let inequality = inequality?;
            inequality
                .cast::<CuttingPlanesInequality>()
                .map(|inequality| inequality.borrow().0.clone())
                .map_err(|_| type_error(&inequality, "CuttingPlanesInequality"))
        })
        .collect()
}

fn read_cutting_planes_steps(
    values: &Bound<'_, PyAny>,
) -> PyResult<Vec<native::CuttingPlanesStep>> {
    items(values)?
        .map(|step| {
            let step = step?;
            step.cast::<CuttingPlanesStep>()
                .map(|step| step.borrow().0.clone())
                .map_err(|_| type_error(&step, "CuttingPlanesStep"))
        })
        .collect()
}
