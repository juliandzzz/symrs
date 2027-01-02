//! Sparse differentiation, nonlinear optimization, kernels, and fixed-step integrators.

use std::collections::BTreeMap;

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use symrs::Symbol;
use symrs_sparse_ad::{CooMatrix, CsrMatrix, MpsConstraint, MpsRowSense, MpsVariable};
use symrs_sparse_ad::{ad, coloring, integrator, kernel, kkt, nlp};

use crate::coerce::{Scalar, Variable, expressions, scalars, variables};
use crate::core::PyExpr;
use crate::core::latex::{inline_math, latex};
use crate::display::{html, svg};
use crate::support::symrs_error;

mod fem;
mod stage;

pub(crate) use stage::StageProgram;

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    stage::register(module)?;
    fem::register(module)?;
    module.add_class::<SparsityPattern>()?;
    module.add_class::<SparseMatrix>()?;
    module.add_class::<NlpProblem>()?;
    module.add_class::<NlpEvaluator>()?;
    module.add_class::<SparseMatrixEvaluator>()?;
    module.add_class::<MpsLinearProgram>()?;
    module.add_class::<KktSystem>()?;
    module.add_class::<NlpOptions>()?;
    module.add_class::<NlpSolution>()?;
    module.add_class::<KktResiduals>()?;
    module.add_class::<SeparableHamiltonian>()?;
    module.add_class::<GaussLegendre4>()?;
    module.add_function(wrap_pyfunction!(jacobian_pattern, module)?)?;
    module.add_function(wrap_pyfunction!(color_columns, module)?)?;
    module.add_function(wrap_pyfunction!(star_color_hessian, module)?)?;
    module.add_function(wrap_pyfunction!(sparse_jacobian, module)?)?;
    module.add_function(wrap_pyfunction!(sparse_hessian, module)?)?;
    module.add_function(wrap_pyfunction!(generate_sparse_kernel, module)?)?;
    module.add_function(wrap_pyfunction!(solve_nlp, module)?)?;
    module.add_function(wrap_pyfunction!(export_mps, module)?)?;
    module.add_function(wrap_pyfunction!(parse_mps, module)?)?;
    Ok(())
}

/// Zero-based compressed sparse row pattern, with sorted unique columns per row.
#[pyclass(frozen, module = "symrs.mechanics")]
struct SparsityPattern(coloring::SparsityPattern);

#[pymethods]
impl SparsityPattern {
    #[new]
    fn new(
        py: Python<'_>,
        rows: usize,
        columns: usize,
        row_offsets: Vec<usize>,
        column_indices: Vec<usize>,
    ) -> PyResult<Self> {
        py.detach(|| {
            coloring::SparsityPattern::from_csr(rows, columns, row_offsets, column_indices)
                .map(Self)
                .map_err(symrs_error)
        })
    }

    #[getter]
    fn shape(&self) -> (usize, usize) {
        (self.0.rows(), self.0.cols())
    }

    #[getter]
    fn row_offsets(&self) -> Vec<usize> {
        self.0.row_offsets().to_vec()
    }

    #[getter]
    fn column_indices(&self) -> Vec<usize> {
        self.0.column_indices().to_vec()
    }

    /// Return a conflict-free coloring of the columns.
    fn color_columns(&self, py: Python<'_>) -> PyResult<Vec<usize>> {
        py.detach(|| {
            coloring::color_columns(&self.0)
                .map(|result| result.colors().to_vec())
                .map_err(symrs_error)
        })
    }

    /// Return a star coloring of this symmetric Hessian pattern.
    fn star_color(&self, py: Python<'_>) -> PyResult<Vec<usize>> {
        py.detach(|| {
            coloring::star_color_hessian(&self.0)
                .map(|result| result.colors().to_vec())
                .map_err(symrs_error)
        })
    }

    fn _repr_svg_(&self, py: Python<'_>) -> String {
        py.detach(|| render_sparsity_svg("SparsityPattern", &self.0))
    }

    fn _repr_html_(&self) -> String {
        sparsity_card("SparsityPattern", &self.0)
    }
}

/// Exact symbolic nonzeros, in CSR order.
#[pyclass(frozen, module = "symrs.mechanics")]
struct SparseMatrix(ad::SparseMatrix);

#[pymethods]
impl SparseMatrix {
    #[getter]
    fn pattern(&self) -> SparsityPattern {
        SparsityPattern(self.0.pattern().clone())
    }

    #[getter]
    fn values(&self) -> Vec<PyExpr> {
        expressions(self.0.values().iter().cloned())
    }

    /// Compile numeric evaluations once for the ordered input variables.
    #[pyo3(signature = (variables, *, parameters=None))]
    fn compile_numeric(
        &self,
        py: Python<'_>,
        variables: Vec<Variable>,
        parameters: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<SparseMatrixEvaluator> {
        let parameters = parameter_values(parameters)?;
        py.detach(|| {
            self.0
                .compile_numeric(&crate::coerce::variables(variables), &parameters)
        })
        .map(SparseMatrixEvaluator)
        .map_err(symrs_error)
    }

    /// Emit standalone C99 or Rust source with CSR metadata.
    #[pyo3(signature = (variables, name, *, language="c99"))]
    fn emit_kernel(
        &self,
        py: Python<'_>,
        variables: Vec<Variable>,
        name: &str,
        language: &str,
    ) -> PyResult<String> {
        self.kernel_source(py, variables, name, language, "csr")
    }

    fn _repr_svg_(&self, py: Python<'_>) -> String {
        py.detach(|| render_sparsity_svg("SparseMatrix sparsity", self.0.pattern()))
    }

    fn _repr_html_(&self, py: Python<'_>) -> String {
        py.detach(|| {
            let pattern = self.0.pattern();
            let mut out = sparsity_card("SparseMatrix", pattern);
            let values = self.0.values();
            if !values.is_empty() {
                let rows: Vec<_> = sparse_entries(pattern)
                    .zip(values)
                    .take(DISPLAY_ROW_LIMIT)
                    .map(|((row, col), value)| {
                        vec![row.to_string(), col.to_string(), inline_math(&latex(value))]
                    })
                    .collect();
                let title = preview_title("Stored values", values.len());
                out.push_str(&html::details(
                    &title,
                    &html::table(&["Row", "Column", "Value"], &rows),
                ));
            }
            out
        })
    }
}

impl SparseMatrix {
    fn kernel_source(
        &self,
        py: Python<'_>,
        coordinates: Vec<Variable>,
        name: &str,
        language: &str,
        storage: &str,
    ) -> PyResult<String> {
        let language = match language {
            "c99" => kernel::KernelLanguage::C99,
            "rust" => kernel::KernelLanguage::Rust,
            _ => return Err(PyValueError::new_err("language must be c99 or rust")),
        };
        let storage = match storage {
            "csr" => kernel::SparseStorage::Csr,
            "coo" => kernel::SparseStorage::Coo,
            _ => return Err(PyValueError::new_err("storage must be csr or coo")),
        };
        py.detach(|| {
            kernel::generate_sparse_kernel(
                &self.0,
                &variables(coordinates),
                name,
                language,
                storage,
            )
            .map(|result| result.source().to_owned())
            .map_err(symrs_error)
        })
    }
}

const DISPLAY_ROW_LIMIT: usize = 32;

fn render_sparsity_svg(title: &str, pattern: &coloring::SparsityPattern) -> String {
    svg::sparsity_pattern_svg(
        title,
        pattern.rows(),
        pattern.cols(),
        sparse_entries(pattern),
    )
}

fn sparsity_card(title: &str, pattern: &coloring::SparsityPattern) -> String {
    html::card(
        title,
        "Compressed sparse row storage",
        &[
            ("Shape", format!("{} × {}", pattern.rows(), pattern.cols())),
            ("Stored entries", pattern.column_indices().len().to_string()),
        ],
    )
}

fn sparse_entries(
    pattern: &coloring::SparsityPattern,
) -> impl Iterator<Item = (usize, usize)> + '_ {
    let columns = pattern.column_indices();
    pattern
        .row_offsets()
        .windows(2)
        .enumerate()
        .flat_map(move |(row, bounds)| {
            columns[bounds[0]..bounds[1]]
                .iter()
                .map(move |&col| (row, col))
        })
}

fn preview_title(name: &str, count: usize) -> String {
    if count > DISPLAY_ROW_LIMIT {
        format!("{name} (first {DISPLAY_ROW_LIMIT} of {count})")
    } else {
        format!("{name} ({count})")
    }
}

#[pyfunction]
fn jacobian_pattern(
    py: Python<'_>,
    equations: Vec<Scalar>,
    coordinates: Vec<Variable>,
) -> PyResult<SparsityPattern> {
    py.detach(|| {
        ad::jacobian_pattern(&scalars(equations), &variables(coordinates))
            .map(SparsityPattern)
            .map_err(symrs_error)
    })
}

#[pyfunction]
fn sparse_jacobian(
    py: Python<'_>,
    equations: Vec<Scalar>,
    coordinates: Vec<Variable>,
) -> PyResult<SparseMatrix> {
    py.detach(|| {
        ad::sparse_jacobian(&scalars(equations), &variables(coordinates))
            .map(SparseMatrix)
            .map_err(symrs_error)
    })
}

#[pyfunction]
fn sparse_hessian(
    py: Python<'_>,
    objective: Scalar,
    coordinates: Vec<Variable>,
) -> PyResult<SparseMatrix> {
    py.detach(|| {
        ad::sparse_hessian(&objective.0, &variables(coordinates))
            .map(SparseMatrix)
            .map_err(symrs_error)
    })
}

#[pyfunction]
fn color_columns(py: Python<'_>, pattern: &SparsityPattern) -> PyResult<Vec<usize>> {
    pattern.color_columns(py)
}

#[pyfunction]
fn star_color_hessian(py: Python<'_>, pattern: &SparsityPattern) -> PyResult<Vec<usize>> {
    pattern.star_color(py)
}

/// A nonlinear minimization problem with equality residuals h=0 and inequalities g≤0.
#[pyclass(frozen, module = "symrs.mechanics")]
pub(crate) struct NlpProblem(kkt::NlpProblem);

impl From<kkt::NlpProblem> for NlpProblem {
    fn from(inner: kkt::NlpProblem) -> Self {
        Self(inner)
    }
}

#[pymethods]
impl NlpProblem {
    #[new]
    #[pyo3(signature = (coordinates, objective, equalities=Vec::new(), inequalities=Vec::new()))]
    fn new(
        py: Python<'_>,
        coordinates: Vec<Variable>,
        objective: Scalar,
        equalities: Vec<Scalar>,
        inequalities: Vec<Scalar>,
    ) -> PyResult<Self> {
        py.detach(|| {
            kkt::NlpProblem::new(
                variables(coordinates),
                objective.0,
                scalars(equalities),
                scalars(inequalities),
            )
            .map(Self)
            .map_err(symrs_error)
        })
    }

    /// Compile objective, constraint, and sparse derivative callbacks.
    #[pyo3(signature = (*, parameters=None))]
    fn compile_numeric(
        &self,
        py: Python<'_>,
        parameters: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<NlpEvaluator> {
        let parameters = parameter_values(parameters)?;
        py.detach(|| self.0.compile_numeric(&parameters))
            .map(NlpEvaluator)
            .map_err(symrs_error)
    }

    #[pyo3(signature = (equality_multipliers=Vec::new(), inequality_multipliers=Vec::new()))]
    fn kkt_system(
        &self,
        py: Python<'_>,
        equality_multipliers: Vec<Variable>,
        inequality_multipliers: Vec<Variable>,
    ) -> PyResult<KktSystem> {
        py.detach(|| {
            self.0
                .kkt(
                    &variables(equality_multipliers),
                    &variables(inequality_multipliers),
                )
                .map(KktSystem)
                .map_err(symrs_error)
        })
    }
}

/// Numeric sparse matrix values compiled in fixed CSR order.
#[pyclass(frozen, module = "symrs.sparse_ad")]
struct SparseMatrixEvaluator(nlp::SparseMatrixEvaluator);

#[pymethods]
impl SparseMatrixEvaluator {
    /// Return the entries in CSR order, including structural zeros.
    fn values(&self, py: Python<'_>, x: Vec<f64>) -> PyResult<Vec<f64>> {
        py.detach(|| self.0.values(&x)).map_err(symrs_error)
    }

    /// Return (values, rows, columns, shape) in fixed row-major order.
    fn evaluate_coo(&self, py: Python<'_>, x: Vec<f64>) -> PyResult<CooMatrix> {
        py.detach(|| self.0.evaluate_coo(&x)).map_err(symrs_error)
    }

    /// Return (data, indices, indptr, shape) for a SciPy CSR matrix.
    fn evaluate_csr(&self, py: Python<'_>, x: Vec<f64>) -> PyResult<CsrMatrix> {
        py.detach(|| self.0.evaluate_csr(&x)).map_err(symrs_error)
    }
}

/// Numerical callbacks with one fixed Jacobian and Hessian structure.
#[pyclass(frozen, module = "symrs.sparse_ad")]
struct NlpEvaluator(nlp::NlpEvaluator);

#[pymethods]
impl NlpEvaluator {
    /// Return (constraint count, decision variable count).
    #[getter]
    fn shape(&self) -> (usize, usize) {
        self.0.shape()
    }

    fn objective(&self, py: Python<'_>, x: Vec<f64>) -> PyResult<f64> {
        py.detach(|| self.0.objective(&x)).map_err(symrs_error)
    }

    fn gradient(&self, py: Python<'_>, x: Vec<f64>) -> PyResult<Vec<f64>> {
        py.detach(|| self.0.gradient(&x)).map_err(symrs_error)
    }

    /// Return original residuals in equality-then-inequality order.
    fn constraints(&self, py: Python<'_>, x: Vec<f64>) -> PyResult<Vec<f64>> {
        py.detach(|| self.0.constraints(&x)).map_err(symrs_error)
    }

    fn jacobian_values(&self, py: Python<'_>, x: Vec<f64>) -> PyResult<Vec<f64>> {
        py.detach(|| self.0.jacobian_values(&x))
            .map_err(symrs_error)
    }

    /// Return row and column indices for jacobian_values.
    fn jacobian_structure(&self, py: Python<'_>) -> (Vec<usize>, Vec<usize>) {
        py.detach(|| self.0.jacobian_structure())
    }

    /// Return (values, rows, columns, shape) in fixed row-major order.
    fn jacobian_coo(&self, py: Python<'_>, x: Vec<f64>) -> PyResult<CooMatrix> {
        py.detach(|| self.0.jacobian_coo(&x)).map_err(symrs_error)
    }

    /// Return (data, indices, indptr, shape) for a SciPy CSR matrix.
    fn jacobian_csr(&self, py: Python<'_>, x: Vec<f64>) -> PyResult<CsrMatrix> {
        py.detach(|| self.0.jacobian_csr(&x)).map_err(symrs_error)
    }

    /// Evaluate lower-triangular entries of the weighted Lagrangian Hessian.
    fn hessian_values(
        &self,
        py: Python<'_>,
        x: Vec<f64>,
        lagrange: Vec<f64>,
        obj_factor: f64,
    ) -> PyResult<Vec<f64>> {
        py.detach(|| self.0.hessian_values(&x, &lagrange, obj_factor))
            .map_err(symrs_error)
    }

    /// Return lower-triangular row and column indices for hessian_values.
    fn hessian_structure(&self, py: Python<'_>) -> (Vec<usize>, Vec<usize>) {
        py.detach(|| self.0.hessian_structure())
    }

    /// Return the lower triangle of the weighted Lagrangian Hessian in COO format.
    fn hessian_coo(
        &self,
        py: Python<'_>,
        x: Vec<f64>,
        lagrange: Vec<f64>,
        obj_factor: f64,
    ) -> PyResult<CooMatrix> {
        py.detach(|| self.0.hessian_coo(&x, &lagrange, obj_factor))
            .map_err(symrs_error)
    }
}

#[pyclass(frozen, module = "symrs.mechanics")]
struct KktSystem(kkt::KktSystem);

#[pymethods]
impl KktSystem {
    #[getter]
    fn variables(&self) -> Vec<String> {
        self.0
            .variables()
            .iter()
            .map(|symbol| symbol.name().to_owned())
            .collect()
    }

    #[getter]
    fn lagrangian(&self) -> PyExpr {
        PyExpr::from_expr(self.0.lagrangian().clone())
    }

    #[getter]
    fn residuals(&self) -> Vec<PyExpr> {
        expressions(self.0.residual().iter().cloned())
    }

    #[getter]
    fn inequalities(&self) -> Vec<PyExpr> {
        expressions(self.0.inequalities().iter().cloned())
    }

    #[getter]
    fn inequality_multipliers(&self) -> Vec<String> {
        self.0
            .inequality_multipliers()
            .iter()
            .map(|symbol| symbol.name().to_owned())
            .collect()
    }

    fn jacobian(&self, py: Python<'_>) -> PyResult<SparseMatrix> {
        py.detach(|| self.0.jacobian().map(SparseMatrix).map_err(symrs_error))
    }

    /// Differentiate the equality and inequality constraints with respect to the primal variables.
    fn constraint_jacobian(&self, py: Python<'_>) -> PyResult<SparseMatrix> {
        py.detach(|| self.0.constraint_jacobian())
            .map(SparseMatrix)
            .map_err(symrs_error)
    }

    fn lagrangian_hessian(&self, py: Python<'_>) -> PyResult<SparseMatrix> {
        py.detach(|| {
            self.0
                .lagrangian_hessian()
                .map(SparseMatrix)
                .map_err(symrs_error)
        })
    }
}

/// Generates standalone C99 or Rust source, with CSR or COO coordinate metadata.
#[pyfunction]
#[pyo3(signature = (matrix, coordinates, name, *, language="c99", storage="csr"))]
fn generate_sparse_kernel(
    py: Python<'_>,
    matrix: &SparseMatrix,
    coordinates: Vec<Variable>,
    name: &str,
    language: &str,
    storage: &str,
) -> PyResult<String> {
    matrix.kernel_source(py, coordinates, name, language, storage)
}

/// Stopping criteria for local first-order nonlinear optimization.
#[pyclass(frozen, module = "symrs.sparse_ad")]
struct NlpOptions(nlp::NlpOptions);

#[pymethods]
impl NlpOptions {
    #[new]
    #[pyo3(signature = (*, tolerance=1e-8, max_iterations=200))]
    fn new(tolerance: f64, max_iterations: usize) -> Self {
        Self(nlp::NlpOptions {
            tolerance,
            max_iterations,
        })
    }

    #[getter]
    fn tolerance(&self) -> f64 {
        self.0.tolerance
    }

    #[getter]
    fn max_iterations(&self) -> usize {
        self.0.max_iterations
    }
}

/// Final primal and dual iterate of the local nonlinear solver.
#[pyclass(frozen, module = "symrs.sparse_ad")]
struct NlpSolution(nlp::NlpSolution);

#[pymethods]
impl NlpSolution {
    #[getter]
    fn primal(&self) -> Vec<f64> {
        self.0.primal.clone()
    }

    #[getter]
    fn equality_multipliers(&self) -> Vec<f64> {
        self.0.equality_multipliers.clone()
    }

    #[getter]
    fn inequality_multipliers(&self) -> Vec<f64> {
        self.0.inequality_multipliers.clone()
    }

    #[getter]
    fn slacks(&self) -> Vec<f64> {
        self.0.slacks.clone()
    }

    #[getter]
    fn objective(&self) -> f64 {
        self.0.objective
    }

    #[getter]
    fn status(&self) -> &'static str {
        match self.0.status {
            nlp::NlpStatus::Converged => "converged",
            nlp::NlpStatus::IterationLimit => "iteration_limit",
            nlp::NlpStatus::LinearSolveFailed => "linear_solve_failed",
            nlp::NlpStatus::LineSearchFailed => "line_search_failed",
        }
    }

    #[getter]
    fn iterations(&self) -> usize {
        self.0.iterations
    }

    #[getter]
    fn residuals(&self) -> KktResiduals {
        KktResiduals(self.0.residuals)
    }

    fn _repr_html_(&self, py: Python<'_>) -> String {
        py.detach(|| {
            let residuals = self.0.residuals;
            let mut out = html::card(
                "NlpSolution",
                "Final iterate and KKT residual norms",
                &[
                    ("Status", self.status().to_owned()),
                    ("Objective", self.0.objective.to_string()),
                    ("Iterations", self.0.iterations.to_string()),
                    ("Stationarity", format!("{:e}", residuals.stationarity)),
                    ("Equality", format!("{:e}", residuals.equality)),
                    ("Inequality", format!("{:e}", residuals.inequality)),
                    (
                        "Complementarity",
                        format!("{:e}", residuals.complementarity),
                    ),
                ],
            );
            for (name, values) in [
                ("Primal iterate", &self.0.primal),
                ("Equality multipliers", &self.0.equality_multipliers),
                ("Inequality multipliers", &self.0.inequality_multipliers),
                ("Slacks", &self.0.slacks),
            ] {
                if !values.is_empty() {
                    let rows: Vec<_> = values
                        .iter()
                        .take(DISPLAY_ROW_LIMIT)
                        .enumerate()
                        .map(|(index, value)| vec![index.to_string(), value.to_string()])
                        .collect();
                    let title = preview_title(name, values.len());
                    out.push_str(&html::details(
                        &title,
                        &html::table(&["Index", "Value"], &rows),
                    ));
                }
            }
            out
        })
    }
}

/// Infinity norms of the unperturbed KKT residuals at the final iterate.
#[pyclass(frozen, module = "symrs.sparse_ad")]
struct KktResiduals(nlp::KktResiduals);

#[pymethods]
impl KktResiduals {
    #[getter]
    fn stationarity(&self) -> f64 {
        self.0.stationarity
    }

    #[getter]
    fn equality(&self) -> f64 {
        self.0.equality
    }

    #[getter]
    fn inequality(&self) -> f64 {
        self.0.inequality
    }

    #[getter]
    fn complementarity(&self) -> f64 {
        self.0.complementarity
    }
}

/// Solve a local nonlinear minimization problem (h = 0, g ≤ 0).
/// Parameters assign all non-decision symbols. Inspect status and residuals
/// to distinguish a converged first-order point from an unfinished iterate.
#[pyfunction]
#[pyo3(signature = (problem, initial, *, parameters=None, options=None))]
fn solve_nlp(
    py: Python<'_>,
    problem: &NlpProblem,
    initial: Vec<f64>,
    parameters: Option<&Bound<'_, PyDict>>,
    options: Option<&NlpOptions>,
) -> PyResult<NlpSolution> {
    let parameters = parameter_values(parameters)?;
    let options = options.map_or_else(nlp::NlpOptions::default, |options| options.0);
    py.detach(|| nlp::solve(&problem.0, &initial, &parameters, &options))
        .map(NlpSolution)
        .map_err(symrs_error)
}

pub(crate) fn parameter_values(
    parameters: Option<&Bound<'_, PyDict>>,
) -> PyResult<BTreeMap<Symbol, f64>> {
    let mut bindings = BTreeMap::new();
    if let Some(parameters) = parameters {
        for (name, value) in parameters.iter() {
            let symbol = PyExpr::coerce_symbol(&name)?;
            if bindings.insert(symbol.clone(), value.extract()?).is_some() {
                return Err(PyValueError::new_err(format!(
                    "duplicate parameter {}",
                    symbol.name()
                )));
            }
        }
    }
    Ok(bindings)
}

type MpsVariableRecord = (String, f64, Option<f64>, Option<f64>);
type MpsConstraintRecord = (String, String, f64, Vec<(usize, f64)>);

/// A continuous minimization LP, with zero-based sparse column indices.
///
/// Variables are (name, objective coefficient, lower, upper); None represents
/// an unbounded endpoint. Constraints are (name, sense, rhs, coefficients),
/// where sense is L, E, or G and coefficients are (column index, value) pairs.
/// The offset adds a constant to the minimization objective.
#[pyclass(frozen, module = "symrs.sparse_ad")]
struct MpsLinearProgram(symrs_sparse_ad::MpsLinearProgram);

#[pymethods]
impl MpsLinearProgram {
    #[new]
    #[pyo3(signature = (name, variables, constraints, objective_name="OBJ", objective_offset=0.0))]
    fn new(
        py: Python<'_>,
        name: String,
        variables: Vec<MpsVariableRecord>,
        constraints: Vec<MpsConstraintRecord>,
        objective_name: &str,
        objective_offset: f64,
    ) -> PyResult<Self> {
        py.detach(|| {
            let variables = variables
                .into_iter()
                .map(|(name, objective, lower, upper)| MpsVariable {
                    name,
                    objective,
                    lower,
                    upper,
                })
                .collect();
            let constraints = constraints
                .into_iter()
                .map(|(name, sense, rhs, coefficients)| {
                    let sense = match sense.as_str() {
                        "L" => MpsRowSense::LessEqual,
                        "E" => MpsRowSense::Equal,
                        "G" => MpsRowSense::GreaterEqual,
                        _ => {
                            return Err(PyValueError::new_err(format!(
                                "expected row sense L, E, or G, got {sense:?}"
                            )));
                        }
                    };
                    Ok(MpsConstraint {
                        name,
                        sense,
                        rhs,
                        coefficients,
                    })
                })
                .collect::<PyResult<_>>()?;
            symrs_sparse_ad::MpsLinearProgram::new(
                name,
                variables,
                constraints,
                objective_name.to_owned(),
                objective_offset,
            )
            .map(Self)
            .map_err(symrs_error)
        })
    }

    #[getter]
    fn name(&self) -> &str {
        self.0.name()
    }

    #[getter]
    fn objective_name(&self) -> &str {
        self.0.objective_name()
    }

    #[getter]
    fn objective_offset(&self) -> f64 {
        self.0.objective_offset()
    }

    #[getter]
    fn variables(&self) -> Vec<MpsVariableRecord> {
        self.0
            .variables()
            .iter()
            .map(|variable| {
                (
                    variable.name.clone(),
                    variable.objective,
                    variable.lower,
                    variable.upper,
                )
            })
            .collect()
    }

    #[getter]
    fn constraints(&self) -> Vec<MpsConstraintRecord> {
        self.0
            .constraints()
            .iter()
            .map(|constraint| {
                let sense = match constraint.sense {
                    MpsRowSense::LessEqual => "L",
                    MpsRowSense::Equal => "E",
                    MpsRowSense::GreaterEqual => "G",
                };
                (
                    constraint.name.clone(),
                    sense.to_owned(),
                    constraint.rhs,
                    constraint.coefficients.clone(),
                )
            })
            .collect()
    }
}

/// Write a continuous linear minimization problem in free MPS format.
#[pyfunction]
fn export_mps(py: Python<'_>, problem: &MpsLinearProgram) -> String {
    py.detach(|| symrs_sparse_ad::export_mps(&problem.0))
}

/// Read a continuous linear minimization problem in fixed or free MPS format.
#[pyfunction]
fn parse_mps(py: Python<'_>, text: &str) -> PyResult<MpsLinearProgram> {
    py.detach(|| symrs_sparse_ad::parse_mps(text))
        .map(MpsLinearProgram)
        .map_err(symrs_error)
}

/// Fixed-step symplectic integration of H(q, p) = T(p) + V(q).
#[pyclass(frozen, module = "symrs.sparse_ad")]
struct SeparableHamiltonian(integrator::SeparableHamiltonian);

#[pymethods]
impl SeparableHamiltonian {
    #[staticmethod]
    fn compile(
        py: Python<'_>,
        positions: Vec<Variable>,
        momenta: Vec<Variable>,
        kinetic: Scalar,
        potential: Scalar,
    ) -> PyResult<Self> {
        py.detach(|| {
            integrator::SeparableHamiltonian::compile(
                &variables(positions),
                &variables(momenta),
                &kinetic.0,
                &potential.0,
            )
        })
        .map(Self)
        .map_err(symrs_error)
    }

    /// Number of canonical pairs.
    #[getter]
    fn dimension(&self) -> usize {
        self.0.dimension()
    }

    fn energy(&self, py: Python<'_>, q: Vec<f64>, p: Vec<f64>) -> PyResult<f64> {
        py.detach(|| self.0.energy(&q, &p)).map_err(symrs_error)
    }

    /// Advance one timestep and return (positions, momenta).
    #[pyo3(signature = (q, p, step, *, method="stormer_verlet"))]
    fn step(
        &self,
        py: Python<'_>,
        q: Vec<f64>,
        p: Vec<f64>,
        step: f64,
        method: &str,
    ) -> PyResult<(Vec<f64>, Vec<f64>)> {
        let method = symplectic_method(method)?;
        py.detach(|| self.0.step(method, &q, &p, step))
            .map_err(symrs_error)
    }

    /// Advance a positive number of fixed timesteps and return the final state.
    #[pyo3(signature = (q, p, step, steps, *, method="stormer_verlet"))]
    fn integrate(
        &self,
        py: Python<'_>,
        q: Vec<f64>,
        p: Vec<f64>,
        step: f64,
        steps: usize,
        method: &str,
    ) -> PyResult<(Vec<f64>, Vec<f64>)> {
        let method = symplectic_method(method)?;
        if steps == 0 {
            return Err(PyValueError::new_err("steps must be positive"));
        }
        py.detach(|| (0..steps).try_fold((q, p), |(q, p), _| self.0.step(method, &q, &p, step)))
            .map_err(symrs_error)
    }
}

fn symplectic_method(method: &str) -> PyResult<integrator::SymplecticMethod> {
    use integrator::SymplecticMethod::{StormerVerlet, Yoshida4};
    match method {
        "stormer_verlet" => Ok(StormerVerlet),
        "yoshida4" => Ok(Yoshida4),
        _ => Err(PyValueError::new_err(
            "method must be 'stormer_verlet' or 'yoshida4'",
        )),
    }
}

/// Implicit, fourth-order Gauss–Legendre integration of y′ = f(t, y).
#[pyclass(frozen, module = "symrs.sparse_ad")]
struct GaussLegendre4(integrator::GaussLegendre4);

#[pymethods]
impl GaussLegendre4 {
    /// Compile the right-hand side and its Jacobian; omit time_variable for autonomous models.
    #[staticmethod]
    #[pyo3(signature = (state_variables, rhs, *, time_variable=None))]
    fn compile(
        py: Python<'_>,
        state_variables: Vec<Variable>,
        rhs: Vec<Scalar>,
        time_variable: Option<Variable>,
    ) -> PyResult<Self> {
        py.detach(|| {
            integrator::GaussLegendre4::compile(
                &variables(state_variables),
                time_variable.as_ref().map(|variable| &variable.0),
                &scalars(rhs),
            )
        })
        .map(Self)
        .map_err(symrs_error)
    }

    #[getter]
    fn dimension(&self) -> usize {
        self.0.dimension()
    }

    /// Evaluate the right-hand side at a given time and state.
    fn evaluate(&self, py: Python<'_>, time: f64, state: Vec<f64>) -> PyResult<Vec<f64>> {
        py.detach(|| self.0.evaluate(time, &state))
            .map_err(symrs_error)
    }

    /// Advance one timestep; the tolerances control the Newton stage residual.
    #[pyo3(signature = (time, state, step, *, absolute_tolerance=1e-12, relative_tolerance=1e-12, max_iterations=16))]
    #[allow(clippy::too_many_arguments)]
    fn step(
        &self,
        py: Python<'_>,
        time: f64,
        state: Vec<f64>,
        step: f64,
        absolute_tolerance: f64,
        relative_tolerance: f64,
        max_iterations: usize,
    ) -> PyResult<Vec<f64>> {
        let options =
            integrator::NewtonOptions::new(absolute_tolerance, relative_tolerance, max_iterations)
                .map_err(symrs_error)?;
        py.detach(|| self.0.step(time, &state, step, options))
            .map_err(symrs_error)
    }
}
