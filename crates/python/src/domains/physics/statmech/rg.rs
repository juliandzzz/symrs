//! Exact polynomial flows, fixed-point spectra, and perturbative critical data.

use std::collections::HashMap;

use pyo3::prelude::*;
use pyo3::types::PyDict;
use symrs::Symbol;
use symrs::math::{RealPolynomialSolutionSet, RealPolynomialSolverLimits};
use symrs_algebra::{ModuleIdealLimits, RationalFunction};
use symrs_statmech::rg::{flow, stability};

use super::{field_rows, from_field, landau, rg_profiles, to_field};
use crate::coerce::{Rows, Scalar, Variable, expressions, rational, scalars, variables};
use crate::core::PyExpr;
use crate::core::latex::{bmatrix, inline_math, latex, symbol_latex};
use crate::display::html::card;
use crate::math::real_geometry::PyRealFormula;
use crate::solvers::roots::RealRoot;
use crate::support::symrs_error;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<RgFlow>()?;
    module.add_class::<RealFixedPoints>()?;
    module.add_class::<FixedPointStability>()?;
    module.add_class::<PerturbativeFixedPoint>()?;
    module.add_class::<EpsilonExpansion>()?;
    module.add_class::<CriticalExponents>()?;
    module.add_class::<CubicBranch>()?;
    module.add_function(wrap_pyfunction!(on_beta, module)?)?;
    module.add_function(wrap_pyfunction!(cubic_beta, module)?)?;
    module.add_function(wrap_pyfunction!(wilson_fisher, module)?)?;
    module.add_function(wrap_pyfunction!(wilson_fisher_exponents, module)?)?;
    module.add_function(wrap_pyfunction!(wilson_fisher_omega, module)?)?;
    module.add_function(wrap_pyfunction!(cubic_fixed_point, module)?)?;
    module.add_function(wrap_pyfunction!(cubic_exponents, module)?)?;
    module.add_function(wrap_pyfunction!(cubic_stability_exponents, module)?)?;
    module.add_function(wrap_pyfunction!(cubic_crossover_threshold, module)?)?;
    rg_profiles::register(module)?;
    landau::register(module)
}

/// An autonomous polynomial beta vector with one component per coupling.
#[pyclass(frozen, module = "symrs.statmech.rg")]
struct RgFlow(flow::RgFlow);

#[pymethods]
impl RgFlow {
    #[new]
    fn new(py: Python<'_>, couplings: Vec<Variable>, beta: Vec<Scalar>) -> PyResult<Self> {
        py.detach(|| {
            flow::RgFlow::new(variables(couplings), &scalars(beta))
                .map(Self)
                .map_err(symrs_error)
        })
    }
    #[getter]
    fn couplings(&self) -> Vec<String> {
        self.0
            .couplings()
            .iter()
            .map(|symbol| symbol.name().to_owned())
            .collect()
    }
    #[getter]
    fn beta_functions(&self) -> Vec<PyExpr> {
        expressions(
            self.0
                .beta_functions()
                .iter()
                .map(symrs::Polynomial::to_expr),
        )
    }
    fn beta_at(&self, py: Python<'_>, coordinates: Vec<Scalar>) -> PyResult<Vec<PyExpr>> {
        py.detach(|| {
            let values = self
                .0
                .beta_at(&field_coordinates(coordinates)?)
                .map_err(symrs_error)?;
            values.iter().map(from_field).collect()
        })
    }
    fn stability_matrix(&self, py: Python<'_>) -> PyResult<Rows> {
        py.detach(|| field_rows(&self.0.stability_matrix().map_err(symrs_error)?))
    }
    fn stability_matrix_at(&self, py: Python<'_>, coordinates: Vec<Scalar>) -> PyResult<Rows> {
        py.detach(|| {
            field_rows(
                &self
                    .0
                    .stability_matrix_at(&field_coordinates(coordinates)?)
                    .map_err(symrs_error)?,
            )
        })
    }
    /// Analyze a rational-function fixed point or a closed real algebraic one
    /// whose specialized Jacobian has rational entries.
    fn analyze_stability(
        &self,
        py: Python<'_>,
        point: Vec<Scalar>,
    ) -> PyResult<FixedPointStability> {
        py.detach(|| {
            stability::FixedPointStability::analyze_expressions(&self.0, &scalars(point))
                .map(FixedPointStability)
                .map_err(symrs_error)
        })
    }
    /// Complete real solution set in the supported zero-dimensional triangular class.
    #[pyo3(signature = (parameters = None))]
    fn fixed_points(
        &self,
        py: Python<'_>,
        parameters: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<RealFixedPoints> {
        let assignments = parameter_assignments(parameters)?;
        py.detach(|| {
            self.0
                .fixed_points(&assignments, RealPolynomialSolverLimits::default())
                .map(RealFixedPoints)
                .map_err(symrs_error)
        })
    }
    /// Exact real fixed locus after rational parameter substitution, including fixed lines.
    /// Unconstrained coordinates remain free; no coordinates are projected out.
    #[pyo3(signature = (parameters = None))]
    fn fixed_locus(
        &self,
        py: Python<'_>,
        parameters: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<PyRealFormula> {
        let assignments = parameter_assignments(parameters)?;
        py.detach(|| {
            self.0
                .fixed_locus(&assignments, ModuleIdealLimits::default())
                .map(PyRealFormula::from)
                .map_err(symrs_error)
        })
    }
    fn perturbative_fixed_point(
        &self,
        py: Python<'_>,
        epsilon: Variable,
        leading: Vec<Scalar>,
    ) -> PyResult<PerturbativeFixedPoint> {
        py.detach(|| {
            self.0
                .perturbative_fixed_point(&epsilon.0, &field_coordinates(leading)?)
                .map(PerturbativeFixedPoint)
                .map_err(symrs_error)
        })
    }
    fn _repr_latex_(&self) -> String {
        let equations = self
            .0
            .couplings()
            .iter()
            .zip(self.0.beta_functions())
            .map(|(g, beta)| {
                format!(
                    r"\beta_{{{}}} &= {}",
                    symbol_latex(g.name()),
                    latex(&beta.to_expr())
                )
            })
            .collect::<Vec<_>>()
            .join(r"\\ ");
        inline_math(&format!(r"\begin{{aligned}}{equations}\end{{aligned}}"))
    }

    fn __repr__(&self) -> String {
        format!("RgFlow(couplings={:?})", self.couplings())
    }
}

fn parameter_assignments(
    parameters: Option<&Bound<'_, PyDict>>,
) -> PyResult<HashMap<Symbol, num_rational::BigRational>> {
    let mut assignments = HashMap::new();
    if let Some(parameters) = parameters {
        for (key, value) in parameters.iter() {
            let symbol = PyExpr::coerce_symbol(&key)?;
            if assignments.insert(symbol, rational(&value)?).is_some() {
                return Err(symrs_error("duplicate parameter assignment"));
            }
        }
    }
    Ok(assignments)
}

#[pyclass(frozen, module = "symrs.statmech.rg")]
struct RealFixedPoints(RealPolynomialSolutionSet);

#[pymethods]
impl RealFixedPoints {
    #[getter]
    fn couplings(&self) -> Vec<String> {
        self.0
            .variables()
            .iter()
            .map(|symbol| symbol.name().to_owned())
            .collect()
    }
    #[getter]
    fn solutions(&self) -> Vec<Vec<RealRoot>> {
        self.0
            .solutions()
            .iter()
            .map(|row| {
                row.iter()
                    .cloned()
                    .map(|value| RealRoot {
                        value,
                        multiplicity: None,
                    })
                    .collect()
            })
            .collect()
    }
    #[getter]
    fn is_unit_ideal(&self) -> bool {
        self.0.is_unit_ideal()
    }
    fn _repr_html_(&self) -> String {
        card(
            "Real RG fixed points",
            "Exact polynomial solution set",
            &[
                ("Couplings", self.couplings().join(", ")),
                ("Real solutions", self.0.solutions().len().to_string()),
                ("Unit ideal", self.0.is_unit_ideal().to_string()),
            ],
        )
    }

    fn __repr__(&self) -> String {
        format!("RealFixedPoints(count={})", self.0.solutions().len())
    }
}

#[pyclass(frozen, module = "symrs.statmech.rg")]
struct FixedPointStability(stability::FixedPointStability);

#[pymethods]
impl FixedPointStability {
    fn characteristic_polynomial(&self, py: Python<'_>, omega: Variable) -> PyResult<PyExpr> {
        py.detach(|| {
            from_field(
                &self
                    .0
                    .characteristic_polynomial(&omega.0)
                    .map_err(symrs_error)?,
            )
        })
    }
    /// Exact eigenvalue/multiplicity pairs where the solver supports the factors.
    fn eigenvalues(&self, py: Python<'_>, omega: Variable) -> PyResult<Vec<(PyExpr, usize)>> {
        py.detach(|| {
            self.0
                .eigenvalues(&omega.0)
                .map(|values| {
                    values
                        .into_iter()
                        .map(|(value, count)| (PyExpr::from_expr(value), count))
                        .collect()
                })
                .map_err(symrs_error)
        })
    }
    fn _repr_latex_(&self) -> PyResult<String> {
        let rows = self
            .0
            .linearization()
            .iter_rows()
            .map(|row| {
                row.iter()
                    .map(|entry| entry.to_expr().map(|expr| latex(&expr)))
                    .collect::<Result<Vec<_>, _>>()
            })
            .collect::<Result<Vec<_>, _>>()
            .map_err(symrs_error)?;
        Ok(inline_math(&format!(r"J_* = {}", bmatrix(rows))))
    }

    fn __repr__(&self) -> &'static str {
        "FixedPointStability()"
    }
}

#[pyclass(frozen, module = "symrs.statmech.rg")]
struct PerturbativeFixedPoint(flow::PerturbativeFixedPoint);

#[pymethods]
impl PerturbativeFixedPoint {
    #[getter]
    fn coordinates(&self) -> Vec<EpsilonExpansion> {
        self.0
            .coordinates()
            .iter()
            .cloned()
            .map(EpsilonExpansion)
            .collect()
    }
    #[getter]
    fn leading_determinant(&self) -> PyResult<PyExpr> {
        from_field(self.0.leading_determinant())
    }
    fn _repr_html_(&self) -> String {
        card(
            "Perturbative RG fixed point",
            "Formal ε expansion",
            &[
                ("Dimension", self.0.coordinates().len().to_string()),
                (
                    "Leading determinant",
                    self.0.leading_determinant().to_string(),
                ),
            ],
        )
    }

    fn __repr__(&self) -> String {
        format!(
            "PerturbativeFixedPoint(dimension={})",
            self.0.coordinates().len()
        )
    }
}

/// Asymptotic epsilon series through degree two.
#[pyclass(frozen, module = "symrs.statmech.rg")]
struct EpsilonExpansion(flow::EpsilonExpansion);

#[pymethods]
impl EpsilonExpansion {
    #[getter]
    fn coefficients(&self) -> PyResult<(PyExpr, PyExpr, PyExpr)> {
        let [a, b, c] = self.0.coefficients();
        Ok((from_field(a)?, from_field(b)?, from_field(c)?))
    }
    fn to_expr(&self, epsilon: Variable) -> PyResult<PyExpr> {
        self.0
            .to_expr(&epsilon.0)
            .map(PyExpr::from_expr)
            .map_err(symrs_error)
    }
    fn _repr_latex_(&self) -> PyResult<String> {
        let expr = self
            .0
            .to_expr(&symrs::Symbol::new("epsilon"))
            .map_err(symrs_error)?;
        Ok(inline_math(&format!(
            r"{}\pmod{{\epsilon^3}}",
            latex(&expr)
        )))
    }

    fn __repr__(&self) -> &'static str {
        "EpsilonExpansion(order=2)"
    }
}

#[pyclass(frozen, module = "symrs.statmech.rg")]
struct CriticalExponents(flow::CriticalExponents);

#[pymethods]
impl CriticalExponents {
    #[getter]
    fn nu_inverse(&self) -> EpsilonExpansion {
        EpsilonExpansion(self.0.nu_inverse.clone())
    }
    #[getter]
    fn nu(&self) -> EpsilonExpansion {
        EpsilonExpansion(self.0.nu.clone())
    }
    #[getter]
    fn eta(&self) -> EpsilonExpansion {
        EpsilonExpansion(self.0.eta.clone())
    }
    #[getter]
    fn alpha(&self) -> EpsilonExpansion {
        EpsilonExpansion(self.0.alpha.clone())
    }
    #[getter]
    fn beta(&self) -> EpsilonExpansion {
        EpsilonExpansion(self.0.beta.clone())
    }
    #[getter]
    fn gamma(&self) -> EpsilonExpansion {
        EpsilonExpansion(self.0.gamma.clone())
    }
    #[getter]
    fn delta(&self) -> EpsilonExpansion {
        EpsilonExpansion(self.0.delta.clone())
    }
    fn _repr_latex_(&self) -> PyResult<String> {
        let epsilon = symrs::Symbol::new("epsilon");
        let values = [
            (r"\nu", &self.0.nu),
            (r"\eta", &self.0.eta),
            (r"\alpha", &self.0.alpha),
            (r"\beta", &self.0.beta),
            (r"\gamma", &self.0.gamma),
            (r"\delta", &self.0.delta),
        ];
        let equations = values
            .into_iter()
            .map(|(name, expansion)| {
                let expr = expansion.to_expr(&epsilon).map_err(symrs_error)?;
                Ok(format!("{name} &= {}", latex(&expr)))
            })
            .collect::<PyResult<Vec<_>>>()?
            .join(r"\\ ");
        Ok(inline_math(&format!(
            r"\begin{{aligned}}{equations}\end{{aligned}}\quad (\bmod\ \epsilon^3)"
        )))
    }

    fn __repr__(&self) -> &'static str {
        "CriticalExponents(order=2)"
    }
}

#[pyclass(eq, eq_int, from_py_object, frozen, module = "symrs.statmech.rg")]
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum CubicBranch {
    Gaussian,
    DecoupledIsing,
    Isotropic,
    Mixed,
}

#[pyfunction]
fn on_beta() -> PyResult<RgFlow> {
    flow::on_beta().map(RgFlow).map_err(symrs_error)
}

#[pyfunction]
fn cubic_beta() -> PyResult<RgFlow> {
    flow::cubic_beta().map(RgFlow).map_err(symrs_error)
}

#[pyfunction]
fn wilson_fisher(py: Python<'_>) -> PyResult<PerturbativeFixedPoint> {
    py.detach(|| {
        flow::wilson_fisher()
            .map(PerturbativeFixedPoint)
            .map_err(symrs_error)
    })
}

#[pyfunction]
fn wilson_fisher_exponents(py: Python<'_>) -> PyResult<CriticalExponents> {
    py.detach(|| {
        flow::wilson_fisher_exponents()
            .map(CriticalExponents)
            .map_err(symrs_error)
    })
}

#[pyfunction]
fn wilson_fisher_omega(py: Python<'_>) -> PyResult<EpsilonExpansion> {
    py.detach(|| {
        flow::wilson_fisher_omega()
            .map(EpsilonExpansion)
            .map_err(symrs_error)
    })
}

#[pyfunction]
fn cubic_fixed_point(py: Python<'_>, branch: CubicBranch) -> PyResult<PerturbativeFixedPoint> {
    py.detach(|| {
        flow::cubic_fixed_point(native_branch(branch))
            .map(PerturbativeFixedPoint)
            .map_err(symrs_error)
    })
}

#[pyfunction]
fn cubic_exponents(py: Python<'_>, branch: CubicBranch) -> PyResult<CriticalExponents> {
    py.detach(|| {
        flow::cubic_exponents(native_branch(branch))
            .map(CriticalExponents)
            .map_err(symrs_error)
    })
}

#[pyfunction]
fn cubic_stability_exponents(
    py: Python<'_>,
    branch: CubicBranch,
) -> PyResult<(EpsilonExpansion, EpsilonExpansion)> {
    let [a, b] = py
        .detach(|| flow::cubic_stability_exponents(native_branch(branch)))
        .map_err(symrs_error)?;
    Ok((EpsilonExpansion(a), EpsilonExpansion(b)))
}

#[pyfunction]
fn cubic_crossover_threshold(py: Python<'_>) -> PyResult<PyExpr> {
    py.detach(|| {
        flow::cubic_crossover_threshold()
            .map(PyExpr::from_expr)
            .map_err(symrs_error)
    })
}

fn field_coordinates(values: Vec<Scalar>) -> PyResult<Vec<RationalFunction>> {
    values.iter().map(|value| to_field(&value.0)).collect()
}

fn native_branch(branch: CubicBranch) -> flow::CubicBranch {
    match branch {
        CubicBranch::Gaussian => flow::CubicBranch::Gaussian,
        CubicBranch::DecoupledIsing => flow::CubicBranch::DecoupledIsing,
        CubicBranch::Isotropic => flow::CubicBranch::Isotropic,
        CubicBranch::Mixed => flow::CubicBranch::Mixed,
    }
}
