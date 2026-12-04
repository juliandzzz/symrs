//! Exact compact-group Haar moments and strong-coupling Wilson expansions.

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::Zero;
use pyo3::prelude::*;
use symrs::Expr;
use symrs_qft::lattice::{
    self as haar, BalancedLink, CreutzSeries, DimensionRational, MatrixEntry, WilsonLattice,
    WilsonSeries,
};

use super::fractions;
use crate::coerce::fraction;
use crate::core::latex::{inline_math, latex, rational_latex};
use crate::display::html::card;
use crate::support::symrs_error;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyDimensionRational>()?;
    module.add_class::<PyWilsonLattice>()?;
    module.add_class::<PyWilsonSeries>()?;
    module.add_class::<PyCreutzSeries>()?;
    module.add("MAX_WEINGARTEN_ORDER", haar::MAX_WEINGARTEN_ORDER)?;
    module.add_function(wrap_pyfunction!(unitary_weingarten, module)?)?;
    module.add_function(wrap_pyfunction!(unitary_weingarten_at, module)?)?;
    module.add_function(wrap_pyfunction!(unitary_haar_moment, module)?)?;
    module.add_function(wrap_pyfunction!(unitary_haar_moment_symbolic, module)?)?;
    module.add_function(wrap_pyfunction!(independent_link_moment, module)?)?;
    module.add_function(wrap_pyfunction!(orthogonal_weingarten, module)?)?;
    module.add_function(wrap_pyfunction!(orthogonal_weingarten_at, module)?)?;
    module.add_function(wrap_pyfunction!(orthogonal_zonal_spherical, module)?)?;
    module.add_function(wrap_pyfunction!(orthogonal_haar_moment, module)?)?;
    Ok(())
}

/// Generic-dimension rational function in lowest terms with monic denominator.
#[pyclass(frozen, eq, name = "DimensionRational", module = "symrs.qft.lattice")]
#[derive(PartialEq)]
struct PyDimensionRational(DimensionRational);

#[pymethods]
impl PyDimensionRational {
    /// Numerator coefficients in ascending degree.
    #[getter]
    fn numerator(&self, py: Python<'_>) -> PyResult<Vec<Py<PyAny>>> {
        fractions(py, self.0.numerator())
    }

    /// Denominator coefficients in ascending degree.
    #[getter]
    fn denominator(&self, py: Python<'_>) -> PyResult<Vec<Py<PyAny>>> {
        fractions(py, self.0.denominator())
    }

    /// Substitute the dimension, returning None at a pole (no fixed-rank continuation).
    fn evaluate(&self, py: Python<'_>, dimension: BigInt) -> PyResult<Option<Py<PyAny>>> {
        let value = py.detach(|| self.0.evaluate(dimension));
        value.as_ref().map(|value| fraction(py, value)).transpose()
    }

    fn __repr__(&self) -> String {
        format!(
            "DimensionRational(numerator_degree={}, denominator_degree={})",
            self.0.numerator().len() - 1,
            self.0.denominator().len() - 1
        )
    }

    fn _repr_latex_(&self) -> String {
        inline_math(&format!(
            r#"\frac{{{}}}{{{}}}"#,
            polynomial_latex("N", self.0.numerator()),
            polynomial_latex("N", self.0.denominator())
        ))
    }
}

/// Infinite hypercubic SU(N) lattice with weight exp[(β/N) Re Tr Uₚ].
#[pyclass(frozen, eq, name = "WilsonLattice", module = "symrs.qft.lattice")]
#[derive(PartialEq)]
struct PyWilsonLattice(WilsonLattice);

#[pymethods]
impl PyWilsonLattice {
    #[new]
    fn new(colors: usize, dimension: usize) -> PyResult<Self> {
        WilsonLattice::new(colors, dimension)
            .map(Self)
            .map_err(symrs_error)
    }

    #[getter]
    fn max_relative_order(&self) -> usize {
        self.0.max_relative_order()
    }

    /// Planar rectangular Wilson loop. A zero side gives the constant one.
    fn rectangle(
        &self,
        py: Python<'_>,
        width: usize,
        height: usize,
        relative_order: usize,
    ) -> PyResult<PyWilsonSeries> {
        py.detach(|| self.0.rectangle(width, height, relative_order))
            .map(PyWilsonSeries)
            .map_err(symrs_error)
    }

    fn string_tension(&self, py: Python<'_>, relative_order: usize) -> PyResult<PyCreutzSeries> {
        py.detach(|| self.0.string_tension(relative_order))
            .map(PyCreutzSeries)
            .map_err(symrs_error)
    }

    fn creutz_ratio(
        &self,
        py: Python<'_>,
        width: usize,
        height: usize,
        relative_order: usize,
    ) -> PyResult<PyCreutzSeries> {
        py.detach(|| self.0.creutz_ratio(width, height, relative_order))
            .map(PyCreutzSeries)
            .map_err(symrs_error)
    }

    fn __repr__(&self) -> String {
        format!(
            "WilsonLattice(max_relative_order={})",
            self.max_relative_order()
        )
    }

    fn _repr_html_(&self) -> String {
        card(
            "Wilson lattice",
            "Infinite hypercubic SU(N) lattice with the Wilson plaquette action",
            &[(
                "Maximum relative order",
                self.0.max_relative_order().to_string(),
            )],
        )
    }
}

/// A truncated Wilson expectation β^valuation ∑ cᵢ β^i.
#[pyclass(frozen, eq, name = "WilsonSeries", module = "symrs.qft.lattice")]
#[derive(PartialEq)]
struct PyWilsonSeries(WilsonSeries);

#[pymethods]
impl PyWilsonSeries {
    #[getter]
    fn valuation(&self) -> usize {
        self.0.valuation()
    }

    #[getter]
    fn coefficients(&self, py: Python<'_>) -> PyResult<Vec<Py<PyAny>>> {
        fractions(py, self.0.coefficients())
    }

    fn __repr__(&self) -> String {
        format!(
            "WilsonSeries(valuation={}, relative_order={})",
            self.valuation(),
            self.0.coefficients().len() - 1
        )
    }

    fn _repr_latex_(&self) -> String {
        let valuation = self.0.valuation();
        let coefficients = self.0.coefficients();
        let series = polynomial_latex("beta", coefficients);
        let next = coefficients.len();
        let body = format!(r#"{series}+\mathcal{{O}}(\beta^{{{next}}})"#);
        let body = if valuation == 0 {
            body
        } else {
            format!(r#"\beta^{{{valuation}}}\left({body}\right)"#)
        };
        inline_math(&body)
    }
}

/// A truncated series −log(β × leading_scale) + ∑ cᵢ β^i.
#[pyclass(frozen, eq, name = "CreutzSeries", module = "symrs.qft.lattice")]
#[derive(PartialEq)]
struct PyCreutzSeries(CreutzSeries);

#[pymethods]
impl PyCreutzSeries {
    #[getter]
    fn leading_scale(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        fraction(py, self.0.leading_scale())
    }

    #[getter]
    fn analytic_coefficients(&self, py: Python<'_>) -> PyResult<Vec<Py<PyAny>>> {
        fractions(py, self.0.analytic_coefficients())
    }

    fn __repr__(&self) -> String {
        format!(
            "CreutzSeries(leading_scale={}, relative_order={})",
            self.0.leading_scale(),
            self.0.analytic_coefficients().len() - 1
        )
    }

    fn _repr_latex_(&self) -> String {
        let analytic = self.0.analytic_coefficients();
        inline_math(&format!(
            r#"-\log\!\left(\beta\cdot{}\right)+\left({}\right)+\mathcal{{O}}(\beta^{{{}}})"#,
            rational_latex(self.0.leading_scale()),
            polynomial_latex("beta", analytic),
            analytic.len()
        ))
    }
}

/// U(N) Weingarten function for the given cycle type at generic dimension.
#[pyfunction]
fn unitary_weingarten(py: Python<'_>, cycle_lengths: Vec<usize>) -> PyResult<PyDimensionRational> {
    py.detach(|| haar::unitary_weingarten(&cycle_lengths))
        .map(PyDimensionRational)
        .map_err(symrs_error)
}

/// U(N) Weingarten function with the Moore–Penrose convention at low rank.
#[pyfunction]
fn unitary_weingarten_at(
    py: Python<'_>,
    cycle_lengths: Vec<usize>,
    dimension: usize,
) -> PyResult<Py<PyAny>> {
    let value = py
        .detach(|| haar::unitary_weingarten_at(&cycle_lengths, dimension))
        .map_err(symrs_error)?;
    fraction(py, &value)
}

/// Balanced U(N) or SU(N) Haar moment with zero-based (row, column) indices.
#[pyfunction]
fn unitary_haar_moment(
    py: Python<'_>,
    dimension: usize,
    entries: Vec<MatrixEntry>,
    conjugates: Vec<MatrixEntry>,
) -> PyResult<Py<PyAny>> {
    let link = BalancedLink::new(&entries, &conjugates).map_err(symrs_error)?;
    let value = py.detach(|| link.moment(dimension)).map_err(symrs_error)?;
    fraction(py, &value)
}

/// Balanced Haar moment as a rational function of the generic group dimension.
#[pyfunction]
fn unitary_haar_moment_symbolic(
    py: Python<'_>,
    entries: Vec<MatrixEntry>,
    conjugates: Vec<MatrixEntry>,
) -> PyResult<PyDimensionRational> {
    let link = BalancedLink::new(&entries, &conjugates).map_err(symrs_error)?;
    Ok(PyDimensionRational(py.detach(|| link.symbolic_moment())))
}

/// Integrate pairs (entries, conjugates) belonging to independent Haar links.
#[pyfunction]
fn independent_link_moment(
    py: Python<'_>,
    dimension: usize,
    links: Vec<LinkEntries>,
) -> PyResult<Py<PyAny>> {
    let balanced = links
        .iter()
        .map(|(entries, conjugates)| BalancedLink::new(entries, conjugates))
        .collect::<Result<Vec<_>, _>>()
        .map_err(symrs_error)?;
    let value = py
        .detach(|| haar::independent_link_moment(dimension, &balanced))
        .map_err(symrs_error)?;
    fraction(py, &value)
}

/// O(N) Weingarten function for the given coset type at generic dimension.
#[pyfunction]
fn orthogonal_weingarten(py: Python<'_>, coset_type: Vec<usize>) -> PyResult<PyDimensionRational> {
    py.detach(|| haar::orthogonal_weingarten(&coset_type))
        .map(PyDimensionRational)
        .map_err(symrs_error)
}

/// O(N) Weingarten function with the Moore–Penrose convention at low rank.
#[pyfunction]
fn orthogonal_weingarten_at(
    py: Python<'_>,
    coset_type: Vec<usize>,
    dimension: usize,
) -> PyResult<Py<PyAny>> {
    let value = py
        .detach(|| haar::orthogonal_weingarten_at(&coset_type, dimension))
        .map_err(symrs_error)?;
    fraction(py, &value)
}

#[pyfunction]
fn orthogonal_zonal_spherical(
    py: Python<'_>,
    partition: Vec<usize>,
    coset_type: Vec<usize>,
) -> PyResult<Py<PyAny>> {
    let value = py
        .detach(|| haar::orthogonal_zonal_spherical(&partition, &coset_type))
        .map_err(symrs_error)?;
    fraction(py, &value)
}

/// O(N) Haar moment with zero-based (row, column) indices.
#[pyfunction]
fn orthogonal_haar_moment(
    py: Python<'_>,
    dimension: usize,
    entries: Vec<MatrixEntry>,
) -> PyResult<Py<PyAny>> {
    let value = py
        .detach(|| haar::orthogonal_haar_moment(dimension, &entries))
        .map_err(symrs_error)?;
    fraction(py, &value)
}

type LinkEntries = (Vec<MatrixEntry>, Vec<MatrixEntry>);

fn polynomial_latex(variable: &str, coefficients: &[BigRational]) -> String {
    let variable = Expr::symbol(variable);
    let terms = coefficients
        .iter()
        .enumerate()
        .filter(|(_, c)| !c.is_zero())
        .map(|(degree, c)| {
            let coefficient = Expr::from_normalized_rational(c.clone());
            if degree == 0 {
                coefficient
            } else {
                let power = Expr::pow(variable.clone(), degree)
                    .expect("positive integer power of a symbol");
                Expr::mul([coefficient, power])
            }
        });
    latex(&Expr::add(terms))
}
