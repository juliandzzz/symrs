//! Integral chain maps and exact derived functors over Z and Q[x].

use num_bigint::BigInt;
use pyo3::prelude::*;
use symrs_algebra::UniPolynomial;
use symrs_algebra::linear::normal_forms::DenseMatrix;
use symrs_topology::Result;
use symrs_topology::homological::chain::{ChainComplex, ChainMap};
use symrs_topology::homological::module::{Module, ext as derived_ext, tor as derived_tor};
use symrs_topology::homological::{IntegerRing, PolynomialRing};

use super::complex::chain_latex;
use super::{Matrix, Rational, matrix, matrix_data};
use crate::coerce::fraction;
use crate::display::html;
use crate::support::symrs_error;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyChainComplex>()?;
    module.add_class::<PyExtTorResult>()?;
    module.add_function(wrap_pyfunction!(ext, module)?)?;
    module.add_function(wrap_pyfunction!(tor, module)?)?;
    module.add_function(wrap_pyfunction!(ext_polynomial, module)?)?;
    module.add_function(wrap_pyfunction!(tor_polynomial, module)?)
}

/// Computes Ext^degree between two finitely presented abelian groups.
#[pyfunction]
fn ext(
    py: Python<'_>,
    degree: usize,
    left: Matrix<BigInt>,
    right: Matrix<BigInt>,
) -> PyResult<PyExtTorResult> {
    py.detach(|| -> Result<_> {
        let left = Module::from_presentation(IntegerRing, &matrix(left)?)?;
        let right = Module::from_presentation(IntegerRing, &matrix(right)?)?;
        Ok(PyExtTorResult::integer(derived_ext(degree, &left, &right)?))
    })
    .map_err(symrs_error)
}

/// Computes Tor_degree between two finitely presented abelian groups.
#[pyfunction]
fn tor(
    py: Python<'_>,
    degree: usize,
    left: Matrix<BigInt>,
    right: Matrix<BigInt>,
) -> PyResult<PyExtTorResult> {
    py.detach(|| -> Result<_> {
        let left = Module::from_presentation(IntegerRing, &matrix(left)?)?;
        let right = Module::from_presentation(IntegerRing, &matrix(right)?)?;
        Ok(PyExtTorResult::integer(derived_tor(degree, &left, &right)?))
    })
    .map_err(symrs_error)
}

/// Computes Ext^degree over Q[x] from polynomial presentation matrices.
#[pyfunction]
fn ext_polynomial(
    py: Python<'_>,
    degree: usize,
    left: Matrix<Vec<Rational>>,
    right: Matrix<Vec<Rational>>,
) -> PyResult<PyExtTorResult> {
    py.detach(|| -> Result<_> {
        let left = polynomial_presentation(left)?;
        let right = polynomial_presentation(right)?;
        Ok(PyExtTorResult::polynomial(derived_ext(
            degree, &left, &right,
        )?))
    })
    .map_err(symrs_error)
}

/// Computes Tor_degree over Q[x] from polynomial presentation matrices.
#[pyfunction]
fn tor_polynomial(
    py: Python<'_>,
    degree: usize,
    left: Matrix<Vec<Rational>>,
    right: Matrix<Vec<Rational>>,
) -> PyResult<PyExtTorResult> {
    py.detach(|| -> Result<_> {
        let left = polynomial_presentation(left)?;
        let right = polynomial_presentation(right)?;
        Ok(PyExtTorResult::polynomial(derived_tor(
            degree, &left, &right,
        )?))
    })
    .map_err(symrs_error)
}

/// A checked finite free chain complex over the integers.
#[pyclass(name = "ChainComplex", module = "symrs.topology", frozen)]
struct PyChainComplex(ChainComplex<IntegerRing>);

#[pymethods]
impl PyChainComplex {
    #[new]
    fn new(
        py: Python<'_>,
        dimensions: Vec<usize>,
        boundaries: Vec<Matrix<BigInt>>,
    ) -> PyResult<Self> {
        py.detach(|| -> Result<_> {
            let boundaries = boundaries.into_iter().map(matrix).collect::<Result<_>>()?;
            ChainComplex::new(IntegerRing, dimensions, boundaries).map(Self)
        })
        .map_err(symrs_error)
    }

    #[getter]
    fn dimensions(&self) -> Vec<usize> {
        (0..self.0.degree_count())
            .map(|d| self.0.dimension(d))
            .collect()
    }

    fn boundary(&self, degree: usize) -> PyResult<Matrix<BigInt>> {
        self.0
            .boundary(degree)
            .map(|m| matrix_data(&m))
            .map_err(symrs_error)
    }

    fn homology(&self, py: Python<'_>, degree: usize) -> PyResult<PyExtTorResult> {
        py.detach(|| {
            self.0
                .homology(degree)
                .map(|h| PyExtTorResult::integer(h.module().clone()))
        })
        .map_err(symrs_error)
    }

    fn mapping_cone(
        &self,
        py: Python<'_>,
        target: &Self,
        components: Vec<Matrix<BigInt>>,
    ) -> PyResult<Self> {
        py.detach(|| {
            self.checked_map(target, components)?
                .mapping_cone()
                .map(Self)
        })
        .map_err(symrs_error)
    }

    fn induced_map(
        &self,
        py: Python<'_>,
        target: &Self,
        components: Vec<Matrix<BigInt>>,
        degree: usize,
    ) -> PyResult<Matrix<BigInt>> {
        py.detach(|| {
            self.checked_map(target, components)?
                .induced(degree)
                .map(|m| matrix_data(m.matrix()))
        })
        .map_err(symrs_error)
    }

    fn cone_sequence_is_exact(
        &self,
        py: Python<'_>,
        target: &Self,
        components: Vec<Matrix<BigInt>>,
    ) -> PyResult<bool> {
        py.detach(|| {
            self.checked_map(target, components)?
                .cone_sequence()?
                .is_exact()
        })
        .map_err(symrs_error)
    }

    fn _repr_latex_(&self) -> String {
        chain_latex((0..self.0.degree_count()).map(|d| self.0.dimension(d)))
    }
}

impl PyChainComplex {
    fn checked_map<'a>(
        &'a self,
        target: &'a Self,
        components: Vec<Matrix<BigInt>>,
    ) -> Result<ChainMap<'a, IntegerRing>> {
        let components = components.into_iter().map(matrix).collect::<Result<_>>()?;
        ChainMap::new(&self.0, &target.0, components)
    }
}

/// Exact module invariants returned by homology, Ext, or Tor.
#[pyclass(name = "ExtTorResult", module = "symrs.topology", frozen)]
struct PyExtTorResult {
    #[pyo3(get)]
    free_rank: usize,
    factors: Factors,
}

#[pymethods]
impl PyExtTorResult {
    #[getter]
    fn ring(&self) -> &'static str {
        match self.factors {
            Factors::Integer(_) => "Z",
            Factors::Polynomial(_) => "Q[x]",
        }
    }

    #[getter]
    fn invariant_factors(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        use pyo3::IntoPyObjectExt;

        match &self.factors {
            Factors::Integer(values) => values.into_py_any(py),
            Factors::Polynomial(values) => {
                let coefficients = values
                    .iter()
                    .map(|poly| {
                        poly.coefficients()
                            .iter()
                            .map(|v| fraction(py, v))
                            .collect::<PyResult<Vec<_>>>()
                    })
                    .collect::<PyResult<Vec<_>>>()?;
                coefficients.into_py_any(py)
            }
        }
    }

    fn _repr_html_(&self) -> String {
        let count = match &self.factors {
            Factors::Integer(values) => values.len(),
            Factors::Polynomial(values) => values.len(),
        };
        html::card(
            "Module invariants",
            self.ring(),
            &[
                ("Free rank", self.free_rank.to_string()),
                ("Torsion invariant factors", count.to_string()),
            ],
        )
    }
}

impl PyExtTorResult {
    fn integer(module: Module<IntegerRing>) -> Self {
        Self {
            free_rank: module.free_rank(),
            factors: Factors::Integer(module.invariant_factors().to_vec()),
        }
    }

    fn polynomial(module: Module<PolynomialRing>) -> Self {
        Self {
            free_rank: module.free_rank(),
            factors: Factors::Polynomial(module.invariant_factors().to_vec()),
        }
    }
}

enum Factors {
    Integer(Vec<BigInt>),
    Polynomial(Vec<UniPolynomial>),
}

fn polynomial_presentation(
    (rows, cols, values): Matrix<Vec<Rational>>,
) -> Result<Module<PolynomialRing>> {
    let entries = values
        .into_iter()
        .map(|value| UniPolynomial::from_coefficients(value.into_iter().map(|v| v.0)))
        .collect();
    let presentation = DenseMatrix::new(rows, cols, entries)?;
    Module::from_presentation(PolynomialRing, &presentation)
}
