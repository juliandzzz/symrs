//! Exact Manin symbols, prime Hecke operators, and rational newform components.

use num_rational::BigRational;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use symrs_algebra::linear::normal_forms::DenseMatrix;
use symrs_ant::modular::symbols::{
    ModularSymbolLimits, ModularSymbolSign, ModularSymbols, NewformComponent,
};

use super::{ant_error, polynomial_latex};
use crate::coerce::fraction;
use crate::display::html;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyModularSymbols>()?;
    module.add_class::<PyNewformComponent>()
}

/// An exact Manin quotient for Gamma_0(N) in even weight and trivial character.
#[pyclass(name = "ModularSymbols", module = "symrs.ant", frozen)]
struct PyModularSymbols {
    inner: ModularSymbols,
    #[pyo3(get)]
    level: u64,
    #[pyo3(get)]
    weight: u32,
    sign: ModularSymbolSign,
}

#[pymethods]
impl PyModularSymbols {
    #[new]
    #[pyo3(signature = (level, weight = 2, *, sign = "plus"))]
    fn new(py: Python<'_>, level: u64, weight: u32, sign: &str) -> PyResult<Self> {
        let sign = match sign {
            "full" => ModularSymbolSign::Full,
            "plus" => ModularSymbolSign::Plus,
            "minus" => ModularSymbolSign::Minus,
            _ => {
                return Err(PyValueError::new_err(
                    "sign must be 'full', 'plus', or 'minus'",
                ));
            }
        };
        let inner = py
            .detach(|| ModularSymbols::new(level, weight, sign, ModularSymbolLimits::default()))
            .map_err(ant_error)?;
        Ok(Self {
            inner,
            level,
            weight,
            sign,
        })
    }

    #[getter]
    fn sign(&self) -> &'static str {
        match self.sign {
            ModularSymbolSign::Full => "full",
            ModularSymbolSign::Plus => "plus",
            ModularSymbolSign::Minus => "minus",
        }
    }

    /// Dimension of the relative Manin quotient, including noncuspidal symbols.
    #[getter]
    fn dimension(&self) -> usize {
        self.inner.dimension()
    }

    #[getter]
    fn cuspidal_dimension(&self) -> usize {
        self.inner.cuspidal_basis().rows()
    }

    /// One row per cuspidal basis vector, in Manin quotient coordinates.
    fn cuspidal_basis(&self, py: Python<'_>) -> PyResult<RationalRows> {
        fraction_rows(py, self.inner.cuspidal_basis())
    }

    /// Gives T_p (or U_p at primes dividing the level) acting on row coordinates.
    #[pyo3(signature = (prime, *, cuspidal = false))]
    fn hecke_matrix(&self, py: Python<'_>, prime: u64, cuspidal: bool) -> PyResult<RationalRows> {
        let matrix = py
            .detach(|| {
                if cuspidal {
                    self.inner.cuspidal_hecke_matrix(prime)
                } else {
                    self.inner.hecke_matrix(prime)
                }
            })
            .map_err(ant_error)?;
        fraction_rows(py, &matrix)
    }

    /// Decomposes the new cuspidal subspace using a separating Hecke combination.
    fn newform_decomposition(
        &self,
        py: Python<'_>,
        separator: Vec<(u64, i64)>,
    ) -> PyResult<Vec<PyNewformComponent>> {
        py.detach(|| {
            self.inner
                .newform_decomposition(&separator)
                .map(|parts| parts.into_iter().map(PyNewformComponent).collect())
        })
        .map_err(ant_error)
    }

    fn _repr_html_(&self) -> String {
        html::card(
            "Modular symbols",
            &format!("Γ₀({})", self.level),
            &[
                ("Weight", self.weight.to_string()),
                ("Reflection sign", self.sign().into()),
                ("Relative dimension", self.dimension().to_string()),
                ("Cuspidal dimension", self.cuspidal_dimension().to_string()),
            ],
        )
    }
}

/// A rational newform component certified by a separating Hecke operator.
#[pyclass(name = "NewformComponent", module = "symrs.ant", frozen)]
struct PyNewformComponent(NewformComponent);

#[pymethods]
impl PyNewformComponent {
    /// Exact coefficients of the separating eigenvalue polynomial, in ascending degree.
    #[getter]
    fn eigenpolynomial(&self, py: Python<'_>) -> PyResult<Vec<Py<PyAny>>> {
        self.0
            .eigenpolynomial()
            .coefficients()
            .iter()
            .map(|coefficient| fraction(py, coefficient))
            .collect()
    }

    /// Rows of a component basis in Manin quotient coordinates.
    #[getter]
    fn basis(&self, py: Python<'_>) -> PyResult<RationalRows> {
        fraction_rows(py, self.0.basis())
    }

    fn _repr_latex_(&self) -> String {
        format!(
            r"$\operatorname{{Newform}}:\quad {}=0$",
            polynomial_latex(self.0.eigenpolynomial().coefficients(), "X")
        )
    }
}

type RationalRows = Vec<Vec<Py<PyAny>>>;

fn fraction_rows(py: Python<'_>, matrix: &DenseMatrix<BigRational>) -> PyResult<RationalRows> {
    (0..matrix.rows())
        .map(|row| {
            (0..matrix.cols())
                .map(|column| fraction(py, &matrix[(row, column)]))
                .collect()
        })
        .collect()
}
