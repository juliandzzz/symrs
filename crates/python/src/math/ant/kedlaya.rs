//! Certified Kedlaya point counts and zeta numerators in odd characteristic.

use num_bigint::BigInt;
use num_integer::Integer;
use num_rational::BigRational;
use pyo3::prelude::*;
use symrs_ant::Result;
use symrs_ant::galois::FiniteFieldExtension;
use symrs_ant::kedlaya::{HyperellipticCurve, KedlayaLimits, KedlayaZeta};

use super::{ant_error, polynomial_latex};
use crate::display::html;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyHyperellipticCurve>()?;
    module.add_class::<PyKedlayaZeta>()?;
    module.add_function(wrap_pyfunction!(kedlaya_point_count, module)?)?;
    module.add_function(wrap_pyfunction!(kedlaya_zeta, module)?)
}

/// Counts points on the smooth projective curve, including infinity.
#[pyfunction]
fn kedlaya_point_count(py: Python<'_>, curve: &PyHyperellipticCurve) -> PyResult<BigInt> {
    py.detach(|| curve.compute_zeta().map(|zeta| zeta.point_count().clone()))
        .map_err(ant_error)
}

/// Computes the exact zeta numerator, point count and certified Frobenius data.
#[pyfunction]
fn kedlaya_zeta(py: Python<'_>, curve: &PyHyperellipticCurve) -> PyResult<PyKedlayaZeta> {
    py.detach(|| {
        let inner = curve.compute_zeta()?;
        Ok(PyKedlayaZeta {
            inner,
            field_size: curve.field_size(),
        })
    })
    .map_err(ant_error)
}

/// The smooth projective model of y² = Q(x) for squarefree odd-degree Q.
#[pyclass(name = "HyperellipticCurve", module = "symrs.ant", frozen)]
struct PyHyperellipticCurve {
    inner: HyperellipticCurve,
    #[pyo3(get)]
    prime: u64,
    #[pyo3(get)]
    extension_degree: usize,
}

#[pymethods]
impl PyHyperellipticCurve {
    #[new]
    fn new(py: Python<'_>, prime: u64, coefficients: Vec<BigInt>) -> PyResult<Self> {
        py.detach(|| {
            let field = FiniteFieldExtension::new(prime, &[0, 1])?;
            Self::from_equation(field, coefficients.into_iter().map(|value| vec![value]))
        })
        .map_err(ant_error)
    }

    /// Constructs the curve over a finite extension given by a monic irreducible modulus.
    #[staticmethod]
    fn over_extension(
        py: Python<'_>,
        prime: u64,
        modulus: Vec<u64>,
        coefficients: Vec<Vec<BigInt>>,
    ) -> PyResult<Self> {
        py.detach(|| {
            let field = FiniteFieldExtension::new(prime, &modulus)?;
            Self::from_equation(field, coefficients.into_iter())
        })
        .map_err(ant_error)
    }

    #[getter]
    fn field_size(&self) -> BigInt {
        num_traits::pow(BigInt::from(self.prime), self.extension_degree)
    }

    #[getter]
    fn genus(&self) -> usize {
        self.inner.genus()
    }

    fn _repr_latex_(&self) -> String {
        format!(
            r"$C/\mathbb{{F}}_{{{}}},\quad g(C)={}$",
            self.field_size(),
            self.genus()
        )
    }
}

impl PyHyperellipticCurve {
    fn compute_zeta(&self) -> Result<KedlayaZeta> {
        self.inner.zeta(KedlayaLimits::default())
    }

    fn from_equation(
        field: FiniteFieldExtension,
        coefficients: impl Iterator<Item = Vec<BigInt>>,
    ) -> Result<Self> {
        let prime = field.characteristic();
        let extension_degree = field.degree();
        let modulus = BigInt::from(prime);
        let residues: Vec<Vec<_>> = coefficients
            .map(|entry| {
                entry
                    .into_iter()
                    .map(|value| {
                        u64::try_from(value.mod_floor(&modulus)).expect("residue is below p")
                    })
                    .collect()
            })
            .collect();
        let inner = HyperellipticCurve::new(field, &residues)?;
        Ok(Self {
            inner,
            prime,
            extension_degree,
        })
    }
}

/// Exact zeta numerator and finite-precision matrix of field-size Frobenius.
#[pyclass(name = "KedlayaZeta", module = "symrs.ant", frozen)]
struct PyKedlayaZeta {
    inner: KedlayaZeta,
    #[pyo3(get)]
    field_size: BigInt,
}

#[pymethods]
impl PyKedlayaZeta {
    /// Coefficients of P(T) = det(1 − T F_q), in ascending degree order.
    #[getter]
    fn numerator(&self) -> Vec<BigInt> {
        self.inner.numerator().to_vec()
    }

    #[getter]
    fn point_count(&self) -> BigInt {
        self.inner.point_count().clone()
    }

    /// The matrix of p^scale F_q modulo p^precision, in the basis x^i dx/y.
    /// Each entry is itself a list of coefficients, in ascending field power order.
    #[getter]
    fn frobenius_residues(&self) -> Vec<Vec<Vec<BigInt>>> {
        let matrix = self.inner.frobenius().scaled_residues();
        matrix
            .as_slice()
            .chunks_exact(matrix.cols())
            .map(<[_]>::to_vec)
            .collect()
    }

    #[getter]
    fn frobenius_scale(&self) -> u32 {
        self.inner.frobenius().scale()
    }

    #[getter]
    fn frobenius_precision(&self) -> u32 {
        self.inner.frobenius().precision()
    }

    fn _repr_latex_(&self) -> String {
        let numerator: Vec<_> = self
            .inner
            .numerator()
            .iter()
            .cloned()
            .map(BigRational::from_integer)
            .collect();
        format!(
            r"$Z(T)=\frac{{{}}}{{(1-T)(1-{}T)}}$",
            polynomial_latex(&numerator, "T"),
            self.field_size
        )
    }

    fn _repr_html_(&self) -> String {
        html::card(
            "Kedlaya zeta computation",
            &format!("Field of order {}", self.field_size),
            &[
                (
                    "Projective point count",
                    self.inner.point_count().to_string(),
                ),
                (
                    "Zeta numerator coefficients",
                    format!("{:?}", self.inner.numerator()),
                ),
                ("Frobenius scale", self.frobenius_scale().to_string()),
                (
                    "Frobenius precision",
                    self.frobenius_precision().to_string(),
                ),
            ],
        )
    }
}
