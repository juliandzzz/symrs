//! Grassmann coordinates, covariant derivatives, and chiral/vector superfields.

use pyo3::prelude::*;
use symrs_qft::superspace::{
    self as susy, ComponentPolynomial, SpinorIndex, SuperspacePolynomial, Theta,
};

use super::component_latex;
use super::{
    GaussianParts, PyComponentPolynomial, PyLorentzIndex, PySpinorIndex, gaussian, gaussian_parts,
};
use crate::core::latex::inline_math;
use crate::support::symrs_error;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PySuperspacePolynomial>()?;
    module.add_function(wrap_pyfunction!(theta_squared, module)?)?;
    module.add_function(wrap_pyfunction!(bar_theta_squared, module)?)?;
    module.add_function(wrap_pyfunction!(chiral, module)?)?;
    module.add_function(wrap_pyfunction!(antichiral, module)?)?;
    module.add_function(wrap_pyfunction!(vector_wz, module)?)?;
    module.add_function(wrap_pyfunction!(w_alpha, module)?)?;
    module.add_function(wrap_pyfunction!(wbar_dot, module)?)?;
    module.add_function(wrap_pyfunction!(epsilon_upper, module)?)?;
    module.add_function(wrap_pyfunction!(epsilon_lower, module)?)?;
    module.add_function(wrap_pyfunction!(sigma, module)?)?;
    module.add_function(wrap_pyfunction!(bar_sigma, module)?)?;
    Ok(())
}

/// An exterior polynomial in θ¹, θ², θ̄¹, θ̄² with component coefficients on the right.
#[pyclass(
    frozen,
    eq,
    name = "SuperspacePolynomial",
    module = "symrs.qft.superspace"
)]
#[derive(PartialEq)]
struct PySuperspacePolynomial(SuperspacePolynomial);

#[pymethods]
impl PySuperspacePolynomial {
    #[staticmethod]
    fn zero() -> Self {
        Self(SuperspacePolynomial::zero())
    }

    #[staticmethod]
    fn one() -> Self {
        Self(SuperspacePolynomial::one())
    }

    #[staticmethod]
    fn constant(value: &Bound<'_, PyAny>) -> PyResult<Self> {
        Ok(Self(SuperspacePolynomial::constant(gaussian(value)?)))
    }

    #[staticmethod]
    fn component(value: &PyComponentPolynomial) -> Self {
        Self(SuperspacePolynomial::component(value.0.clone()))
    }

    #[staticmethod]
    #[pyo3(signature = (index, *, dotted=false))]
    fn coordinate(index: PySpinorIndex, dotted: bool) -> Self {
        Self(SuperspacePolynomial::coordinate(theta(index, dotted)))
    }

    fn is_zero(&self) -> bool {
        self.0.is_zero()
    }

    fn scale(&self, py: Python<'_>, coefficient: &Bound<'_, PyAny>) -> PyResult<Self> {
        let coefficient = gaussian(coefficient)?;
        Ok(Self(py.detach(|| self.0.scale(&coefficient))))
    }

    fn pow(&self, py: Python<'_>, exponent: usize) -> Self {
        Self(py.detach(|| self.0.pow(exponent)))
    }

    fn body(&self) -> PyComponentPolynomial {
        PyComponentPolynomial(self.0.body())
    }

    fn partial(&self, py: Python<'_>, index: PyLorentzIndex) -> Self {
        Self(py.detach(|| self.0.partial(index.into())))
    }

    #[pyo3(signature = (index, *, dotted=false))]
    fn left_derivative(&self, py: Python<'_>, index: PySpinorIndex, dotted: bool) -> Self {
        Self(py.detach(|| self.0.left_derivative(theta(index, dotted))))
    }

    fn d(&self, py: Python<'_>, alpha: PySpinorIndex) -> Self {
        Self(py.detach(|| self.0.d(alpha.into())))
    }

    fn dbar(&self, py: Python<'_>, dot: PySpinorIndex) -> Self {
        Self(py.detach(|| self.0.dbar(dot.into())))
    }

    fn d_squared(&self, py: Python<'_>) -> Self {
        Self(py.detach(|| self.0.d_squared()))
    }

    fn dbar_squared(&self, py: Python<'_>) -> Self {
        Self(py.detach(|| self.0.dbar_squared()))
    }

    fn berezin_theta(&self, py: Python<'_>) -> Self {
        Self(py.detach(|| self.0.berezin_theta()))
    }

    fn berezin_bar_theta(&self, py: Python<'_>) -> Self {
        Self(py.detach(|| self.0.berezin_bar_theta()))
    }

    fn berezin(&self, py: Python<'_>) -> PyComponentPolynomial {
        PyComponentPolynomial(py.detach(|| self.0.berezin()))
    }

    fn __add__(&self, py: Python<'_>, rhs: &Self) -> Self {
        Self(py.detach(|| &self.0 + &rhs.0))
    }

    fn __sub__(&self, py: Python<'_>, rhs: &Self) -> Self {
        Self(py.detach(|| &self.0 - &rhs.0))
    }

    fn __mul__(&self, py: Python<'_>, rhs: &Self) -> Self {
        Self(py.detach(|| &self.0 * &rhs.0))
    }

    fn __neg__(&self, py: Python<'_>) -> Self {
        Self(py.detach(|| -&self.0))
    }

    fn __repr__(&self) -> &'static str {
        if self.is_zero() {
            "SuperspacePolynomial.zero()"
        } else {
            "<SuperspacePolynomial>"
        }
    }

    fn _repr_latex_(&self) -> String {
        let body: Vec<_> = self
            .0
            .coefficients()
            .map(|(thetas, coefficient)| {
                let exterior = thetas.map(theta_latex).collect::<Vec<_>>().join(r"\,");
                let coefficient = component_latex(coefficient);
                if exterior.is_empty() {
                    coefficient
                } else {
                    format!(r"{exterior}\left({coefficient}\right)")
                }
            })
            .collect();
        inline_math(&if body.is_empty() {
            "0".to_owned()
        } else {
            body.join("+")
        })
    }
}

#[pyfunction]
fn theta_squared() -> PySuperspacePolynomial {
    PySuperspacePolynomial(susy::theta_squared())
}

#[pyfunction]
fn bar_theta_squared() -> PySuperspacePolynomial {
    PySuperspacePolynomial(susy::bar_theta_squared())
}

/// Build a chiral superfield from scalar, two fermion components, and auxiliary.
#[pyfunction]
fn chiral(
    py: Python<'_>,
    phi: &PyComponentPolynomial,
    psi: Vec<PyRef<'_, PyComponentPolynomial>>,
    auxiliary: &PyComponentPolynomial,
) -> PyResult<PySuperspacePolynomial> {
    let psi = component_array(psi, "psi")?;
    Ok(PySuperspacePolynomial(
        py.detach(|| susy::chiral(&phi.0, &psi, &auxiliary.0)),
    ))
}

/// Build an antichiral superfield from conjugate components.
#[pyfunction]
fn antichiral(
    py: Python<'_>,
    phi_bar: &PyComponentPolynomial,
    psi_bar: Vec<PyRef<'_, PyComponentPolynomial>>,
    auxiliary_bar: &PyComponentPolynomial,
) -> PyResult<PySuperspacePolynomial> {
    let psi_bar = component_array(psi_bar, "psi_bar")?;
    Ok(PySuperspacePolynomial(py.detach(|| {
        susy::antichiral(&phi_bar.0, &psi_bar, &auxiliary_bar.0)
    })))
}

/// An Abelian vector superfield in Wess–Zumino gauge.
#[pyfunction]
fn vector_wz(
    py: Python<'_>,
    vector: Vec<PyRef<'_, PyComponentPolynomial>>,
    gaugino: Vec<PyRef<'_, PyComponentPolynomial>>,
    gaugino_bar: Vec<PyRef<'_, PyComponentPolynomial>>,
    auxiliary: &PyComponentPolynomial,
) -> PyResult<PySuperspacePolynomial> {
    let vector = component_array(vector, "vector")?;
    let gaugino = component_array(gaugino, "gaugino")?;
    let gaugino_bar = component_array(gaugino_bar, "gaugino_bar")?;
    Ok(PySuperspacePolynomial(py.detach(|| {
        susy::vector_wz(&vector, &gaugino, &gaugino_bar, &auxiliary.0)
    })))
}

#[pyfunction]
fn w_alpha(
    py: Python<'_>,
    vector: &PySuperspacePolynomial,
    alpha: PySpinorIndex,
) -> PySuperspacePolynomial {
    PySuperspacePolynomial(py.detach(|| susy::w_alpha(&vector.0, alpha.into())))
}

#[pyfunction]
fn wbar_dot(
    py: Python<'_>,
    vector: &PySuperspacePolynomial,
    dot: PySpinorIndex,
) -> PySuperspacePolynomial {
    PySuperspacePolynomial(py.detach(|| susy::wbar_dot(&vector.0, dot.into())))
}

#[pyfunction]
fn epsilon_upper(first: PySpinorIndex, second: PySpinorIndex) -> i8 {
    susy::epsilon_upper(first.into(), second.into())
}

#[pyfunction]
fn epsilon_lower(first: PySpinorIndex, second: PySpinorIndex) -> i8 {
    susy::epsilon_lower(first.into(), second.into())
}

#[pyfunction]
fn sigma(
    py: Python<'_>,
    mu: PyLorentzIndex,
    alpha: PySpinorIndex,
    dot: PySpinorIndex,
) -> PyResult<GaussianParts> {
    gaussian_parts(py, &susy::sigma(mu.into(), alpha.into(), dot.into()))
}

#[pyfunction]
fn bar_sigma(
    py: Python<'_>,
    mu: PyLorentzIndex,
    dot: PySpinorIndex,
    alpha: PySpinorIndex,
) -> PyResult<GaussianParts> {
    gaussian_parts(py, &susy::bar_sigma(mu.into(), dot.into(), alpha.into()))
}

fn theta(index: PySpinorIndex, dotted: bool) -> Theta {
    if dotted {
        Theta::Dotted(index.into())
    } else {
        Theta::Undotted(index.into())
    }
}

fn component_array<const N: usize>(
    values: Vec<PyRef<'_, PyComponentPolynomial>>,
    role: &str,
) -> PyResult<[ComponentPolynomial; N]> {
    let values: [_; N] = values.try_into().map_err(|values: Vec<_>| {
        symrs_error(format!("{role} needs {N} components, got {}", values.len()))
    })?;
    Ok(values.map(|value| value.0.clone()))
}

fn theta_latex(theta: Theta) -> &'static str {
    match theta {
        Theta::Undotted(SpinorIndex::One) => r"\theta^1",
        Theta::Undotted(SpinorIndex::Two) => r"\theta^2",
        Theta::Dotted(SpinorIndex::One) => r"\bar\theta^1",
        Theta::Dotted(SpinorIndex::Two) => r"\bar\theta^2",
    }
}
