//! Exact symmetry-constrained polynomial k·p Hamiltonians.

use std::collections::BTreeMap;

use num_rational::BigRational;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyListMethods, PyMapping, PyMappingMethods, PyTuple};
use symrs_condmat::kp::{self, models};

use super::{Exact, ExactRows, exact_input_rows, exact_rows};
use crate::coerce::rational;
use crate::display::html::{card, table};
use crate::support::symrs_error;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<SymmetryKind>()?;
    module.add_class::<SurfaceSymmetry>()?;
    module.add_class::<SymmetryConstraint>()?;
    module.add_class::<Hamiltonian>()?;
    module.add_function(wrap_pyfunction!(invariant_basis, module)?)?;
    module.add_function(wrap_pyfunction!(surface_spin_orbit_generators, module)?)?;
    module.add_function(wrap_pyfunction!(bhz_generators, module)?)?;
    module.add_function(wrap_pyfunction!(kane_mele_generators, module)?)?;
    module.add_function(wrap_pyfunction!(bi2se3_generators, module)?)?;
    module.add_function(wrap_pyfunction!(luttinger_generators, module)?)
}

/// Specifies conjugation and energy reversal in the symmetry equation.
#[pyclass(eq, eq_int, from_py_object, frozen, module = "symrs.condmat.kp")]
#[derive(Clone, Copy, PartialEq)]
enum SymmetryKind {
    Unitary,
    Antiunitary,
    Chiral,
    ParticleHole,
}

/// Crystalline symmetry of the spin-orbit surface model.
#[pyclass(eq, eq_int, from_py_object, frozen, module = "symrs.condmat.kp")]
#[derive(Clone, Copy, PartialEq)]
enum SurfaceSymmetry {
    C4v,
    C2v,
}

/// A momentum substitution and a projective unitary action on electronic bands.
#[pyclass(frozen, module = "symrs.condmat.kp")]
struct SymmetryConstraint(kp::SymmetryConstraint);

#[pymethods]
impl SymmetryConstraint {
    #[new]
    fn new(
        py: Python<'_>,
        kind: SymmetryKind,
        momentum: Vec<Vec<Bound<'_, PyAny>>>,
        electronic: Vec<Vec<Exact>>,
    ) -> PyResult<Self> {
        let kind = match kind {
            SymmetryKind::Unitary => kp::SymmetryKind::Unitary,
            SymmetryKind::Antiunitary => kp::SymmetryKind::Antiunitary,
            SymmetryKind::Chiral => kp::SymmetryKind::Chiral,
            SymmetryKind::ParticleHole => kp::SymmetryKind::ParticleHole,
        };
        let momentum = momentum
            .into_iter()
            .map(rational_vector)
            .collect::<PyResult<_>>()?;
        let electronic = exact_input_rows(electronic);
        py.detach(|| kp::SymmetryConstraint::new(kind, momentum, electronic))
            .map(Self)
            .map_err(symrs_error)
    }

    fn _repr_html_(&self) -> String {
        let (momentum, bands) = self.0.dimensions();
        card(
            "k·p symmetry constraint",
            "Exact action on momentum and bands",
            &[
                (
                    "Action",
                    match self.0.kind() {
                        kp::SymmetryKind::Unitary => "Unitary",
                        kp::SymmetryKind::Antiunitary => "Antiunitary",
                        kp::SymmetryKind::Chiral => "Chiral",
                        kp::SymmetryKind::ParticleHole => "Particle–hole",
                    }
                    .into(),
                ),
                ("Momentum dimensions", momentum.to_string()),
                ("Bands", bands.to_string()),
            ],
        )
    }

    fn __repr__(&self) -> &'static str {
        "<symrs.condmat.kp.SymmetryConstraint>"
    }
}

/// A polynomial with Hermitian coefficient matrices over the Gaussian rationals.
#[pyclass(eq, frozen, module = "symrs.condmat.kp")]
#[derive(PartialEq)]
struct Hamiltonian(kp::Hamiltonian);

#[pymethods]
impl Hamiltonian {
    #[new]
    fn new(
        py: Python<'_>,
        momentum_dim: usize,
        bands: usize,
        terms: &Bound<'_, PyMapping>,
    ) -> PyResult<Self> {
        let terms = terms
            .items()?
            .iter()
            .map(|item| {
                let (powers, matrix) = item.extract::<(Bound<'_, PyTuple>, Vec<Vec<Exact>>)>()?;
                Ok((powers.extract::<Vec<usize>>()?, exact_input_rows(matrix)))
            })
            .collect::<PyResult<BTreeMap<_, _>>>()?;
        py.detach(|| kp::Hamiltonian::new(momentum_dim, bands, terms))
            .map(Self)
            .map_err(symrs_error)
    }

    /// Nonzero coefficients keyed by monomial exponents.
    #[getter]
    fn terms<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let result = PyDict::new(py);
        for (powers, matrix) in self.0.terms() {
            result.set_item(
                PyTuple::new(py, powers.iter().copied())?,
                exact_rows(py, matrix)?,
            )?;
        }
        Ok(result)
    }

    fn evaluate(&self, py: Python<'_>, momentum: Vec<Bound<'_, PyAny>>) -> PyResult<ExactRows> {
        let momentum = rational_vector(momentum)?;
        let matrix = py
            .detach(|| self.0.evaluate(&momentum))
            .map_err(symrs_error)?;
        exact_rows(py, &matrix)
    }

    fn is_covariant_under(
        &self,
        py: Python<'_>,
        symmetry: PyRef<'_, SymmetryConstraint>,
    ) -> PyResult<bool> {
        let symmetry = &symmetry.0;
        py.detach(|| self.0.is_covariant_under(symmetry))
            .map_err(symrs_error)
    }

    fn _repr_html_(&self) -> String {
        let rows: Vec<_> = self
            .0
            .terms()
            .iter()
            .map(|(powers, matrix)| {
                vec![
                    powers
                        .iter()
                        .map(ToString::to_string)
                        .collect::<Vec<_>>()
                        .join(", "),
                    matrix.len().to_string(),
                ]
            })
            .collect();
        card(
            "k·p Hamiltonian",
            "Exact Hermitian coefficient matrices",
            &[("Monomials", rows.len().to_string())],
        ) + &table(&["Momentum powers", "Matrix dimension"], &rows)
    }

    fn __repr__(&self) -> String {
        format!("Hamiltonian(terms={})", self.0.terms().len())
    }
}

/// Return a homogeneous basis through max_degree in ascending degree order.
#[pyfunction]
fn invariant_basis(
    py: Python<'_>,
    momentum_dim: usize,
    bands: usize,
    max_degree: usize,
    generators: Vec<PyRef<'_, SymmetryConstraint>>,
) -> PyResult<Vec<Hamiltonian>> {
    let generators: Vec<_> = generators
        .iter()
        .map(|generator| generator.0.clone())
        .collect();
    py.detach(|| kp::invariant_basis(momentum_dim, bands, max_degree, &generators))
        .map(|basis| basis.into_iter().map(Hamiltonian).collect())
        .map_err(symrs_error)
}

#[pyfunction]
fn surface_spin_orbit_generators(symmetry: SurfaceSymmetry) -> PyResult<Vec<SymmetryConstraint>> {
    let symmetry = match symmetry {
        SurfaceSymmetry::C4v => models::SurfaceSymmetry::C4v,
        SurfaceSymmetry::C2v => models::SurfaceSymmetry::C2v,
    };
    wrap_generators(models::surface_spin_orbit_generators(symmetry))
}

#[pyfunction]
fn bhz_generators() -> PyResult<Vec<SymmetryConstraint>> {
    wrap_generators(models::bhz_generators())
}

#[pyfunction]
fn kane_mele_generators() -> PyResult<Vec<SymmetryConstraint>> {
    wrap_generators(models::kane_mele_generators())
}

#[pyfunction]
fn bi2se3_generators() -> PyResult<Vec<SymmetryConstraint>> {
    wrap_generators(models::bi2se3_generators())
}

#[pyfunction]
fn luttinger_generators() -> PyResult<Vec<SymmetryConstraint>> {
    wrap_generators(models::luttinger_generators())
}

fn rational_vector(values: Vec<Bound<'_, PyAny>>) -> PyResult<Vec<BigRational>> {
    values.iter().map(rational).collect()
}

fn wrap_generators(
    result: Result<Vec<kp::SymmetryConstraint>, kp::KpError>,
) -> PyResult<Vec<SymmetryConstraint>> {
    result
        .map(|items| items.into_iter().map(SymmetryConstraint).collect())
        .map_err(symrs_error)
}
