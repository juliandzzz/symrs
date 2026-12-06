//! Exact lattice reduction, nearest-plane approximation, and shortest/closest vectors.

use std::num::NonZeroUsize;

use num_bigint::BigInt;
use num_rational::BigRational;
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use symrs_crypto::lattice::{
    BkzOptions, CvpCertificate, CvpMethod, LatticeBasis, LatticeError, LatticePoint,
    LatticePreReduction, LatticeReduction, LllDelta, LllOptions, SvpCertificate,
};

use crate::coerce as exact;
use crate::core::latex::{bmatrix, inline_math};
use crate::display::html;
use crate::support::symrs_error;

const DEFAULT_LLL_STEPS: usize = 100_000;
const DEFAULT_BKZ_NODES: usize = 1_000_000;
const DEFAULT_EXACT_NODES: usize = 1_000_000;

type Matrix = Vec<Vec<BigInt>>;
type Reduction = (Matrix, Matrix);
type PointCoordinates = (Vec<BigInt>, Vec<BigInt>);

/// An integer lattice given by linearly independent row vectors.
#[pyclass(frozen, name = "LatticeBasis", module = "symrs.crypto")]
pub(super) struct PyLatticeBasis(LatticeBasis);

#[pymethods]
impl PyLatticeBasis {
    #[new]
    fn new(py: Python<'_>, rows: Matrix) -> PyResult<Self> {
        py.detach(move || LatticeBasis::new(rows).map(Self))
            .map_err(lattice_error)
    }

    fn _repr_latex_(&self, py: Python<'_>) -> String {
        py.detach(|| {
            let rows = self
                .0
                .rows()
                .iter()
                .map(|row| row.iter().map(ToString::to_string));
            inline_math(&bmatrix(rows))
        })
    }

    fn _repr_html_(&self) -> String {
        html::card(
            "LatticeBasis",
            "Integer lattice with independent basis rows",
            &[
                ("Rank", self.0.rank().to_string()),
                ("Ambient dimension", self.0.ambient_dimension().to_string()),
            ],
        )
    }

    /// Return `(reduced_rows, transform)` with `reduced_rows = transform @ rows`.
    /// None selects the default Lovász parameter (3/4) or row-visit budget (100,000).
    #[pyo3(signature = (*, delta=None, max_steps=None))]
    fn lll(
        &self,
        py: Python<'_>,
        delta: Option<&Bound<'_, PyAny>>,
        max_steps: Option<usize>,
    ) -> PyResult<Reduction> {
        let options = if delta.is_none() && max_steps.is_none() {
            None
        } else {
            Some(lll_options(delta, max_steps)?)
        };
        py.detach(|| {
            match options {
                Some(options) => self.0.lll_reduce(&options),
                None => self.0.lll(),
            }
            .map(reduction)
        })
        .map_err(lattice_error)
    }

    /// Return `(reduced_rows, transform)` after exact bounded block reduction.
    #[pyo3(signature = (block_size, *, delta=None, max_steps=DEFAULT_LLL_STEPS, max_nodes=DEFAULT_BKZ_NODES))]
    fn bkz(
        &self,
        py: Python<'_>,
        block_size: usize,
        delta: Option<&Bound<'_, PyAny>>,
        max_steps: usize,
        max_nodes: usize,
    ) -> PyResult<Reduction> {
        let options = bkz_options(block_size, delta, max_steps, max_nodes)?;
        py.detach(|| self.reduce_bkz(&options))
            .map_err(lattice_error)
    }

    /// Approximate CVP and return `(lattice_vector, coefficients_in_basis)`.
    fn nearest_plane(
        &self,
        py: Python<'_>,
        target: &Bound<'_, PyAny>,
    ) -> PyResult<PointCoordinates> {
        let target = rational_target(target)?;
        py.detach(|| self.nearest_lattice_point(&target))
            .map_err(lattice_error)
    }

    /// Find a shortest nonzero vector, optionally using BKZ instead of LLL before search.
    #[pyo3(signature = (*, max_nodes=DEFAULT_EXACT_NODES, block_size=None, delta=None, max_steps=None, max_bkz_nodes=DEFAULT_BKZ_NODES))]
    fn exact_svp(
        &self,
        py: Python<'_>,
        max_nodes: usize,
        block_size: Option<usize>,
        delta: Option<&Bound<'_, PyAny>>,
        max_steps: Option<usize>,
        max_bkz_nodes: usize,
    ) -> PyResult<PySvpCertificate> {
        let max_nodes = nonzero(max_nodes, "max_nodes")?;
        let pre_reduction = pre_reduction(block_size, delta, max_steps, max_bkz_nodes)?;
        py.detach(|| self.0.exact_svp(&pre_reduction, max_nodes))
            .map(PySvpCertificate)
            .map_err(lattice_error)
    }

    /// Find a closest point to an exact rational target, even outside the row span.
    #[pyo3(signature = (target, *, method="enumeration", max_nodes=DEFAULT_EXACT_NODES, block_size=None, delta=None, max_steps=None, max_bkz_nodes=DEFAULT_BKZ_NODES))]
    #[allow(clippy::too_many_arguments)]
    fn exact_cvp(
        &self,
        py: Python<'_>,
        target: &Bound<'_, PyAny>,
        method: &str,
        max_nodes: usize,
        block_size: Option<usize>,
        delta: Option<&Bound<'_, PyAny>>,
        max_steps: Option<usize>,
        max_bkz_nodes: usize,
    ) -> PyResult<PyCvpCertificate> {
        let method = match method {
            "enumeration" => CvpMethod::Enumeration,
            "kannan_embedding" => CvpMethod::KannanEmbedding,
            _ => {
                return Err(PyValueError::new_err(
                    "method must be 'enumeration' or 'kannan_embedding'",
                ));
            }
        };
        let max_nodes = nonzero(max_nodes, "max_nodes")?;
        let pre_reduction = pre_reduction(block_size, delta, max_steps, max_bkz_nodes)?;
        let target = rational_target(target)?;
        py.detach(|| self.0.exact_cvp(&target, method, &pre_reduction, max_nodes))
            .map(PyCvpCertificate)
            .map_err(lattice_error)
    }
}

impl PyLatticeBasis {
    fn reduce_bkz(&self, options: &BkzOptions) -> Result<Reduction, LatticeError> {
        self.0.bkz_reduce(options).map(reduction)
    }

    fn nearest_lattice_point(
        &self,
        target: &[BigRational],
    ) -> Result<PointCoordinates, LatticeError> {
        self.0
            .babai_nearest_plane(target)
            .map(|point| coordinates(&point))
    }
}

/// Exact SVP witness; verify checks membership and replays the optimality search.
#[pyclass(frozen, name = "SvpCertificate", module = "symrs.crypto")]
pub(super) struct PySvpCertificate(SvpCertificate);

#[pymethods]
impl PySvpCertificate {
    /// (Lattice vector, integer coefficients in the original row basis).
    #[getter]
    fn point(&self) -> PointCoordinates {
        coordinates(self.0.point())
    }

    #[getter]
    fn squared_norm(&self) -> BigInt {
        self.0.squared_norm().clone()
    }

    /// Check membership in basis and replay optimality in unimodular coordinates.
    #[pyo3(signature = (basis, *, max_nodes=DEFAULT_EXACT_NODES))]
    fn verify(&self, py: Python<'_>, basis: &PyLatticeBasis, max_nodes: usize) -> PyResult<bool> {
        let max_nodes = nonzero(max_nodes, "max_nodes")?;
        py.detach(|| self.0.verify(&basis.0, max_nodes))
            .map_err(lattice_error)
    }
}

/// Exact CVP witness; verify replays the optimality search on the original basis.
#[pyclass(frozen, name = "CvpCertificate", module = "symrs.crypto")]
pub(super) struct PyCvpCertificate(CvpCertificate);

#[pymethods]
impl PyCvpCertificate {
    /// (Lattice vector, integer coefficients in the original row basis).
    #[getter]
    fn point(&self) -> PointCoordinates {
        coordinates(self.0.point())
    }

    #[getter]
    fn squared_distance(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        exact::fraction(py, self.0.squared_distance())
    }

    #[pyo3(signature = (basis, target, *, max_nodes=DEFAULT_EXACT_NODES))]
    fn verify(
        &self,
        py: Python<'_>,
        basis: &PyLatticeBasis,
        target: &Bound<'_, PyAny>,
        max_nodes: usize,
    ) -> PyResult<bool> {
        let target = rational_target(target)?;
        let max_nodes = nonzero(max_nodes, "max_nodes")?;
        py.detach(|| self.0.verify(&basis.0, &target, max_nodes))
            .map_err(lattice_error)
    }
}

/// Return `(reduced_rows, transform)` with `reduced_rows = transform @ basis`.
#[pyfunction(signature = (basis, *, delta=None, max_steps=DEFAULT_LLL_STEPS))]
pub(super) fn lll_reduce(
    py: Python<'_>,
    basis: Matrix,
    delta: Option<&Bound<'_, PyAny>>,
    max_steps: usize,
) -> PyResult<Reduction> {
    let options = lll_options(delta, Some(max_steps))?;
    py.detach(move || {
        let basis = LatticeBasis::new(basis)?;
        basis.lll_reduce(&options).map(reduction)
    })
    .map_err(lattice_error)
}

/// Return `(reduced_rows, transform)` after exact bounded block reduction.
#[pyfunction(signature = (basis, block_size, *, delta=None, max_steps=DEFAULT_LLL_STEPS, max_nodes=DEFAULT_BKZ_NODES))]
pub(super) fn bkz_reduce(
    py: Python<'_>,
    basis: Matrix,
    block_size: usize,
    delta: Option<&Bound<'_, PyAny>>,
    max_steps: usize,
    max_nodes: usize,
) -> PyResult<Reduction> {
    let options = bkz_options(block_size, delta, max_steps, max_nodes)?;
    py.detach(move || PyLatticeBasis(LatticeBasis::new(basis)?).reduce_bkz(&options))
        .map_err(lattice_error)
}

/// Approximate CVP and return `(lattice_vector, coefficients_in_basis)`.
#[pyfunction]
pub(super) fn babai_nearest_plane(
    py: Python<'_>,
    basis: Matrix,
    target: &Bound<'_, PyAny>,
) -> PyResult<PointCoordinates> {
    let target = rational_target(target)?;
    py.detach(move || PyLatticeBasis(LatticeBasis::new(basis)?).nearest_lattice_point(&target))
        .map_err(lattice_error)
}

fn pre_reduction(
    block_size: Option<usize>,
    delta: Option<&Bound<'_, PyAny>>,
    max_steps: Option<usize>,
    max_bkz_nodes: usize,
) -> PyResult<LatticePreReduction> {
    let lll = lll_options(delta, max_steps)?;
    match block_size {
        Some(block_size) => {
            BkzOptions::new(block_size, nonzero(max_bkz_nodes, "max_bkz_nodes")?, lll)
                .map(LatticePreReduction::Bkz)
                .map_err(lattice_error)
        }
        None => Ok(LatticePreReduction::Lll(lll)),
    }
}

fn bkz_options(
    block_size: usize,
    delta: Option<&Bound<'_, PyAny>>,
    max_steps: usize,
    max_nodes: usize,
) -> PyResult<BkzOptions> {
    let lll = lll_options(delta, Some(max_steps))?;
    BkzOptions::new(block_size, nonzero(max_nodes, "max_nodes")?, lll).map_err(lattice_error)
}

fn rational_target(target: &Bound<'_, PyAny>) -> PyResult<Vec<BigRational>> {
    target
        .try_iter()?
        .map(|value| exact::rational(&value?))
        .collect()
}

fn lll_options(delta: Option<&Bound<'_, PyAny>>, max_steps: Option<usize>) -> PyResult<LllOptions> {
    let options = match max_steps {
        Some(max_steps) => LllOptions::new(nonzero(max_steps, "max_steps")?),
        None => LllOptions::default(),
    };
    match delta {
        Some(delta) => {
            let delta = LllDelta::new(exact::rational(delta)?).map_err(lattice_error)?;
            Ok(options.with_delta(delta))
        }
        None => Ok(options),
    }
}

fn nonzero(value: usize, name: &str) -> PyResult<NonZeroUsize> {
    NonZeroUsize::new(value)
        .ok_or_else(|| PyValueError::new_err(format!("{name} must be positive")))
}

fn reduction(result: LatticeReduction) -> Reduction {
    (result.basis().rows().to_vec(), result.transform().to_vec())
}

fn coordinates(point: &LatticePoint) -> PointCoordinates {
    (point.vector().to_vec(), point.coefficients().to_vec())
}

fn lattice_error(error: LatticeError) -> PyErr {
    match error {
        LatticeError::LllStepLimitExceeded { .. }
        | LatticeError::EnumerationLimitExceeded { .. } => {
            PyRuntimeError::new_err(error.to_string())
        }
        _ => symrs_error(error),
    }
}
