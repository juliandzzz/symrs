//! Integral and field homology, cohomology, and cup-product coordinates.

use num_bigint::BigInt;
use num_rational::BigRational;
use pyo3::IntoPyObjectExt;
use pyo3::exceptions::PyIndexError;
use pyo3::prelude::*;
use symrs_topology::field::{RationalField, Zp64};
use symrs_topology::homology::{self, AbelianGroup, CohomologyRing};

use super::complex::{PySimplicialComplex, with_chains, with_simplicial_model};
use crate::coerce::fraction;
use crate::display::html;
use crate::support::symrs_error;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyHomologyGroup>()?;
    module.add_class::<PyCohomologyRing>()?;
    module.add_function(wrap_pyfunction!(integer_homology, module)?)?;
    module.add_function(wrap_pyfunction!(relative_homology, module)?)?;
    module.add_function(wrap_pyfunction!(cyclic_homology, module)?)?;
    module.add_function(wrap_pyfunction!(integer_cohomology, module)?)?;
    module.add_function(wrap_pyfunction!(field_homology, module)?)?;
    module.add_function(wrap_pyfunction!(field_cohomology, module)?)?;
    module.add_function(wrap_pyfunction!(integer_cohomology_ring, module)?)?;
    module.add_function(wrap_pyfunction!(field_cohomology_ring, module)?)
}

/// Computes ordinary integral homology in one degree.
#[pyfunction]
fn integer_homology(source: &Bound<'_, PyAny>, degree: usize) -> PyResult<PyHomologyGroup> {
    with_chains(source, |chains| {
        homology::integer_homology(chains, degree).map(PyHomologyGroup)
    })
}

/// Computes integral homology of a simplicial pair, with inclusion by vertex labels.
#[pyfunction]
fn relative_homology(
    py: Python<'_>,
    complex: &PySimplicialComplex,
    subcomplex: &PySimplicialComplex,
    degree: usize,
) -> PyResult<PyHomologyGroup> {
    py.detach(|| {
        let chains = complex.0.relative_chains(&subcomplex.0)?;
        homology::integer_homology(&chains, degree).map(PyHomologyGroup)
    })
    .map_err(symrs_error)
}

/// Computes homology with Z/modulus coefficients as a finite abelian group.
#[pyfunction]
fn cyclic_homology(
    source: &Bound<'_, PyAny>,
    degree: usize,
    modulus: BigInt,
) -> PyResult<PyHomologyGroup> {
    with_chains(source, |chains| {
        homology::cyclic_homology(chains, degree, &modulus).map(PyHomologyGroup)
    })
}

/// Computes ordinary integral cohomology in one degree.
#[pyfunction]
fn integer_cohomology(source: &Bound<'_, PyAny>, degree: usize) -> PyResult<PyHomologyGroup> {
    with_chains(source, |chains| {
        homology::integer_cohomology(chains, degree).map(PyHomologyGroup)
    })
}

/// Returns a Betti number over Q or a prime field.
#[pyfunction]
#[pyo3(signature = (source, degree, prime = None))]
fn field_homology(source: &Bound<'_, PyAny>, degree: usize, prime: Option<u64>) -> PyResult<usize> {
    with_chains(source, |chains| match prime {
        None => homology::field_homology(chains, degree, RationalField),
        Some(p) => homology::modular_homology(chains, degree, p),
    })
}

/// Returns a cohomology dimension over Q or a prime field.
#[pyfunction]
#[pyo3(signature = (source, degree, prime = None))]
fn field_cohomology(
    source: &Bound<'_, PyAny>,
    degree: usize,
    prime: Option<u64>,
) -> PyResult<usize> {
    with_chains(source, |chains| match prime {
        None => homology::field_cohomology(chains, degree, RationalField),
        Some(p) => homology::field_cohomology(chains, degree, prime_field(p)?),
    })
}

/// Computes the integral cup-product ring of a simplicial or triangulable CW complex.
#[pyfunction]
fn integer_cohomology_ring(complex: &Bound<'_, PyAny>) -> PyResult<PyCohomologyRing> {
    with_simplicial_model(complex, |model| {
        let ring = homology::integer_cohomology_ring(model)?;
        Ok(PyCohomologyRing(Ring::Integer(ring)))
    })
}

/// Computes the cup-product ring over Q or a prime field.
#[pyfunction]
#[pyo3(signature = (complex, prime = None))]
fn field_cohomology_ring(
    complex: &Bound<'_, PyAny>,
    prime: Option<u64>,
) -> PyResult<PyCohomologyRing> {
    with_simplicial_model(complex, |model| {
        let ring = match prime {
            None => Ring::Rational(homology::field_cohomology_ring(model, RationalField)?),
            Some(p) => Ring::Prime(p, homology::field_cohomology_ring(model, prime_field(p)?)?),
        };
        Ok(PyCohomologyRing(ring))
    })
}

/// A finitely generated abelian group in invariant-factor form.
#[derive(PartialEq)]
#[pyclass(name = "HomologyGroup", module = "symrs.topology", frozen, eq)]
pub(super) struct PyHomologyGroup(pub(super) AbelianGroup);

#[pymethods]
impl PyHomologyGroup {
    #[getter]
    fn betti(&self) -> usize {
        self.0.betti()
    }

    #[getter]
    fn torsion(&self) -> Vec<BigInt> {
        self.0.torsion().to_vec()
    }

    fn _repr_latex_(&self) -> String {
        let mut summands = Vec::new();
        if self.betti() != 0 {
            summands.push(format!(r"\mathbb{{Z}}^{{{}}}", self.betti()));
        }
        summands.extend(
            self.0
                .torsion()
                .iter()
                .map(|n| format!(r"\mathbb{{Z}}/{n}\mathbb{{Z}}")),
        );
        if summands.is_empty() {
            "$0$".into()
        } else {
            format!("${}$", summands.join(r"\oplus "))
        }
    }
}

/// The cup-product ring in the native generator bases.
#[pyclass(name = "CohomologyRing", module = "symrs.topology", frozen)]
struct PyCohomologyRing(Ring);

#[pymethods]
impl PyCohomologyRing {
    fn generator_count(&self, degree: usize) -> usize {
        match &self.0 {
            Ring::Integer(ring) => ring.representatives(degree).map_or(0, |m| m.cols()),
            Ring::Rational(ring) => ring.representatives(degree).map_or(0, |m| m.cols()),
            Ring::Prime(_, ring) => ring.representatives(degree).map_or(0, |m| m.cols()),
        }
    }

    fn torsion(&self, degree: usize) -> Vec<BigInt> {
        match &self.0 {
            Ring::Integer(ring) => ring.torsion(degree).to_vec(),
            _ => Vec::new(),
        }
    }

    fn product(
        &self,
        py: Python<'_>,
        p: usize,
        i: usize,
        q: usize,
        j: usize,
    ) -> PyResult<Vec<Py<PyAny>>> {
        let invalid = || PyIndexError::new_err("cohomology generator index out of range");
        match &self.0 {
            Ring::Integer(ring) => ring
                .product(p, i, q, j)
                .ok_or_else(invalid)?
                .iter()
                .map(|v| v.into_py_any(py))
                .collect(),
            Ring::Rational(ring) => ring
                .product(p, i, q, j)
                .ok_or_else(invalid)?
                .iter()
                .map(|v| fraction(py, v))
                .collect(),
            Ring::Prime(_, ring) => ring
                .product(p, i, q, j)
                .ok_or_else(invalid)?
                .iter()
                .map(|v| v.into_py_any(py))
                .collect(),
        }
    }

    fn _repr_html_(&self) -> String {
        let coefficients = match &self.0 {
            Ring::Integer(_) => "ℤ".into(),
            Ring::Rational(_) => "ℚ".into(),
            Ring::Prime(p, _) => format!("F_{p}"),
        };
        html::card(
            "Cohomology ring",
            "Simplicial cup product",
            &[("Coefficients", coefficients)],
        )
    }
}

enum Ring {
    Integer(CohomologyRing<BigInt>),
    Rational(CohomologyRing<BigRational>),
    Prime(u64, CohomologyRing<u64>),
}

fn prime_field(prime: u64) -> symrs_topology::Result<Zp64> {
    Zp64::new(prime).ok_or(symrs_topology::TopologyError::InvalidPrime(prime))
}
