//! Exact link polynomials and the normalized integral Khovanov complex.

use std::collections::BTreeMap;

use num_bigint::BigInt;
use pyo3::IntoPyObjectExt;
use pyo3::prelude::*;
use symrs_topology::knots::{
    BraidWord, CrossingSign, KhovanovComplex, KnotsLimits, LaurentPolynomial, LinkDiagram,
    PdCrossing,
};

use super::homology::PyHomologyGroup;
use super::{Matrix, matrix_data};
use crate::display::html;
use crate::support::symrs_error;

type SignedCrossing = (i8, (usize, usize, usize, usize));
type LaurentTerms = BTreeMap<i32, BigInt>;
type Homology<T> = BTreeMap<(i32, i32), T>;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyBraidWord>()?;
    module.add_class::<PyLinkDiagram>()?;
    module.add_class::<PyKhovanovComplex>()?;
    module.add_function(wrap_pyfunction!(kauffman_bracket, module)?)?;
    module.add_function(wrap_pyfunction!(jones_polynomial, module)?)?;
    module.add_function(wrap_pyfunction!(alexander_conway_polynomial, module)?)?;
    module.add_function(wrap_pyfunction!(homfly_pt_polynomial, module)?)?;
    module.add_function(wrap_pyfunction!(khovanov_homology, module)?)
}

/// An Artin braid word with signed, one-based generator indices.
#[pyclass(name = "BraidWord", module = "symrs.topology", frozen)]
struct PyBraidWord(BraidWord);

#[pymethods]
impl PyBraidWord {
    #[new]
    fn new(py: Python<'_>, strands: usize, letters: Vec<i32>) -> PyResult<Self> {
        py.detach(|| BraidWord::new(strands, letters).map(Self))
            .map_err(symrs_error)
    }

    #[getter]
    fn strands(&self) -> usize {
        self.0.strands()
    }

    #[getter]
    fn letters(&self, py: Python<'_>) -> Vec<i32> {
        py.detach(|| self.0.letters().to_vec())
    }

    fn __mul__(&self, py: Python<'_>, other: &Self) -> PyResult<Self> {
        py.detach(|| self.0.multiply(&other.0).map(Self))
            .map_err(symrs_error)
    }

    fn inverse(&self, py: Python<'_>) -> Self {
        py.detach(|| Self(self.0.inverse()))
    }

    /// Adds one strand with a positive (+1) or negative (-1) Markov crossing.
    fn stabilize(&self, py: Python<'_>, sign: i8) -> PyResult<Self> {
        let sign = crossing_sign(sign)?;
        py.detach(|| self.0.stabilize(sign).map(Self))
            .map_err(symrs_error)
    }

    /// Tests equality in the braid group using the faithful Artin action.
    fn equivalent(&self, py: Python<'_>, other: &Self) -> PyResult<bool> {
        py.detach(|| self.0.equivalent(&other.0, KnotsLimits::default()))
            .map_err(symrs_error)
    }

    fn closure(&self, py: Python<'_>) -> PyResult<PyLinkDiagram> {
        py.detach(|| self.0.closure().map(PyLinkDiagram))
            .map_err(symrs_error)
    }

    fn _repr_latex_(&self, py: Python<'_>) -> String {
        py.detach(|| {
            let word = self
                .0
                .letters()
                .iter()
                .map(|&g| {
                    let index = g.unsigned_abs();
                    let inverse = if g < 0 { "^{-1}" } else { "" };
                    format!(r"\sigma_{{{index}}}{inverse}")
                })
                .collect::<Vec<_>>()
                .join(" ");
            let word = if word.is_empty() { "1" } else { &word };
            format!(r"${word}\in B_{{{}}}$", self.strands())
        })
    }
}

/// A nonempty planar oriented link diagram.
#[pyclass(name = "LinkDiagram", module = "symrs.topology", frozen)]
struct PyLinkDiagram(LinkDiagram);

#[pymethods]
impl PyLinkDiagram {
    /// Constructs a diagram from signed planar data and the number of crossing-free circles.
    #[staticmethod]
    #[pyo3(signature = (crossings, *, free_circles = 0))]
    fn from_pd(
        py: Python<'_>,
        crossings: Vec<SignedCrossing>,
        free_circles: usize,
    ) -> PyResult<Self> {
        py.detach(|| {
            let crossings = crossings
                .into_iter()
                .map(|(sign, (a, b, c, d))| Ok(PdCrossing::new(crossing_sign(sign)?, [a, b, c, d])))
                .collect::<PyResult<Vec<_>>>()?;
            LinkDiagram::from_pd(&crossings, free_circles)
                .map(Self)
                .map_err(symrs_error)
        })
    }

    #[getter]
    fn crossing_count(&self) -> usize {
        self.0.crossing_count()
    }

    #[getter]
    fn free_circles(&self) -> usize {
        self.0.free_circles()
    }

    #[getter]
    fn writhe(&self, py: Python<'_>) -> i64 {
        py.detach(|| self.0.writhe())
    }

    /// Signed crossings in canonical arc labels: incoming under/over, outgoing under/over.
    fn pd_code(&self, py: Python<'_>) -> Vec<SignedCrossing> {
        py.detach(|| {
            self.0
                .pd_code()
                .into_iter()
                .map(|crossing| {
                    let (sign, [a, b, c, d]) = crossing.into_signed_arcs();
                    let sign = match sign {
                        CrossingSign::Positive => 1,
                        CrossingSign::Negative => -1,
                    };
                    (sign, (a, b, c, d))
                })
                .collect()
        })
    }

    /// Builds the normalized unreduced Khovanov cochain complex over the integers.
    fn khovanov(&self, py: Python<'_>) -> PyResult<PyKhovanovComplex> {
        py.detach(|| {
            self.0
                .khovanov(KnotsLimits::default())
                .map(PyKhovanovComplex)
        })
        .map_err(symrs_error)
    }

    fn _repr_html_(&self, py: Python<'_>) -> String {
        html::card(
            "Link diagram",
            "Oriented planar diagram",
            &[
                ("Crossings", self.crossing_count().to_string()),
                ("Free circles", self.free_circles().to_string()),
                ("Writhe", self.writhe(py).to_string()),
            ],
        )
    }
}

/// An unreduced integral Khovanov complex, bigraded by cochain and quantum degree.
#[pyclass(name = "KhovanovComplex", module = "symrs.topology", frozen)]
struct PyKhovanovComplex(KhovanovComplex);

#[pymethods]
impl PyKhovanovComplex {
    /// Row-major matrix of the differential from (i, j) to (i+1, j), if present.
    fn differential(&self, py: Python<'_>, i: i32, j: i32) -> Option<Matrix<BigInt>> {
        py.detach(|| self.0.differential(i, j).map(matrix_data))
    }

    /// The graded Euler characteristic as a map from q-exponent to coefficient.
    fn euler_characteristic(&self, py: Python<'_>) -> LaurentTerms {
        py.detach(|| univariate(self.0.euler_characteristic()))
    }

    /// Nonzero integral groups, keyed by (i, j).
    fn integral_homology(&self, py: Python<'_>) -> PyResult<Homology<PyHomologyGroup>> {
        py.detach(|| {
            self.0.integral_homology().map(|groups| {
                groups
                    .into_iter()
                    .map(|(degree, group)| (degree, PyHomologyGroup(group)))
                    .collect()
            })
        })
        .map_err(symrs_error)
    }

    /// Nonzero dimensions over the field of the given prime order, keyed by (i, j).
    fn modular_homology(&self, py: Python<'_>, prime: u64) -> PyResult<Homology<usize>> {
        py.detach(|| self.0.modular_homology(prime))
            .map_err(symrs_error)
    }

    fn _repr_html_(&self, py: Python<'_>) -> String {
        py.detach(|| {
            let rows = self
                .0
                .euler_characteristic()
                .terms()
                .iter()
                .map(|([j], coeff)| vec![j.to_string(), coeff.to_string()])
                .collect::<Vec<_>>();
            html::details(
                "Khovanov complex: graded Euler characteristic",
                &html::table(&["q-exponent", "Coefficient"], &rows),
            )
        })
    }
}

/// The Kauffman bracket in A, normalized to 1 on the unknot.
#[pyfunction]
fn kauffman_bracket(py: Python<'_>, diagram: &PyLinkDiagram) -> PyResult<LaurentTerms> {
    py.detach(|| {
        diagram
            .0
            .kauffman_bracket(KnotsLimits::default())
            .map(|p| univariate(&p))
    })
    .map_err(symrs_error)
}

/// The Jones polynomial with exponents of t^(1/2), normalized to 1 on the unknot.
#[pyfunction]
fn jones_polynomial(py: Python<'_>, diagram: &PyLinkDiagram) -> PyResult<LaurentTerms> {
    py.detach(|| {
        diagram
            .0
            .jones(KnotsLimits::default())
            .map(|p| univariate(&p))
    })
    .map_err(symrs_error)
}

/// Alexander polynomial in t^(1/2), or Conway polynomial in z when conway=True.
#[pyfunction]
#[pyo3(signature = (diagram, *, conway = false))]
fn alexander_conway_polynomial(
    py: Python<'_>,
    diagram: &PyLinkDiagram,
    conway: bool,
) -> PyResult<LaurentTerms> {
    py.detach(|| {
        let limits = KnotsLimits::default();
        let polynomial = if conway {
            diagram.0.conway(limits)
        } else {
            diagram.0.alexander(limits)
        }?;
        Ok(univariate(&polynomial))
    })
    .map_err(|error: symrs_topology::TopologyError| symrs_error(error))
}

/// The HOMFLY-PT polynomial, keyed by (v-exponent, z-exponent).
#[pyfunction]
fn homfly_pt_polynomial(
    py: Python<'_>,
    diagram: &PyLinkDiagram,
) -> PyResult<BTreeMap<(i32, i32), BigInt>> {
    py.detach(|| {
        diagram
            .0
            .homfly_pt(KnotsLimits::default())
            .map(|polynomial| {
                polynomial
                    .terms()
                    .iter()
                    .map(|(&[v, z], c)| ((v, z), c.clone()))
                    .collect()
            })
    })
    .map_err(symrs_error)
}

/// Nonzero unreduced Khovanov groups over Z, or field dimensions when prime is supplied.
#[pyfunction]
#[pyo3(signature = (diagram, *, prime = None))]
fn khovanov_homology<'py>(
    py: Python<'py>,
    diagram: &PyLinkDiagram,
    prime: Option<u64>,
) -> PyResult<Bound<'py, PyAny>> {
    let complex = diagram.khovanov(py)?;
    match prime {
        Some(p) => complex.modular_homology(py, p)?.into_bound_py_any(py),
        None => complex.integral_homology(py)?.into_bound_py_any(py),
    }
}

fn crossing_sign(sign: i8) -> PyResult<CrossingSign> {
    match sign {
        1 => Ok(CrossingSign::Positive),
        -1 => Ok(CrossingSign::Negative),
        _ => Err(symrs_error("crossing sign must be +1 or -1")),
    }
}

fn univariate(polynomial: &LaurentPolynomial<1>) -> LaurentTerms {
    polynomial
        .terms()
        .iter()
        .map(|(&[exponent], c)| (exponent, c.clone()))
        .collect()
}
