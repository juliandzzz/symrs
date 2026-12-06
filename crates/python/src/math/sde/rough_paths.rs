//! Exact polygonal signatures and zero-Taylor SPDE regularity structures.

use std::collections::BTreeMap;
use std::convert::Infallible;

use num_rational::BigRational;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyTuple};
use symrs::math::hopf::HopfLimits;
use symrs::math::hopf::core::HopfElement;
use symrs::math::hopf::decorated::DecoratedTree;
use symrs::math::hopf::shuffle::Word;
use symrs_sde::rough_paths as native;
use symrs_sde::rough_paths::Decoration;

use crate::coerce::{fraction, rational};
use crate::core::latex::inline_math;
use crate::display::html;
use crate::support::symrs_error;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PathSignature>()?;
    module.add_class::<RegularityTree>()?;
    module.add_class::<RegularityStructure>()
}

/// Exact sparse tensor signature of a piecewise-linear path.
#[pyclass(frozen, module = "symrs.sde")]
struct PathSignature {
    inner: native::PathSignature,
    #[pyo3(get)]
    dimension: usize,
    #[pyo3(get)]
    order: usize,
}

#[pymethods]
impl PathSignature {
    /// Use exact rational points, in traversal order.
    #[new]
    fn new(py: Python<'_>, points: Vec<Vec<Rational>>, order: usize) -> PyResult<Self> {
        py.detach(|| {
            let points: Vec<Vec<_>> = points
                .into_iter()
                .map(|point| point.into_iter().map(|value| value.0).collect())
                .collect();
            let inner = native::PathSignature::from_points(&points, order, HopfLimits::default())
                .map_err(symrs_error)?;
            Ok(Self {
                inner,
                dimension: points[0].len(),
                order,
            })
        })
    }

    /// Nonzero tensor coefficients, indexed by zero-based coordinate tuples.
    fn terms<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        word_series(py, self.inner.series())
    }

    /// Check the exact ordered Chen product, ignoring the path translations.
    fn verify_chen(&self, py: Python<'_>, first: &Self, second: &Self) -> PyResult<bool> {
        py.detach(|| {
            self.inner
                .verify_chen(&first.inner, &second.inner, HopfLimits::default())
        })
        .map_err(symrs_error)
    }

    /// Check one exact shuffle identity whose total degree is at most the order.
    fn verify_shuffle(&self, py: Python<'_>, u: Vec<usize>, v: Vec<usize>) -> PyResult<bool> {
        py.detach(|| {
            self.inner
                .verify_shuffle(&Word::new(u), &Word::new(v), HopfLimits::default())
        })
        .map_err(symrs_error)
    }

    /// Signed Lévy area closed by the endpoint chord.
    fn levy_area(&self, py: Python<'_>, i: usize, j: usize) -> PyResult<Py<PyAny>> {
        let area = py
            .detach(|| self.inner.levy_area(i, j))
            .map_err(symrs_error)?;
        fraction(py, &area)
    }

    /// Free Lie log-signature in the sparse tensor-word embedding.
    fn log_signature<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let series = py
            .detach(|| self.inner.log_signature(HopfLimits::default()))
            .map_err(symrs_error)?;
        word_series(py, &series)
    }

    fn _repr_latex_(&self) -> String {
        inline_math(&format!(
            r"S_{{\le {}}}(X) \in T^{{\le {}}}(\mathbb{{Q}}^{{{}}})",
            self.order, self.order, self.dimension
        ))
    }

    fn _repr_html_(&self) -> String {
        html::card(
            "Path signature",
            "Exact tensor coefficients",
            &[
                ("Dimension", self.dimension.to_string()),
                ("Truncation order", self.order.to_string()),
                ("Nonzero terms", self.inner.series().len().to_string()),
            ],
        )
    }
}

/// Canonical nonplanar symbol made from noise, products, and heat integration.
#[pyclass(frozen, eq, module = "symrs.sde")]
#[derive(PartialEq, Eq)]
struct RegularityTree(native::RegularityTree);

#[pymethods]
impl RegularityTree {
    /// The noise symbol.
    #[staticmethod]
    fn noise() -> Self {
        Self(native::RegularityTree::noise())
    }

    /// Heat integration with a derivative of the specified parabolic order.
    #[pyo3(signature = (derivative_order=0))]
    fn integrate(&self, py: Python<'_>, derivative_order: usize) -> Self {
        py.detach(|| Self(self.0.integrate(derivative_order)))
    }

    /// The commutative product; no factors gives the unit.
    #[staticmethod]
    fn product(py: Python<'_>, factors: Vec<Py<Self>>) -> Self {
        py.detach(|| {
            Self(native::RegularityTree::product(
                factors.iter().map(|tree| &tree.get().0),
            ))
        })
    }

    fn _repr_latex_(&self, py: Python<'_>) -> String {
        py.detach(|| inline_math(&tree_latex(self.0.decorated())))
    }

    fn _repr_html_(&self) -> String {
        html::card(
            "Regularity tree",
            "Parabolic noise and integration symbol",
            &[("Edges", (self.0.decorated().order() - 1).to_string())],
        )
    }
}

type BareExpectations = Vec<(Py<RegularityTree>, Rational)>;

/// Zero-Taylor grading and BPHZ subtraction for parabolic white noise.
#[pyclass(frozen, module = "symrs.sde")]
struct RegularityStructure(native::RegularityStructure);

#[pymethods]
impl RegularityStructure {
    /// Spatial dimensions 1, 2, and 3 give the KPZ, Φ⁴₂, and Φ⁴₃ gradings.
    #[new]
    fn new(py: Python<'_>, space_dimension: usize, kappa: Rational) -> PyResult<Self> {
        py.detach(|| native::RegularityStructure::parabolic(space_dimension, &kappa.0))
            .map(Self)
            .map_err(symrs_error)
    }

    /// Homogeneity with parabolic scaling (time has weight two).
    fn homogeneity(&self, py: Python<'_>, tree: &RegularityTree) -> PyResult<Py<PyAny>> {
        fraction(py, &py.detach(|| self.0.homogeneity(&tree.0)))
    }

    /// Compute the zero-Taylor BPHZ counterterm from bare connected expectations.
    /// Omitted expectations are zero; each symbol may appear at most once.
    fn bphz_counterterm(
        &self,
        py: Python<'_>,
        tree: &RegularityTree,
        expectations: BareExpectations,
    ) -> PyResult<Py<PyAny>> {
        let value = py.detach(|| {
            let bare = bare_expectations(expectations)?;
            self.0
                .bphz_counterterm(&tree.0, bare, HopfLimits::default())
                .map_err(symrs_error)
        })?;
        fraction(py, &value)
    }

    /// Apply the BPHZ character and return the nonzero (symbol, coefficient) pairs.
    fn renormalize(
        &self,
        py: Python<'_>,
        tree: &RegularityTree,
        expectations: BareExpectations,
    ) -> PyResult<Vec<(RegularityTree, Py<PyAny>)>> {
        let terms = py.detach(|| {
            let bare = bare_expectations(expectations)?;
            let series = self
                .0
                .renormalize(&tree.0, bare, HopfLimits::default())
                .map_err(symrs_error)?;
            Ok::<_, PyErr>(
                series
                    .terms()
                    .map(|(tree, weight)| (RegularityTree(tree.clone()), weight.clone()))
                    .collect::<Vec<_>>(),
            )
        })?;
        terms
            .into_iter()
            .map(|(tree, weight)| Ok((tree, fraction(py, &weight)?)))
            .collect()
    }

    fn _repr_latex_(&self) -> String {
        let degree = self.0.homogeneity(&native::RegularityTree::noise());
        inline_math(&format!(
            r"|\Xi|_{{\mathfrak{{s}}}} = \frac{{{}}}{{{}}},\quad |\mathcal{{I}}(\tau)|_{{\mathfrak{{s}}}} = |\tau|_{{\mathfrak{{s}}}} + 2",
            degree.numer(),
            degree.denom()
        ))
    }

    fn _repr_html_(&self) -> String {
        html::card(
            "Regularity structure",
            "Zero-Taylor BPHZ",
            &[(
                "Noise homogeneity",
                self.0
                    .homogeneity(&native::RegularityTree::noise())
                    .to_string(),
            )],
        )
    }
}

struct Rational(BigRational);

impl<'a, 'py> FromPyObject<'a, 'py> for Rational {
    type Error = PyErr;

    fn extract(value: Borrowed<'a, 'py, PyAny>) -> PyResult<Self> {
        rational(&value).map(Self)
    }
}

fn word_series<'py>(py: Python<'py>, series: &HopfElement<Word>) -> PyResult<Bound<'py, PyDict>> {
    let terms = PyDict::new(py);
    for (word, coefficient) in series.terms() {
        terms.set_item(
            PyTuple::new(py, word.letters().iter().copied())?,
            fraction(py, coefficient)?,
        )?;
    }
    Ok(terms)
}

fn bare_expectations(
    expectations: BareExpectations,
) -> PyResult<impl FnMut(&native::RegularityTree) -> Result<BigRational, Infallible>> {
    let count = expectations.len();
    let table = expectations
        .into_iter()
        .map(|(tree, value)| (tree.get().0.clone(), value.0))
        .collect::<BTreeMap<_, _>>();
    if table.len() != count {
        return Err(PyValueError::new_err(
            "duplicate regularity-tree expectation",
        ));
    }
    Ok(move |tree: &native::RegularityTree| Ok(table.get(tree).cloned().unwrap_or_default()))
}

fn tree_latex(tree: &DecoratedTree<Decoration>) -> String {
    let product = || {
        if tree.branches().is_empty() {
            "1".to_owned()
        } else {
            tree.branches()
                .iter()
                .map(|(_, branch)| tree_latex(branch))
                .collect::<Vec<_>>()
                .join(r"\;")
        }
    };
    match tree.node() {
        Decoration::Root => product(),
        Decoration::Noise => r"\Xi".to_owned(),
        Decoration::Integration(0) => format!(r"\mathcal{{I}}\left({}\right)", product()),
        Decoration::Integration(order) => {
            format!(r"\mathcal{{I}}_{{{order}}}\left({}\right)", product())
        }
    }
}
