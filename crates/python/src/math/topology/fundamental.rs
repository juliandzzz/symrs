//! Fundamental group presentations, pushouts, and abelian invariants.

use pyo3::prelude::*;
use symrs_topology::fundamental_group::{
    GroupLetter, GroupOrderLimits, GroupPresentation, cw_fundamental_group,
    simplicial_fundamental_group, simplicial_van_kampen as gluing, van_kampen as pushout,
};

use super::complex::{PyCwComplex, PySimplicialComplex};
use super::homology::PyHomologyGroup;
use crate::support::{symrs_error, type_error};

type Word = Vec<(usize, bool)>;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyFundamentalGroup>()?;
    module.add_function(wrap_pyfunction!(fundamental_group, module)?)?;
    module.add_function(wrap_pyfunction!(van_kampen, module)?)?;
    module.add_function(wrap_pyfunction!(simplicial_van_kampen, module)?)
}

/// Computes the fundamental group of a connected simplicial or CW complex.
#[pyfunction]
fn fundamental_group(complex: &Bound<'_, PyAny>) -> PyResult<PyFundamentalGroup> {
    let py = complex.py();
    if let Ok(complex) = complex.cast::<PySimplicialComplex>() {
        let complex = complex.get();
        return py
            .detach(|| simplicial_fundamental_group(&complex.0).map(PyFundamentalGroup))
            .map_err(symrs_error);
    }
    if let Ok(complex) = complex.cast::<PyCwComplex>() {
        let complex = complex.get();
        return py
            .detach(|| cw_fundamental_group(&complex.0).map(PyFundamentalGroup))
            .map_err(symrs_error);
    }
    Err(type_error(complex, "SimplicialComplex or CWComplex"))
}

/// Identifies the supplied images of each common generator in a pushout.
#[pyfunction]
fn van_kampen(
    py: Python<'_>,
    left: &PyFundamentalGroup,
    right: &PyFundamentalGroup,
    to_left: Vec<Word>,
    to_right: Vec<Word>,
) -> PyResult<PyFundamentalGroup> {
    py.detach(|| {
        pushout(
            &left.0,
            &right.0,
            &read_words(to_left),
            &read_words(to_right),
        )
        .map(PyFundamentalGroup)
    })
    .map_err(symrs_error)
}

/// Glues two connected complexes along a nonempty, possibly disconnected subcomplex.
#[pyfunction]
fn simplicial_van_kampen(
    py: Python<'_>,
    left: &PySimplicialComplex,
    right: &PySimplicialComplex,
    common: &PySimplicialComplex,
) -> PyResult<PyFundamentalGroup> {
    py.detach(|| gluing(&left.0, &right.0, &common.0).map(PyFundamentalGroup))
        .map_err(symrs_error)
}

/// A group presentation with indexed generators and relator words.
#[pyclass(name = "FundamentalGroup", module = "symrs.topology", frozen)]
struct PyFundamentalGroup(GroupPresentation);

#[pymethods]
impl PyFundamentalGroup {
    #[new]
    fn new(py: Python<'_>, generator_count: usize, relators: Vec<Word>) -> PyResult<Self> {
        py.detach(|| GroupPresentation::new(generator_count, read_words(relators)).map(Self))
            .map_err(symrs_error)
    }

    #[getter]
    fn generator_count(&self) -> usize {
        self.0.generator_count()
    }

    #[getter]
    fn relators(&self) -> Vec<Word> {
        self.0
            .relators()
            .iter()
            .map(|word| word.iter().map(|l| (l.generator, l.inverse)).collect())
            .collect()
    }

    fn simplify(&self, py: Python<'_>) -> Self {
        py.detach(|| Self(self.0.clone().tietze_simplify()))
    }

    fn abelianization(&self, py: Python<'_>) -> PyResult<PyHomologyGroup> {
        py.detach(|| self.0.abelianization().map(PyHomologyGroup))
            .map_err(symrs_error)
    }

    /// Exact order if the coset table closes within the limits; otherwise None.
    #[pyo3(signature = (*, max_cosets = None, max_steps = None))]
    fn order(
        &self,
        py: Python<'_>,
        max_cosets: Option<usize>,
        max_steps: Option<usize>,
    ) -> PyResult<Option<usize>> {
        let mut limits = GroupOrderLimits::unbounded();
        if let Some(max_cosets) = max_cosets {
            limits = limits.with_max_cosets(max_cosets);
        }
        if let Some(max_steps) = max_steps {
            limits = limits.with_max_steps(max_steps);
        }
        py.detach(|| self.0.order(limits)).map_err(symrs_error)
    }

    fn _repr_latex_(&self) -> String {
        use std::fmt::Write;

        let generators = (0..self.generator_count())
            .map(|g| format!("g_{{{g}}}"))
            .collect::<Vec<_>>();
        let relations = self
            .0
            .relators()
            .iter()
            .map(|word| {
                let mut relation = String::new();
                for letter in word {
                    write!(
                        relation,
                        "g_{{{}}}{}",
                        letter.generator,
                        if letter.inverse { "^{-1}" } else { "" }
                    )
                    .unwrap();
                }
                relation
            })
            .collect::<Vec<_>>();
        format!(
            r"$\langle {} \mid {} \rangle$",
            generators.join(","),
            relations.join(",")
        )
    }
}

fn read_words(words: Vec<Word>) -> Vec<Vec<GroupLetter>> {
    words
        .into_iter()
        .map(|word| {
            word.into_iter()
                .map(|(generator, inverse)| GroupLetter { generator, inverse })
                .collect()
        })
        .collect()
}
