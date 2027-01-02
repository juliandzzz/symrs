//! Finite relations, order diagrams, and lattice adjunctions.
use crate::coerce::fraction;
use crate::display::{html, svg};
use crate::support::symrs_error;
use num_bigint::BigUint;
use pyo3::prelude::*;
use symrs::math::order::{
    DEFAULT_MAX_CONCEPTS, FiniteRelation, FormalContext, GaloisConnection, HeytingAlgebra,
    IncidenceElement, Lattice, LinearExtensionLimits, Poset,
};

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyFiniteRelation>()?;
    module.add_class::<PyPoset>()?;
    module.add_class::<PyLattice>()?;
    module.add_class::<PyHeytingAlgebra>()?;
    module.add_class::<PyGaloisConnection>()?;
    module.add_class::<PyFormalContext>()?;
    Ok(())
}

#[pyclass(frozen, name = "FiniteRelation", module = "symrs.algebra")]
struct PyFiniteRelation(FiniteRelation);

#[pymethods]
impl PyFiniteRelation {
    #[new]
    fn new(size: usize, pairs: Vec<(usize, usize)>) -> PyResult<Self> {
        FiniteRelation::new(size, pairs)
            .map(Self)
            .map_err(symrs_error)
    }
    #[staticmethod]
    fn with_labels(labels: Vec<String>, pairs: Vec<(usize, usize)>) -> PyResult<Self> {
        FiniteRelation::with_labels(labels, pairs)
            .map(Self)
            .map_err(symrs_error)
    }
    #[getter]
    fn labels(&self) -> Vec<String> {
        self.0.labels().to_vec()
    }
    #[getter]
    fn pairs(&self) -> Vec<(usize, usize)> {
        self.0.pairs().collect()
    }
    fn contains(&self, x: usize, y: usize) -> bool {
        self.0.contains(x, y)
    }
    fn is_reflexive(&self) -> bool {
        self.0.is_reflexive()
    }
    fn is_symmetric(&self) -> bool {
        self.0.is_symmetric()
    }
    fn is_transitive(&self) -> bool {
        self.0.is_transitive()
    }
    fn is_partial_order(&self) -> bool {
        self.0.is_partial_order()
    }
    fn is_equivalence(&self) -> bool {
        self.0.is_equivalence()
    }
    fn converse(&self, py: Python<'_>) -> Self {
        Self(py.detach(|| self.0.converse()))
    }
    fn reflexive_closure(&self, py: Python<'_>) -> Self {
        Self(py.detach(|| self.0.reflexive_closure()))
    }
    fn symmetric_closure(&self, py: Python<'_>) -> Self {
        Self(py.detach(|| self.0.symmetric_closure()))
    }
    fn transitive_closure(&self, py: Python<'_>) -> Self {
        Self(py.detach(|| self.0.transitive_closure()))
    }
    fn _repr_html_(&self) -> String {
        html::card(
            "Finite relation",
            "Ordered pairs on a finite ground set",
            &[
                ("Elements", self.0.len().to_string()),
                ("Pairs", self.0.pairs().count().to_string()),
            ],
        )
    }
}

#[pyclass(frozen, name = "Poset", module = "symrs.algebra")]
struct PyPoset(Poset);

#[pymethods]
impl PyPoset {
    #[new]
    fn new(py: Python<'_>, relation: &PyFiniteRelation) -> PyResult<Self> {
        py.detach(|| Poset::new(relation.0.clone()))
            .map(Self)
            .map_err(symrs_error)
    }
    #[staticmethod]
    fn from_edges(py: Python<'_>, size: usize, edges: Vec<(usize, usize)>) -> PyResult<Self> {
        py.detach(|| Poset::from_edges(size, edges))
            .map(Self)
            .map_err(symrs_error)
    }
    fn __len__(&self) -> usize {
        self.0.len()
    }
    fn leq(&self, x: usize, y: usize) -> bool {
        self.0.leq(x, y)
    }
    fn hasse_edges(&self, py: Python<'_>) -> Vec<(usize, usize)> {
        py.detach(|| self.0.hasse_edges())
    }
    fn linear_extensions(&self, py: Python<'_>) -> PyResult<Vec<Vec<usize>>> {
        py.detach(|| self.0.linear_extensions(LinearExtensionLimits::default()))
            .map_err(symrs_error)
    }
    fn linear_extension_count(&self, py: Python<'_>) -> PyResult<BigUint> {
        py.detach(|| {
            self.0
                .linear_extension_count(LinearExtensionLimits::default())
        })
        .map_err(symrs_error)
    }
    fn dilworth_decomposition(&self, py: Python<'_>) -> (Vec<Vec<usize>>, Vec<usize>) {
        let report = py.detach(|| self.0.dilworth_decomposition());
        (report.chains, report.antichain)
    }
    fn mobius(&self, py: Python<'_>, lower: usize, upper: usize) -> PyResult<Option<Py<PyAny>>> {
        let value = py.detach(|| IncidenceElement::mobius(&self.0).get(lower, upper).cloned());
        value.as_ref().map(|value| fraction(py, value)).transpose()
    }
    fn _repr_svg_(&self, py: Python<'_>) -> String {
        let edges: Vec<_> = self
            .hasse_edges(py)
            .into_iter()
            .map(|(x, y)| (x, y, String::new(), svg::Arrow::Directed))
            .collect();
        svg::directed_graph_svg("Hasse diagram", self.0.relation().labels(), &edges, &[])
    }
}

#[pyclass(frozen, name = "Lattice", module = "symrs.algebra")]
struct PyLattice(Lattice);

#[pymethods]
impl PyLattice {
    #[new]
    fn new(py: Python<'_>, poset: &PyPoset) -> PyResult<Self> {
        py.detach(|| Lattice::new(poset.0.clone()))
            .map(Self)
            .map_err(symrs_error)
    }
    #[getter]
    fn poset(&self) -> PyPoset {
        PyPoset(self.0.poset().clone())
    }
    #[getter]
    fn bottom(&self) -> usize {
        self.0.bottom()
    }
    #[getter]
    fn top(&self) -> usize {
        self.0.top()
    }
    fn meet(&self, x: usize, y: usize) -> Option<usize> {
        self.0.meet(x, y)
    }
    fn join(&self, x: usize, y: usize) -> Option<usize> {
        self.0.join(x, y)
    }
    fn is_distributive(&self, py: Python<'_>) -> bool {
        py.detach(|| self.0.is_distributive())
    }
    fn is_modular(&self, py: Python<'_>) -> bool {
        py.detach(|| self.0.is_modular())
    }
    fn is_boolean(&self, py: Python<'_>) -> bool {
        py.detach(|| self.0.is_boolean())
    }
    fn birkhoff(&self, py: Python<'_>) -> PyResult<BirkhoffIdeals> {
        let rep = py
            .detach(|| self.0.birkhoff_representation())
            .map_err(symrs_error)?;
        let ideals = (0..self.0.poset().len())
            .map(|i| {
                rep.ideal(i)
                    .expect("Birkhoff image exists for each lattice element")
                    .iter()
                    .copied()
                    .collect()
            })
            .collect();
        Ok((rep.irreducibles().to_vec(), ideals))
    }
    fn lfp(&self, py: Python<'_>, mapping: Vec<usize>) -> PyResult<(usize, Vec<usize>)> {
        py.detach(|| self.0.lfp(&mapping))
            .map(|fp| (fp.value, fp.trace))
            .map_err(symrs_error)
    }
    fn gfp(&self, py: Python<'_>, mapping: Vec<usize>) -> PyResult<(usize, Vec<usize>)> {
        py.detach(|| self.0.gfp(&mapping))
            .map(|fp| (fp.value, fp.trace))
            .map_err(symrs_error)
    }
    fn _repr_svg_(&self, py: Python<'_>) -> String {
        self.poset()._repr_svg_(py)
    }
}

#[pyclass(frozen, name = "HeytingAlgebra", module = "symrs.algebra")]
struct PyHeytingAlgebra(HeytingAlgebra);

#[pymethods]
impl PyHeytingAlgebra {
    #[new]
    fn new(py: Python<'_>, lattice: &PyLattice) -> PyResult<Self> {
        py.detach(|| HeytingAlgebra::new(lattice.0.clone()))
            .map(Self)
            .map_err(symrs_error)
    }
    fn implies(&self, a: usize, b: usize) -> Option<usize> {
        self.0.implies(a, b)
    }
    fn pseudocomplement(&self, a: usize) -> Option<usize> {
        self.0.pseudocomplement(a)
    }
    fn verify_axioms(&self, py: Python<'_>) -> bool {
        py.detach(|| self.0.verify_axioms())
    }
    fn _repr_html_(&self) -> String {
        html::card(
            "Heyting algebra",
            "Finite intuitionistic implication",
            &[("Elements", self.0.lattice().poset().len().to_string())],
        )
    }
}

#[pyclass(frozen, name = "GaloisConnection", module = "symrs.algebra")]
struct PyGaloisConnection(GaloisConnection);

#[pymethods]
impl PyGaloisConnection {
    #[new]
    fn new(
        py: Python<'_>,
        left: &PyPoset,
        right: &PyPoset,
        forward: Vec<usize>,
        backward: Vec<usize>,
    ) -> PyResult<Self> {
        py.detach(|| GaloisConnection::new(&left.0, &right.0, forward, backward))
            .map(Self)
            .map_err(symrs_error)
    }
    fn forward(&self, index: usize) -> Option<usize> {
        self.0.forward(index)
    }
    fn backward(&self, index: usize) -> Option<usize> {
        self.0.backward(index)
    }
    fn closure(&self, index: usize) -> Option<usize> {
        self.0.closure(index)
    }
    fn kernel(&self, index: usize) -> Option<usize> {
        self.0.kernel(index)
    }
    fn _repr_html_(&self) -> String {
        html::card("Galois connection", "Finite order adjunction", &[])
    }
}

#[pyclass(frozen, name = "FormalContext", module = "symrs.algebra")]
struct PyFormalContext(FormalContext);

#[pymethods]
impl PyFormalContext {
    #[new]
    fn new(objects: usize, attributes: usize, incidence: Vec<(usize, usize)>) -> PyResult<Self> {
        FormalContext::new(objects, attributes, incidence)
            .map(Self)
            .map_err(symrs_error)
    }
    fn concept_lattice(&self, py: Python<'_>) -> PyResult<(PyLattice, Vec<ConceptSets>)> {
        py.detach(|| {
            let result = self
                .0
                .try_concept_lattice(DEFAULT_MAX_CONCEPTS)
                .map_err(symrs_error)?;
            let (order, concepts) = result.into_parts();
            let sets = concepts
                .into_iter()
                .map(|c| {
                    (
                        c.extent.into_iter().collect(),
                        c.intent.into_iter().collect(),
                    )
                })
                .collect();
            Ok((PyLattice(order), sets))
        })
    }
    fn _repr_html_(&self) -> String {
        html::card(
            "Formal context",
            "Objects and attributes for concept analysis",
            &[],
        )
    }
}

type BirkhoffIdeals = (Vec<usize>, Vec<Vec<usize>>);
type ConceptSets = (Vec<usize>, Vec<usize>);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn concept_lattice_rejects_exponential_context() {
        Python::initialize();
        Python::attach(|py| {
            let incidence = (0..13)
                .flat_map(|x| (0..13).filter_map(move |y| (x != y).then_some((x, y))))
                .collect();
            let context = PyFormalContext::new(13, 13, incidence).unwrap();
            let err = context.concept_lattice(py).err().unwrap();
            assert!(err.is_instance_of::<pyo3::exceptions::PyValueError>(py));
        });
    }
}
