//! Exact reversible chains, tree likelihoods, and Fourier-coordinate quartet geometry.

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyModule;
use symrs::GroebnerLimits;
use symrs_bio::phylogenetics::{
    DnaMatrix, DnaModel, GroupModel, LikelihoodTree, QuartetSplit, ReversibleDna,
    identifiable_cfn_split,
};

use crate::algebra::PyPolynomial;
use crate::coerce::{Rows, Scalar, rational, scalars, wrap_exprs};
use crate::core::PyExpr;
use crate::display::svg;
use crate::support::symrs_error;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyDnaModel>()?;
    module.add_class::<PyReversibleDna>()?;
    module.add_class::<PyLikelihoodTree>()?;
    module.add_class::<PyGroupModel>()?;
    module.add_class::<PyQuartetSplit>()?;
    module.add_class::<PyGroebnerLimits>()?;
    module.add_function(wrap_pyfunction!(py_identifiable_cfn_split, module)?)
}

/// An exact nucleotide substitution model with absolute (not unit-clock) rates.
#[pyclass(frozen, name = "DnaModel", module = "symrs.bio.phylogenetics")]
struct PyDnaModel(DnaModel);

#[pymethods]
impl PyDnaModel {
    /// Uses the same off-diagonal rate for every pair of states.
    #[staticmethod]
    fn jc69(rate: Scalar) -> Self {
        Self(DnaModel::Jc69 { rate: rate.0 })
    }

    /// Uses separate off-diagonal transition and transversion rates.
    #[staticmethod]
    fn k80(transition: Scalar, transversion: Scalar) -> Self {
        Self(DnaModel::K80 {
            transition: transition.0,
            transversion: transversion.0,
        })
    }

    /// Uses one exchangeability and frequency weights in A, C, G, T order.
    #[staticmethod]
    fn f81(weights: [Scalar; 4], exchangeability: Scalar) -> Self {
        Self(DnaModel::F81 {
            weights: weights.map(|value| value.0),
            exchangeability: exchangeability.0,
        })
    }

    /// Sets the transition exchangeability to kappa times the transversion exchangeability.
    #[staticmethod]
    fn hky85(weights: [Scalar; 4], kappa: Scalar, transversion: Scalar) -> Self {
        Self(DnaModel::Hky85 {
            weights: weights.map(|value| value.0),
            kappa: kappa.0,
            transversion: transversion.0,
        })
    }

    /// Uses separate purine, pyrimidine, and transversion exchangeabilities.
    #[staticmethod]
    fn tn93(
        weights: [Scalar; 4],
        purine: Scalar,
        pyrimidine: Scalar,
        transversion: Scalar,
    ) -> Self {
        Self(DnaModel::Tn93 {
            weights: weights.map(|value| value.0),
            purine: purine.0,
            pyrimidine: pyrimidine.0,
            transversion: transversion.0,
        })
    }

    /// Uses symmetric exchangeabilities in AC, AG, AT, CG, CT, GT order.
    #[staticmethod]
    fn gtr(weights: [Scalar; 4], exchangeabilities: [Scalar; 6]) -> Self {
        Self(DnaModel::Gtr {
            weights: weights.map(|value| value.0),
            exchangeabilities: exchangeabilities.map(|value| value.0),
        })
    }

    /// Normalizes positive frequency weights and constructs the reversible chain.
    fn build(&self, py: Python<'_>) -> PyResult<PyReversibleDna> {
        py.detach(|| self.0.clone().build())
            .map(PyReversibleDna)
            .map_err(symrs_error)
    }
}

/// A reversible four-state chain. Its rows and columns are ordered A, C, G, T.
#[pyclass(frozen, name = "ReversibleDna", module = "symrs.bio.phylogenetics")]
struct PyReversibleDna(ReversibleDna);

#[pymethods]
impl PyReversibleDna {
    #[getter]
    fn stationary(&self) -> Vec<PyExpr> {
        wrap_exprs(self.0.stationary().iter().cloned())
    }

    fn generator(&self, py: Python<'_>) -> Rows {
        dna_rows(py.detach(|| self.0.generator()))
    }

    fn balance_residuals(&self, py: Python<'_>) -> Rows {
        dna_rows(py.detach(|| self.0.balance_residuals()))
    }

    /// Returns the stationary expected number of jumps, not the mismatch probability.
    fn expected_substitutions(&self, py: Python<'_>, time: Scalar) -> PyExpr {
        PyExpr::from_expr(py.detach(|| self.0.expected_substitutions(&time.0)))
    }

    /// Returns the exact transition matrix, with the starting state on the row axis.
    fn transition(&self, py: Python<'_>, time: Scalar) -> PyResult<Rows> {
        py.detach(|| self.0.transition(&time.0))
            .map(dna_rows)
            .map_err(symrs_error)
    }

    /// Returns the Laplace transform (s I - Q)^(-1) of the transition matrix.
    fn transition_resolvent(&self, py: Python<'_>, laplace: Scalar) -> PyResult<Rows> {
        py.detach(|| self.0.transition_resolvent(&laplace.0))
            .map(dna_rows)
            .map_err(symrs_error)
    }
}

/// A rooted likelihood tree for the two- and four-state model alphabets.
#[pyclass(frozen, name = "LikelihoodTree", module = "symrs.bio.phylogenetics")]
struct PyLikelihoodTree(Tree);

enum Tree {
    Two(LikelihoodTree<2>),
    Four(LikelihoodTree<4>),
}

#[pymethods]
impl PyLikelihoodTree {
    /// Creates a leaf with one observation likelihood per state (two or four).
    /// Use all ones for an unobserved leaf.
    #[staticmethod]
    fn leaf(observation: Vec<Scalar>) -> PyResult<Self> {
        let tree = match observation.as_slice() {
            [a, b] => Tree::Two(LikelihoodTree::Leaf([a.0.clone(), b.0.clone()])),
            [a, b, c, d] => Tree::Four(LikelihoodTree::Leaf([
                a.0.clone(),
                b.0.clone(),
                c.0.clone(),
                d.0.clone(),
            ])),
            _ => {
                return Err(PyValueError::new_err(
                    "observation must have 2 or 4 entries",
                ));
            }
        };
        Ok(Self(tree))
    }

    /// Combines children and their row-oriented kernels with a shared alphabet of 2 or 4 states.
    #[staticmethod]
    #[pyo3(signature = (children, *, states))]
    fn branch(
        py: Python<'_>,
        children: Vec<(Bound<'_, PyAny>, Py<Self>)>,
        states: usize,
    ) -> PyResult<Self> {
        let tree = match states {
            2 => Tree::Two(likelihood_branch(py, &children, |tree| match tree {
                Tree::Two(tree) => Some(tree),
                Tree::Four(_) => None,
            })?),
            4 => Tree::Four(likelihood_branch(py, &children, |tree| match tree {
                Tree::Four(tree) => Some(tree),
                Tree::Two(_) => None,
            })?),
            _ => return Err(PyValueError::new_err("states must be 2 or 4")),
        };
        Ok(Self(tree))
    }

    #[getter]
    fn states(&self) -> usize {
        match &self.0 {
            Tree::Two(_) => 2,
            Tree::Four(_) => 4,
        }
    }

    /// Computes the exact sum-product likelihood at a single site.
    fn site_likelihood(&self, root_distribution: &Bound<'_, PyAny>) -> PyResult<PyExpr> {
        match &self.0 {
            Tree::Two(tree) => site_likelihood(tree, root_distribution),
            Tree::Four(tree) => site_likelihood(tree, root_distribution),
        }
    }

    fn _repr_svg_(&self, py: Python<'_>) -> String {
        py.detach(|| match &self.0 {
            Tree::Two(tree) => likelihood_tree_svg(tree),
            Tree::Four(tree) => likelihood_tree_svg(tree),
        })
    }
}

/// A group-based Fourier model; four-state coordinates encode A, C, G, T as 0, 1, 2, 3.
#[pyclass(
    eq,
    eq_int,
    from_py_object,
    frozen,
    name = "GroupModel",
    module = "symrs.bio.phylogenetics"
)]
#[derive(Clone, Copy, PartialEq, Eq)]
enum PyGroupModel {
    Cfn,
    Jc69,
    K80,
    K3p,
}

#[pymethods]
impl PyGroupModel {
    #[getter]
    fn states(&self) -> u8 {
        GroupModel::from(*self).states()
    }

    /// Applies the tensorized Walsh transform.
    fn forward(&self, py: Python<'_>, probabilities: Vec<Scalar>) -> PyResult<Vec<PyExpr>> {
        let model = GroupModel::from(*self);
        py.detach(move || model.forward(&scalars(probabilities)))
            .map(wrap_exprs)
            .map_err(symrs_error)
    }

    /// Inverts the tensorized Walsh transform.
    fn inverse(&self, py: Python<'_>, coordinates: Vec<Scalar>) -> PyResult<Vec<PyExpr>> {
        let model = GroupModel::from(*self);
        py.detach(move || model.inverse(&scalars(coordinates)))
            .map(wrap_exprs)
            .map_err(symrs_error)
    }
}

/// An unrooted split of four labeled leaves into two pairs.
#[pyclass(
    eq,
    eq_int,
    from_py_object,
    frozen,
    name = "QuartetSplit",
    module = "symrs.bio.phylogenetics"
)]
#[derive(Clone, Copy, PartialEq, Eq)]
enum PyQuartetSplit {
    AbCd,
    AcBd,
    AdBc,
}

#[pymethods]
impl PyQuartetSplit {
    /// Returns the normalized Fourier-coordinate monomial for a four-character index.
    fn monomial(&self, model: PyGroupModel, index: [u8; 4]) -> PyResult<PyExpr> {
        QuartetSplit::from(*self)
            .monomial(model.into(), index)
            .map(PyExpr::from_expr)
            .map_err(symrs_error)
    }

    /// Eliminates the edge parameters to return a reduced lex basis on the chosen panel.
    #[pyo3(signature = (model, indices, limits = None))]
    fn invariants(
        &self,
        py: Python<'_>,
        model: PyGroupModel,
        indices: Vec<[u8; 4]>,
        limits: Option<&PyGroebnerLimits>,
    ) -> PyResult<Vec<PyPolynomial>> {
        let split = QuartetSplit::from(*self);
        let limits = limits.map_or_else(GroebnerLimits::default, |value| value.0);
        py.detach(move || {
            split
                .invariants(model.into(), &indices, limits)
                .map_err(symrs_error)?
                .into_iter()
                .map(|polynomial| {
                    let ring = polynomial.variables().to_vec();
                    PyPolynomial::from_polynomial(polynomial, ring)
                })
                .collect()
        })
    }
}

/// Native work limits for exact quartet invariant elimination.
#[pyclass(frozen, name = "GroebnerLimits", module = "symrs.bio.phylogenetics")]
struct PyGroebnerLimits(GroebnerLimits);

#[pymethods]
impl PyGroebnerLimits {
    #[new]
    #[pyo3(signature = (*, max_generators = None, max_variables = None, max_critical_pairs = None,
        max_reduction_steps = None, max_terms_per_polynomial = None, max_total_basis_terms = None,
        max_coefficient_bits = None))]
    fn new(
        max_generators: Option<usize>,
        max_variables: Option<usize>,
        max_critical_pairs: Option<usize>,
        max_reduction_steps: Option<usize>,
        max_terms_per_polynomial: Option<usize>,
        max_total_basis_terms: Option<usize>,
        max_coefficient_bits: Option<u64>,
    ) -> Self {
        let defaults = GroebnerLimits::default();
        Self(GroebnerLimits {
            max_generators: max_generators.unwrap_or(defaults.max_generators),
            max_variables: max_variables.unwrap_or(defaults.max_variables),
            max_critical_pairs: max_critical_pairs.unwrap_or(defaults.max_critical_pairs),
            max_reduction_steps: max_reduction_steps.unwrap_or(defaults.max_reduction_steps),
            max_terms_per_polynomial: max_terms_per_polynomial
                .unwrap_or(defaults.max_terms_per_polynomial),
            max_total_basis_terms: max_total_basis_terms.unwrap_or(defaults.max_total_basis_terms),
            max_coefficient_bits: max_coefficient_bits.unwrap_or(defaults.max_coefficient_bits),
        })
    }

    #[getter]
    fn max_generators(&self) -> usize {
        self.0.max_generators
    }

    #[getter]
    fn max_variables(&self) -> usize {
        self.0.max_variables
    }

    #[getter]
    fn max_critical_pairs(&self) -> usize {
        self.0.max_critical_pairs
    }

    #[getter]
    fn max_reduction_steps(&self) -> usize {
        self.0.max_reduction_steps
    }

    #[getter]
    fn max_terms_per_polynomial(&self) -> usize {
        self.0.max_terms_per_polynomial
    }

    #[getter]
    fn max_total_basis_terms(&self) -> usize {
        self.0.max_total_basis_terms
    }

    #[getter]
    fn max_coefficient_bits(&self) -> u64 {
        self.0.max_coefficient_bits
    }
}

/// Identifies a split from the six exact pair correlations AB, AC, AD, BC, BD, CD.
#[pyfunction(name = "identifiable_cfn_split")]
fn py_identifiable_cfn_split(
    py: Python<'_>,
    pairs: [Bound<'_, PyAny>; 6],
) -> PyResult<Option<PyQuartetSplit>> {
    let [ab, ac, ad, bc, bd, cd] = pairs;
    let pairs = [
        rational(&ab)?,
        rational(&ac)?,
        rational(&ad)?,
        rational(&bc)?,
        rational(&bd)?,
        rational(&cd)?,
    ];
    Ok(py.detach(|| identifiable_cfn_split(&pairs)).map(Into::into))
}

impl From<PyGroupModel> for GroupModel {
    fn from(value: PyGroupModel) -> Self {
        match value {
            PyGroupModel::Cfn => Self::Cfn,
            PyGroupModel::Jc69 => Self::Jc69,
            PyGroupModel::K80 => Self::K80,
            PyGroupModel::K3p => Self::K3p,
        }
    }
}

impl From<PyQuartetSplit> for QuartetSplit {
    fn from(value: PyQuartetSplit) -> Self {
        match value {
            PyQuartetSplit::AbCd => Self::AbCd,
            PyQuartetSplit::AcBd => Self::AcBd,
            PyQuartetSplit::AdBc => Self::AdBc,
        }
    }
}

impl From<QuartetSplit> for PyQuartetSplit {
    fn from(value: QuartetSplit) -> Self {
        match value {
            QuartetSplit::AbCd => Self::AbCd,
            QuartetSplit::AcBd => Self::AcBd,
            QuartetSplit::AdBc => Self::AdBc,
        }
    }
}

fn likelihood_tree_svg<const N: usize>(root: &LikelihoodTree<N>) -> String {
    let mut nodes = Vec::new();
    let mut pending = vec![(root, None)];
    while let Some((tree, parent)) = pending.pop() {
        let index = nodes.len();
        let label = match tree {
            LikelihoodTree::Leaf(_) if parent.is_none() => "Root (leaf)",
            LikelihoodTree::Leaf(_) => "Leaf",
            LikelihoodTree::Branch(children) => {
                pending.extend(children.iter().rev().map(|(_, child)| (child, Some(index))));
                if parent.is_none() { "Root" } else { "Branch" }
            }
        };
        nodes.push((label.to_owned(), parent));
    }
    svg::tree_svg(&format!("LikelihoodTree ({N} states)"), &nodes)
}

fn dna_rows(matrix: DnaMatrix) -> Rows {
    matrix.into_iter().map(wrap_exprs).collect()
}

fn likelihood_branch<const N: usize>(
    py: Python<'_>,
    children: &[(Bound<'_, PyAny>, Py<PyLikelihoodTree>)],
    subtree: impl Fn(&Tree) -> Option<&LikelihoodTree<N>>,
) -> PyResult<LikelihoodTree<N>> {
    let children = children
        .iter()
        .map(|(matrix, child)| {
            let child = subtree(&child.get().0).ok_or_else(|| {
                PyValueError::new_err(format!(
                    "child tree must use the branch alphabet of {N} states"
                ))
            })?;
            let kernel = matrix
                .extract::<[[Scalar; N]; N]>()?
                .map(|row| row.map(|entry| entry.0));
            Ok((kernel, child))
        })
        .collect::<PyResult<Vec<_>>>()?;
    Ok(py.detach(move || {
        LikelihoodTree::Branch(
            children
                .into_iter()
                .map(|(kernel, child)| (kernel, child.clone()))
                .collect(),
        )
    }))
}

fn site_likelihood<const N: usize>(
    tree: &LikelihoodTree<N>,
    root_distribution: &Bound<'_, PyAny>,
) -> PyResult<PyExpr> {
    let root = root_distribution
        .extract::<[Scalar; N]>()?
        .map(|entry| entry.0);
    Ok(PyExpr::from_expr(
        root_distribution
            .py()
            .detach(|| tree.site_likelihood(&root)),
    ))
}
