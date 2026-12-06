//! Exact rooted-tree, B-series, shuffle, and Birkhoff bindings.

use std::borrow::Borrow;
use std::cell::RefCell;
use std::collections::BTreeMap;
use std::hash::{Hash, Hasher};

use num_bigint::BigInt;
use num_rational::BigRational;
use pyo3::{
    prelude::*,
    types::{PyDict, PyTuple},
};
use symrs::math::hopf::{
    HopfError, HopfLimits,
    bseries::{BSeries, RungeKuttaTableau},
    core::{GradedConnectedHopf, HopfBudget, HopfElement},
    decorated::{
        BirkhoffDecomposition, DecoratedConnesKreimer, DecoratedForest, DecoratedTree,
        RenormalizationError, RotaBaxterTarget, birkhoff_decompose as decompose,
    },
    rooted_trees::{RootedTree, Tree, enumerate_rooted_trees},
    shuffle::{ShuffleAlgebra, Word},
};
use symrs_algebra::RationalFunction;
use thiserror::Error;

use crate::coerce::{Scalar, fraction, rational, scalars};
use crate::core::{PyExpr, latex::inline_math};
use crate::display::{html, svg};
use crate::support::symrs_error;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyHopfRootedTree>()?;
    module.add_class::<PyRungeKuttaTableau>()?;
    module.add_class::<PyBSeries>()?;
    module.add_class::<PyDecoratedTree>()?;
    module.add_class::<PyBirkhoffDecomposition>()?;
    module.add_function(wrap_pyfunction!(shuffle_product, module)?)?;
    module.add_function(wrap_pyfunction!(birkhoff_decompose, module)?)?;
    Ok(())
}

/// An unlabeled nonplanar rooted tree in the Hopf basis.
#[pyclass(frozen, eq, hash, name = "HopfRootedTree", module = "symrs.algebra")]
#[derive(PartialEq, Eq, PartialOrd, Ord)]
struct PyHopfRootedTree(RootedTree);

#[pymethods]
impl PyHopfRootedTree {
    #[new]
    #[pyo3(signature = (children=Vec::new()))]
    fn new(children: Vec<PyRef<'_, Self>>) -> PyResult<Self> {
        check_tree_order(children.iter().map(|child| child.0.order()))?;
        Ok(Self(RootedTree::new(
            children.iter().map(|child| child.0.clone()),
        )))
    }

    /// Enumerate each tree of order at most `max_order` exactly once.
    #[staticmethod]
    fn through_order(py: Python<'_>, max_order: usize) -> PyResult<Vec<Self>> {
        let trees = py
            .detach(|| enumerate_rooted_trees(max_order, HopfLimits::default()))
            .map_err(symrs_error)?;
        Ok(trees.into_iter().flatten().map(Self).collect())
    }

    #[getter]
    fn order(&self) -> usize {
        self.0.order()
    }

    #[getter]
    fn children(&self) -> Vec<Self> {
        self.0.children().cloned().map(Self).collect()
    }

    #[getter]
    fn tree_factorial(&self) -> BigInt {
        self.0.tree_factorial()
    }

    #[getter]
    fn symmetry_factor(&self) -> BigInt {
        self.0.symmetry_factor()
    }

    fn _repr_latex_(&self) -> String {
        inline_math(&format!(
            r"|t|={}\quad t!={}\quad \sigma(t)={}",
            self.0.order(),
            self.0.tree_factorial(),
            self.0.symmetry_factor(),
        ))
    }

    fn _repr_svg_(&self) -> String {
        tree_svg("Rooted tree", &self.0, |_, _| String::new())
    }
}

/// Exact Runge–Kutta tableau with optional time nodes satisfying `c = A 1`.
/// Coefficients are formal rational functions; removable-pole guards are not retained.
#[pyclass(frozen, name = "RungeKuttaTableau", module = "symrs.algebra")]
struct PyRungeKuttaTableau {
    inner: RungeKuttaTableau,
    stages: usize,
}

#[pymethods]
impl PyRungeKuttaTableau {
    #[new]
    #[pyo3(signature = (a, b, c=None))]
    fn new(
        py: Python<'_>,
        a: Vec<Vec<Scalar>>,
        b: Vec<Scalar>,
        c: Option<Vec<Scalar>>,
    ) -> PyResult<Self> {
        let a: Vec<_> = a.into_iter().map(scalars).collect();
        let b = scalars(b);
        let c = c.map(scalars);
        let limits = HopfLimits::default();
        let inner = py
            .detach(|| match c {
                Some(c) => RungeKuttaTableau::from_tableau(&a, &b, &c, limits),
                None => RungeKuttaTableau::new(&a, &b, limits),
            })
            .map_err(symrs_error)?;
        Ok(Self {
            inner,
            stages: b.len(),
        })
    }

    /// Compute the elementary weights of the tableau through `max_order`.
    fn b_series(&self, py: Python<'_>, max_order: usize) -> PyResult<PyBSeries> {
        wrap_series(py.detach(|| self.inner.b_series(max_order, HopfLimits::default())))
    }

    /// Nonzero symplecticity residuals, indexed by zero-based stage pairs.
    fn symplectic_conditions(&self, py: Python<'_>) -> PyResult<BTreeMap<(usize, usize), PyExpr>> {
        py.detach(|| {
            let result = self.inner.symplectic_conditions(HopfLimits::default());
            expr_map(result.map_err(symrs_error)?)
        })
    }

    fn _repr_latex_(&self) -> String {
        inline_math(&format!(r"\operatorname{{RK}}(A,b)\quad s={}", self.stages))
    }
}

/// A truncated exact B-series with coefficients in the formal rational-function field.
/// Removable-pole guards are not retained.
#[pyclass(frozen, eq, name = "BSeries", module = "symrs.algebra")]
#[derive(PartialEq, Eq)]
struct PyBSeries(BSeries);

#[pymethods]
impl PyBSeries {
    #[staticmethod]
    fn from_coefficients(
        py: Python<'_>,
        max_order: usize,
        coefficients: &Bound<'_, PyDict>,
    ) -> PyResult<Self> {
        let limits = HopfLimits::default();
        let mut budget = HopfBudget::new(limits);
        let weights = dict_entries(coefficients, &mut budget)?
            .map(|(key, value)| {
                let tree = key.extract::<PyRef<'_, PyHopfRootedTree>>()?;
                let scalar = value.extract::<Scalar>()?;
                Ok((tree.0.clone(), scalar.0))
            })
            .collect::<PyResult<Vec<_>>>()?;
        wrap_series(py.detach(|| BSeries::from_coefficients(max_order, weights, limits)))
    }

    #[staticmethod]
    fn identity(max_order: usize) -> PyResult<Self> {
        wrap_series(BSeries::identity(max_order, HopfLimits::default()))
    }

    #[staticmethod]
    fn exact_flow(py: Python<'_>, max_order: usize) -> PyResult<Self> {
        wrap_series(py.detach(|| BSeries::exact_flow(max_order, HopfLimits::default())))
    }

    #[getter]
    fn max_order(&self) -> usize {
        self.0.max_order()
    }

    /// Return zero for an absent weight, or None outside the known truncation.
    fn coefficient(&self, py: Python<'_>, tree: &PyHopfRootedTree) -> PyResult<Option<PyExpr>> {
        py.detach(|| {
            let weight = self.0.coefficient(&tree.0);
            weight.as_ref().map(coefficient_expr).transpose()
        })
    }

    /// Nonzero weights in canonical tree order.
    fn terms(&self, py: Python<'_>) -> PyResult<TreeWeights> {
        py.detach(|| {
            let weights = self.0.terms();
            expr_map(weights.map(|(tree, weight)| (PyHopfRootedTree(tree.clone()), weight)))
        })
    }

    /// Compose two series, applying `inner` first, through their common order.
    fn compose(&self, py: Python<'_>, inner: &Self) -> PyResult<Self> {
        wrap_series(py.detach(|| self.0.compose(&inner.0, HopfLimits::default())))
    }

    fn inverse(&self, py: Python<'_>) -> PyResult<Self> {
        wrap_series(py.detach(|| self.0.inverse(HopfLimits::default())))
    }

    /// Nonzero exact-flow residuals `a(t) - 1/t!` through the truncation.
    fn order_conditions(&self, py: Python<'_>) -> PyResult<TreeWeights> {
        py.detach(|| tree_weights(self.0.order_conditions(HopfLimits::default())))
    }

    /// Nonzero modified-vector-field weights through the truncation.
    fn modified_equation(&self, py: Python<'_>) -> PyResult<TreeWeights> {
        py.detach(|| tree_weights(self.0.modified_equation(HopfLimits::default())))
    }

    fn symplectic_conditions(&self, py: Python<'_>) -> PyResult<TreePairWeights> {
        py.detach(|| {
            let weights = self.0.symplectic_conditions(HopfLimits::default());
            let pairs = weights.map_err(symrs_error)?.into_iter();
            expr_map(pairs.map(|((left, right), weight)| {
                let pair = (PyHopfRootedTree(left), PyHopfRootedTree(right));
                (pair, weight)
            }))
        })
    }

    fn reversibility_conditions(&self, py: Python<'_>) -> PyResult<TreeWeights> {
        py.detach(|| tree_weights(self.0.reversibility_conditions(HopfLimits::default())))
    }

    fn _repr_latex_(&self) -> String {
        let n = self.0.max_order();
        inline_math(&format!(
            r"y+\sum_{{1\leq|t|\leq {n}}}\frac{{h^{{|t|}}a(t)}}{{\sigma(t)}}F(t)+O(h^{{{}}})",
            n + 1,
        ))
    }
}

/// A canonical nonplanar tree with string labels on nodes and edges.
#[pyclass(frozen, eq, hash, name = "DecoratedTree", module = "symrs.algebra")]
#[derive(PartialEq, Eq)]
struct PyDecoratedTree(DecoratedTree<String, String>);

#[pymethods]
impl PyDecoratedTree {
    #[new]
    #[pyo3(signature = (label, branches=Vec::new()))]
    fn new(label: String, branches: Vec<(String, PyRef<'_, Self>)>) -> PyResult<Self> {
        check_tree_order(branches.iter().map(|(_, tree)| tree.0.order()))?;
        Ok(Self(DecoratedTree::with_labels(
            label,
            branches
                .into_iter()
                .map(|(edge, tree)| (edge, tree.0.clone())),
        )))
    }

    #[getter]
    fn label(&self) -> &str {
        self.0.node()
    }

    #[getter]
    fn branches(&self) -> Vec<(String, Self)> {
        self.0
            .branches()
            .iter()
            .map(|(edge, tree)| (edge.clone(), Self(tree.clone())))
            .collect()
    }

    #[getter]
    fn order(&self) -> usize {
        self.0.order()
    }

    fn _repr_html_(&self) -> String {
        html::card(
            "Decorated rooted tree",
            self.0.node(),
            &[("Vertices", self.0.order().to_string())],
        )
    }

    fn _repr_svg_(&self) -> String {
        tree_svg("Decorated rooted tree", &self.0, |node, edge| match edge {
            Some(edge) => format!("{edge} → {node}"),
            None => node.clone(),
        })
    }
}

/// Preparation and minimal-subtraction characters evaluated on a decorated tree.
#[pyclass(frozen, name = "BirkhoffDecomposition", module = "symrs.algebra")]
struct PyBirkhoffDecomposition(BirkhoffDecomposition<Laurent>);

#[pymethods]
impl PyBirkhoffDecomposition {
    #[getter]
    fn preparation(&self, py: Python<'_>) -> PyResult<LaurentCoefficients> {
        laurent_coefficients(py, &self.0.preparation)
    }

    #[getter]
    fn counterterm(&self, py: Python<'_>) -> PyResult<LaurentCoefficients> {
        laurent_coefficients(py, &self.0.counterterm)
    }

    #[getter]
    fn renormalized(&self, py: Python<'_>) -> PyResult<LaurentCoefficients> {
        laurent_coefficients(py, &self.0.renormalized)
    }

    fn _repr_html_(&self) -> String {
        html::card(
            "Birkhoff decomposition",
            "Minimal subtraction: strictly negative powers",
            &[
                ("Preparation", laurent_summary(&self.0.preparation)),
                ("Counterterm", laurent_summary(&self.0.counterterm)),
                ("Renormalized", laurent_summary(&self.0.renormalized)),
            ],
        )
    }
}

/// Shuffle two words, retaining multiplicities. Letters lie in `range(alphabet_size)`.
#[pyfunction(signature = (left, right, *, alphabet_size))]
fn shuffle_product<'py>(
    py: Python<'py>,
    left: Vec<usize>,
    right: Vec<usize>,
    alphabet_size: usize,
) -> PyResult<Bound<'py, PyDict>> {
    let result = py
        .detach(|| {
            ShuffleAlgebra::new(alphabet_size).multiply_basis(
                &Word::new(left),
                &Word::new(right),
                &mut HopfBudget::new(HopfLimits::default()),
            )
        })
        .map_err(symrs_error)?;
    let coefficients = PyDict::new(py);
    for (word, multiplicity) in result.terms() {
        let key = PyTuple::new(py, word.letters().iter().copied())?;
        coefficients.set_item(key, fraction(py, multiplicity)?)?;
    }
    Ok(coefficients)
}

/// Decompose a decorated-tree character with finite exact Laurent coefficients.
/// `bare` must supply values for all connected factors visited by the recursion;
/// products of trees are evaluated multiplicatively.
#[pyfunction]
fn birkhoff_decompose(
    py: Python<'_>,
    tree: &PyDecoratedTree,
    bare: &Bound<'_, PyDict>,
) -> PyResult<PyBirkhoffDecomposition> {
    let limits = HopfLimits::default();
    let mut budget = HopfBudget::new(limits);
    let bare = bare_values(bare, &mut budget)?;
    py.detach(|| {
        let target = PolePart(RefCell::new(budget));
        decompose(
            &DecoratedConnesKreimer::new(),
            &HopfElement::basis(DecoratedForest::singleton(tree.0.clone())),
            &target,
            |forest| forest_value(forest, &bare, &target),
            limits,
        )
    })
    .map(PyBirkhoffDecomposition)
    .map_err(|error| match error {
        RenormalizationError::Hopf(error) => symrs_error(error),
        RenormalizationError::Target(error) => symrs_error(error),
    })
}

impl Hash for PyHopfRootedTree {
    fn hash<H: Hasher>(&self, state: &mut H) {
        hash_tree(&self.0, state);
    }
}

impl Hash for PyDecoratedTree {
    fn hash<H: Hasher>(&self, state: &mut H) {
        hash_tree(&self.0, state);
    }
}

fn hash_tree<N: Hash, E: Hash>(tree: &Tree<N, E>, state: &mut impl Hasher) {
    tree.node().hash(state);
    tree.branches().len().hash(state);
    for (edge, child) in tree.branches() {
        edge.hash(state);
        hash_tree(child, state);
    }
}

fn check_tree_order(orders: impl Iterator<Item = usize>) -> PyResult<()> {
    let order = orders.fold(1, usize::saturating_add);
    HopfBudget::new(HopfLimits::default())
        .check_degree(order)
        .map_err(symrs_error)
}

fn tree_svg<N, E>(
    title: &str,
    tree: &Tree<N, E>,
    label: impl Fn(&N, Option<&E>) -> String,
) -> String {
    let mut nodes = Vec::with_capacity(tree.order());
    let mut pending = vec![(tree, None, None)];
    while let Some((tree, parent, edge)) = pending.pop() {
        let index = nodes.len();
        nodes.push((label(tree.node(), edge), parent));
        for (edge, child) in tree.branches().iter().rev() {
            pending.push((child, Some(index), Some(edge)));
        }
    }
    svg::tree_svg(title, &nodes)
}

fn wrap_series(series: Result<BSeries, HopfError>) -> PyResult<PyBSeries> {
    series.map(PyBSeries).map_err(symrs_error)
}

fn tree_weights(
    weights: Result<BTreeMap<RootedTree, RationalFunction>, HopfError>,
) -> PyResult<TreeWeights> {
    let pairs = weights.map_err(symrs_error)?.into_iter();
    expr_map(pairs.map(|(tree, weight)| (PyHopfRootedTree(tree), weight)))
}

fn expr_map<K: Ord, C: Borrow<RationalFunction>>(
    weights: impl IntoIterator<Item = (K, C)>,
) -> PyResult<BTreeMap<K, PyExpr>> {
    weights
        .into_iter()
        .map(|(key, weight)| Ok((key, coefficient_expr(weight.borrow())?)))
        .collect()
}

fn coefficient_expr(weight: &RationalFunction) -> PyResult<PyExpr> {
    weight.to_expr().map(PyExpr::from_expr).map_err(symrs_error)
}

fn laurent_summary(series: &Laurent) -> String {
    const PREVIEW_TERMS: usize = 16;
    if series.is_empty() {
        return "0".into();
    }
    let mut terms: Vec<_> = series
        .terms()
        .take(PREVIEW_TERMS)
        .map(|(power, coefficient)| format!("ε^{power}: {coefficient}"))
        .collect();
    if series.len() > PREVIEW_TERMS {
        terms.push(format!("… ({} more)", series.len() - PREVIEW_TERMS));
    }
    terms.join("; ")
}

fn laurent_coefficients(py: Python<'_>, series: &Laurent) -> PyResult<LaurentCoefficients> {
    series
        .terms()
        .map(|(&power, coefficient)| Ok((power, fraction(py, coefficient)?)))
        .collect()
}

fn bare_values(bare: &Bound<'_, PyDict>, budget: &mut HopfBudget) -> PyResult<BareCharacter> {
    dict_entries(bare, budget)?
        .map(|(key, value)| {
            let tree = key.extract::<PyRef<'_, PyDecoratedTree>>()?;
            let series = dict_entries(value.cast::<PyDict>()?, budget)?
                .map(|(power, coefficient)| Ok((power.extract::<i32>()?, rational(&coefficient)?)))
                .collect::<PyResult<Laurent>>()?;
            Ok((tree.0.clone(), series))
        })
        .collect()
}

fn dict_entries<'py>(
    dict: &Bound<'py, PyDict>,
    budget: &mut HopfBudget,
) -> PyResult<impl Iterator<Item = (Bound<'py, PyAny>, Bound<'py, PyAny>)> + use<'py>> {
    budget.spend(dict.len()).map_err(symrs_error)?;
    budget.check_terms(dict.len()).map_err(symrs_error)?;
    // Scalar coercion can execute Python code that mutates the input dictionary.
    Ok(dict.copy()?.into_iter())
}

fn forest_value(
    forest: &DecoratedForest<String, String>,
    bare: &BareCharacter,
    target: &PolePart,
) -> Result<Laurent, LaurentError> {
    forest
        .trees()
        .iter()
        .try_fold(target.one()?, |product, tree| {
            let term = bare
                .get(tree)
                .ok_or_else(|| LaurentError::MissingBare(tree.node().clone()))?;
            target.multiply(&product, term)
        })
}

// The recursion owns its Hopf budget; coefficient work also needs its own bound.
struct PolePart(RefCell<HopfBudget>);

impl RotaBaxterTarget for PolePart {
    type Value = Laurent;
    type Error = LaurentError;

    fn zero(&self) -> Result<Laurent, LaurentError> {
        Ok(Laurent::new())
    }

    fn one(&self) -> Result<Laurent, LaurentError> {
        Ok(Laurent::basis(0))
    }

    fn add(&self, left: &Laurent, right: &Laurent) -> Result<Laurent, LaurentError> {
        let mut budget = self.0.borrow_mut();
        budget.spend(left.len() + right.len())?;
        let mut sum = left.clone();
        for (&power, coefficient) in right.terms() {
            sum.add_term(power, coefficient.clone());
            budget.check_terms(sum.len())?;
        }
        Ok(sum)
    }

    fn multiply(&self, left: &Laurent, right: &Laurent) -> Result<Laurent, LaurentError> {
        let mut budget = self.0.borrow_mut();
        let mut product = Laurent::new();
        for (&p, a) in left.terms() {
            budget.spend(right.len())?;
            for (&q, b) in right.terms() {
                let power = p.checked_add(q).ok_or(LaurentError::ExponentOverflow)?;
                product.add_term(power, a * b);
                budget.check_terms(product.len())?;
            }
        }
        Ok(product)
    }

    fn scale(&self, series: &Laurent, scalar: &BigRational) -> Result<Laurent, LaurentError> {
        self.0.borrow_mut().spend(series.len())?;
        Ok(series
            .terms()
            .map(|(&power, coefficient)| (power, scalar * coefficient))
            .collect())
    }

    fn project(&self, series: &Laurent) -> Result<Laurent, LaurentError> {
        self.0.borrow_mut().spend(series.len())?;
        let poles = series.terms().take_while(|&(&power, _)| power < 0);
        Ok(poles
            .map(|(&power, coefficient)| (power, coefficient.clone()))
            .collect())
    }
}

#[derive(Debug, Error)]
enum LaurentError {
    #[error(transparent)]
    Limit(#[from] HopfError),
    #[error("Laurent exponent does not fit in i32")]
    ExponentOverflow,
    #[error("missing bare Laurent value for the decorated tree rooted at {0:?}")]
    MissingBare(String),
}

type TreeWeights = BTreeMap<PyHopfRootedTree, PyExpr>;
type TreePairWeights = BTreeMap<(PyHopfRootedTree, PyHopfRootedTree), PyExpr>;
type BareCharacter = BTreeMap<LabeledTree, Laurent>;
type LabeledTree = DecoratedTree<String, String>;
type Laurent = HopfElement<i32>;
type LaurentCoefficients = BTreeMap<i32, Py<PyAny>>;
