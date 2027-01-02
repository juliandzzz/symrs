use std::num::NonZeroUsize;

use num_bigint::{BigInt, BigUint};
use num_rational::BigRational;

use num_traits::{One, Signed, ToPrimitive};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use symrs::{Expr, ExprView};
use symrs_tensor::{
    Grading, Index, Sign, SignedPermutation, SignedPermutationGroup, TensorCanonicalizer,
    TensorFactor, TensorHead, TensorLimits, TensorMetric, TensorProduct, TensorSum, Variance,
    YoungProjector, YoungTableau,
};

use crate::coerce as exact;
use crate::core::PyExpr;
use crate::core::latex::{bmatrix, inline_math, latex, rational_latex, symbol_latex};
use crate::display::html;
use crate::support::symrs_error;

mod calculus;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyVariance>()?;
    module.add_class::<PyGrading>()?;
    module.add_class::<PyIndex>()?;
    module.add_class::<PySignedPermutation>()?;
    module.add_class::<PySignedPermutationGroup>()?;
    module.add_class::<PyYoungTableau>()?;
    module.add_class::<PyYoungProjector>()?;
    module.add_class::<PyTensorHead>()?;
    module.add_class::<PyTensorMetric>()?;
    module.add_class::<PyTensorFactor>()?;
    module.add_class::<PyTensorProduct>()?;
    module.add_class::<PyTensorSum>()?;
    module.add_function(wrap_pyfunction!(canonicalize_tensor_expr, module)?)?;
    calculus::register(module)
}

/// The variance of an abstract-index occurrence or slot.
#[pyclass(
    frozen,
    eq,
    from_py_object,
    name = "Variance",
    module = "symrs.diffgeom"
)]
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum PyVariance {
    Covariant,
    Contravariant,
}

impl From<PyVariance> for Variance {
    fn from(value: PyVariance) -> Self {
        match value {
            PyVariance::Covariant => Self::Covariant,
            PyVariance::Contravariant => Self::Contravariant,
        }
    }
}

impl From<Variance> for PyVariance {
    fn from(value: Variance) -> Self {
        match value {
            Variance::Covariant => Self::Covariant,
            Variance::Contravariant => Self::Contravariant,
        }
    }
}

/// The parity of a homogeneous tensor or derivation.
#[pyclass(frozen, eq, from_py_object, name = "Grading", module = "symrs.tensor")]
#[derive(Clone, Copy, PartialEq, Eq)]
enum PyGrading {
    Bosonic,
    Fermionic,
}

impl From<PyGrading> for Grading {
    fn from(value: PyGrading) -> Self {
        match value {
            PyGrading::Bosonic => Self::Bosonic,
            PyGrading::Fermionic => Self::Fermionic,
        }
    }
}

impl From<Grading> for PyGrading {
    fn from(value: Grading) -> Self {
        match value {
            Grading::Bosonic => Self::Bosonic,
            Grading::Fermionic => Self::Fermionic,
        }
    }
}

/// A named abstract index with a fixed variance.
#[pyclass(frozen, eq, from_py_object, name = "Index", module = "symrs.diffgeom")]
#[derive(Clone, PartialEq, Eq)]
pub(crate) struct PyIndex(Index);

#[pymethods]
impl PyIndex {
    fn _repr_latex_(&self) -> String {
        inline_math(&indexed_latex("{}", std::slice::from_ref(&self.0)))
    }

    #[new]
    fn new(name: String, variance: PyVariance) -> Self {
        Self(Index::new(name, variance.into()))
    }

    /// Construct a lower index.
    #[staticmethod]
    fn covariant(name: String) -> Self {
        Self(Index::covariant(name))
    }

    /// Construct an upper index.
    #[staticmethod]
    fn contravariant(name: String) -> Self {
        Self(Index::contravariant(name))
    }

    /// The index name, or None for a canonical dummy scoped to its product.
    #[getter]
    fn name(&self) -> Option<&str> {
        self.0.name()
    }

    #[getter]
    fn variance(&self) -> PyVariance {
        self.0.variance().into()
    }
}

impl From<Index> for PyIndex {
    fn from(index: Index) -> Self {
        Self(index)
    }
}

impl From<PyIndex> for Index {
    fn from(index: PyIndex) -> Self {
        index.0
    }
}

/// A signed slot permutation: output slot i copies input slot images[i].
#[pyclass(
    frozen,
    eq,
    from_py_object,
    name = "SignedPermutation",
    module = "symrs.diffgeom"
)]
#[derive(Clone, PartialEq, Eq)]
struct PySignedPermutation(SignedPermutation);

#[pymethods]
impl PySignedPermutation {
    fn _repr_latex_(&self) -> String {
        let images = self.0.images();
        let sign = if self.0.sign() == Sign::Positive {
            "+"
        } else {
            "-"
        };
        let mapping = if images.is_empty() {
            "()".to_owned()
        } else {
            bmatrix([
                (0..images.len()).map(|i| i.to_string()).collect::<Vec<_>>(),
                images.iter().map(usize::to_string).collect(),
            ])
        };
        inline_math(&format!("{sign}{mapping}"))
    }

    #[new]
    #[pyo3(signature = (images, sign=1))]
    fn new(images: Vec<usize>, sign: i8) -> PyResult<Self> {
        let sign = match sign {
            1 => Sign::Positive,
            -1 => Sign::Negative,
            _ => return Err(PyValueError::new_err("permutation sign must be +1 or -1")),
        };
        SignedPermutation::new(images, sign)
            .map(Self)
            .map_err(symrs_error)
    }

    /// Return the positive identity on `degree` slots.
    #[staticmethod]
    fn identity(degree: usize) -> Self {
        Self(SignedPermutation::identity(degree))
    }

    /// Output slot `i` copies input slot `images[i]`.
    #[getter]
    fn images(&self) -> Vec<usize> {
        self.0.images().to_vec()
    }

    /// The scalar sign, either +1 or -1.
    #[getter]
    fn sign(&self) -> i8 {
        match self.0.sign() {
            Sign::Positive => 1,
            Sign::Negative => -1,
        }
    }

    /// Return the two-sided inverse.
    fn inverse(&self) -> Self {
        Self(self.0.inverse())
    }

    /// Compose on the left: the image of `i` is `self.images[rhs.images[i]]`.
    fn compose(&self, rhs: &Self) -> PyResult<Self> {
        if self.0.images().len() != rhs.0.images().len() {
            return Err(PyValueError::new_err("permutation degrees must match"));
        }
        Ok(Self(self.0.compose(&rhs.0)))
    }
}

/// A signed permutation group represented by its stabilizer chain.
#[pyclass(frozen, name = "SignedPermutationGroup", module = "symrs.tensor")]
struct PySignedPermutationGroup(SignedPermutationGroup);

#[pymethods]
impl PySignedPermutationGroup {
    fn _repr_html_(&self) -> String {
        html::card(
            "Signed permutation group",
            "Slot symmetries",
            &[
                ("Degree", self.degree().to_string()),
                ("Order", self.0.order().to_string()),
            ],
        )
    }

    #[new]
    fn new(py: Python<'_>, degree: usize, generators: Vec<PySignedPermutation>) -> PyResult<Self> {
        py.detach(|| {
            let generators: Vec<_> = generators
                .into_iter()
                .map(|generator| generator.0)
                .collect();
            SignedPermutationGroup::new(degree, &generators)
        })
        .map(Self)
        .map_err(symrs_error)
    }

    #[getter]
    fn degree(&self) -> usize {
        self.0.degree()
    }

    /// Exact group order, including the sign kernel.
    #[getter]
    fn order(&self) -> BigUint {
        self.0.order()
    }

    /// Test membership of the permutation with its scalar sign.
    fn contains(&self, permutation: &PySignedPermutation) -> bool {
        self.0.contains(&permutation.0)
    }

    /// The natural slot base, not including the terminal sign kernel.
    #[getter]
    fn base(&self) -> Vec<usize> {
        self.0.base().collect()
    }

    /// Generators strong with respect to the slot prefix.
    #[getter]
    fn strong_generators(&self) -> Vec<PySignedPermutation> {
        self.0
            .strong_generators()
            .iter()
            .cloned()
            .map(PySignedPermutation)
            .collect()
    }

    /// Return one representative per image of `level` fixing all earlier slots.
    /// The positive identity is always first.
    fn transversal(&self, level: usize) -> PyResult<Vec<PySignedPermutation>> {
        if level >= self.0.degree() {
            return Err(PyValueError::new_err("transversal level out of range"));
        }
        Ok(self
            .0
            .transversal(level)
            .cloned()
            .map(PySignedPermutation)
            .collect())
    }

    /// Look up the transversal representative sending `level` to `image`, if any.
    fn transporter(&self, level: usize, image: usize) -> Option<PySignedPermutation> {
        self.0
            .transporter(level, image)
            .cloned()
            .map(PySignedPermutation)
    }
}

/// A standard Young tableau with zero-based entries increasing in rows and columns.
#[pyclass(
    frozen,
    eq,
    from_py_object,
    name = "YoungTableau",
    module = "symrs.tensor"
)]
#[derive(Clone, PartialEq, Eq)]
struct PyYoungTableau(YoungTableau);

#[pymethods]
impl PyYoungTableau {
    fn _repr_latex_(&self) -> String {
        let rows = self.0.rows();
        let Some(first) = rows.first() else {
            return inline_math(r"\varnothing");
        };
        let body = rows
            .iter()
            .map(|row| {
                row.iter()
                    .map(usize::to_string)
                    .collect::<Vec<_>>()
                    .join(" & ")
            })
            .collect::<Vec<_>>()
            .join(r" \\ ");
        inline_math(&format!(
            r"\begin{{array}}{{{}}} {body} \end{{array}}",
            "c".repeat(first.len())
        ))
    }

    #[new]
    fn new(rows: Vec<Vec<usize>>) -> PyResult<Self> {
        YoungTableau::new(rows).map(Self).map_err(symrs_error)
    }

    /// Enumerate standard tableaux of the given partition shape.
    #[staticmethod]
    fn standard(py: Python<'_>, shape: Vec<usize>) -> PyResult<Vec<Self>> {
        py.detach(|| YoungTableau::standard(&shape))
            .map(|tableaux| tableaux.into_iter().map(Self).collect())
            .map_err(symrs_error)
    }

    #[getter]
    fn rows(&self) -> Vec<Vec<usize>> {
        self.0.rows().to_vec()
    }

    #[getter]
    fn rank(&self) -> usize {
        self.0.rank()
    }
}

/// The hook-normalized Young projector on an ordered list of named free axes.
/// This projects onto a GL symmetry type, not a metric trace-free component.
#[pyclass(frozen, name = "YoungProjector", module = "symrs.tensor")]
struct PyYoungProjector(YoungProjector);

#[pymethods]
impl PyYoungProjector {
    fn _repr_html_(&self) -> String {
        html::card(
            "Young projector",
            "Projection by signed slot permutations",
            &[
                ("Slots", self.0.slots().join(", ")),
                ("Terms", self.0.term_count().to_string()),
            ],
        )
    }

    #[new]
    #[pyo3(signature = (tableau, slots, *, max_monomial_size=None, max_orbit_steps=None, max_relation_steps=None))]
    fn new(
        py: Python<'_>,
        tableau: PyYoungTableau,
        slots: Vec<String>,
        max_monomial_size: Option<usize>,
        max_orbit_steps: Option<usize>,
        max_relation_steps: Option<usize>,
    ) -> PyResult<Self> {
        let limits = tensor_limits(max_monomial_size, max_orbit_steps, max_relation_steps);
        py.detach(|| YoungProjector::with_limits(tableau.0, slots, limits))
            .map(Self)
            .map_err(symrs_error)
    }

    #[getter]
    fn tableau(&self) -> PyYoungTableau {
        PyYoungTableau(self.0.tableau().clone())
    }

    #[getter]
    fn slots(&self) -> Vec<String> {
        self.0.slots().to_vec()
    }

    /// The number of terms in the operator without expanding it.
    #[getter]
    fn term_count(&self) -> BigUint {
        self.0.term_count()
    }

    /// The hook-product denominator of each term.
    #[getter]
    fn hook_product(&self) -> BigInt {
        self.0.hook_product()
    }

    /// Expand (fractions.Fraction, permutation images) pairs, subject to the budget.
    #[getter]
    fn terms(&self, py: Python<'_>) -> PyResult<Vec<(Py<PyAny>, Vec<usize>)>> {
        let terms = py
            .detach(|| {
                self.0
                    .terms()?
                    .map(|(value, images)| {
                        symrs::check_cancelled()?;
                        Ok((value.is_negative(), images))
                    })
                    .collect::<Result<Vec<_>, symrs_tensor::TensorError>>()
            })
            .map_err(symrs_error)?;
        // All coefficients are ±1/hook. Reuse the two immutable Fraction
        // objects rather than constructing one Python rational per permutation.
        let unit = BigRational::new(BigInt::one(), self.0.hook_product());
        let weights = [exact::fraction(py, &unit)?, exact::fraction(py, &-unit)?];
        Ok(terms
            .into_iter()
            .map(|(negative, images)| (weights[usize::from(negative)].clone_ref(py), images))
            .collect())
    }

    /// Apply the row symmetrizer followed by the column antisymmetrizer.
    fn project(&self, py: Python<'_>, sum: &PyTensorSum) -> PyResult<PyTensorSum> {
        py.detach(|| self.0.project(&sum.0))
            .map(PyTensorSum)
            .map_err(symrs_error)
    }

    /// Return the Garnir residuals for successive column belts.
    fn garnir_relations(&self, py: Python<'_>, sum: &PyTensorSum) -> PyResult<Vec<PyTensorSum>> {
        py.detach(|| self.0.garnir_relations(&sum.0))
            .map(|residuals| residuals.into_iter().map(PyTensorSum).collect())
            .map_err(symrs_error)
    }
}

/// A homogeneous tensor species with fixed slot variances and optional signed generators.
#[pyclass(frozen, eq, name = "TensorHead", module = "symrs.diffgeom")]
#[derive(PartialEq, Eq)]
struct PyTensorHead(TensorHead);

#[pymethods]
impl PyTensorHead {
    fn _repr_latex_(&self) -> String {
        inline_math(&symbol_latex(self.0.name()))
    }

    #[new]
    #[pyo3(signature = (name, slots, generators=None, *, grading=None))]
    fn new(
        py: Python<'_>,
        name: String,
        slots: Vec<PyVariance>,
        generators: Option<Vec<PySignedPermutation>>,
        grading: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let grading = grading
            .map(extract_grading)
            .transpose()?
            .unwrap_or_default();
        py.detach(|| {
            TensorHead::new(
                name,
                slots.into_iter().map(Variance::from).collect(),
                generators
                    .unwrap_or_default()
                    .into_iter()
                    .map(|generator| generator.0)
                    .collect(),
            )
        })
        .map(|head| Self(head.with_grading(grading)))
        .map_err(symrs_error)
    }

    /// Declare an all-lowered algebraic curvature tensor with the first Bianchi identity.
    #[staticmethod]
    fn riemann(name: String) -> Self {
        Self(TensorHead::riemann(name))
    }

    #[getter]
    fn name(&self) -> &str {
        self.0.name()
    }

    /// The parity of this tensor species.
    #[getter]
    fn grading(&self) -> PyGrading {
        self.0.grading().into()
    }
}

fn extract_grading(value: &Bound<'_, PyAny>) -> PyResult<Grading> {
    if let Ok(name) = value.extract::<String>() {
        return match name.as_str() {
            "bosonic" => Ok(Grading::Bosonic),
            "fermionic" => Ok(Grading::Fermionic),
            _ => Err(invalid_grading()),
        };
    }
    value
        .extract::<PyGrading>()
        .map(Grading::from)
        .map_err(|_| invalid_grading())
}

fn invalid_grading() -> PyErr {
    PyValueError::new_err("grading must be 'bosonic', 'fermionic', or a Grading value")
}

/// An indexed occurrence of a tensor head, with indices in declared slot order.
#[pyclass(
    frozen,
    eq,
    from_py_object,
    name = "TensorFactor",
    module = "symrs.diffgeom"
)]
#[derive(Clone, PartialEq, Eq)]
struct PyTensorFactor(TensorFactor);

#[pymethods]
impl PyTensorFactor {
    fn _repr_latex_(&self) -> String {
        inline_math(&factor_latex(&self.0))
    }

    #[new]
    fn new(head: &PyTensorHead, indices: Vec<PyIndex>) -> PyResult<Self> {
        TensorFactor::new(
            head.0.clone(),
            indices.into_iter().map(|index| index.0).collect(),
        )
        .map(Self)
        .map_err(symrs_error)
    }

    #[getter]
    fn head(&self) -> PyTensorHead {
        PyTensorHead(self.0.head().clone())
    }

    #[getter]
    fn indices(&self) -> Vec<PyIndex> {
        self.0.indices().iter().cloned().map(PyIndex).collect()
    }
}

/// A product of homogeneous factors with Einstein index contractions.
/// The empty product denotes one. Repeated names must pair one upper and one lower index.
#[pyclass(
    frozen,
    eq,
    from_py_object,
    name = "TensorProduct",
    module = "symrs.diffgeom"
)]
#[derive(Clone, PartialEq, Eq)]
struct PyTensorProduct(TensorProduct);

#[pymethods]
impl PyTensorProduct {
    fn _repr_latex_(&self) -> String {
        let body = product_latex(&self.0);
        inline_math(if body.is_empty() { "1" } else { &body })
    }

    #[new]
    fn new(py: Python<'_>, factors: Vec<PyTensorFactor>) -> PyResult<Self> {
        py.detach(|| TensorProduct::new(factors.into_iter().map(|factor| factor.0).collect()))
            .map(Self)
            .map_err(symrs_error)
    }

    #[getter]
    fn factors(&self) -> Vec<PyTensorFactor> {
        self.0
            .factors()
            .iter()
            .cloned()
            .map(PyTensorFactor)
            .collect()
    }

    /// The free index signature in name order.
    #[getter]
    fn free_indices(&self) -> Vec<PyIndex> {
        self.0.free_indices().into_iter().map(PyIndex).collect()
    }

    fn __mul__(&self, py: Python<'_>, other: &Self) -> PyResult<Self> {
        py.detach(|| self.0.multiply(&other.0))
            .map(Self)
            .map_err(symrs_error)
    }
}

/// An exact linear combination of tensor products with the same free indices.
/// Construct from an iterable of (coefficient, product) pairs.
#[pyclass(frozen, eq, name = "TensorSum", module = "symrs.diffgeom")]
#[derive(PartialEq, Eq)]
pub(crate) struct PyTensorSum(TensorSum<Expr>);

#[pymethods]
impl PyTensorSum {
    fn _repr_latex_(&self) -> String {
        inline_math(&sum_latex(self.0.terms().map(|(coefficient, product)| {
            (coefficient, product_latex(product))
        })))
    }

    #[new]
    fn new(py: Python<'_>, terms: &Bound<'_, PyAny>) -> PyResult<Self> {
        let terms = exact::items(terms)?
            .map(|term| {
                let (value, product): (Bound<'_, PyAny>, PyTensorProduct) = term?.extract()?;
                Ok((exact::expr(&value)?, product.0))
            })
            .collect::<PyResult<Vec<_>>>()?;
        py.detach(|| TensorSum::new(terms))
            .map(Self)
            .map_err(symrs_error)
    }

    /// Terms as (fractions.Fraction or Expr, TensorProduct) pairs.
    #[getter]
    fn terms(&self, py: Python<'_>) -> PyResult<Vec<(Py<PyAny>, PyTensorProduct)>> {
        self.0
            .terms()
            .map(|(value, product)| {
                Ok((
                    coefficient_object(py, value)?,
                    PyTensorProduct(product.clone()),
                ))
            })
            .collect()
    }

    /// Domain restrictions, including those from canceled terms.
    #[getter]
    fn conditions(&self) -> Vec<String> {
        condition_strings(self.0.domain_conditions())
    }

    /// The common free index signature, also retained on zero tensors.
    #[getter]
    fn free_indices(&self) -> Vec<PyIndex> {
        self.0.free_indices().iter().cloned().map(PyIndex).collect()
    }

    /// Test whether there are no nonzero terms in this representation.
    fn is_zero(&self) -> bool {
        self.0.is_zero()
    }

    /// Reduce exactly under slot symmetries, dummy renaming, and first Bianchi.
    /// Positive integers impose Schouten; formal dimensions only evaluate traces.
    #[pyo3(signature = (*, dimension=None, max_monomial_size=None, max_orbit_steps=None, max_relation_steps=None))]
    fn canonicalize(
        &self,
        py: Python<'_>,
        dimension: Option<&Bound<'_, PyAny>>,
        max_monomial_size: Option<usize>,
        max_orbit_steps: Option<usize>,
        max_relation_steps: Option<usize>,
    ) -> PyResult<Self> {
        let limits = tensor_limits(max_monomial_size, max_orbit_steps, max_relation_steps);
        let dimension = dimension.map(exact::expr).transpose()?;
        let fixed = match dimension {
            None => None,
            Some(ref d) if d.as_rational().is_some() => {
                let value = exact::expr_rational(d)?;
                let size = value
                    .is_integer()
                    .then(|| value.to_usize())
                    .flatten()
                    .ok_or_else(|| PyValueError::new_err("dimension must be a positive integer"))?;
                positive_dimension(Some(size))?
            }
            Some(d) => {
                return py
                    .detach(|| self.0.canonicalize_with_symbolic_dimension(&d, limits))
                    .map(Self)
                    .map_err(symrs_error);
            }
        };
        py.detach(|| TensorCanonicalizer::new(fixed, limits).reduce(&self.0))
            .map(Self)
            .map_err(symrs_error)
    }
}

/// A symmetric, nondegenerate metric and its inverse on the index space.
#[pyclass(
    frozen,
    eq,
    from_py_object,
    name = "TensorMetric",
    module = "symrs.tensor"
)]
#[derive(Clone, PartialEq, Eq)]
struct PyTensorMetric(TensorMetric);

#[pymethods]
impl PyTensorMetric {
    #[new]
    fn new(name: String) -> Self {
        Self(TensorMetric::new(name))
    }

    #[getter]
    fn name(&self) -> &str {
        self.0.name()
    }

    fn _repr_latex_(&self) -> String {
        inline_math(&symbol_latex(self.name()))
    }

    /// Construct the metric factor with two lower slots.
    fn covariant(&self, first: &str, second: &str) -> PyTensorFactor {
        PyTensorFactor(self.0.covariant(first, second))
    }

    /// Construct the inverse metric factor with two upper slots.
    fn contravariant(&self, first: &str, second: &str) -> PyTensorFactor {
        PyTensorFactor(self.0.contravariant(first, second))
    }

    /// Construct the mixed identity tensor, independent of the metric.
    #[staticmethod]
    fn identity(upper: &str, lower: &str) -> PyTensorFactor {
        PyTensorFactor(TensorMetric::identity(upper, lower))
    }

    /// Raise the selected lower free index using an inverse metric attachment.
    fn raise_index(&self, product: &PyTensorProduct, name: &str) -> PyResult<PyTensorProduct> {
        self.0
            .raise(&product.0, name)
            .map(PyTensorProduct)
            .map_err(symrs_error)
    }

    /// Lower the selected upper free index using a metric attachment.
    fn lower_index(&self, product: &PyTensorProduct, name: &str) -> PyResult<PyTensorProduct> {
        self.0
            .lower(&product.0, name)
            .map(PyTensorProduct)
            .map_err(symrs_error)
    }
}

fn tensor_limits(
    max_monomial_size: Option<usize>,
    max_orbit_steps: Option<usize>,
    max_relation_steps: Option<usize>,
) -> TensorLimits {
    let mut limits = TensorLimits::default();
    if let Some(size) = max_monomial_size {
        limits = limits.with_monomial_size(size);
    }
    if let Some(steps) = max_orbit_steps {
        limits = limits.with_orbit_steps(steps);
    }
    if let Some(steps) = max_relation_steps {
        limits = limits.with_relation_steps(steps);
    }
    limits
}

fn condition_strings(conditions: &[symrs::DomainCondition]) -> Vec<String> {
    let mut rendered = Vec::with_capacity(conditions.len());
    for condition in conditions {
        let text = crate::core::assumptions::format_condition(condition);
        if !rendered.contains(&text) {
            rendered.push(text);
        }
    }
    rendered
}

fn positive_dimension(dimension: Option<usize>) -> PyResult<Option<NonZeroUsize>> {
    dimension
        .map(|value| {
            NonZeroUsize::new(value)
                .ok_or_else(|| PyValueError::new_err("dimension must be positive"))
        })
        .transpose()
}

fn product_latex(product: &TensorProduct) -> String {
    product
        .factors()
        .iter()
        .map(factor_latex)
        .collect::<Vec<_>>()
        .join(r"\,")
}

fn factor_latex(factor: &TensorFactor) -> String {
    indexed_latex(&symbol_latex(factor.head().name()), factor.indices())
}

fn indexed_latex(base: &str, indices: &[Index]) -> String {
    let mut body = base.to_owned();
    for (i, run) in indices
        .chunk_by(|a, b| a.variance() == b.variance())
        .enumerate()
    {
        if i != 0 {
            body.push_str("{}");
        }
        body.push(match run[0].variance() {
            Variance::Covariant => '_',
            Variance::Contravariant => '^',
        });
        body.push('{');
        body.push_str(
            &run.iter()
                .map(|index| match index.name() {
                    Some(name) => symbol_latex(name),
                    None => format!(
                        r"\iota_{{{}}}",
                        index
                            .dummy_id()
                            .expect("unnamed indices are canonical dummies")
                    ),
                })
                .collect::<Vec<_>>()
                .join(r"\,"),
        );
        body.push('}');
    }
    body
}

fn coefficient_object(py: Python<'_>, value: &Expr) -> PyResult<Py<PyAny>> {
    match value.as_rational() {
        Some(rational) if value.domain_conditions().is_empty() => exact::fraction(py, rational),
        _ => Py::new(py, PyExpr::from_expr(value.clone())).map(Py::into_any),
    }
}

fn sum_latex<'a>(terms: impl IntoIterator<Item = (&'a Expr, String)>) -> String {
    let mut body = String::new();
    for (coefficient, factors) in terms {
        let rational = coefficient.as_rational();
        if rational.is_some_and(Signed::is_negative) {
            body.push_str(if body.is_empty() { "-" } else { " - " });
        } else if !body.is_empty() {
            body.push_str(" + ");
        }
        let scalar = match rational {
            Some(value) => {
                let magnitude = value.abs();
                (factors.is_empty() || !magnitude.is_one()).then(|| rational_latex(&magnitude))
            }
            None => {
                let rendered = latex(coefficient);
                Some(
                    if !factors.is_empty() && matches!(coefficient.view(), ExprView::Add(_)) {
                        format!(r"\left({rendered}\right)")
                    } else {
                        rendered
                    },
                )
            }
        };
        if let Some(scalar) = scalar {
            body.push_str(&scalar);
            if !factors.is_empty() {
                body.push_str(r"\,");
            }
        }
        body.push_str(&factors);
    }
    if body.is_empty() {
        "0".to_owned()
    } else {
        body
    }
}

impl From<TensorSum> for PyTensorSum {
    fn from(sum: TensorSum) -> Self {
        Self(sum.into())
    }
}

/// Reduce exactly under slot symmetries, dummy renaming, and first Bianchi.
/// Positive integers impose Schouten; formal dimensions only evaluate traces.
#[pyfunction]
#[pyo3(signature = (expression, *, dimension=None, max_monomial_size=None, max_orbit_steps=None, max_relation_steps=None))]
fn canonicalize_tensor_expr(
    py: Python<'_>,
    expression: &PyTensorSum,
    dimension: Option<&Bound<'_, PyAny>>,
    max_monomial_size: Option<usize>,
    max_orbit_steps: Option<usize>,
    max_relation_steps: Option<usize>,
) -> PyResult<PyTensorSum> {
    expression.canonicalize(
        py,
        dimension,
        max_monomial_size,
        max_orbit_steps,
        max_relation_steps,
    )
}
