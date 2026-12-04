//! Dirac traces, tensor wrappers and momentum objects.

use num_traits::One;
use pyo3::basic::CompareOp;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyAnyMethods;
use symrs::ExprView;
use symrs_hep::{
    Dimension, Dimensions, DiracChain, DiracElement, Gamma5Scheme, Index, IndexPosition,
    IndexSpace, Momentum, TensorExpr, TensorFactor, dirac_chain_to_form as form_chain,
    dirac_trace_with_scheme as trace_chain, from_form_expr as parse_form_expr,
    tensor_to_form as form_tensor, to_form_expr as format_form_expr,
};

use crate::core::PyExpr;
use crate::core::latex::{inline_math, latex, split_sign, symbol_latex};

use super::color::{PyIndex, parse_index_space, parse_position};

fn value_error(error: impl std::fmt::Display) -> PyErr {
    PyValueError::new_err(error.to_string())
}

/// A slashed momentum or a Lorentz index specification.
#[pyclass(frozen, name = "Momentum", module = "symrs.hep")]
#[derive(Clone)]
pub struct PyMomentum {
    pub(crate) inner: Momentum,
}

#[pymethods]
impl PyMomentum {
    #[new]
    fn new(name: &str) -> Self {
        Self {
            inner: Momentum::new(name),
        }
    }

    /// Momentum label.
    #[getter]
    fn name(&self) -> String {
        self.inner.name().to_owned()
    }

    /// Exact inner product with another momentum or name.
    fn dot(&self, other: &Bound<'_, PyAny>) -> PyResult<PyExpr> {
        let other = coerce_momentum(other)?;
        Ok(PyExpr::from_expr(self.inner.dot(&other)))
    }

    /// Symbolic expression for the momentum.
    fn to_expr(&self) -> PyExpr {
        PyExpr::from_expr(self.inner.to_expr())
    }

    fn __str__(&self) -> String {
        self.inner.name().to_owned()
    }

    fn __repr__(&self) -> String {
        format!("Momentum({})", self.inner.name())
    }

    fn __richcmp__(&self, other: &Bound<'_, PyAny>, op: CompareOp) -> bool {
        let equal = match other.cast::<PyMomentum>() {
            Ok(other) => other.borrow().inner.name() == self.inner.name(),
            Err(_) => other
                .extract::<String>()
                .map(|name| name == self.inner.name())
                .unwrap_or(false),
        };
        match op {
            CompareOp::Eq => equal,
            CompareOp::Ne => !equal,
            _ => false,
        }
    }
}

pub(crate) fn coerce_momentum(value: &Bound<'_, PyAny>) -> PyResult<Momentum> {
    if let Ok(momentum) = value.cast::<PyMomentum>() {
        return Ok(momentum.borrow().inner.clone());
    }
    if let Ok(name) = value.extract::<String>() {
        return Ok(Momentum::new(name));
    }
    Err(PyValueError::new_err(
        "expected a Momentum or a momentum name",
    ))
}

/// An exact tensor expression with its dimension context.
#[pyclass(frozen, name = "Tensor", module = "symrs.hep")]
#[derive(Clone)]
pub struct PyTensor {
    pub(crate) inner: TensorExpr,
    pub(crate) dimensions: Dimensions,
}

impl PyTensor {
    pub(crate) fn new(inner: TensorExpr, dimensions: Dimensions) -> Self {
        Self { inner, dimensions }
    }
}

#[pymethods]
impl PyTensor {
    /// Contracts every dummy index pair.
    fn contract(&self, py: Python<'_>) -> PyResult<Self> {
        Ok(Self {
            inner: py
                .detach(|| self.inner.contract(&self.dimensions))
                .map_err(value_error)?,
            dimensions: self.dimensions.clone(),
        })
    }

    /// Build an indexed momentum factor such as `Tensor.momentum("k", "mu")`.
    /// `position` selects `"up"` (default) or `"down"` variance for a label.
    #[staticmethod]
    #[pyo3(signature = (momentum, index, position = "up"))]
    fn momentum(
        momentum: &Bound<'_, PyAny>,
        index: &Bound<'_, PyAny>,
        position: &str,
    ) -> PyResult<Self> {
        Ok(Self::new(
            TensorExpr::momentum(
                coerce_momentum(momentum)?,
                coerce_lorentz_index(index, position)?,
            ),
            Dimensions::symbolic(),
        ))
    }

    /// Build a metric factor with two Lorentz indices of the same variance.
    #[staticmethod]
    #[pyo3(signature = (first, second, position = "up"))]
    fn metric(first: &str, second: &str, position: &str) -> PyResult<Self> {
        let position = parse_position(position)?;
        Ok(Self::new(
            TensorExpr::metric(
                Index::new(IndexSpace::Lorentz, first, position),
                Index::new(IndexSpace::Lorentz, second, position),
            )
            .map_err(value_error)?,
            Dimensions::symbolic(),
        ))
    }

    /// Builds a metric projected onto the specified Lorentz sector.
    #[staticmethod]
    fn projected_metric(
        space: &str,
        first: &Bound<'_, PyAny>,
        second: &Bound<'_, PyAny>,
    ) -> PyResult<Self> {
        let tensor = TensorExpr::projected_metric(
            lorentz_space(space)?,
            coerce_lorentz_index(first, "up")?,
            coerce_lorentz_index(second, "up")?,
        )
        .map_err(value_error)?;
        Ok(Self::new(tensor, Dimensions::symbolic()))
    }

    /// Builds a momentum component projected onto the specified Lorentz sector.
    #[staticmethod]
    fn projected_momentum(
        space: &str,
        momentum: &Bound<'_, PyAny>,
        index: &Bound<'_, PyAny>,
    ) -> PyResult<Self> {
        let tensor = TensorExpr::projected_momentum(
            lorentz_space(space)?,
            coerce_momentum(momentum)?,
            coerce_lorentz_index(index, "up")?,
        )
        .map_err(value_error)?;
        Ok(Self::new(tensor, Dimensions::symbolic()))
    }

    /// Builds a physical Levi-Civita tensor on four indices.
    #[staticmethod]
    fn levi_civita(indices: &Bound<'_, PyAny>) -> PyResult<Self> {
        let indices = coerce_array(indices, "indices", |index| {
            coerce_lorentz_index(index, "up")
        })?;
        let tensor = TensorExpr::levi_civita(indices).map_err(value_error)?;
        Ok(Self::new(tensor, Dimensions::symbolic()))
    }

    /// Contracts a physical Levi-Civita tensor with four momenta.
    #[staticmethod]
    fn levi_civita_momenta(momenta: &Bound<'_, PyAny>) -> PyResult<Self> {
        let momenta = coerce_array(momenta, "momenta", coerce_momentum)?;
        Ok(Self::new(
            TensorExpr::levi_civita_momenta(momenta),
            Dimensions::symbolic(),
        ))
    }

    /// Applies the four-dimensional Schouten identity to five antisymmetrized indices.
    #[staticmethod]
    fn schouten(
        five_indices: &Bound<'_, PyAny>,
        contracted_index: &Bound<'_, PyAny>,
    ) -> PyResult<Self> {
        let indices = coerce_array(five_indices, "five_indices", |index| {
            coerce_lorentz_index(index, "up")
        })?;
        let contracted = coerce_lorentz_index(contracted_index, "up")?;
        let tensor = TensorExpr::schouten(indices, contracted).map_err(value_error)?;
        Ok(Self::new(tensor, Dimensions::symbolic()))
    }

    /// Adds another tensor expression.
    fn __add__(&self, other: &PyTensor) -> Self {
        Self {
            inner: self.inner.add(&other.inner),
            dimensions: self.dimensions.clone(),
        }
    }

    /// Tensor product with another expression.
    fn __mul__(&self, other: &PyTensor) -> Self {
        Self {
            inner: self.inner.mul(&other.inner),
            dimensions: self.dimensions.clone(),
        }
    }

    /// Scales by an exact expression.
    fn __rmul__(&self, other: &Bound<'_, PyAny>) -> PyResult<Self> {
        Ok(Self {
            inner: self.inner.scale(PyExpr::coerce_expr(other)?),
            dimensions: self.dimensions.clone(),
        })
    }

    /// Exact scalar value when no free index remains.
    fn scalar_value(&self) -> PyResult<PyExpr> {
        self.inner
            .scalar_value()
            .map(PyExpr::from_expr)
            .ok_or_else(|| PyValueError::new_err("tensor expression has free indices"))
    }

    /// Symbolic expression for this tensor.
    fn to_expr(&self) -> PyExpr {
        PyExpr::from_expr(self.inner.to_expr())
    }

    /// Whether the expression is zero.
    fn is_zero(&self) -> bool {
        self.inner.is_zero()
    }

    fn __str__(&self) -> String {
        self.inner.to_expr().to_string()
    }

    fn __repr__(&self) -> String {
        format!("Tensor({})", self.inner.to_expr())
    }

    fn _repr_latex_(&self) -> String {
        inline_math(&hep_tensor_latex(&self.inner))
    }

    fn __richcmp__(&self, other: &Bound<'_, PyAny>, op: CompareOp) -> bool {
        let mine = self.inner.to_expr();
        let equal = if let Ok(other) = other.cast::<PyTensor>() {
            mine == other.borrow().inner.to_expr()
        } else if let Ok(other) = PyExpr::coerce_expr(other) {
            mine == other
        } else {
            false
        };
        match op {
            CompareOp::Eq => equal,
            CompareOp::Ne => !equal,
            _ => false,
        }
    }
}

fn hep_tensor_latex(tensor: &TensorExpr) -> String {
    let mut body = String::new();
    for term in tensor.terms() {
        let (negative, coefficient) = split_sign(term.coefficient());
        if coefficient.is_zero() {
            continue;
        }
        body.push_str(match (body.is_empty(), negative) {
            (true, true) => "-",
            (true, false) => "",
            (false, true) => " - ",
            (false, false) => " + ",
        });
        if term.factors().is_empty() {
            body.push_str(&latex(&coefficient));
            continue;
        }
        if !coefficient.as_rational().is_some_and(One::is_one) {
            let scalar = latex(&coefficient);
            if matches!(coefficient.view(), ExprView::Add(_)) {
                body.push_str(&format!(r"\left({scalar}\right)"));
            } else {
                body.push_str(&scalar);
            }
            body.push_str(r"\,");
        }
        let product = term
            .factors()
            .iter()
            .map(tensor_factor_latex)
            .collect::<Vec<_>>()
            .join(r"\,");
        body.push_str(&product);
    }
    if body.is_empty() {
        "0".to_owned()
    } else {
        body
    }
}

fn tensor_factor_latex(factor: &TensorFactor) -> String {
    let mut body = match factor {
        TensorFactor::Metric { .. } => String::from("g"),
        TensorFactor::Delta { .. } => String::from(r"\delta"),
        TensorFactor::Momentum { momentum, .. } => symbol_latex(momentum.name()),
        TensorFactor::Tensor { name, .. } => symbol_latex(name.name()),
        TensorFactor::LeviCivita(_) => String::from(r"\varepsilon"),
        TensorFactor::ProjectedMetric { space, .. } => projected_latex(*space, "g".to_owned()),
        TensorFactor::ProjectedMomentum {
            space, momentum, ..
        } => projected_latex(*space, symbol_latex(momentum.name())),
    };
    let indices = factor.indices();
    for (run, slots) in indices
        .chunk_by(|a, b| a.position() == b.position())
        .enumerate()
    {
        if run > 0 {
            body.push_str("{}");
        }
        body.push_str(match slots[0].position() {
            IndexPosition::Upper => "^{",
            IndexPosition::Lower => "_{",
        });
        let labels = slots
            .iter()
            .map(|index| projected_latex(index.space(), symbol_latex(index.label().name())))
            .collect::<Vec<_>>()
            .join(r"\,");
        body.push_str(&labels);
        body.push('}');
    }
    body
}

fn projected_latex(space: IndexSpace, label: String) -> String {
    match space {
        IndexSpace::Lorentz4 => format!(r"\bar{{{label}}}"),
        IndexSpace::LorentzEps => format!(r"\hat{{{label}}}"),
        IndexSpace::Lorentz | IndexSpace::Spinor | IndexSpace::ColorFund | IndexSpace::ColorAdj => {
            label
        }
    }
}

/// Builds the Dirac chain element described by a Python object.
fn dirac_element(value: &Bound<'_, PyAny>) -> PyResult<DiracElement> {
    if let Ok(momentum) = value.cast::<PyMomentum>() {
        return Ok(DiracElement::Slash(momentum.borrow().inner.clone()));
    }
    if let Ok(index) = value.cast::<PyIndex>() {
        return Ok(DiracElement::Gamma(index.borrow().inner.clone()));
    }
    if let Ok(text) = value.extract::<String>() {
        return match text.as_str() {
            "gamma5" | "gamma_5" | "g5" => Ok(DiracElement::Gamma5),
            "proj_l" | "left" => Ok(DiracElement::ProjL),
            "proj_r" | "right" => Ok(DiracElement::ProjR),
            other => Ok(DiracElement::Gamma(Index::lorentz(other))),
        };
    }
    if let Ok((kind, name, position)) = value.extract::<(String, String, String)>() {
        let index = |position: &str| match position {
            "down" | "lower" => Index::lorentz_down(name.clone()),
            "up" | "upper" => Index::lorentz(name.clone()),
            other => Index::lorentz(format!("{name}_{other}")),
        };
        return match kind.as_str() {
            "gamma" => Ok(DiracElement::Gamma(index(&position))),
            "lorentz" | "lorentz4" | "lorentz_eps" => Ok(DiracElement::Gamma(Index::new(
                lorentz_space(&kind)?,
                name,
                parse_position(&position)?,
            ))),
            "slash" => Ok(DiracElement::Slash(Momentum::new(name))),
            other => Err(PyValueError::new_err(format!(
                "unknown Dirac element kind {other:?}"
            ))),
        };
    }
    let (kind, name) = value
        .extract::<(String, String)>()
        .map_err(|_| PyValueError::new_err("unsupported Dirac chain element"))?;
    match kind.as_str() {
        "gamma" => Ok(DiracElement::Gamma(Index::lorentz(name))),
        "lorentz" | "lorentz4" | "lorentz_eps" => {
            Ok(DiracElement::Gamma(Index::up(lorentz_space(&kind)?, name)))
        }
        "slash" => Ok(DiracElement::Slash(Momentum::new(name))),
        "gamma5" => Ok(DiracElement::Gamma5),
        other => Err(PyValueError::new_err(format!(
            "unknown Dirac element kind {other:?}"
        ))),
    }
}

pub(crate) fn dimension_from(value: &Bound<'_, PyAny>) -> PyResult<Dimension> {
    if let Ok(name) = value.extract::<String>() {
        return Ok(Dimension::symbolic(name));
    }
    if let Ok(expression) = value.cast::<PyExpr>() {
        return Ok(Dimension::from_expr(expression.borrow().inner.clone()));
    }
    let exact = value.extract::<u32>().map_err(|_| {
        PyValueError::new_err("dimension must be a name, an Expr, or a nonnegative integer")
    })?;
    Ok(Dimension::exact(exact))
}

fn coerce_lorentz_index(value: &Bound<'_, PyAny>, position: &str) -> PyResult<Index> {
    let position = parse_position(position)?;
    if let Ok(index) = value.cast::<PyIndex>() {
        let index = index.borrow();
        if !index.inner.space().is_lorentz() {
            return Err(PyValueError::new_err("expected a Lorentz index"));
        }
        return Ok(index.inner.clone());
    }
    if let Ok(label) = value.extract::<String>() {
        return Ok(Index::new(IndexSpace::Lorentz, label, position));
    }
    if let Ok((space, label)) = value.extract::<(String, String)>() {
        return Ok(Index::new(lorentz_space(&space)?, label, position));
    }
    if let Ok((space, label, position)) = value.extract::<(String, String, String)>() {
        return Ok(Index::new(
            lorentz_space(&space)?,
            label,
            parse_position(&position)?,
        ));
    }
    Err(PyValueError::new_err(
        "expected a Lorentz Index, index label, or (space, label[, position]) tuple",
    ))
}

fn lorentz_space(name: &str) -> PyResult<IndexSpace> {
    let space = parse_index_space(name)?;
    if !space.is_lorentz() {
        return Err(PyValueError::new_err(format!(
            "expected a Lorentz index space, got {name:?}"
        )));
    }
    Ok(space)
}

fn coerce_array<T, const N: usize>(
    items: &Bound<'_, PyAny>,
    name: &str,
    coerce: impl Fn(&Bound<'_, PyAny>) -> PyResult<T>,
) -> PyResult<[T; N]> {
    items
        .try_iter()?
        .map(|item| coerce(&item?))
        .collect::<PyResult<Vec<_>>>()?
        .try_into()
        .map_err(|_| PyValueError::new_err(format!("{name} must contain exactly {N} items")))
}

/// Serialize an exact expression as a FORM right-hand side.
#[pyfunction]
fn to_form_expr(py: Python<'_>, expression: &PyExpr) -> PyResult<String> {
    py.detach(|| format_form_expr(&expression.inner))
        .map_err(value_error)
}

/// Parse a FORM right-hand side or a single expression definition.
#[pyfunction]
fn from_form_expr(py: Python<'_>, text: &str) -> PyResult<PyExpr> {
    py.detach(|| parse_form_expr(text))
        .map(PyExpr::from_expr)
        .map_err(value_error)
}

/// Serialize a tensor as a FORM Local definition.
#[pyfunction]
fn tensor_to_form(py: Python<'_>, tensor: &PyTensor) -> PyResult<String> {
    py.detach(|| form_tensor(&tensor.inner))
        .map_err(value_error)
}

/// Serialize ordered gamma matrices as a FORM Local definition. The elements match `dirac_trace`.
#[pyfunction]
#[pyo3(signature = (elements, spin_line = 1))]
fn dirac_chain_to_form(
    py: Python<'_>,
    elements: &Bound<'_, PyAny>,
    spin_line: usize,
) -> PyResult<String> {
    let chain = parse_dirac_chain(elements)?;
    py.detach(|| form_chain(&chain, spin_line))
        .map_err(value_error)
}

fn parse_dirac_chain(elements: &Bound<'_, PyAny>) -> PyResult<DiracChain> {
    let elements = elements
        .try_iter()?
        .map(|element| dirac_element(&element?))
        .collect::<PyResult<Vec<_>>>()?;
    DiracChain::new(elements).map_err(value_error)
}

/// Exact trace of a product of gamma matrices and slashed momenta.
#[pyfunction]
#[pyo3(signature = (elements, dimension = None, scheme = "strict"))]
pub fn dirac_trace(
    py: Python<'_>,
    elements: &Bound<'_, PyAny>,
    dimension: Option<&Bound<'_, PyAny>>,
    scheme: &str,
) -> PyResult<PyTensor> {
    dirac_trace_with_scheme(py, elements, scheme, dimension)
}

/// Exact Dirac trace with an explicit gamma5 scheme.
/// Omit dimension for symbolic d, or for dimension 4 with the four_dim scheme.
#[pyfunction]
#[pyo3(signature = (elements, scheme, dimension = None))]
pub fn dirac_trace_with_scheme(
    py: Python<'_>,
    elements: &Bound<'_, PyAny>,
    scheme: &str,
    dimension: Option<&Bound<'_, PyAny>>,
) -> PyResult<PyTensor> {
    let scheme = match scheme {
        "strict" => Gamma5Scheme::StrictNoChiral,
        "four_dim" => Gamma5Scheme::FourDim,
        "ndr" => Gamma5Scheme::Ndr,
        "larin" => Gamma5Scheme::Larin,
        "bmhv" => Gamma5Scheme::Bmhv,
        _ => {
            return Err(PyValueError::new_err(format!(
                "unknown gamma5 scheme {scheme:?}; expected strict, four_dim, ndr, larin, or bmhv"
            )));
        }
    };
    let chain = parse_dirac_chain(elements)?;
    let dimension = match dimension {
        Some(dimension) => dimension_from(dimension)?,
        None if scheme == Gamma5Scheme::FourDim => Dimension::exact(4),
        None => Dimension::symbolic("d"),
    };
    let dimensions = Dimensions::new(dimension.clone(), Dimension::symbolic("Nc"));
    let trace = py
        .detach(|| trace_chain(&chain, &dimension, scheme))
        .map_err(value_error)?;
    Ok(PyTensor::new(trace, dimensions))
}

/// Metric tensor with two Lorentz indices.
#[pyfunction]
#[pyo3(signature = (first, second, dimension = None))]
pub fn metric_tensor(
    first: &str,
    second: &str,
    dimension: Option<&Bound<'_, PyAny>>,
) -> PyResult<PyTensor> {
    let dimension = match dimension {
        Some(dimension) => dimension_from(dimension)?,
        None => Dimension::symbolic("d"),
    };
    let dimensions = Dimensions::new(dimension, Dimension::symbolic("Nc"));
    let tensor =
        TensorExpr::metric(Index::lorentz(first), Index::lorentz(second)).map_err(value_error)?;
    Ok(PyTensor::new(tensor, dimensions))
}

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyTensor>()?;
    module.add_class::<PyMomentum>()?;
    module.add_function(wrap_pyfunction!(dirac_trace, module)?)?;
    module.add_function(wrap_pyfunction!(dirac_trace_with_scheme, module)?)?;
    module.add_function(wrap_pyfunction!(metric_tensor, module)?)?;
    module.add_function(wrap_pyfunction!(to_form_expr, module)?)?;
    module.add_function(wrap_pyfunction!(from_form_expr, module)?)?;
    module.add_function(wrap_pyfunction!(tensor_to_form, module)?)?;
    module.add_function(wrap_pyfunction!(dirac_chain_to_form, module)?)?;
    Ok(())
}
