//! Python interface to the dimension-free tensor expression graph.

mod differentiation;
mod dimension;
mod realize;

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyString;
use symrs::tensor_ir::{self, IndexId, Op, SvdPart, TensorExpr, Unary};

use crate::coerce::{Scalar, expr, matrix, rational};
use crate::core::latex::{inline_math, symbol_latex};
use crate::display::html;
use crate::support::symrs_error;
use differentiation::{PyContractionCost, PyPrimalCost};
use dimension::{Extent, dimension_text, dimensions};
pub(crate) use dimension::{PyDimension, dimension_latex, positive_extent};
use realize::PyTensorBindings;

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyDimension>()?;
    module.add_class::<PyTensorExpr>()?;
    module.add_class::<PySvdPart>()?;
    module.add_class::<PyTensorBindings>()?;
    module.add_class::<PyContractionCost>()?;
    module.add_class::<PyPrimalCost>()
}

/// Immutable tensor DAG with checked symbolic axes; a scalar has no axes.
#[pyclass(frozen, eq, hash, name = "TensorExpr", module = "symrs.tensor_ir")]
#[derive(Eq, PartialEq, Hash)]
pub(crate) struct PyTensorExpr(pub(crate) TensorExpr);

impl PyTensorExpr {
    pub(crate) fn build(
        py: Python<'_>,
        op: impl FnOnce() -> tensor_ir::Result<TensorExpr> + Send,
    ) -> PyResult<Self> {
        py.detach(op).map(Self).map_err(symrs_error)
    }
}

#[pymethods]
impl PyTensorExpr {
    #[staticmethod]
    fn variable(name: String, axes: Vec<Extent>) -> Self {
        Self(TensorExpr::variable(name, dimensions(axes)))
    }

    #[staticmethod]
    fn scalar(value: Scalar) -> Self {
        Self(TensorExpr::scalar(value.0))
    }

    #[staticmethod]
    fn extent(size: Extent) -> Self {
        Self(TensorExpr::extent(size.0))
    }

    #[staticmethod]
    fn zeros(axes: Vec<Extent>) -> Self {
        Self(TensorExpr::zeros(dimensions(axes)))
    }

    #[staticmethod]
    fn ones(axes: Vec<Extent>) -> Self {
        Self(TensorExpr::ones(dimensions(axes)))
    }

    #[staticmethod]
    fn delta(size: Extent) -> Self {
        Self(TensorExpr::delta(size.0))
    }

    #[staticmethod]
    fn from_matrix(py: Python<'_>, rows: Vec<Vec<Scalar>>) -> PyResult<Self> {
        py.detach(|| {
            TensorExpr::from_matrix(&matrix(rows)?)
                .map(Self)
                .map_err(symrs_error)
        })
    }

    #[getter]
    fn axes(&self) -> Vec<PyDimension> {
        self.0.axes().iter().cloned().map(PyDimension).collect()
    }

    #[getter]
    fn rank(&self) -> usize {
        self.0.rank()
    }

    #[getter]
    fn variable_name(&self) -> Option<&str> {
        self.0.variable_name()
    }

    fn node_count(&self, py: Python<'_>) -> usize {
        py.detach(|| self.0.node_count())
    }

    fn is_zero(&self) -> bool {
        self.0.is_zero()
    }

    /// Apply a named function or an exact rational power elementwise.
    fn map(&self, op: &Bound<'_, PyAny>) -> PyResult<Self> {
        Ok(Self(self.0.map(unary(op)?)))
    }

    /// A factor pairs a tensor with one integer label per axis. All labels not in output are summed.
    #[staticmethod]
    fn einsum(
        py: Python<'_>,
        factors: Vec<(PyRef<'_, Self>, Vec<usize>)>,
        output: Vec<usize>,
    ) -> PyResult<Self> {
        let labels = |ids: Vec<usize>| ids.into_iter().map(IndexId).collect::<Vec<_>>();
        let factors = factors
            .into_iter()
            .map(|(tensor, ids)| (tensor.0.clone(), labels(ids)))
            .collect();
        Self::build(py, || TensorExpr::einsum(factors, &labels(output)))
    }

    fn scale(&self, py: Python<'_>, scalar: &Bound<'_, PyAny>) -> PyResult<Self> {
        let factor = if let Ok(value) = scalar.cast::<Self>() {
            value.get().0.clone()
        } else {
            TensorExpr::scalar(expr(scalar)?)
        };
        Self::build(py, || self.0.scale(&factor))
    }

    /// Select a thin SVD factor. Supply rank if the two symbolic sizes are incomparable.
    #[pyo3(signature = (part, rank=None))]
    fn svd(&self, py: Python<'_>, part: &PySvdPart, rank: Option<Extent>) -> PyResult<Self> {
        Self::build(py, || match rank {
            Some(size) => self.0.svd_with_rank(part.native(), size.0),
            None => self.0.svd(part.native()),
        })
    }

    fn add(&self, py: Python<'_>, rhs: &Self) -> PyResult<Self> {
        Self::build(py, || self.0.add(&rhs.0))
    }

    fn sub(&self, py: Python<'_>, rhs: &Self) -> PyResult<Self> {
        Self::build(py, || self.0.sub(&rhs.0))
    }

    fn hadamard(&self, py: Python<'_>, rhs: &Self) -> PyResult<Self> {
        Self::build(py, || self.0.hadamard(&rhs.0))
    }

    fn matmul(&self, py: Python<'_>, rhs: &Self) -> PyResult<Self> {
        Self::build(py, || self.0.matmul(&rhs.0))
    }

    fn solve(&self, py: Python<'_>, rhs: &Self) -> PyResult<Self> {
        Self::build(py, || self.0.solve(&rhs.0))
    }

    fn transpose(&self, py: Python<'_>) -> PyResult<Self> {
        Self::build(py, || self.0.transpose())
    }

    fn trace(&self, py: Python<'_>) -> PyResult<Self> {
        Self::build(py, || self.0.trace())
    }

    fn inverse(&self, py: Python<'_>) -> PyResult<Self> {
        Self::build(py, || self.0.inverse())
    }

    fn logdet(&self, py: Python<'_>) -> PyResult<Self> {
        Self::build(py, || self.0.logdet())
    }

    fn cholesky(&self, py: Python<'_>) -> PyResult<Self> {
        Self::build(py, || self.0.cholesky())
    }

    fn sum_all(&self, py: Python<'_>) -> PyResult<Self> {
        Self::build(py, || self.0.sum_all())
    }

    fn squared_norm(&self, py: Python<'_>) -> PyResult<Self> {
        Self::build(py, || self.0.squared_norm())
    }

    fn expand_linearity(&self, py: Python<'_>) -> PyResult<Self> {
        Self::build(py, || self.0.expand_linearity())
    }

    fn reshape(&self, py: Python<'_>, axes: Vec<Extent>) -> PyResult<Self> {
        Self::build(py, || self.0.reshape(dimensions(axes)))
    }

    fn permute(&self, py: Python<'_>, order: Vec<usize>) -> PyResult<Self> {
        Self::build(py, || self.0.permute(&order))
    }

    fn sum(&self, py: Python<'_>, axis: usize) -> PyResult<Self> {
        Self::build(py, || self.0.sum(axis))
    }

    fn softmax(&self, py: Python<'_>, axis: usize) -> PyResult<Self> {
        Self::build(py, || self.0.softmax(axis))
    }

    fn __add__(&self, py: Python<'_>, rhs: &Self) -> PyResult<Self> {
        self.add(py, rhs)
    }

    fn __sub__(&self, py: Python<'_>, rhs: &Self) -> PyResult<Self> {
        self.sub(py, rhs)
    }

    fn __matmul__(&self, py: Python<'_>, rhs: &Self) -> PyResult<Self> {
        self.matmul(py, rhs)
    }

    fn __repr__(&self) -> String {
        format!(
            "TensorExpr({}, axes=[{}])",
            operation(&self.0),
            self.0
                .axes()
                .iter()
                .map(dimension_text)
                .collect::<Vec<_>>()
                .join(", ")
        )
    }

    fn _repr_latex_(&self) -> String {
        let label = match self.variable_name() {
            Some(name) => symbol_latex(name),
            None => format!(r"operatorname{{{}}}", operation(&self.0)),
        };
        let shape = self
            .0
            .axes()
            .iter()
            .map(dimension_latex)
            .collect::<Vec<_>>()
            .join(r" 	imes ");
        if shape.is_empty() {
            inline_math(&format!(r"{label} in mathbb{{R}}"))
        } else {
            inline_math(&format!(r"{label} in mathbb{{R}}^{{{shape}}}"))
        }
    }

    fn _repr_html_(&self) -> String {
        html::card(
            "Tensor",
            operation(&self.0),
            &[
                ("Rank", self.rank().to_string()),
                (
                    "Axes",
                    self.0
                        .axes()
                        .iter()
                        .map(dimension_text)
                        .collect::<Vec<_>>()
                        .join(" × "),
                ),
            ],
        )
    }
}

/// Left vectors, singular values, or transposed right vectors.
#[pyclass(frozen, eq, hash, name = "SvdPart", module = "symrs.tensor_ir")]
#[derive(Eq, PartialEq, Hash)]
enum PySvdPart {
    U,
    S,
    Vt,
}

impl PySvdPart {
    fn native(&self) -> SvdPart {
        match self {
            Self::U => SvdPart::U,
            Self::S => SvdPart::S,
            Self::Vt => SvdPart::Vt,
        }
    }
}

#[pymethods]
impl PySvdPart {
    fn _repr_latex_(&self) -> String {
        inline_math(match self {
            Self::U => "U",
            Self::S => r"sigma",
            Self::Vt => r"V^{mathsf{T}}",
        })
    }
}

pub(crate) fn unary(value: &Bound<'_, PyAny>) -> PyResult<Unary> {
    if !value.is_instance_of::<PyString>() {
        return rational(value).map(Unary::Pow);
    }
    Ok(match value.extract::<String>()?.as_str() {
        "abs" => Unary::Abs,
        "exp" => Unary::Exp,
        "log" => Unary::Log,
        "sin" => Unary::Sin,
        "cos" => Unary::Cos,
        "tanh" => Unary::Tanh,
        "sigmoid" => Unary::Sigmoid,
        "softplus" => Unary::Softplus,
        _ => {
            return Err(PyValueError::new_err(
                "expected abs, exp, log, sin, cos, tanh, sigmoid, softplus or a rational exponent",
            ));
        }
    })
}

// Show just the root and shape; shared operands can have exponential tree size.
fn operation(tensor: &TensorExpr) -> &str {
    match tensor.op() {
        Op::Variable(name) => name,
        Op::Extent(_) => "extent",
        Op::Scalar(_) => "scalar",
        Op::Dense(_) => "dense",
        Op::Zero => "zeros",
        Op::Ones => "ones",
        Op::Delta => "delta",
        Op::Add(_) => "sum",
        Op::Map(_, _) => "map",
        Op::Contract(_) => "einsum",
        Op::Reshape(_) => "reshape",
        Op::Inverse(_) => "inverse",
        Op::LogDet(_) => "logdet",
        Op::Solve(_, _) => "solve",
        Op::Cholesky(_) => "cholesky",
        Op::Svd(_, _) => "svd",
        Op::Lower(_) => "lower",
    }
}
