//! Shape-checked matrix and tensor expressions, differentiation and exact realization.

use std::collections::BTreeMap;
use std::num::NonZeroUsize;

use num_traits::One;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use symrs_ml::matrix_calc::{
    self, Dimension, MatrixBindings, MatrixExpr, MatrixExprView, MatrixVar, ScalarMap, Shape,
    TensorExpr,
};

use crate::coerce::{Rows, Scalar, guarded_matrix_rows, matrix, rational, scalars};
use crate::core::PyExpr;
use crate::core::latex::{inline_math, latex, rational_latex, symbol_latex};
use crate::support::symrs_error;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyDimension>()?;
    module.add_class::<PyShape>()?;
    module.add_class::<PyMatrixVar>()?;
    module.add_class::<PyMatrixExpr>()?;
    module.add_class::<PyMatrixBindings>()?;
    module.add_class::<PyTensorExpr>()?;
    module.add_function(wrap_pyfunction!(scaled_dot_product_attention, module)?)?;
    module.add_function(wrap_pyfunction!(lora_weight, module)?)?;
    module.add_function(wrap_pyfunction!(pullback_curvature, module)?)?;
    module.add_function(wrap_pyfunction!(categorical_fisher_vector_product, module)?)?;
    module.add_function(wrap_pyfunction!(kfac_block, module)?)?;
    module.add_function(wrap_pyfunction!(rope_rotation, module)?)?;
    module.add_function(wrap_pyfunction!(rope_relative_score, module)?)
}

/// A positive extent, possibly a product of named dimensions.
#[pyclass(frozen, eq, name = "Dimension", module = "symrs.ml.matrix_calc")]
#[derive(PartialEq, Eq)]
struct PyDimension(Dimension);

#[pymethods]
impl PyDimension {
    #[staticmethod]
    fn known(size: usize) -> PyResult<Self> {
        Ok(Self(Dimension::known(positive_extent(size)?)))
    }

    #[staticmethod]
    fn one() -> Self {
        Self(Dimension::one())
    }

    #[staticmethod]
    fn named(name: String) -> Self {
        Self(Dimension::named(name))
    }

    fn product(&self, rhs: &Self) -> Self {
        Self(self.0.product(&rhs.0))
    }

    fn realize(&self, sizes: BTreeMap<String, usize>) -> PyResult<usize> {
        let sizes = sizes
            .into_iter()
            .map(|(name, size)| Ok((name, positive_extent(size)?)))
            .collect::<PyResult<_>>()?;
        self.0.realize(&sizes).map_err(symrs_error)
    }
}

/// Row and column extents of a formal matrix.
#[pyclass(frozen, eq, name = "Shape", module = "symrs.ml.matrix_calc")]
#[derive(PartialEq, Eq)]
struct PyShape(Shape);

#[pymethods]
impl PyShape {
    #[new]
    fn new(rows: &PyDimension, cols: &PyDimension) -> Self {
        Self(Shape::new(rows.0.clone(), cols.0.clone()))
    }

    #[staticmethod]
    fn scalar() -> Self {
        Self(Shape::scalar())
    }

    #[staticmethod]
    fn square(size: &PyDimension) -> Self {
        Self(Shape::square(size.0.clone()))
    }

    #[getter]
    fn rows(&self) -> PyDimension {
        PyDimension(self.0.rows.clone())
    }

    #[getter]
    fn cols(&self) -> PyDimension {
        PyDimension(self.0.cols.clone())
    }
}

/// Formal input identity, keyed by both its name and shape.
#[pyclass(frozen, eq, name = "MatrixVar", module = "symrs.ml.matrix_calc")]
#[derive(PartialEq, Eq)]
struct PyMatrixVar(MatrixVar);

#[pymethods]
impl PyMatrixVar {
    #[new]
    fn new(name: String, shape: &PyShape) -> Self {
        Self(MatrixVar::new(name, shape.0.clone()))
    }

    #[getter]
    fn name(&self) -> &str {
        &self.0.name
    }

    #[getter]
    fn shape(&self) -> PyShape {
        PyShape(self.0.shape.clone())
    }
}

/// An immutable matrix DAG with shape-checked operators and derivatives.
#[pyclass(frozen, name = "MatrixExpr", module = "symrs.ml.matrix_calc")]
struct PyMatrixExpr(MatrixExpr);

#[pymethods]
impl PyMatrixExpr {
    #[staticmethod]
    fn variable(variable: &PyMatrixVar) -> Self {
        Self(MatrixExpr::variable(variable.0.clone()))
    }

    #[staticmethod]
    fn fill(shape: &PyShape, value: Scalar) -> Self {
        Self(MatrixExpr::fill(shape.0.clone(), value.0))
    }

    #[staticmethod]
    fn extent(size: &PyDimension) -> Self {
        Self(MatrixExpr::extent(size.0.clone()))
    }

    #[staticmethod]
    fn identity(size: &PyDimension) -> Self {
        Self(MatrixExpr::identity(size.0.clone()))
    }

    #[getter]
    fn shape(&self) -> PyShape {
        PyShape(self.0.shape().clone())
    }

    fn _repr_latex_(&self, py: Python<'_>) -> String {
        py.detach(|| {
            // A shared DAG can expand exponentially when rendered as an expression tree.
            let mut remaining = 128;
            inline_math(&matrix_expr_latex(&self.0, &mut remaining))
        })
    }

    fn plus(&self, rhs: &Self) -> PyResult<Self> {
        self.0.plus(&rhs.0).map(Self).map_err(symrs_error)
    }

    fn matmul(&self, rhs: &Self) -> PyResult<Self> {
        self.0.matmul(&rhs.0).map(Self).map_err(symrs_error)
    }

    fn hadamard(&self, rhs: &Self) -> PyResult<Self> {
        self.0.hadamard(&rhs.0).map(Self).map_err(symrs_error)
    }

    fn kronecker(&self, rhs: &Self) -> Self {
        Self(self.0.kronecker(&rhs.0))
    }

    fn scale(&self, coefficient: Scalar) -> Self {
        Self(self.0.scale(coefficient.0))
    }

    fn transpose(&self) -> Self {
        Self(self.0.transpose())
    }

    fn inverse(&self) -> PyResult<Self> {
        self.0.inverse().map(Self).map_err(symrs_error)
    }

    fn trace(&self) -> PyResult<Self> {
        self.0.trace().map(Self).map_err(symrs_error)
    }

    fn logdet(&self) -> PyResult<Self> {
        self.0.logdet().map(Self).map_err(symrs_error)
    }

    fn exp(&self) -> PyResult<Self> {
        self.0
            .elementwise(ScalarMap::Exp)
            .map(Self)
            .map_err(symrs_error)
    }

    fn log(&self) -> PyResult<Self> {
        self.0
            .elementwise(ScalarMap::Log)
            .map(Self)
            .map_err(symrs_error)
    }

    fn abs(&self) -> PyResult<Self> {
        self.0
            .elementwise(ScalarMap::Abs)
            .map(Self)
            .map_err(symrs_error)
    }

    fn power(&self, exponent: &Bound<'_, PyAny>) -> PyResult<Self> {
        self.0
            .elementwise(ScalarMap::Power(rational(exponent)?))
            .map(Self)
            .map_err(symrs_error)
    }

    fn softmax(&self) -> Self {
        Self(self.0.softmax())
    }

    fn sigmoid(&self) -> Self {
        Self(self.0.sigmoid())
    }

    fn tanh(&self) -> Self {
        Self(self.0.tanh())
    }

    fn relu(&self) -> Self {
        Self(self.0.relu())
    }

    fn row_centered(&self) -> Self {
        Self(self.0.row_centered())
    }

    fn rms_norm(&self, epsilon: Scalar) -> Self {
        Self(self.0.rms_norm(epsilon.0))
    }

    fn layer_norm(&self, epsilon: Scalar) -> Self {
        Self(self.0.layer_norm(epsilon.0))
    }

    fn frechet(&self, py: Python<'_>, variable: &PyMatrixVar, direction: &Self) -> PyResult<Self> {
        py.detach(|| self.0.frechet(&variable.0, &direction.0))
            .map(Self)
            .map_err(symrs_error)
    }

    fn pullback(&self, py: Python<'_>, variable: &PyMatrixVar, seed: &Self) -> PyResult<Self> {
        py.detach(|| self.0.pullback(&variable.0, &seed.0))
            .map(Self)
            .map_err(symrs_error)
    }

    fn gradient(&self, py: Python<'_>, variable: &PyMatrixVar) -> PyResult<Self> {
        py.detach(|| self.0.gradient(&variable.0))
            .map(Self)
            .map_err(symrs_error)
    }
}

fn matrix_expr_latex(expression: &MatrixExpr, remaining: &mut usize) -> String {
    use MatrixExprView as View;

    if *remaining == 0 {
        return r"\cdots".to_owned();
    }
    *remaining -= 1;
    let mut render = |child| matrix_expr_latex(child, remaining);
    let apply = |operator: &str, arguments: String| format!(r"{operator}\left({arguments}\right)");
    let infix =
        |left: String, op: &str, right: String| format!(r"\left({left} {op} {right}\right)");
    let power = |base: String, exponent: &str| format!(r"\left({base}\right)^{{{exponent}}}");

    match expression.view() {
        View::Variable(variable) => symbol_latex(&variable.name),
        View::Fill(value) => apply(
            &format!(
                r"\operatorname{{fill}}_{{{}}}",
                shape_latex(expression.shape())
            ),
            latex(value),
        ),
        View::Extent(size) => dimension_latex(size),
        View::Identity => format!(r"I_{{{}}}", dimension_latex(&expression.shape().rows)),
        View::Add(left, right) => infix(render(left), "+", render(right)),
        View::Matmul(left, right) => infix(render(left), r"\,", render(right)),
        View::Hadamard(left, right) => infix(render(left), r"\odot", render(right)),
        View::Kronecker(left, right) => infix(render(left), r"\otimes", render(right)),
        View::KroneckerAdjointLeft(right, seed) => apply(
            r"\operatorname{KronAdj}_{\mathrm{left}}",
            format!("{}, {}", render(right), render(seed)),
        ),
        View::KroneckerAdjointRight(left, seed) => apply(
            r"\operatorname{KronAdj}_{\mathrm{right}}",
            format!("{}, {}", render(left), render(seed)),
        ),
        View::Transpose(child) => power(render(child), r"\mathsf{T}"),
        View::Inverse(child) => power(render(child), "-1"),
        View::Trace(child) => apply(r"\operatorname{tr}", render(child)),
        View::LogDet(child) => apply(r"\log\det", render(child)),
        View::Elementwise(map, child) => {
            let child = render(child);
            match map {
                ScalarMap::Exp => apply(r"\exp_{\circ}", child),
                ScalarMap::Log => apply(r"\log_{\circ}", child),
                ScalarMap::Abs => apply(r"\operatorname{abs}_{\circ}", child),
                ScalarMap::Power(p) => power(child, &format!(r"\circ {}", rational_latex(p))),
            }
        }
        View::Reindex {
            source,
            axes,
            order,
        } => {
            let axes = axes
                .iter()
                .map(dimension_latex)
                .collect::<Vec<_>>()
                .join(", ");
            let order = order
                .iter()
                .map(ToString::to_string)
                .collect::<Vec<_>>()
                .join(", ");
            let shape = shape_latex(expression.shape());
            apply(
                &format!(r"\operatorname{{reindex}}_{{({axes});\,({order});\,{shape}}}"),
                render(source),
            )
        }
    }
}

fn shape_latex(shape: &Shape) -> String {
    format!(
        r"{} \times {}",
        dimension_latex(&shape.rows),
        dimension_latex(&shape.cols)
    )
}

fn dimension_latex(dimension: &Dimension) -> String {
    let (fixed, factors) = dimension.monomial();
    if factors.len() == 0 {
        return fixed.to_string();
    }
    let factors = factors.map(symbol_latex).collect::<Vec<_>>().join(r"\,");
    if fixed.is_one() {
        factors
    } else {
        format!(r"{fixed}\,{factors}")
    }
}

/// Concrete positive extents and exact matrix values for formal inputs.
#[pyclass(name = "MatrixBindings", module = "symrs.ml.matrix_calc")]
struct PyMatrixBindings(MatrixBindings);

#[pymethods]
impl PyMatrixBindings {
    #[new]
    fn new() -> Self {
        Self(MatrixBindings::default())
    }

    fn define_dimension(&mut self, name: String, size: usize) -> PyResult<()> {
        self.0.define_dimension(name, positive_extent(size)?);
        Ok(())
    }

    fn bind(
        &mut self,
        py: Python<'_>,
        variable: &PyMatrixVar,
        value: Vec<Vec<Scalar>>,
    ) -> PyResult<()> {
        py.detach(|| {
            self.0
                .bind(variable.0.clone(), matrix(value)?)
                .map_err(symrs_error)
        })
    }

    fn evaluate(&self, py: Python<'_>, expr: &PyMatrixExpr) -> PyResult<Rows> {
        py.detach(|| guarded_matrix_rows(&self.0.evaluate(&expr.0).map_err(symrs_error)?))
    }
}

/// A tensor with named or concrete axes backed by a matrix expression.
#[pyclass(frozen, name = "TensorExpr", module = "symrs.ml.matrix_calc")]
struct PyTensorExpr(TensorExpr);

#[pymethods]
impl PyTensorExpr {
    #[staticmethod]
    fn from_matrix(axes: Vec<PyRef<'_, PyDimension>>, storage: &PyMatrixExpr) -> PyResult<Self> {
        let axes = axes.iter().map(|axis| axis.0.clone()).collect();
        TensorExpr::from_matrix(axes, storage.0.clone())
            .map(Self)
            .map_err(symrs_error)
    }

    #[getter]
    fn axes(&self) -> Vec<PyDimension> {
        self.0.axes().iter().cloned().map(PyDimension).collect()
    }

    fn matrix(&self) -> PyMatrixExpr {
        PyMatrixExpr(self.0.matrix().clone())
    }

    fn unfold(&self, order: Vec<usize>, row_axes: usize) -> PyResult<PyMatrixExpr> {
        self.0
            .unfold(&order, row_axes)
            .map(PyMatrixExpr)
            .map_err(symrs_error)
    }

    fn contract(&self, rhs: &Self, pairs: Vec<(usize, usize)>) -> PyResult<Self> {
        self.0
            .contract(&rhs.0, &pairs)
            .map(Self)
            .map_err(symrs_error)
    }
}

/// Single-head scaled dot-product attention without masking.
#[pyfunction]
fn scaled_dot_product_attention(
    query: &PyMatrixExpr,
    key: &PyMatrixExpr,
    value: &PyMatrixExpr,
) -> PyResult<PyMatrixExpr> {
    matrix_calc::scaled_dot_product_attention(&query.0, &key.0, &value.0)
        .map(PyMatrixExpr)
        .map_err(symrs_error)
}

/// Effective low-rank-adapted weight in output-by-input layout.
#[pyfunction]
fn lora_weight(
    base: &PyMatrixExpr,
    left_factor: &PyMatrixExpr,
    right_factor: &PyMatrixExpr,
    scale: Scalar,
) -> PyResult<PyMatrixExpr> {
    matrix_calc::lora_weight(&base.0, &left_factor.0, &right_factor.0, scale.0)
        .map(PyMatrixExpr)
        .map_err(symrs_error)
}

/// Pull an output-space curvature action back through a matrix expression.
#[pyfunction]
fn pullback_curvature(
    py: Python<'_>,
    output: &PyMatrixExpr,
    parameter: &PyMatrixVar,
    direction: &PyMatrixExpr,
    output_action: &Bound<'_, PyAny>,
) -> PyResult<PyMatrixExpr> {
    let tangent = output.frechet(py, parameter, direction)?;
    let seed = output_action.call1((tangent,))?;
    let seed = seed.extract::<PyRef<'_, PyMatrixExpr>>()?;
    output.pullback(py, parameter, &seed)
}

/// Matrix-free Fisher action for independent categorical draws from logit rows.
#[pyfunction]
fn categorical_fisher_vector_product(
    py: Python<'_>,
    logits: &PyMatrixExpr,
    parameter: &PyMatrixVar,
    direction: &PyMatrixExpr,
) -> PyResult<PyMatrixExpr> {
    py.detach(|| {
        matrix_calc::categorical_fisher_vector_product(&logits.0, &parameter.0, &direction.0)
    })
    .map(PyMatrixExpr)
    .map_err(symrs_error)
}

/// Product of uncentered sample moments in column-major weight order.
#[pyfunction]
fn kfac_block(activations: &PyMatrixExpr, scores: &PyMatrixExpr) -> PyResult<PyMatrixExpr> {
    matrix_calc::kfac_block(&activations.0, &scores.0)
        .map(PyMatrixExpr)
        .map_err(symrs_error)
}

/// Block-diagonal rotary matrix acting on adjacent coordinate pairs.
#[pyfunction]
fn rope_rotation(py: Python<'_>, angles: Vec<Scalar>) -> PyResult<Rows> {
    py.detach(|| {
        guarded_matrix_rows(&matrix_calc::rope_rotation(&scalars(angles)).map_err(symrs_error)?)
    })
}

/// Inner product of query and key after independent pairwise rotations.
#[pyfunction]
fn rope_relative_score(
    py: Python<'_>,
    query: Vec<Scalar>,
    key: Vec<Scalar>,
    query_angles: Vec<Scalar>,
    key_angles: Vec<Scalar>,
) -> PyResult<PyExpr> {
    py.detach(|| {
        matrix_calc::rope_relative_score(
            &scalars(query),
            &scalars(key),
            &scalars(query_angles),
            &scalars(key_angles),
        )
    })
    .map(PyExpr::from_expr)
    .map_err(symrs_error)
}

fn positive_extent(size: usize) -> PyResult<NonZeroUsize> {
    NonZeroUsize::new(size).ok_or_else(|| PyValueError::new_err("dimension size must be positive"))
}
