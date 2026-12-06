//! Shape-checked matrix and tensor expressions, differentiation and exact realization.

use std::collections::BTreeMap;
use std::num::NonZeroUsize;

use num_traits::One;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyAny, PyTuple};
use symrs_ml::matrix_calc::{
    self, Dimension, MatrixAttributes, MatrixBindings, MatrixExpr, MatrixExprView, MatrixRelation,
    MatrixVar, ScalarMap, Shape, TensorExpr,
};

use crate::coerce::{Rows, Scalar, guarded_matrix_rows, matrix, rational, scalars};
use crate::core::PyExpr;
use crate::core::latex::{bmatrix, inline_math, latex, rational_latex, symbol_latex};
use crate::support::symrs_error;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyDimension>()?;
    module.add_class::<PyShape>()?;
    module.add_class::<PyMatrixVar>()?;
    module.add_class::<PyMatrixExpr>()?;
    module.add_class::<PyMatrixRelation>()?;
    module.add_function(wrap_pyfunction!(dims, module)?)?;
    module.add_function(wrap_pyfunction!(matrix_symbol, module)?)?;
    module.add_function(wrap_pyfunction!(block_matrix, module)?)?;
    module.add_function(wrap_pyfunction!(directional_derivative, module)?)?;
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

/// Create independent positive dimensions from whitespace-separated names.
#[pyfunction]
fn dims<'py>(py: Python<'py>, names: &str) -> PyResult<Bound<'py, PyTuple>> {
    let values = names
        .split_whitespace()
        .map(|name| Py::new(py, PyDimension(Dimension::named(name))))
        .collect::<PyResult<Vec<_>>>()?;
    PyTuple::new(py, values)
}

/// Create a typed real matrix symbol with optional spectral assumptions.
#[pyfunction(name = "MatrixSymbol", signature = (name, rows, cols, *, spd=false, psd=false, symmetric=false, orthonormal=false, projector=false))]
#[allow(clippy::too_many_arguments)]
fn matrix_symbol(
    name: String,
    rows: &Bound<'_, PyAny>,
    cols: &Bound<'_, PyAny>,
    spd: bool,
    psd: bool,
    symmetric: bool,
    orthonormal: bool,
    projector: bool,
) -> PyResult<PyMatrixExpr> {
    let shape = Shape::new(matrix_dimension(rows)?, matrix_dimension(cols)?);
    let attributes = MatrixAttributes::default()
        .with_spd(spd)
        .with_psd(psd)
        .with_symmetric(symmetric)
        .with_orthonormal(orthonormal)
        .with_projector(projector);
    MatrixExpr::variable_with_attributes(MatrixVar::new(name, shape), attributes)
        .map(PyMatrixExpr)
        .map_err(symrs_error)
}

/// Concatenate a rectangular grid of blocks without fixing any dimensions.
#[pyfunction(name = "BlockMatrix")]
fn block_matrix(py: Python<'_>, blocks: Vec<Vec<Py<PyMatrixExpr>>>) -> PyResult<PyMatrixExpr> {
    let blocks = blocks
        .into_iter()
        .map(|row| {
            row.into_iter()
                .map(|block| block.borrow(py).0.clone())
                .collect()
        })
        .collect();
    MatrixExpr::block(blocks)
        .map(PyMatrixExpr)
        .map_err(symrs_error)
}

/// The directional Fréchet derivative, including noncommuting products.
#[pyfunction(name = "D")]
fn directional_derivative(
    py: Python<'_>,
    expression: &PyMatrixExpr,
    variable: MatrixInput<'_>,
    direction: &PyMatrixExpr,
) -> PyResult<PyMatrixExpr> {
    expression.frechet(py, variable, direction)
}

fn matrix_dimension(value: &Bound<'_, PyAny>) -> PyResult<Dimension> {
    if let Ok(dimension) = value.extract::<PyRef<PyDimension>>() {
        return Ok(dimension.0.clone());
    }
    value
        .extract::<usize>()
        .and_then(positive_extent)
        .map(Dimension::known)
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

    fn __add__(&self, rhs: &Self) -> Self {
        Self(self.0.plus(&rhs.0))
    }

    fn _repr_latex_(&self) -> String {
        inline_math(&dimension_latex(&self.0))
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
pub(super) struct PyShape(pub(super) Shape);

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

#[derive(FromPyObject)]
enum MatrixInput<'py> {
    Variable(PyRef<'py, PyMatrixVar>),
    Symbol(PyRef<'py, PyMatrixExpr>),
}

impl MatrixInput<'_> {
    fn key(&self) -> PyResult<MatrixVar> {
        match self {
            Self::Variable(var) => Ok(var.0.clone()),
            Self::Symbol(expr) => match expr.0.view() {
                MatrixExprView::Variable(var) | MatrixExprView::AttributedVariable(var, _) => {
                    Ok(var.clone())
                }
                _ => Err(PyValueError::new_err("expected a formal matrix variable")),
            },
        }
    }
}

/// A shape-checked matrix equality assumption.
#[pyclass(frozen, name = "MatrixRelation", module = "symrs.ml.matrix_calc")]
struct PyMatrixRelation(MatrixRelation);

#[pymethods]
impl PyMatrixRelation {
    #[new]
    fn new(left: &PyMatrixExpr, right: &PyMatrixExpr) -> PyResult<Self> {
        MatrixRelation::new(left.0.clone(), right.0.clone())
            .map(Self)
            .map_err(symrs_error)
    }

    fn _repr_latex_(&self, py: Python<'_>) -> String {
        py.detach(|| {
            let mut remaining = 128;
            let (left, right) = self.0.sides();
            inline_math(&format!(
                "{} = {}",
                matrix_expr_latex(left, &mut remaining),
                matrix_expr_latex(right, &mut remaining)
            ))
        })
    }
}

/// An immutable matrix DAG with shape-checked operators and derivatives.
#[pyclass(frozen, name = "MatrixExpr", module = "symrs.ml.matrix_calc")]
pub(super) struct PyMatrixExpr(pub(super) MatrixExpr);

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

    #[getter(T)]
    fn transposed(&self) -> Self {
        self.transpose()
    }

    fn __add__(&self, rhs: &Self) -> PyResult<Self> {
        self.plus(rhs)
    }

    fn __sub__(&self, rhs: &Self) -> PyResult<Self> {
        self.0.minus(&rhs.0).map(Self).map_err(symrs_error)
    }

    fn __matmul__(&self, rhs: &Self) -> PyResult<Self> {
        self.matmul(rhs)
    }

    fn __mul__(&self, coefficient: Scalar) -> Self {
        self.scale(coefficient)
    }

    fn __rmul__(&self, coefficient: Scalar) -> Self {
        self.scale(coefficient)
    }

    fn __neg__(&self) -> Self {
        Self(self.0.scale(symrs::Expr::integer(-1)))
    }

    fn __eq__(&self, rhs: &Self) -> bool {
        self.0.same_expression(&rhs.0)
    }

    fn __pow__(&self, exponent: Scalar, modulo: Option<&Bound<'_, PyAny>>) -> PyResult<Self> {
        if modulo.is_some() {
            return Err(PyValueError::new_err(
                "matrix powers do not accept a modulus",
            ));
        }
        self.matrix_power(exponent)
    }

    fn matrix_power(&self, exponent: Scalar) -> PyResult<Self> {
        self.0
            .matrix_power(exponent.0)
            .map(Self)
            .map_err(symrs_error)
    }

    fn inner(&self, rhs: &Self) -> PyResult<Self> {
        self.0.inner(&rhs.0).map(Self).map_err(symrs_error)
    }

    fn frobenius_norm_squared(&self) -> Self {
        Self(self.0.frobenius_norm_squared())
    }

    fn sylvester(&self, rhs: &Self) -> PyResult<Self> {
        self.0.sylvester(&rhs.0).map(Self).map_err(symrs_error)
    }

    fn relation(&self, rhs: &Self) -> PyResult<PyMatrixRelation> {
        PyMatrixRelation::new(self, rhs)
    }

    /// Expand and normalize an expression, optionally using exact equality assumptions.
    #[pyo3(signature = (relations=None))]
    fn simplify(
        &self,
        py: Python<'_>,
        relations: Option<Vec<Py<PyMatrixRelation>>>,
    ) -> PyResult<Self> {
        let relations = owned_relations(py, relations);
        py.detach(|| matrix_calc::simplify_matrix(&self.0, &relations))
            .map(Self)
            .map_err(symrs_error)
    }

    /// Prove equality; `False` means that normalization did not prove the identity.
    #[pyo3(signature = (rhs, relations=None))]
    fn equivalent(
        &self,
        py: Python<'_>,
        rhs: &Self,
        relations: Option<Vec<Py<PyMatrixRelation>>>,
    ) -> PyResult<bool> {
        let relations = owned_relations(py, relations);
        py.detach(|| matrix_calc::matrices_equivalent(&self.0, &rhs.0, &relations))
            .map_err(symrs_error)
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

    fn frechet(
        &self,
        py: Python<'_>,
        variable: MatrixInput<'_>,
        direction: &Self,
    ) -> PyResult<Self> {
        let key = variable.key()?;
        py.detach(|| self.0.frechet(&key, &direction.0))
            .map(Self)
            .map_err(symrs_error)
    }

    fn pullback(&self, py: Python<'_>, variable: MatrixInput<'_>, seed: &Self) -> PyResult<Self> {
        let key = variable.key()?;
        py.detach(|| self.0.pullback(&key, &seed.0))
            .map(Self)
            .map_err(symrs_error)
    }

    fn gradient(&self, py: Python<'_>, variable: MatrixInput<'_>) -> PyResult<Self> {
        let key = variable.key()?;
        py.detach(|| self.0.gradient(&key))
            .map(Self)
            .map_err(symrs_error)
    }
}

fn owned_relations(
    py: Python<'_>,
    relations: Option<Vec<Py<PyMatrixRelation>>>,
) -> Vec<MatrixRelation> {
    relations
        .unwrap_or_default()
        .into_iter()
        .map(|relation| relation.borrow(py).0.clone())
        .collect()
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
        View::Variable(variable) | View::AttributedVariable(variable, _) => {
            symbol_latex(&variable.name)
        }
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
        View::Scale(c, x) => format!(r"{}\,{}", latex(c), render(x)),
        View::Block(rows) => bmatrix(
            rows.iter()
                .map(|row| row.iter().map(&mut render).collect::<Vec<_>>()),
        ),
        View::BlockSlice { source, row, col } => {
            format!(r"\left[{}\right]_{{({row},{col})}}", render(source))
        }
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
        View::MatrixPower(child, exponent) => power(render(child), &latex(exponent)),
        View::Sylvester(a, b) => apply(
            r"\operatorname{Sylvester}",
            format!("{}, {}", render(a), render(b)),
        ),
        View::Trace(child) => apply(r"\operatorname{tr}", render(child)),
        View::LogDet(child) => apply(r"\log\det", render(child)),
        View::Softmax(child) => apply(r"operatorname{softmax}", render(child)),
        View::Restricted { value, .. } => apply(r"operatorname{on primal domain}", render(value)),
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

pub(super) fn shape_latex(shape: &Shape) -> String {
    format!(
        r"{} \times {}",
        dimension_latex(&shape.rows),
        dimension_latex(&shape.cols)
    )
}

fn dimension_latex(dimension: &Dimension) -> String {
    dimension
        .terms()
        .map(|(fixed, factors)| {
            if factors.len() == 0 {
                return fixed.to_string();
            }
            let factors = factors.map(symbol_latex).collect::<Vec<_>>().join(r",");
            if fixed.is_one() {
                factors
            } else {
                format!(r"{fixed}\,{factors}")
            }
        })
        .collect::<Vec<_>>()
        .join(" + ")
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
        variable: MatrixInput<'_>,
        value: Vec<Vec<Scalar>>,
    ) -> PyResult<()> {
        let key = variable.key()?;
        py.detach(|| self.0.bind(key, matrix(value)?).map_err(symrs_error))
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
    let tangent = py
        .detach(|| output.0.frechet(&parameter.0, &direction.0))
        .map(PyMatrixExpr)
        .map_err(symrs_error)?;
    let seed = output_action.call1((tangent,))?;
    let seed = seed.extract::<PyRef<'_, PyMatrixExpr>>()?.0.clone();
    py.detach(|| output.0.pullback(&parameter.0, &seed))
        .map(PyMatrixExpr)
        .map_err(symrs_error)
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
