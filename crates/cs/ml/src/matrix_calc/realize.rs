//! Lowering of a shape-checked matrix DAG to bounded exact scalar matrices.

use std::collections::{BTreeMap, HashMap};
use std::num::NonZeroUsize;
use std::sync::Arc;

use num_traits::{One, Signed};
use symrs::{
    DomainCondition, Expr, PredicateDecision, REAL_POSITIVE_DOMAIN_PREDICATE, SymbolicExprMatrix,
    SymbolicMatrixError, SymbolicMatrixLimits, SymbolicMatrixResource, abs, exp, is_exact_positive,
    ln,
};

use super::{MatrixCalcError, MatrixExpr, MatrixVar, Op, ScalarMap, Shape, Slot};

/// Concrete sizes and exact scalar matrices for the formal inputs of a matrix expression.
#[derive(Default)]
pub struct MatrixBindings {
    dimensions: BTreeMap<String, NonZeroUsize>,
    matrices: BTreeMap<MatrixVar, Arc<SymbolicExprMatrix>>,
}

impl MatrixBindings {
    /// Defines or replaces a named size. Bound matrices are checked against the current sizes
    /// when used.
    pub fn define_dimension(&mut self, name: impl Into<String>, size: NonZeroUsize) {
        self.dimensions.insert(name.into(), size);
    }

    /// Binds an exact matrix to a formal input whose named sizes are already defined.
    pub fn bind(
        &mut self,
        variable: MatrixVar,
        value: SymbolicExprMatrix,
    ) -> Result<(), MatrixCalcError> {
        if value.shape() != self.realize_shape(&variable.shape)? {
            return Err(MatrixCalcError::ShapeMismatch);
        }
        let bounds = SymbolicMatrixLimits::default();
        check_shape(value.shape(), bounds)?;
        check_count(
            value.stored_entries(),
            bounds.max_nonzero_entries,
            SymbolicMatrixResource::MatrixEntries,
        )?;
        check_count(
            value.domain_conditions().len(),
            bounds.max_domain_conditions,
            SymbolicMatrixResource::DomainConditions,
        )?;
        for (_, _, entry) in value.iter_stored() {
            check_count(
                entry.node_count(),
                bounds.max_expression_nodes,
                SymbolicMatrixResource::ExpressionNodes,
            )?;
        }
        self.matrices.insert(variable, Arc::new(value));
        Ok(())
    }

    /// Realizes the expression under the default symbolic matrix limits.
    ///
    /// Log-determinants use the bounded polynomial determinant backend; inverses
    /// use the exact rational-function backend.
    pub fn evaluate(&self, expr: &MatrixExpr) -> Result<SymbolicExprMatrix, MatrixCalcError> {
        let mut lowering = Lowering {
            bindings: self,
            bounds: SymbolicMatrixLimits::default(),
            memo: HashMap::new(),
        };
        let result = lowering.visit(expr)?;
        drop(lowering);
        Ok(Arc::unwrap_or_clone(result))
    }

    fn realize_shape(&self, shape: &Shape) -> Result<(usize, usize), MatrixCalcError> {
        Ok((
            shape.rows.realize(&self.dimensions)?,
            shape.cols.realize(&self.dimensions)?,
        ))
    }
}

struct Lowering<'a> {
    bindings: &'a MatrixBindings,
    bounds: SymbolicMatrixLimits,
    memo: HashMap<usize, Arc<SymbolicExprMatrix>>,
}

impl Lowering<'_> {
    fn visit(&mut self, expr: &MatrixExpr) -> Result<Arc<SymbolicExprMatrix>, MatrixCalcError> {
        let id = expr.id();
        if let Some(value) = self.memo.get(&id) {
            return Ok(Arc::clone(value));
        }
        let shape = self.bindings.realize_shape(expr.shape())?;
        let bounds = self.bounds;
        check_shape(shape, bounds)?;
        let value = match expr.op() {
            Op::Variable(variable) => {
                let value = self
                    .bindings
                    .matrices
                    .get(variable)
                    .ok_or_else(|| MatrixCalcError::UnboundMatrix(variable.name.clone()))?;
                if value.shape() != shape {
                    return Err(MatrixCalcError::ShapeMismatch);
                }
                self.memo.insert(id, Arc::clone(value));
                return Ok(Arc::clone(value));
            }
            Op::Fill(value) => fill(shape, value, bounds)?,
            Op::Extent(dim) => scalar(
                Expr::integer(dim.realize(&self.bindings.dimensions)?),
                bounds,
            )?,
            Op::Identity => SymbolicExprMatrix::identity_with_limits(shape.0, bounds)?,
            Op::Add(a, b) => self
                .visit(a)?
                .add_with_limits(self.visit(b)?.as_ref(), bounds)?,
            Op::Matmul(a, b) => self
                .visit(a)?
                .mul_with_limits(self.visit(b)?.as_ref(), bounds)?,
            Op::Hadamard(a, b) => {
                hadamard(self.visit(a)?.as_ref(), self.visit(b)?.as_ref(), bounds)?
            }
            Op::Tensor(map, lhs, rhs) => tensor(
                map.target,
                shape,
                self.visit(lhs)?.as_ref(),
                self.visit(rhs)?.as_ref(),
                bounds,
            )?,
            Op::Transpose(a) => self.visit(a)?.transpose_with_limits(bounds)?,
            Op::Inverse(a) => self.visit(a)?.inverse_with_limits(bounds)?,
            Op::Trace(a) => scalar(self.visit(a)?.trace_with_limits(bounds)?, bounds)?,
            Op::LogDet(a) => scalar(
                checked_log(&determinant(self.visit(a)?.as_ref(), bounds)?)?,
                bounds,
            )?,
            Op::Map(map, a) => map_entries(map, self.visit(a)?.as_ref(), bounds)?,
            Op::Reindex(order, a) => {
                let source = self.visit(a)?;
                let strides = order.strides(&self.bindings.dimensions)?;
                reindex(shape, &source, &strides, bounds)?
            }
        };
        let value = Arc::new(value);
        self.memo.insert(id, Arc::clone(&value));
        Ok(value)
    }
}

fn fill(
    shape: (usize, usize),
    value: &Expr,
    bounds: SymbolicMatrixLimits,
) -> Result<SymbolicExprMatrix, MatrixCalcError> {
    if value.is_zero() {
        return Ok(SymbolicExprMatrix::from_triplets_with_limits(
            shape.0,
            shape.1,
            [(0, 0, value.clone())],
            bounds,
        )?);
    }
    check_count(
        cell_count(shape)?,
        bounds.max_input_entries,
        SymbolicMatrixResource::InputEntries,
    )?;
    let entries = coordinates(shape).map(|(i, j)| (i, j, value.clone()));
    Ok(SymbolicExprMatrix::from_triplets_with_limits(
        shape.0, shape.1, entries, bounds,
    )?)
}

fn scalar(
    value: Expr,
    bounds: SymbolicMatrixLimits,
) -> Result<SymbolicExprMatrix, MatrixCalcError> {
    Ok(SymbolicExprMatrix::from_triplets_with_limits(
        1,
        1,
        [(0, 0, value)],
        bounds,
    )?)
}

fn hadamard(
    a: &SymbolicExprMatrix,
    b: &SymbolicExprMatrix,
    bounds: SymbolicMatrixLimits,
) -> Result<SymbolicExprMatrix, MatrixCalcError> {
    let (a, b) = if a.stored_entries() <= b.stored_entries() {
        (a, b)
    } else {
        (b, a)
    };
    let entries = a.iter_stored().filter_map(|(i, j, x)| {
        b.get(i, j)
            .map(|y| (i, j, Expr::mul([x.clone(), y.clone()])))
    });
    from_binary_entries(a.shape(), entries, a, b, bounds)
}

fn tensor(
    target: Slot,
    shape: (usize, usize),
    lhs: &SymbolicExprMatrix,
    rhs: &SymbolicExprMatrix,
    bounds: SymbolicMatrixLimits,
) -> Result<SymbolicExprMatrix, MatrixCalcError> {
    match target {
        Slot::Product => {
            check_count(
                lhs.stored_entries().saturating_mul(rhs.stored_entries()),
                bounds.max_input_entries,
                SymbolicMatrixResource::InputEntries,
            )?;
            let (rows_b, cols_b) = rhs.shape();
            let entries = lhs.iter_stored().flat_map(|(i, j, a)| {
                rhs.iter_stored().map(move |(k, l, b)| {
                    (
                        i * rows_b + k,
                        j * cols_b + l,
                        Expr::mul([a.clone(), b.clone()]),
                    )
                })
            });
            from_binary_entries(shape, entries, lhs, rhs, bounds)
        }
        Slot::A | Slot::B => {
            // Each stored product entry corresponds to exactly one pair of factor entries.
            let (rows_b, cols_b) = if matches!(target, Slot::A) {
                lhs.shape()
            } else {
                shape
            };
            let entries = rhs.iter_stored().filter_map(|(r, c, product)| {
                let a = (r / rows_b, c / cols_b);
                let b = (r % rows_b, c % cols_b);
                let ((i, j), (k, l)) = if matches!(target, Slot::A) {
                    (a, b)
                } else {
                    (b, a)
                };
                lhs.get(k, l)
                    .map(|factor| (i, j, Expr::mul([factor.clone(), product.clone()])))
            });
            from_binary_entries(shape, entries, lhs, rhs, bounds)
        }
    }
}

fn from_binary_entries(
    (rows, cols): (usize, usize),
    entries: impl IntoIterator<Item = (usize, usize, Expr)>,
    lhs: &SymbolicExprMatrix,
    rhs: &SymbolicExprMatrix,
    bounds: SymbolicMatrixLimits,
) -> Result<SymbolicExprMatrix, MatrixCalcError> {
    let value = SymbolicExprMatrix::from_triplets_with_limits(rows, cols, entries, bounds)?;
    inherit_conditions(
        value,
        lhs.domain_conditions()
            .iter()
            .chain(rhs.domain_conditions()),
        bounds,
    )
}

fn determinant(
    source: &SymbolicExprMatrix,
    bounds: SymbolicMatrixLimits,
) -> Result<Expr, MatrixCalcError> {
    if source.domain_conditions().is_empty() {
        return Ok(source.determinant_with_limits(bounds)?);
    }
    // The polynomial backend rejects guards on entries. The source matrix already holds
    // those guards separately; restore them on the determinant before taking its logarithm.
    check_count(
        source.rows(),
        bounds.max_determinant_dimension,
        SymbolicMatrixResource::DeterminantDimension,
    )?;
    let entries = source
        .iter_stored()
        .map(|(i, j, value)| (i, j, value.without_conditions()));
    let unguarded = SymbolicExprMatrix::from_triplets_with_limits(
        source.rows(),
        source.columns(),
        entries,
        bounds,
    )?;
    let det = unguarded.determinant_with_limits(bounds)?;
    Ok(det.with_conditions(source.domain_conditions().iter().cloned()))
}

fn map_entries(
    map: &ScalarMap,
    source: &SymbolicExprMatrix,
    bounds: SymbolicMatrixLimits,
) -> Result<SymbolicExprMatrix, MatrixCalcError> {
    let (rows, cols) = source.shape();
    let count = cell_count((rows, cols))?;
    let implicit_zero = if source.stored_entries() < count {
        Some(map_scalar(map, &Expr::integer(0))?)
    } else {
        None
    };
    let mut error = None;
    let mut stop_on_error = |value: Result<_, _>| match value {
        Ok(entry) => Some(entry),
        Err(err) => {
            error = Some(err);
            None
        }
    };
    let result = match implicit_zero {
        Some(zero) if !zero.is_zero() => {
            check_count(
                count,
                bounds.max_input_entries,
                SymbolicMatrixResource::InputEntries,
            )?;
            let entries = coordinates((rows, cols)).map_while(|(i, j)| {
                let value = source
                    .get(i, j)
                    .map_or_else(|| Ok(zero.clone()), |x| map_scalar(map, x));
                stop_on_error(value.map(|value| (i, j, value)))
            });
            SymbolicExprMatrix::from_triplets_with_limits(rows, cols, entries, bounds)
        }
        _ => {
            let entries = source.iter_stored().map_while(|(i, j, x)| {
                stop_on_error(map_scalar(map, x).map(|value| (i, j, value)))
            });
            SymbolicExprMatrix::from_triplets_with_limits(rows, cols, entries, bounds)
        }
    };
    if let Some(err) = error {
        return Err(err);
    }
    inherit_conditions(result?, source.domain_conditions().iter(), bounds)
}

fn map_scalar(map: &ScalarMap, value: &Expr) -> Result<Expr, MatrixCalcError> {
    let result = match map {
        ScalarMap::Exp if value.is_zero() => Expr::integer(1),
        ScalarMap::Exp => exp(value),
        ScalarMap::Log => return checked_log(value),
        ScalarMap::Abs => value
            .as_rational()
            .map_or_else(|| abs(value), |r| Expr::from_normalized_rational(r.abs())),
        ScalarMap::Power(power) => Expr::pow_rational(value.clone(), power.clone())?,
    };
    Ok(result.with_conditions(value.domain_conditions().iter().cloned()))
}

fn checked_log(value: &Expr) -> Result<Expr, MatrixCalcError> {
    if let Some(value) = value.as_rational()
        && !value.is_positive()
    {
        return Err(MatrixCalcError::NonPositiveLog);
    }
    match is_exact_positive(value) {
        PredicateDecision::False => Err(MatrixCalcError::NonPositiveLog),
        PredicateDecision::True if value.as_rational().is_some_and(One::is_one) => {
            Ok(Expr::integer(0).with_conditions(value.domain_conditions().iter().cloned()))
        }
        PredicateDecision::True => Ok(ln(value)),
        PredicateDecision::Unknown => {
            Ok(ln(value).with_domain_condition(DomainCondition::predicate(
                REAL_POSITIVE_DOMAIN_PREDICATE,
                [value.without_conditions()],
            )))
        }
    }
}

fn reindex(
    (rows, cols): (usize, usize),
    source: &SymbolicExprMatrix,
    strides: &[(usize, usize, usize)],
    bounds: SymbolicMatrixLimits,
) -> Result<SymbolicExprMatrix, MatrixCalcError> {
    let entries = source.iter_stored().map(|(i, j, value)| {
        let index = i * source.columns() + j;
        let destination = strides
            .iter()
            .map(|&(extent, input, output)| (index / input % extent) * output)
            .sum::<usize>();
        (destination / cols, destination % cols, value.clone())
    });
    let value = SymbolicExprMatrix::from_triplets_with_limits(rows, cols, entries, bounds)?;
    inherit_conditions(value, source.domain_conditions().iter(), bounds)
}

fn inherit_conditions<'a>(
    value: SymbolicExprMatrix,
    conditions: impl IntoIterator<Item = &'a DomainCondition>,
    bounds: SymbolicMatrixLimits,
) -> Result<SymbolicExprMatrix, MatrixCalcError> {
    let mut conditions = conditions.into_iter().peekable();
    if conditions.peek().is_none() {
        return Ok(value);
    }
    // A guarded zero keeps source restrictions matrix-wide even when no output entry is stored.
    let marker = Expr::integer(0).with_conditions(conditions.cloned());
    let (rows, cols) = value.shape();
    let restricted_zero =
        SymbolicExprMatrix::from_triplets_with_limits(rows, cols, [(0, 0, marker)], bounds)?;
    Ok(value.add_with_limits(&restricted_zero, bounds)?)
}

fn cell_count((rows, cols): (usize, usize)) -> Result<usize, MatrixCalcError> {
    rows.checked_mul(cols)
        .ok_or(MatrixCalcError::DimensionOverflow)
}

fn coordinates((rows, cols): (usize, usize)) -> impl Iterator<Item = (usize, usize)> {
    (0..rows).flat_map(move |i| (0..cols).map(move |j| (i, j)))
}

fn check_shape(
    (rows, cols): (usize, usize),
    bounds: SymbolicMatrixLimits,
) -> Result<(), SymbolicMatrixError> {
    check_count(rows, bounds.max_rows, SymbolicMatrixResource::Rows)?;
    check_count(cols, bounds.max_columns, SymbolicMatrixResource::Columns)
}

fn check_count(
    count: usize,
    limit: usize,
    resource: SymbolicMatrixResource,
) -> Result<(), SymbolicMatrixError> {
    if count > limit {
        return Err(SymbolicMatrixError::ResourceLimit { resource, limit });
    }
    Ok(())
}

#[cfg(test)]
#[path = "realization_tests.rs"]
mod tests;
