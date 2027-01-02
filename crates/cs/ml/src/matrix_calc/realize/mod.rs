//! Lowering of a shape-checked matrix DAG to bounded exact scalar matrices.

use std::collections::{BTreeMap, HashMap};
use std::num::NonZeroUsize;
use std::sync::Arc;

use num_traits::{One, Signed};
use symrs::math::{
    PredicateDecision, REAL_POSITIVE_DOMAIN_PREDICATE, SymbolicMatrixError, SymbolicMatrixLimits,
    SymbolicMatrixResource, is_exact_negative, is_exact_positive,
};
use symrs::{DomainCondition, Expr, SymbolicExprMatrix, abs, exp, ln};

use super::{MatrixCalcError, MatrixExpr, MatrixVar, Op, ScalarMap, Shape, Slot};

mod spectral;
use spectral::{matrix_power, sylvester, validate_attributes};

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
        self.evaluate_with_limits(expr, SymbolicMatrixLimits::unbounded())
    }

    /// Realizes the expression under explicit symbolic matrix limits.
    pub fn evaluate_with_limits(
        &self,
        expr: &MatrixExpr,
        lowering_bounds: SymbolicMatrixLimits,
    ) -> Result<SymbolicExprMatrix, MatrixCalcError> {
        let mut lowering = Lowering {
            bindings: self,
            bounds: lowering_bounds,
            memo: HashMap::new(),
        };
        let result = lowering.visit(expr)?;
        drop(lowering);
        discharge_proved_nonzero(Arc::unwrap_or_clone(result), lowering_bounds)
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
            Op::Variable(variable) | Op::AttributedVariable(variable, _) => {
                let value = self
                    .bindings
                    .matrices
                    .get(variable)
                    .ok_or_else(|| MatrixCalcError::UnboundMatrix(variable.name.clone()))?;
                if value.shape() != shape {
                    return Err(MatrixCalcError::ShapeMismatch);
                }
                if let Op::AttributedVariable(_, attributes) = expr.op() {
                    validate_attributes(value, *attributes, bounds)?;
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
            Op::Scale(coefficient, source) => {
                scale(self.visit(source)?.as_ref(), coefficient, bounds)?
            }
            Op::Block(rows) => self.blocks(rows, shape)?,
            Op::BlockSlice {
                source,
                layout,
                row,
                col,
            } => {
                let (i, j) = layout.origin(*row, *col);
                let offset = |d: Option<super::Dimension>| {
                    d.map(|d| d.realize(&self.bindings.dimensions))
                        .transpose()
                        .map(|n| n.unwrap_or(0))
                };
                block_slice(
                    self.visit(source)?.as_ref(),
                    shape,
                    (offset(i)?, offset(j)?),
                    bounds,
                )?
            }
            Op::MatrixPower(source, exponent) => {
                matrix_power(self.visit(source)?.as_ref(), exponent, bounds)?
            }
            Op::Sylvester(coefficient, rhs) => sylvester(
                self.visit(coefficient)?.as_ref(),
                self.visit(rhs)?.as_ref(),
                bounds,
            )?,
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
            Op::Inverse(a) => inverse(self.visit(a)?.as_ref(), bounds)?,
            Op::Trace(a) => scalar(self.visit(a)?.trace_with_limits(bounds)?, bounds)?,
            Op::LogDet(a) => scalar(
                checked_log(&determinant(self.visit(a)?.as_ref(), bounds)?)?,
                bounds,
            )?,
            Op::Softmax(a) => softmax(self.visit(a)?.as_ref(), bounds)?,
            Op::Restricted { value, guards } => {
                let sources = guards
                    .iter()
                    .map(|guard| self.visit(guard))
                    .collect::<Result<Vec<_>, _>>()?;
                let value = self.visit(value)?;
                inherit_conditions(
                    value.as_ref().clone(),
                    sources.iter().flat_map(|source| source.domain_conditions()),
                    bounds,
                )?
            }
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

    fn blocks(
        &mut self,
        blocks: &[Vec<MatrixExpr>],
        shape: (usize, usize),
    ) -> Result<SymbolicExprMatrix, MatrixCalcError> {
        let mut entries = Vec::new();
        let mut sources = Vec::new();
        let mut row_offset = 0;
        for row in blocks {
            let mut col_offset = 0;
            let mut row_height = 0;
            for block in row {
                let value = self.visit(block)?;
                check_count(
                    entries.len().saturating_add(value.stored_entries()),
                    self.bounds.max_input_entries,
                    SymbolicMatrixResource::InputEntries,
                )?;
                entries.extend(
                    value
                        .iter_stored()
                        .map(|(i, j, x)| (row_offset + i, col_offset + j, x.clone())),
                );
                let (m, n) = value.shape();
                row_height = m;
                col_offset += n;
                sources.push(value);
            }
            row_offset += row_height;
        }
        let value =
            SymbolicExprMatrix::from_triplets_with_limits(shape.0, shape.1, entries, self.bounds)?;
        inherit_conditions(
            value,
            sources.iter().flat_map(|source| source.domain_conditions()),
            self.bounds,
        )
    }
}

fn scale(
    source: &SymbolicExprMatrix,
    coefficient: &Expr,
    bounds: SymbolicMatrixLimits,
) -> Result<SymbolicExprMatrix, MatrixCalcError> {
    let (m, n) = source.shape();
    let entries = source
        .iter_stored()
        .map(|(i, j, value)| (i, j, Expr::mul([coefficient.clone(), value.clone()])));
    let value = SymbolicExprMatrix::from_triplets_with_limits(m, n, entries, bounds)?;
    inherit_conditions(
        value,
        source
            .domain_conditions()
            .iter()
            .chain(coefficient.domain_conditions()),
        bounds,
    )
}

fn block_slice(
    source: &SymbolicExprMatrix,
    shape: (usize, usize),
    (r, c): (usize, usize),
    bounds: SymbolicMatrixLimits,
) -> Result<SymbolicExprMatrix, MatrixCalcError> {
    let entries = source
        .iter_stored()
        .filter(|(i, j, _)| (r..r + shape.0).contains(i) && (c..c + shape.1).contains(j))
        .map(|(i, j, value)| (i - r, j - c, value.clone()));
    let value = SymbolicExprMatrix::from_triplets_with_limits(shape.0, shape.1, entries, bounds)?;
    inherit_conditions(value, source.domain_conditions(), bounds)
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

fn inverse(
    source: &SymbolicExprMatrix,
    bounds: SymbolicMatrixLimits,
) -> Result<SymbolicExprMatrix, MatrixCalcError> {
    if source.shape() != (1, 1) {
        return Ok(source.inverse_with_limits(bounds)?);
    }
    let value = source.trace_with_limits(bounds)?;
    if value.is_zero() {
        return Err(SymbolicMatrixError::Singular.into());
    }
    scalar(Expr::pow(value, -1)?, bounds)
}

fn softmax(
    source: &SymbolicExprMatrix,
    bounds: SymbolicMatrixLimits,
) -> Result<SymbolicExprMatrix, MatrixCalcError> {
    let (rows, cols) = source.shape();
    let count = cell_count((rows, cols))?;
    check_count(
        count,
        bounds.max_input_entries,
        SymbolicMatrixResource::InputEntries,
    )?;
    let zero = Expr::integer(0);
    let mut entries = Vec::with_capacity(count);
    for i in 0..rows {
        let logits = (0..cols).map(|j| source.get(i, j).unwrap_or(&zero));
        let center = logits
            .clone()
            .map(Expr::as_rational)
            .try_fold(None, |max, value| {
                let value = value?;
                Some(Some(max.map_or(value, |max| std::cmp::max(max, value))))
            })
            .flatten();
        let weights = logits
            .map(|logit| {
                let shifted = center.map_or_else(
                    || logit.clone(),
                    |max| Expr::add([logit.clone(), Expr::from_normalized_rational(-max)]),
                );
                if shifted.is_zero() {
                    Expr::integer(1)
                } else {
                    exp(shifted)
                }
            })
            .collect::<Vec<_>>();
        let total = Expr::add(weights.iter().cloned());
        let normalizer = Expr::pow(total, -1)?;
        entries.extend(
            weights
                .into_iter()
                .enumerate()
                .map(|(j, weight)| (i, j, Expr::mul([weight, normalizer.clone()]))),
        );
    }
    let value = SymbolicExprMatrix::from_triplets_with_limits(rows, cols, entries, bounds)?;
    inherit_conditions(value, source.domain_conditions(), bounds)
}

fn discharge_proved_nonzero(
    value: SymbolicExprMatrix,
    bounds: SymbolicMatrixLimits,
) -> Result<SymbolicExprMatrix, MatrixCalcError> {
    let mut proved: Vec<_> = value
        .domain_conditions()
        .iter()
        .filter(|condition| {
            let DomainCondition::NonZero(argument) = condition else {
                return false;
            };
            is_exact_positive(argument) == PredicateDecision::True
                || is_exact_negative(argument) == PredicateDecision::True
        })
        .collect();
    if proved.is_empty() {
        return Ok(value);
    }
    proved.sort_unstable();
    let entries = value.iter_stored().map(|(i, j, entry)| {
        let keep = entry
            .domain_conditions()
            .iter()
            .filter(|c| proved.binary_search(c).is_err());
        (
            i,
            j,
            entry.without_conditions().with_conditions(keep.cloned()),
        )
    });
    let (rows, cols) = value.shape();
    let normalized = SymbolicExprMatrix::from_triplets_with_limits(rows, cols, entries, bounds)?;
    inherit_conditions(
        normalized,
        value
            .domain_conditions()
            .iter()
            .filter(|c| proved.binary_search(c).is_err()),
        bounds,
    )
}

fn determinant(
    source: &SymbolicExprMatrix,
    bounds: SymbolicMatrixLimits,
) -> Result<Expr, MatrixCalcError> {
    if source.shape() == (1, 1) {
        return Ok(source.trace_with_limits(bounds)?);
    }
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
mod tests {
    use num_rational::BigRational;

    use super::*;
    use crate::matrix_calc::{Dimension, KronMap, TensorExpr};

    #[test]
    fn log_ad_checks_the_primal_domain_even_for_a_constant_or_higher_derivative() {
        let x = MatrixVar::new("x", Shape::scalar());
        let z = MatrixVar::new("z", Shape::scalar());
        let loss = MatrixExpr::variable(x.clone())
            .elementwise(ScalarMap::Log)
            .unwrap();
        let dx = loss.gradient(&x).unwrap();
        let dxx = dx.gradient(&x).unwrap();
        let dz = loss.gradient(&z).unwrap();
        let tangent = loss
            .frechet(&x, &MatrixExpr::fill(Shape::scalar(), Expr::integer(0)))
            .unwrap();
        let mut env = MatrixBindings::default();
        for value in [-1, 0] {
            env.bind(x.clone(), matrix([[value]])).unwrap();
            for result in [&dx, &dxx, &dz, &tangent] {
                assert!(matches!(
                    env.evaluate(result),
                    Err(MatrixCalcError::NonPositiveLog)
                ));
            }
        }
        env.bind(x.clone(), matrix([[2]])).unwrap();
        for (result, expected) in [
            (&dx, Expr::rational(1, 2).unwrap()),
            (&dxx, Expr::rational(-1, 4).unwrap()),
            (&dz, Expr::integer(0)),
            (&tangent, Expr::integer(0)),
        ] {
            assert_eq!(env.evaluate(result).unwrap().entry(0, 0).unwrap(), expected);
        }
        let t = Expr::symbol("t");
        env.bind(
            x,
            SymbolicExprMatrix::from_rows(vec![vec![t.clone()]]).unwrap(),
        )
        .unwrap();
        assert!(env.evaluate(&dz).unwrap().domain_conditions().contains(
            &DomainCondition::predicate(REAL_POSITIVE_DOMAIN_PREDICATE, [t])
        ));
    }

    #[test]
    fn singleton_logdet_supports_exponentials_and_rejects_negative_entries_in_ad() {
        let x = MatrixVar::new("x", Shape::scalar());
        let var = MatrixExpr::variable(x.clone());
        let mut env = MatrixBindings::default();
        env.bind(x.clone(), matrix([[-1]])).unwrap();
        let dx = var.logdet().unwrap().gradient(&x).unwrap();
        assert!(matches!(
            env.evaluate(&dx),
            Err(MatrixCalcError::NonPositiveLog)
        ));

        let t = Expr::symbol("t");
        env.bind(
            x.clone(),
            SymbolicExprMatrix::from_rows(vec![vec![t]]).unwrap(),
        )
        .unwrap();
        let loss = var.elementwise(ScalarMap::Exp).unwrap().logdet().unwrap();
        assert_eq!(
            env.evaluate(&loss.gradient(&x).unwrap()).unwrap(),
            matrix([[1]])
        );
    }

    #[test]
    fn softmax_centers_each_rational_row_and_ad_annihilates_row_shifts() {
        let mut env = MatrixBindings::default();
        let x = MatrixVar::new(
            "x",
            Shape::square(Dimension::known(NonZeroUsize::new(2).unwrap())),
        );
        let softmax = MatrixExpr::variable(x.clone()).softmax();
        env.bind(x.clone(), matrix([[1000, 1000], [-1001, -1000]]))
            .unwrap();
        let realized = env.evaluate(&softmax).unwrap();
        assert_eq!(realized.entry(0, 0).unwrap(), Expr::rational(1, 2).unwrap());
        assert_eq!(realized.entry(0, 1).unwrap(), Expr::rational(1, 2).unwrap());
        env.bind(x.clone(), matrix([[0, 0], [-1, 0]])).unwrap();
        assert_eq!(realized, env.evaluate(&softmax).unwrap());
        let ones = MatrixExpr::fill(x.shape.clone(), Expr::integer(1));
        let tangent = softmax.frechet(&x, &ones).unwrap();
        env.bind(x, matrix([[1000, 1000], [-1000, -1000]])).unwrap();
        assert_eq!(env.evaluate(&tangent).unwrap(), matrix([[0, 0], [0, 0]]));
    }

    #[test]
    fn bindings_check_named_shapes_when_bound_and_used() {
        let mut bindings = MatrixBindings::default();
        let n = Dimension::named("n");
        let var = MatrixVar::new("v", Shape::square(n.clone()));
        let expr = MatrixExpr::variable(var.clone());
        assert!(
            matches!(bindings.bind(var.clone(), matrix([[1, 0], [0, 1]])), Err(MatrixCalcError::UnboundDimension(name)) if name == "n")
        );
        bindings.define_dimension("n", NonZeroUsize::new(2).unwrap());
        assert!(
            matches!(bindings.evaluate(&expr), Err(MatrixCalcError::UnboundMatrix(name)) if name == "v")
        );
        assert!(matches!(
            bindings.bind(var.clone(), matrix([[1]])),
            Err(MatrixCalcError::ShapeMismatch)
        ));
        bindings.bind(var, matrix([[1, 2], [3, 4]])).unwrap();
        assert_eq!(bindings.evaluate(&expr).unwrap(), matrix([[1, 2], [3, 4]]));
        assert_eq!(
            bindings.evaluate(&MatrixExpr::extent(n)).unwrap(),
            matrix([[2]])
        );
        bindings.define_dimension("n", NonZeroUsize::MIN);
        assert!(matches!(
            bindings.evaluate(&expr),
            Err(MatrixCalcError::ShapeMismatch)
        ));
    }

    #[test]
    fn exact_matrix_ops_reuse_shared_dag_nodes() {
        let mut bindings = MatrixBindings::default();
        let a = bind(&mut bindings, "a", [[1, 2], [3, 4]]);
        let doubled = a.plus(&a).unwrap();
        let expr = doubled.hadamard(&a.transpose()).unwrap();
        let mut lowering = Lowering {
            bindings: &bindings,
            bounds: SymbolicMatrixLimits::default(),
            memo: HashMap::new(),
        };
        let result = lowering.visit(&expr).unwrap();
        assert!(Arc::ptr_eq(&result, &lowering.visit(&expr).unwrap()));
        assert_eq!(lowering.memo.len(), 4);
        assert_eq!(*result, matrix([[2, 12], [12, 32]]));
        let product = a.matmul(&a.inverse().unwrap()).unwrap();
        assert_eq!(
            bindings.evaluate(&product).unwrap(),
            matrix([[1, 0], [0, 1]])
        );
        assert_eq!(
            bindings.evaluate(&product.trace().unwrap()).unwrap(),
            matrix([[2]])
        );
    }

    #[test]
    fn kronecker_lowering_uses_both_quotient_and_remainder_indices() {
        let mut bindings = MatrixBindings::default();
        let a = bind(&mut bindings, "a", [[2], [3]]);
        let b = bind(&mut bindings, "b", [[5, 7, 11]]);
        let c = bind(&mut bindings, "c", [[1, 2, 3], [4, 5, 6]]);
        let mut kron = KronMap {
            a: a.shape().clone(),
            b: b.shape().clone(),
            target: Slot::A,
        };
        assert_eq!(
            bindings.evaluate(&a.kronecker(&b)).unwrap(),
            matrix([[10, 14, 22], [15, 21, 33]])
        );
        assert_eq!(
            bindings
                .evaluate(&MatrixExpr::tensor(&kron, &b, &c))
                .unwrap(),
            matrix([[52], [121]])
        );
        kron.target = Slot::B;
        assert_eq!(
            bindings
                .evaluate(&MatrixExpr::tensor(&kron, &a, &c))
                .unwrap(),
            matrix([[14, 19, 24]])
        );
    }

    #[test]
    fn scalar_maps_apply_to_implicit_zeros_and_preserve_exact_values() {
        let mut bindings = MatrixBindings::default();
        let a = bind(&mut bindings, "a", [[0, -8, 1]]);
        let power = ScalarMap::Power(BigRational::new(1.into(), 3.into()));
        assert_eq!(
            bindings.evaluate(&a.elementwise(power).unwrap()).unwrap(),
            matrix([[0, -2, 1]])
        );
        assert_eq!(
            bindings
                .evaluate(&a.elementwise(ScalarMap::Abs).unwrap())
                .unwrap(),
            matrix([[0, 8, 1]])
        );
        let result = bindings
            .evaluate(&a.elementwise(ScalarMap::Exp).unwrap())
            .unwrap();
        assert_eq!(result.entry(0, 0).unwrap(), Expr::integer(1));
        assert_eq!(result.entry(0, 1).unwrap(), exp(Expr::integer(-8)));
        assert!(matches!(
            bindings.evaluate(&a.elementwise(ScalarMap::Log).unwrap()),
            Err(MatrixCalcError::NonPositiveLog)
        ));
        let negative = bind(&mut bindings, "negative", [[1, -8]]);
        assert!(matches!(
            bindings.evaluate(&negative.elementwise(ScalarMap::Log).unwrap()),
            Err(MatrixCalcError::NonPositiveLog)
        ));
        let reciprocal = a
            .elementwise(ScalarMap::Power(BigRational::from_integer((-1).into())))
            .unwrap();
        assert!(matches!(
            bindings.evaluate(&reciprocal),
            Err(MatrixCalcError::Scalar(_))
        ));
    }

    #[test]
    fn sparse_map_and_product_keep_detached_source_conditions() {
        let mut bindings = MatrixBindings::default();
        let guard = DomainCondition::NonZero(Expr::symbol("x"));
        let guarded_zero = Expr::integer(0).with_domain_condition(guard.clone());
        let a = MatrixExpr::fill(Shape::scalar(), guarded_zero);
        let b = bind(&mut bindings, "b", [[2]]);
        let one = MatrixExpr::fill(
            Shape::scalar(),
            Expr::integer(1).with_domain_condition(guard.clone()),
        );
        let kron = KronMap {
            a: a.shape().clone(),
            b: b.shape().clone(),
            target: Slot::A,
        };
        for (expr, expected) in [
            (a.elementwise(ScalarMap::Exp).unwrap(), matrix([[1]])),
            (a.elementwise(ScalarMap::Abs).unwrap(), matrix([[0]])),
            (one.elementwise(ScalarMap::Log).unwrap(), matrix([[0]])),
            (a.hadamard(&b).unwrap(), matrix([[0]])),
            (a.kronecker(&b), matrix([[0]])),
            (MatrixExpr::tensor(&kron, &b, &a), matrix([[0]])),
        ] {
            let result = bindings.evaluate(&expr).unwrap();
            assert_eq!(
                result.entry(0, 0).unwrap().without_conditions(),
                expected.entry(0, 0).unwrap()
            );
            assert_eq!(result.domain_conditions(), std::slice::from_ref(&guard));
        }
    }

    #[test]
    fn logdet_rejects_nonpositive_determinants_and_preserves_symbolic_source_domain() {
        let mut bindings = MatrixBindings::default();
        let negative = bind(&mut bindings, "neg", [[1, 2], [3, 4]]);
        let singular = bind(&mut bindings, "zero", [[1, 1], [1, 1]]);
        for expr in [negative, singular] {
            assert!(matches!(
                bindings.evaluate(&expr.logdet().unwrap()),
                Err(MatrixCalcError::NonPositiveLog)
            ));
        }
        let a = bind(&mut bindings, "a", [[-2, 0], [0, -3]]);
        assert_eq!(
            bindings
                .evaluate(&a.logdet().unwrap())
                .unwrap()
                .entry(0, 0)
                .unwrap(),
            ln(Expr::integer(6))
        );
        let x = Expr::symbol("x");
        let y = Expr::symbol("y");
        let supplied = DomainCondition::NonZero(y);
        let guarded_x = x.with_domain_condition(supplied.clone());
        let expr = MatrixExpr::fill(Shape::scalar(), guarded_x)
            .logdet()
            .unwrap();
        let result = bindings.evaluate(&expr).unwrap();
        let positive = DomainCondition::predicate(REAL_POSITIVE_DOMAIN_PREDICATE, [x.clone()]);
        assert!(result.domain_conditions().contains(&supplied));
        assert!(result.domain_conditions().contains(&positive));
        assert_eq!(result.entry(0, 0).unwrap().without_conditions(), ln(x));
    }

    #[test]
    fn reindex_permutates_packed_axes_and_preserves_a_detached_guard() {
        let batch = Dimension::known(NonZeroUsize::new(2).unwrap());
        let steps = Dimension::named("steps");
        let features = batch.clone();
        let shape = Shape::new(batch.product(&steps), features.clone());
        let var = MatrixVar::new("tensor", shape);
        let tensor = TensorExpr::from_matrix(
            vec![batch, steps, features],
            MatrixExpr::variable(var.clone()),
        )
        .unwrap();
        let unfolded = tensor.unfold(&[2, 0, 1], 1).unwrap();
        let mut bindings = MatrixBindings::default();
        assert!(matches!(
            bindings.evaluate(&unfolded),
            Err(MatrixCalcError::UnboundDimension(name)) if name == "steps"
        ));
        bindings.define_dimension("steps", NonZeroUsize::new(3).unwrap());
        let guard = DomainCondition::NonZero(Expr::symbol("u"));
        let value = SymbolicExprMatrix::from_triplets(
            6,
            2,
            [
                (0, 0, Expr::integer(0).with_domain_condition(guard.clone())),
                (2, 1, Expr::integer(5)),
                (4, 0, Expr::integer(7)),
            ],
        )
        .unwrap();
        bindings.bind(var, value).unwrap();
        let result = bindings.evaluate(&unfolded).unwrap();
        assert_eq!(result.shape(), (2, 6));
        assert_eq!(result.stored_entries(), 2);
        assert_eq!(result.entry(0, 4).unwrap(), Expr::integer(7));
        assert_eq!(result.entry(1, 2).unwrap(), Expr::integer(5));
        assert_eq!(result.domain_conditions(), &[guard]);
    }

    #[test]
    fn resource_guards_distinguish_dense_work_from_sparse_shapes() {
        let bindings = MatrixBindings::default();
        let dim = Dimension::known(NonZeroUsize::new(9000).unwrap());
        let shape = Shape::square(dim.clone());
        let zero = MatrixExpr::fill(shape.clone(), Expr::integer(0));
        assert_eq!(bindings.evaluate(&zero).unwrap().stored_entries(), 0);
        for dense in [
            MatrixExpr::fill(shape, Expr::integer(1)),
            zero.elementwise(ScalarMap::Exp).unwrap(),
        ] {
            assert!(matches!(
                bindings.evaluate_with_limits(
                    &dense,
                    SymbolicMatrixLimits::unbounded().with_max_input_entries(64_000_000)
                ),
                Err(MatrixCalcError::Matrix(
                    SymbolicMatrixError::ResourceLimit {
                        resource: SymbolicMatrixResource::InputEntries,
                        ..
                    }
                ))
            ));
        }
        assert_eq!(
            bindings
                .evaluate(&MatrixExpr::identity(dim))
                .unwrap()
                .stored_entries(),
            9000
        );
        let huge = MatrixExpr::identity(Dimension::known(NonZeroUsize::MAX));
        let larger = huge.kronecker(&MatrixExpr::identity(Dimension::known(
            NonZeroUsize::new(2).unwrap(),
        )));
        assert!(matches!(
            bindings.evaluate(&larger),
            Err(MatrixCalcError::DimensionOverflow)
        ));
    }

    fn matrix<const R: usize, const C: usize>(data: [[i32; C]; R]) -> SymbolicExprMatrix {
        SymbolicExprMatrix::from_rows(
            data.into_iter()
                .map(|row| row.into_iter().map(Expr::integer).collect())
                .collect(),
        )
        .unwrap()
    }

    fn bind<const R: usize, const C: usize>(
        bindings: &mut MatrixBindings,
        name: &str,
        data: [[i32; C]; R],
    ) -> MatrixExpr {
        let shape = Shape::new(
            Dimension::known(NonZeroUsize::new(R).unwrap()),
            Dimension::known(NonZeroUsize::new(C).unwrap()),
        );
        let var = MatrixVar::new(name, shape);
        bindings.bind(var.clone(), matrix(data)).unwrap();
        MatrixExpr::variable(var)
    }
}
