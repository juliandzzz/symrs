use std::{collections::HashMap, sync::Arc};

use thiserror::Error;

use super::super::{MatrixCalcError, MatrixExpr, MatrixExprView, Shape};

/// A shape-checked linear map between real matrix spaces, with factors fixed at application.
/// Sums, compositions, and adjoints remain factored rather than expanding into Kronecker matrices.
#[derive(Clone, Debug)]
pub struct LinearSuperoperator {
    operator: Arc<Operator>,
    adjointed: bool,
}

/// A factor lacked the assumption needed to certify an orthogonal projector.
#[derive(Debug, Error)]
pub enum ProjectionFactorError {
    #[error(
        "row projector must be an identity or a matrix variable declared as an orthogonal projector"
    )]
    Row,
    #[error(
        "column projector must be an identity or a matrix variable declared as an orthogonal projector"
    )]
    Column,
}

impl LinearSuperoperator {
    /// Constructs `E ↦ L E R`, with input shape `(L.cols, R.rows)`.
    pub fn two_sided(left: &MatrixExpr, right: &MatrixExpr) -> Self {
        Self::two_sided_with_certificate(left.clone(), right.clone(), false)
    }

    /// Constructs `E ↦ (I - P) E (I - Q)` under declared orthogonal-projector assumptions.
    /// This is a self-adjoint idempotent on the Frobenius inner product space, hence PSD.
    pub fn orthogonal_complement_projector(
        row_projector: &MatrixExpr,
        column_projector: &MatrixExpr,
    ) -> Result<Self, ProjectionFactorError> {
        let left = complement(row_projector).ok_or(ProjectionFactorError::Row)?;
        let right = complement(column_projector).ok_or(ProjectionFactorError::Column)?;
        Ok(Self::two_sided_with_certificate(left, right, true))
    }

    pub fn input_shape(&self) -> &Shape {
        if self.adjointed {
            &self.operator.output
        } else {
            &self.operator.input
        }
    }

    pub fn output_shape(&self) -> &Shape {
        if self.adjointed {
            &self.operator.input
        } else {
            &self.operator.output
        }
    }

    /// Whether this operator was certified as a projection by its constructor.
    /// `false` does not exclude other operators from being projections.
    pub fn is_certified_orthogonal_projector(&self) -> bool {
        matches!(
            self.operator.action,
            Action::TwoSided {
                orthogonal_projector: true,
                ..
            }
        )
    }

    pub fn plus(&self, rhs: &Self) -> Result<Self, MatrixCalcError> {
        if self.input_shape() != rhs.input_shape() || self.output_shape() != rhs.output_shape() {
            return Err(MatrixCalcError::ShapeMismatch);
        }
        Ok(Self::new(
            self.input_shape().clone(),
            self.output_shape().clone(),
            Action::Sum(self.clone(), rhs.clone()),
        ))
    }

    /// Applies `rhs` first and then `self`.
    pub fn compose(&self, rhs: &Self) -> Result<Self, MatrixCalcError> {
        if rhs.output_shape() != self.input_shape() {
            return Err(MatrixCalcError::ShapeMismatch);
        }
        Ok(Self::new(
            rhs.input_shape().clone(),
            self.output_shape().clone(),
            Action::Compose(self.clone(), rhs.clone()),
        ))
    }

    /// Returns the adjoint with respect to the real Frobenius inner products.
    pub fn adjoint(&self) -> Self {
        Self {
            operator: Arc::clone(&self.operator),
            adjointed: !self.adjointed && !self.is_certified_orthogonal_projector(),
        }
    }

    pub fn apply(&self, direction: &MatrixExpr) -> Result<MatrixExpr, MatrixCalcError> {
        if self.input_shape() != direction.shape() {
            return Err(MatrixCalcError::ShapeMismatch);
        }
        let mut work = vec![Step::Apply(self, direction.clone(), false)];
        let mut values: Vec<MatrixExpr> = Vec::new();
        let mut memo: HashMap<_, (_, MatrixExpr)> = HashMap::new();
        while let Some(step) = work.pop() {
            match step {
                Step::Apply(op, input, reversed) => {
                    let reversed = reversed ^ op.adjointed;
                    let key = (Arc::as_ptr(&op.operator), input.id(), reversed);
                    if let Some((_, value)) = memo.get(&key) {
                        values.push(value.clone());
                        continue;
                    }
                    work.push(Step::Remember(key, input.clone()));
                    match &op.operator.action {
                        Action::TwoSided {
                            left,
                            right,
                            orthogonal_projector,
                        } => {
                            let value = if reversed && !orthogonal_projector {
                                left.transpose()
                                    .mul_unchecked(&input)
                                    .mul_unchecked(&right.transpose())
                            } else {
                                left.mul_unchecked(&input).mul_unchecked(right)
                            };
                            values.push(value);
                        }
                        Action::Sum(left, right) => {
                            work.push(Step::Add);
                            work.push(Step::Apply(right, input.clone(), reversed));
                            work.push(Step::Apply(left, input, reversed));
                        }
                        Action::Compose(outer, inner) => {
                            let (outer, inner) = if reversed {
                                (inner, outer)
                            } else {
                                (outer, inner)
                            };
                            work.push(Step::ApplyToLast(outer, reversed));
                            work.push(Step::Apply(inner, input, reversed));
                        }
                    }
                }
                Step::Remember(key, input) => {
                    // Keep the input alive so its pointer identity cannot be recycled.
                    memo.insert(
                        key,
                        (input, values.last().expect("operator result").clone()),
                    );
                }
                Step::ApplyToLast(op, reversed) => {
                    work.push(Step::Apply(
                        op,
                        values.pop().expect("inner operator result"),
                        reversed,
                    ));
                }
                Step::Add => {
                    let right = values.pop().expect("right summand");
                    let left = values.pop().expect("left summand");
                    values.push(left.add_unchecked(&right));
                }
            }
        }
        Ok(values.pop().expect("linear operator application result"))
    }

    fn two_sided_with_certificate(
        left: MatrixExpr,
        right: MatrixExpr,
        orthogonal_projector: bool,
    ) -> Self {
        let input = Shape::new(left.shape().cols.clone(), right.shape().rows.clone());
        let output = Shape::new(left.shape().rows.clone(), right.shape().cols.clone());
        Self::new(
            input,
            output,
            Action::TwoSided {
                left,
                right,
                orthogonal_projector,
            },
        )
    }

    fn new(input: Shape, output: Shape, action: Action) -> Self {
        Self {
            operator: Arc::new(Operator {
                input,
                output,
                action,
            }),
            adjointed: false,
        }
    }
}

#[derive(Debug)]
struct Operator {
    input: Shape,
    output: Shape,
    action: Action,
}

#[derive(Debug)]
enum Action {
    TwoSided {
        left: MatrixExpr,
        right: MatrixExpr,
        orthogonal_projector: bool,
    },
    Sum(LinearSuperoperator, LinearSuperoperator),
    Compose(LinearSuperoperator, LinearSuperoperator),
}

type EvalKey = (*const Operator, usize, bool);

enum Step<'a> {
    Apply(&'a LinearSuperoperator, MatrixExpr, bool),
    ApplyToLast(&'a LinearSuperoperator, bool),
    Remember(EvalKey, MatrixExpr),
    Add,
}

fn complement(projector: &MatrixExpr) -> Option<MatrixExpr> {
    match projector.view() {
        MatrixExprView::Identity => Some(MatrixExpr::zero(projector.shape())),
        MatrixExprView::AttributedVariable(_, attrs) if attrs.is_projector() => Some(
            MatrixExpr::identity(projector.shape().rows.clone())
                .add_unchecked(&projector.scale(symrs::Expr::integer(-1))),
        ),
        _ => None,
    }
}
