//! Domain assumptions and symbolic matrix operations shared by AD and relations.

mod normal_form;

use num_traits::{One, Signed, Zero};
use symrs::Expr;

use super::{Dimension, MatrixCalcError, MatrixExpr, MatrixVar, Op, Shape};

pub(crate) use normal_form::trace_polynomial_is_zero;
pub use normal_form::{MatrixRelation, matrices_equivalent, simplify_matrix};

/// Declared real matrix assumptions. Orthonormal means orthonormal columns;
/// projector means symmetric and idempotent (an orthogonal projector).
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Hash, Ord, PartialOrd)]
pub struct MatrixAttributes {
    spd: bool,
    psd: bool,
    symmetric: bool,
    orthonormal: bool,
    projector: bool,
}

impl MatrixAttributes {
    #[must_use]
    pub const fn with_spd(mut self, enabled: bool) -> Self {
        self.spd = enabled;
        self
    }

    #[must_use]
    pub const fn with_psd(mut self, enabled: bool) -> Self {
        self.psd = enabled;
        self
    }

    #[must_use]
    pub const fn with_symmetric(mut self, enabled: bool) -> Self {
        self.symmetric = enabled;
        self
    }

    #[must_use]
    pub const fn with_orthonormal(mut self, enabled: bool) -> Self {
        self.orthonormal = enabled;
        self
    }

    #[must_use]
    pub const fn with_projector(mut self, enabled: bool) -> Self {
        self.projector = enabled;
        self
    }

    pub const fn is_spd(self) -> bool {
        self.spd
    }
    pub const fn is_psd(self) -> bool {
        self.spd || self.psd || self.projector
    }
    pub const fn is_symmetric(self) -> bool {
        self.symmetric || self.is_psd()
    }
    pub const fn is_orthonormal(self) -> bool {
        self.orthonormal
    }
    pub const fn is_projector(self) -> bool {
        self.projector
    }
}

impl MatrixExpr {
    pub fn variable_with_attributes(
        variable: MatrixVar,
        attributes: MatrixAttributes,
    ) -> Result<Self, MatrixCalcError> {
        if attributes.is_symmetric() && variable.shape.rows != variable.shape.cols {
            return Err(MatrixCalcError::InvalidAttributes);
        }
        if attributes == MatrixAttributes::default() {
            return Ok(Self::variable(variable));
        }
        Ok(Self::node(
            variable.shape.clone(),
            Op::AttributedVariable(variable, attributes),
        ))
    }

    /// Structural equality of immutable expressions, including declared assumptions.
    pub fn same_expression(&self, rhs: &Self) -> bool {
        self == rhs
    }

    pub fn minus(&self, rhs: &Self) -> Result<Self, MatrixCalcError> {
        self.plus(&rhs.scale(Expr::integer(-1)))
    }

    pub fn inner(&self, rhs: &Self) -> Result<Self, MatrixCalcError> {
        self.same_shape(rhs)?;
        self.transpose().matmul(rhs)?.trace()
    }

    pub fn frobenius_norm_squared(&self) -> Self {
        Self::node(
            Shape::scalar(),
            Op::Trace(self.transpose().mul_unchecked(self)),
        )
    }

    /// Pointwise real spectral power, not entrywise exponentiation. Noninteger
    /// powers are interpreted on positive definite matrices, also allowing
    /// positive semidefinite matrices for positive rational exponents.
    pub fn matrix_power(&self, exponent: Expr) -> Result<Self, MatrixCalcError> {
        self.square()?;
        if exponent.as_rational().is_some_and(One::is_one) {
            return Ok(self.clone());
        }
        if exponent
            .as_rational()
            .is_some_and(|p| p == &(-num_rational::BigRational::one()))
        {
            return self.inverse();
        }
        Ok(Self::node(
            self.shape().clone(),
            Op::MatrixPower(self.clone(), exponent),
        ))
    }

    /// Solve `A X + X A = H` on the domain where the Sylvester map is nonsingular.
    pub fn sylvester(&self, rhs: &Self) -> Result<Self, MatrixCalcError> {
        self.square()?;
        self.same_shape(rhs)?;
        Ok(self.sylvester_unchecked(rhs))
    }

    /// Form a rectangular grid of compatible blocks, with additive symbolic extents.
    pub fn block(rows: Vec<Vec<Self>>) -> Result<Self, MatrixCalcError> {
        let layout = Self::block_layout(&rows)?;
        Ok(Self::node(layout.shape(), Op::Block(rows)))
    }

    /// True only when the expression structure guarantees real symmetry.
    pub fn is_symmetric(&self) -> bool {
        if self.shape().rows != self.shape().cols {
            return false;
        }
        if self.shape() == &Shape::scalar() {
            return true;
        }
        match self.op() {
            Op::Identity | Op::Fill(_) => true,
            Op::AttributedVariable(_, attrs) => attrs.is_symmetric(),
            Op::Transpose(x)
            | Op::Inverse(x)
            | Op::MatrixPower(x, _)
            | Op::Scale(_, x)
            | Op::Restricted { value: x, .. } => x.is_symmetric(),
            Op::Add(a, b) | Op::Hadamard(a, b) => a.is_symmetric() && b.is_symmetric(),
            Op::Matmul(a, b) => &a.transpose() == b,
            Op::Sylvester(a, b) => a.is_symmetric() && b.is_symmetric(),
            _ => false,
        }
    }

    pub(super) fn spectral_psd(&self) -> bool {
        match self.op() {
            Op::Identity => true,
            Op::Fill(c) => c.as_rational().is_some_and(|q| !q.is_negative()),
            Op::AttributedVariable(_, attrs) => attrs.is_psd(),
            Op::Matmul(a, b) => &a.transpose() == b,
            Op::Add(a, b) => a.spectral_psd() && b.spectral_psd(),
            Op::Scale(c, x) => c
                .as_rational()
                .is_some_and(|q| q.is_zero() || (!q.is_negative() && x.spectral_psd())),
            Op::MatrixPower(x, p) => p
                .as_rational()
                .is_some_and(|q| q.is_positive() && x.spectral_psd()),
            _ => false,
        }
    }

    pub(super) fn spectral_pd(&self) -> bool {
        match self.op() {
            Op::Identity => true,
            Op::AttributedVariable(_, attrs) => attrs.is_spd(),
            Op::Add(a, b) => {
                (a.spectral_pd() && b.spectral_psd()) || (a.spectral_psd() && b.spectral_pd())
            }
            Op::Scale(c, x) => c.as_rational().is_some_and(Signed::is_positive) && x.spectral_pd(),
            Op::MatrixPower(x, _) | Op::Inverse(x) => x.spectral_pd(),
            _ => false,
        }
    }

    pub(super) fn sylvester_unchecked(&self, rhs: &Self) -> Self {
        Self::node(
            self.shape().clone(),
            Op::Sylvester(self.clone(), rhs.clone()),
        )
    }

    pub(super) fn block_layout(rows: &[Vec<Self>]) -> Result<BlockLayout, MatrixCalcError> {
        let shapes = rows
            .iter()
            .map(|row| row.iter().map(Self::shape).collect())
            .collect::<Vec<_>>();
        BlockLayout::check(&shapes)
    }

    pub(super) fn block_slice(&self, layout: &BlockLayout, row: usize, col: usize) -> Self {
        Self::node(
            layout.cell(row, col),
            Op::BlockSlice {
                source: self.clone(),
                layout: layout.clone(),
                row,
                col,
            },
        )
    }

    pub(super) fn embed_in_block(&self, layout: &BlockLayout, row: usize, col: usize) -> Self {
        let grid = layout
            .cells()
            .enumerate()
            .map(|(i, cells)| {
                cells
                    .enumerate()
                    .map(|(j, shape)| {
                        if (i, j) == (row, col) {
                            self.clone()
                        } else {
                            Self::zero(&shape)
                        }
                    })
                    .collect()
            })
            .collect();
        Self::node(layout.shape(), Op::Block(grid))
    }
}

/// Partition used by reverse AD to select a block of an arbitrary cotangent.
#[derive(Clone, Debug, Eq, PartialEq, Hash, Ord, PartialOrd)]
pub(super) struct BlockLayout {
    rows: Vec<Dimension>,
    cols: Vec<Dimension>,
}

impl BlockLayout {
    pub(super) fn check(blocks: &[Vec<&Shape>]) -> Result<Self, MatrixCalcError> {
        let first = blocks
            .first()
            .filter(|row| !row.is_empty())
            .ok_or(MatrixCalcError::ShapeMismatch)?;
        let cols = first.iter().map(|x| x.cols.clone()).collect::<Vec<_>>();
        let rows = blocks
            .iter()
            .map(|row| {
                if row.len() != cols.len() {
                    return Err(MatrixCalcError::ShapeMismatch);
                }
                let height = &row[0].rows;
                if row
                    .iter()
                    .zip(&cols)
                    .any(|(x, width)| &x.rows != height || &x.cols != width)
                {
                    return Err(MatrixCalcError::ShapeMismatch);
                }
                Ok(height.clone())
            })
            .collect::<Result<_, _>>()?;
        Ok(Self { rows, cols })
    }

    fn cell(&self, row: usize, col: usize) -> Shape {
        Shape::new(self.rows[row].clone(), self.cols[col].clone())
    }

    fn cells(&self) -> impl Iterator<Item = impl Iterator<Item = Shape> + '_> + '_ {
        self.rows.iter().map(|m| {
            self.cols
                .iter()
                .map(move |n| Shape::new(m.clone(), n.clone()))
        })
    }

    pub(super) fn origin(&self, row: usize, col: usize) -> (Option<Dimension>, Option<Dimension>) {
        (
            sum_dimensions(&self.rows[..row]),
            sum_dimensions(&self.cols[..col]),
        )
    }

    fn shape(&self) -> Shape {
        Shape::new(
            sum_dimensions(&self.rows).expect("nonempty row grid"),
            sum_dimensions(&self.cols).expect("nonempty column grid"),
        )
    }
}

fn sum_dimensions(dimensions: &[Dimension]) -> Option<Dimension> {
    dimensions
        .iter()
        .cloned()
        .reduce(|left, right| left.plus(&right))
}

#[cfg(test)]
mod tests;
