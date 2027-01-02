//! Matrix shapes over the shared tensor dimension algebra.

pub use symrs::math::structures::tensor_ir::DimExpr as Dimension;

/// Rows and columns of a real matrix expression.
#[derive(Clone, Debug, Eq, PartialEq, Hash, Ord, PartialOrd)]
pub struct Shape {
    pub rows: Dimension,
    pub cols: Dimension,
}

impl Shape {
    pub fn new(rows: Dimension, cols: Dimension) -> Self {
        Self { rows, cols }
    }

    pub fn scalar() -> Self {
        Self::square(Dimension::one())
    }

    pub fn square(size: Dimension) -> Self {
        Self::new(size.clone(), size)
    }

    pub(super) fn transposed(&self) -> Self {
        Self::new(self.cols.clone(), self.rows.clone())
    }

    pub(super) fn product(&self, rhs: &Self) -> Self {
        Self::new(self.rows.product(&rhs.rows), self.cols.product(&rhs.cols))
    }
}
