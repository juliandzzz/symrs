//! Arithmetic expression lowering with domain-specific atoms and power bounds.

use num_bigint::{BigUint, Sign};
use symrs_core::{Cancelled, Expr, ExprView, TryFold};

/// A target algebra for addition, multiplication and integer powers.
/// Resolve symbols, coefficients and opaque subexpressions in `atom`;
/// returning `None` delegates to the arithmetic grammar. The target decides
/// whether guards are admissible and how to represent invalid operations.
pub trait ExprLowerer {
    type Value: Clone;
    type Error: From<Cancelled>;
    type Power: for<'a> TryFrom<&'a BigUint>;

    const SIGNED_POWERS: bool = false;

    fn atom(&mut self, node: &Expr) -> Result<Option<Self::Value>, Self::Error>;
    fn unsupported(&self, node: &Expr) -> Self::Error;
    fn overflow(&self, node: &Expr) -> Self::Error {
        self.unsupported(node)
    }
    fn sum(&mut self, terms: Vec<Self::Value>) -> Result<Self::Value, Self::Error>;
    fn product(&mut self, factors: Vec<Self::Value>) -> Result<Self::Value, Self::Error>;
    fn power(
        &mut self,
        base: Self::Value,
        magnitude: Self::Power,
        inverse: bool,
    ) -> Result<Self::Value, Self::Error>;

    /// Validate or retain a completed value before it enters the DAG memo.
    fn finish_node(
        &mut self,
        _node: &Expr,
        value: Self::Value,
    ) -> Result<Self::Value, Self::Error> {
        Ok(value)
    }

    /// Lower one value DAG; the memo does not persist across calls.
    fn lower(&mut self, expression: &Expr) -> Result<Self::Value, Self::Error> {
        Arithmetic(self).try_fold(expression)
    }
}

struct Arithmetic<'a, L: ?Sized>(&'a mut L);

impl<L: ExprLowerer + ?Sized> TryFold for Arithmetic<'_, L> {
    type Output = L::Value;
    type Error = L::Error;

    fn shortcut(&mut self, node: &Expr) -> Result<Option<Self::Output>, Self::Error> {
        if let Some(value) = self.0.atom(node)? {
            return self.0.finish_node(node, value).map(Some);
        }
        match node.view() {
            ExprView::Add(_) | ExprView::Mul(_) => Ok(None),
            ExprView::Pow { exponent, .. }
                if L::SIGNED_POWERS || exponent.sign() != Sign::Minus =>
            {
                // Reject unrepresentable powers before expanding their bases.
                L::Power::try_from(exponent.magnitude()).map_err(|_| self.0.overflow(node))?;
                Ok(None)
            }
            _ => Err(self.0.unsupported(node)),
        }
    }

    fn fold(
        &mut self,
        node: &Expr,
        mut args: Vec<Self::Output>,
    ) -> Result<Self::Output, Self::Error> {
        let value = match node.view() {
            ExprView::Add(_) => self.0.sum(args)?,
            ExprView::Mul(_) => self.0.product(args)?,
            ExprView::Pow { exponent, .. } => {
                let base = args.pop().expect("power has one child");
                let magnitude =
                    L::Power::try_from(exponent.magnitude()).map_err(|_| self.0.overflow(node))?;
                self.0
                    .power(base, magnitude, exponent.sign() == Sign::Minus)?
            }
            _ => unreachable!("non-arithmetic nodes are resolved before descent"),
        };
        self.0.finish_node(node, value)
    }
}
