//! Formal inverses preserve the coefficient’s nonzero guard.

use crate::linear::FieldContext;
use symrs_core::Expr;

/// Symbolic arithmetic with conditional inverses, not a pivot oracle.
#[derive(Clone, Copy, Debug)]
pub struct FormalExprField;

#[derive(Clone, Copy, Debug, Eq, PartialEq, thiserror::Error)]
#[error("cannot certify a symbolic zero test")]
pub struct IndeterminateZero;

impl FieldContext<Expr> for FormalExprField {
    type Error = IndeterminateZero;
    fn zero(&self) -> Expr {
        Expr::integer(0)
    }
    fn one(&self) -> Expr {
        Expr::integer(1)
    }
    fn is_zero(&self, x: &Expr) -> bool {
        x.is_zero() && x.domain_conditions().is_empty()
    }
    fn try_is_zero(&self, x: &Expr) -> Result<bool, Self::Error> {
        if x.as_rational().is_none() || !x.domain_conditions().is_empty() {
            return Err(IndeterminateZero);
        }
        Ok(x.is_zero())
    }
    fn add(&self, x: &Expr, y: &Expr) -> Result<Expr, Self::Error> {
        Ok(x + y)
    }
    fn sub(&self, x: &Expr, y: &Expr) -> Result<Expr, Self::Error> {
        Ok(x - y)
    }
    fn mul(&self, x: &Expr, y: &Expr) -> Result<Expr, Self::Error> {
        Ok(x * y)
    }
    fn neg(&self, x: &Expr) -> Expr {
        -x
    }
    fn try_inv(&self, x: &Expr) -> Option<Expr> {
        Expr::pow(x.clone(), -1).ok()
    }
}
