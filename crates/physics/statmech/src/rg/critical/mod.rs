//! Exact minimal-subtraction RG functions for the Gross–Neveu and Landau–Potts models.
//! The finite polynomials are formal loop truncations, not convergence estimates.

use symrs_core::{Expr, ExprError};
use thiserror::Error;

mod gross_neveu;
mod potts;

pub use gross_neveu::{GrossNeveuRg, gross_neveu};
pub use potts::{PottsRg, potts};

/// Highest loop order to retain, not the highest power of the coupling.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum LoopOrder {
    One = 1,
    Two,
    Three,
    Four,
}

/// Errors in constructing a critical model’s loop truncation.
#[derive(Clone, Debug, Eq, Error, PartialEq)]
pub enum CriticalRgError {
    #[error("the general-q Landau–Potts functions are implemented through three loops only")]
    UnsupportedPottsOrder,
    #[error(transparent)]
    Expression(#[from] ExprError),
}

fn coupling_terms<const N: usize>(
    g: &Expr,
    order: LoopOrder,
    first_power: u32,
    stride: usize,
    coefficients: [Expr; N],
) -> Result<Expr, ExprError> {
    let terms = (first_power..)
        .step_by(stride)
        .zip(coefficients.into_iter().take(order as usize))
        .map(|(power, coefficient)| Ok(Expr::mul([coefficient, Expr::pow(g.clone(), power)?])))
        .collect::<Result<Vec<_>, _>>()?;
    Ok(Expr::add(terms))
}

fn scaled(expr: Expr, numerator: i64, denominator: i64) -> Result<Expr, ExprError> {
    Ok(Expr::mul([Expr::rational(numerator, denominator)?, expr]))
}

fn parameter_poly(parameter: &Expr, coefficients: &[i64]) -> Expr {
    coefficients
        .iter()
        .rev()
        .fold(Expr::integer(0), |sum, &c| parameter * sum + c)
}

fn zeta3() -> Expr {
    Expr::apply("zeta", [Expr::integer(3)])
}

#[cfg(test)]
mod tests;
