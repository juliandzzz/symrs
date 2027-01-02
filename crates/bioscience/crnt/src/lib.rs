//! Exact chemical reaction network theory for finite mass-action systems.

use symrs::real_geometry::formula::{RealFormula, RelationOp};
use symrs::{Expr, Polynomial, Symbol};

pub mod acr;
pub mod bifurcation;
pub mod deficiency;
pub mod dynamics;
mod error;
mod linear;
pub mod network;
pub mod prelude;
pub mod reduction;
mod siphons;
mod stoichiometry;
pub mod stoichiometry_balance;

pub use error::{CrntError, NetworkResource};

/// An exact reaction-network calculation or its typed failure.
pub type Result<T> = std::result::Result<T, CrntError>;

fn positive_exists(formula: RealFormula) -> Result<RealFormula> {
    Ok(exists(positive_locus(formula)?))
}

fn positive_locus(formula: RealFormula) -> Result<RealFormula> {
    let variables = formula.free_variables();
    require_positive(vec![formula], &variables)
}

fn exists(formula: RealFormula) -> RealFormula {
    formula
        .free_variables()
        .into_iter()
        .rev()
        .fold(formula, |body, variable| {
            RealFormula::Exists(variable, Box::new(body))
        })
}

fn require_positive<'a>(
    mut clauses: Vec<RealFormula>,
    variables: impl IntoIterator<Item = &'a Symbol>,
) -> Result<RealFormula> {
    for variable in variables {
        clauses.push(RealFormula::atom(
            Polynomial::from_expr(&Expr::symbol(variable.name()))?,
            RelationOp::Gt,
        ));
    }
    Ok(RealFormula::And(clauses))
}

#[cfg(test)]
mod tests;
