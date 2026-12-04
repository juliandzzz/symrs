//! Exact chemical reaction network theory for finite mass-action systems.

use symrs::real_geometry::formula::{RealFormula, RelationOp};
use symrs::{Expr, Polynomial, Symbol};

pub mod deficiency;
pub mod dynamics;
mod error;
pub mod network;
mod siphons;
mod stoichiometry;

pub use error::{CrntError, NetworkResource};

fn positive_exists(formula: RealFormula) -> Result<RealFormula, CrntError> {
    let variables = formula.free_variables();
    Ok(exists(require_positive(vec![formula], &variables)?))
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
) -> Result<RealFormula, CrntError> {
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
