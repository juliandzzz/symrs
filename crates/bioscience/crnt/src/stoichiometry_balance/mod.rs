//! Exact molecular equation balancing and minimum-length net reaction pathways.
//!
//! Molecular equations conserve each element and electric charge. Pathways
//! instead combine directed reactions to achieve a target species change.

use num_rational::BigRational;
use num_traits::{Signed, Zero};
use symrs_algebra::linear::normal_forms::NormalFormLimits;

use crate::CrntError;

mod arithmetic;
mod composition;
mod formula;
mod integer_search;
mod pathway;

pub use composition::CompositionMatrix;
pub use formula::{FormulaLimits, MolecularFormula};
pub use integer_search::IntegerSearchLimits;
pub use pathway::{
    NetPathway, PathwayLimits, PathwayOutcome, minimum_net_pathway, minimum_net_pathway_with_limits,
};

use composition::check_equation_sides;
use integer_search::{IntegerDomain, IntegerMinimum, minimize_integer_sum};

/// The arbitrary-precision integer underlying the workspace's [`BigRational`].
pub type StoichiometricInteger = <BigRational as arithmetic::RatioInteger>::Integer;

/// Limits on parsing, integer kernel reduction, and positive balance search.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct StoichiometryBalanceLimits {
    formula: FormulaLimits,
    smith: NormalFormLimits,
    integer_search: IntegerSearchLimits,
}

impl StoichiometryBalanceLimits {
    /// Sets the limit on each molecular formula.
    #[must_use]
    pub const fn with_formula_limits(mut self, limits: FormulaLimits) -> Self {
        self.formula = limits;
        self
    }

    /// Sets composition storage and exact Smith reduction limits.
    #[must_use]
    pub const fn with_smith_limits(mut self, limits: NormalFormLimits) -> Self {
        self.smith = limits;
        self
    }

    /// Sets limits on the minimum-sum search for multidimensional kernels.
    #[must_use]
    pub const fn with_integer_search_limits(mut self, limits: IntegerSearchLimits) -> Self {
        self.integer_search = limits;
        self
    }
}

/// Positive balance coefficients in input order on each side of the equation.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct BalancedEquation {
    coefficients: Vec<StoichiometricInteger>,
    reactant_count: usize,
}

impl BalancedEquation {
    /// Coefficients in reactant order.
    pub fn reactants(&self) -> &[StoichiometricInteger] {
        &self.coefficients[..self.reactant_count]
    }

    /// Coefficients in product order.
    pub fn products(&self) -> &[StoichiometricInteger] {
        &self.coefficients[self.reactant_count..]
    }
}

/// Exact result of balancing an equation with every supplied formula present.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum BalanceOutcome {
    /// A positive balance minimizing the coefficient sum. Ties may return any minimum.
    Balanced(BalancedEquation),
    /// No balance has strictly positive coefficients on all columns.
    Infeasible,
}

/// Parses and balances an equation with default resource limits.
///
/// # Errors
/// See [`balance_equation_with_limits`] for error conditions.
pub fn balance_equation(
    reactants: &[&str],
    products: &[&str],
) -> Result<BalanceOutcome, CrntError> {
    balance_equation_with_limits(reactants, products, StoichiometryBalanceLimits::default())
}

/// Finds a strictly positive integer balance of minimum coefficient sum.
///
/// A one-dimensional kernel yields its primitive positive generator directly.
/// For a higher-dimensional kernel, exact integer search minimizes the sum
/// over all positive balances; the minimum is necessarily primitive. Each
/// formula occurrence has its own coefficient, even if an occurrence repeats.
///
/// # Errors
/// Returns an error for malformed formulas, an empty side, or an exhausted
/// parsing, Smith reduction, LP, or integer search limit.
pub fn balance_equation_with_limits(
    reactants: &[&str],
    products: &[&str],
    limits: StoichiometryBalanceLimits,
) -> Result<BalanceOutcome, CrntError> {
    check_equation_sides(reactants.len(), products.len())?;
    let parse_side = |side: &[&str]| {
        side.iter()
            .map(|formula| MolecularFormula::parse_with_limits(formula, limits.formula))
            .collect::<Result<Vec<_>, _>>()
    };
    let reactants = parse_side(reactants)?;
    let products = parse_side(products)?;
    let composition = CompositionMatrix::new_with_limits(&reactants, &products, limits.smith)?;
    minimum_positive_balance(&composition, limits)
}

fn minimum_positive_balance(
    composition: &CompositionMatrix,
    limits: StoichiometryBalanceLimits,
) -> Result<BalanceOutcome, CrntError> {
    let mut basis = composition.integer_nullspace_basis_with_limits(limits.smith)?;
    let coefficients = match basis.len() {
        0 => return Ok(BalanceOutcome::Infeasible),
        1 => {
            let mut generator = basis.pop().expect("rank-one integer kernel");
            if generator.iter().all(Signed::is_negative) {
                generator = generator.into_iter().map(std::ops::Neg::neg).collect();
            } else if !generator.iter().all(Signed::is_positive) {
                return Ok(BalanceOutcome::Infeasible);
            }
            generator
        }
        _ => {
            let matrix = composition.matrix();
            let rhs = vec![StoichiometricInteger::zero(); matrix.rows()];
            match minimize_integer_sum(
                matrix,
                &rhs,
                IntegerDomain::PositiveKernel,
                limits.integer_search,
            )? {
                IntegerMinimum::Optimal { point, .. } => point,
                IntegerMinimum::Infeasible => return Ok(BalanceOutcome::Infeasible),
                IntegerMinimum::InfeasibleWithinLimit { .. } => {
                    unreachable!("no coefficient-sum cap")
                }
            }
        }
    };
    Ok(BalanceOutcome::Balanced(BalancedEquation {
        coefficients,
        reactant_count: composition.reactant_count(),
    }))
}

#[cfg(test)]
mod tests;
