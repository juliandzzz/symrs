use std::collections::BTreeSet;

use num_traits::Zero;
use symrs_algebra::linear::normal_forms::{
    DenseMatrix, NormalFormError, NormalFormLimits, integer_smith_form_with_limits,
};

use super::{MolecularFormula, StoichiometricInteger};
use crate::CrntError;

/// Signed elemental and charge matrix in equation order.
///
/// The reactant columns come first and have their counts and charge negated;
/// the product columns follow unchanged. Element rows are lexicographic, and
/// the last row is always the signed electric charge, even if it is zero.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CompositionMatrix {
    elements: Vec<String>,
    reactant_count: usize,
    matrix: DenseMatrix<StoichiometricInteger>,
}

impl CompositionMatrix {
    /// Constructs the matrix with default normal-form storage limits.
    ///
    /// # Errors
    /// Returns an error if either side is empty or the matrix exceeds the limit.
    pub fn new(
        reactants: &[MolecularFormula],
        products: &[MolecularFormula],
    ) -> Result<Self, CrntError> {
        Self::new_with_limits(reactants, products, NormalFormLimits::default())
    }

    /// Constructs the matrix with the storage limit from `limits`.
    ///
    /// # Errors
    /// Returns an error if either side is empty or the matrix exceeds the limit.
    pub fn new_with_limits(
        reactants: &[MolecularFormula],
        products: &[MolecularFormula],
        limits: NormalFormLimits,
    ) -> Result<Self, CrntError> {
        check_equation_sides(reactants.len(), products.len())?;
        let columns = reactants.len().checked_add(products.len()).ok_or(
            CrntError::InvalidStoichiometryBalance {
                reason: "formula column count overflows usize",
            },
        )?;
        limits.check_shape(1, columns).map_err(smith_error)?;
        let mut elements = BTreeSet::new();
        for formula in reactants.iter().chain(products) {
            for symbol in formula.elements().keys() {
                if elements.insert(symbol) {
                    limits
                        .check_shape(elements.len() + 1, columns)
                        .map_err(smith_error)?;
                }
            }
        }
        let elements: Vec<String> = elements.into_iter().cloned().collect();
        let matrix = DenseMatrix::from_fn(elements.len() + 1, columns, |row, col| {
            let (formula, reactant) = if col < reactants.len() {
                (&reactants[col], true)
            } else {
                (&products[col - reactants.len()], false)
            };
            let count = match elements.get(row) {
                Some(symbol) => formula.elements().get(symbol).cloned().unwrap_or_default(),
                None => formula.charge().clone(),
            };
            if reactant { -count } else { count }
        })
        .expect("matrix dimensions checked before allocation");
        Ok(Self {
            elements,
            reactant_count: reactants.len(),
            matrix,
        })
    }

    /// Ordered element labels, excluding the final charge row.
    pub fn elements(&self) -> &[String] {
        &self.elements
    }

    /// The number of initial columns that belong to reactants.
    pub const fn reactant_count(&self) -> usize {
        self.reactant_count
    }

    /// Signed matrix with one column per supplied occurrence of a formula.
    pub const fn matrix(&self) -> &DenseMatrix<StoichiometricInteger> {
        &self.matrix
    }

    /// A saturated lattice basis for all integer balances (with arbitrary sign).
    ///
    /// # Errors
    /// Returns an error if the default exact Smith reduction limits are exceeded.
    pub fn integer_nullspace_basis(&self) -> Result<Vec<Vec<StoichiometricInteger>>, CrntError> {
        self.integer_nullspace_basis_with_limits(NormalFormLimits::default())
    }

    /// Returns the integer kernel using a caller-bounded Smith reduction.
    ///
    /// For `U A V = D`, the columns of the unimodular `V` at and after
    /// the rank of `D` span every integer solution of `A x = 0` over the
    /// integers, not merely a sublattice of finite index.
    ///
    /// # Errors
    /// Returns an error if the exact Smith reduction exceeds its limits.
    pub fn integer_nullspace_basis_with_limits(
        &self,
        limits: NormalFormLimits,
    ) -> Result<Vec<Vec<StoichiometricInteger>>, CrntError> {
        let (diagonal, _, right) =
            integer_smith_form_with_limits(&self.matrix, limits).map_err(smith_error)?;
        let rank = (0..diagonal.rows().min(diagonal.cols()))
            .take_while(|&index| !diagonal[(index, index)].is_zero())
            .count();
        Ok((rank..right.cols())
            .map(|column| {
                (0..right.rows())
                    .map(|row| right[(row, column)].clone())
                    .collect()
            })
            .collect())
    }
}

pub(super) fn check_equation_sides(reactants: usize, products: usize) -> Result<(), CrntError> {
    if reactants == 0 || products == 0 {
        return Err(CrntError::InvalidStoichiometryBalance {
            reason: "a molecular equation needs at least one reactant and one product",
        });
    }
    Ok(())
}

fn smith_error(error: NormalFormError) -> CrntError {
    let (resource, limit) = match error {
        NormalFormError::MatrixEntries { limit } => ("Smith matrix entries", limit),
        NormalFormError::Operations { limit } => ("Smith operations", limit),
        NormalFormError::CoefficientBits { limit } => (
            "Smith coefficient bits",
            usize::try_from(limit).unwrap_or(usize::MAX),
        ),
        _ => {
            return CrntError::InvalidStoichiometryBalance {
                reason: "invalid integer Smith matrix",
            };
        }
    };
    CrntError::StoichiometryBalanceLimit { resource, limit }
}
