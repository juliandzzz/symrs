//! Wilson B/G matrices and exact GF secular analysis.

mod coordinates;

use std::cmp::Ordering;

use num_rational::BigRational;
use num_traits::Zero;
use symrs::math::{
    PredicateDecision, RealAlgebraic, SymbolicExprMatrix, exact_equal,
    real_roots_of_algebraic_expression,
};
use symrs_core::{Expr, Symbol};

use super::domain::{check_guards, positive, real, sign};
use super::{Result, VibrationalError};

pub use coordinates::wilson_b;

/// Exact positive squared angular frequency with its algebraic multiplicity.
/// The angular frequency is the positive square root of the represented value.
#[derive(Clone, Debug)]
pub struct SquaredFrequency {
    pub value: RealAlgebraic,
    pub multiplicity: u32,
}

/// Constructs `G = B M⁻¹ Bᵀ`, with three columns per atom and positive atomic masses.
pub fn wilson_g(b: &SymbolicExprMatrix, masses: &[Expr]) -> Result<SymbolicExprMatrix> {
    if masses.len().checked_mul(3) != Some(b.columns()) || b.rows() == 0 || masses.is_empty() {
        return Err(VibrationalError::InvalidInput(
            "B must have three columns per mass and at least one row",
        ));
    }
    let mut entries = Vec::with_capacity(b.columns());
    for (atom, mass) in masses.iter().enumerate() {
        let reciprocal = positive(mass, "positive atomic mass required")?.pow_i64(-1)?;
        entries.extend((3 * atom..3 * atom + 3).map(|i| (i, i, reciprocal.clone())));
    }
    let b = real_matrix(b)?;
    let inverse_masses = SymbolicExprMatrix::from_triplets(b.columns(), b.columns(), entries)?;
    Ok(b.mul(&inverse_masses)?.mul(&b.transpose()?)?)
}

/// Forms `det(λ I - GF)` over the symbolic matrix rational-function field.
/// This does not assume positive definiteness; use [`gf_spectrum`] for stable modes.
pub fn gf_secular_polynomial(
    force: &SymbolicExprMatrix,
    metric: &SymbolicExprMatrix,
    variable: &Symbol,
) -> Result<Expr> {
    Ok(product(force, metric)?.characteristic_polynomial(variable)?)
}

/// Isolates every squared frequency of a stable, nonredundant GF system.
///
/// Both `F` and `G` must be symmetric and certify strict positive definiteness
/// via exact rational-function Cholesky pivots. Root isolation requires the
/// resulting coefficients to be closed.
/// Degenerate modes are returned once with their full multiplicity.
pub fn gf_spectrum(
    force: &SymbolicExprMatrix,
    metric: &SymbolicExprMatrix,
    variable: &Symbol,
) -> Result<Vec<SquaredFrequency>> {
    let gf = product(force, metric)?;
    force.cholesky_decomposition()?;
    metric.cholesky_decomposition()?;
    let secular = check_guards(gf.characteristic_polynomial(variable)?)?;
    let roots = real_roots_of_algebraic_expression(&secular, variable)?;
    let total: usize = roots.iter().map(|(_, m)| *m as usize).sum();
    if total != gf.rows() {
        return Err(VibrationalError::Uncertified(
            "GF spectrum is not fully real",
        ));
    }
    roots
        .into_iter()
        .map(|(value, multiplicity)| {
            let order = value
                .compare_rational_with_limits(&BigRational::zero(), Default::default())
                .map_err(|_| VibrationalError::Uncertified("squared frequency sign"))?;
            if order != Ordering::Greater {
                return Err(VibrationalError::InvalidInput(
                    "stable GF modes require positive squared frequencies",
                ));
            }
            Ok(SquaredFrequency {
                value,
                multiplicity,
            })
        })
        .collect()
}

/// Assigns the squared frequency to a supplied normal-mode direction in
/// internal displacement coordinates. Verifies `GF v = λ v` componentwise
/// exactly; rejects mixed directions instead of guessing from the spectrum.
pub fn gf_mode_eigenvalue(
    force: &SymbolicExprMatrix,
    metric: &SymbolicExprMatrix,
    direction: &[Expr],
) -> Result<Expr> {
    let gf = product(force, metric)?;
    if direction.len() != gf.rows() {
        return Err(VibrationalError::InvalidInput(
            "mode-direction length must match GF order",
        ));
    }
    let direction: Vec<_> = direction
        .iter()
        .map(|x| real(x, "real mode direction required"))
        .collect::<Result<_>>()?;
    let pivot = direction
        .iter()
        .position(|v| {
            matches!(
                sign(&v.without_conditions()),
                Some(Ordering::Less | Ordering::Greater)
            )
        })
        .ok_or(VibrationalError::Uncertified(
            "nonzero normal-mode direction",
        ))?;
    let v = SymbolicExprMatrix::from_rows(direction.iter().map(|x| vec![x.clone()]).collect())?;
    let image = gf.mul(&v)?;
    let lambda = check_guards(image.entry(pivot, 0)?.div(&direction[pivot])?)?;
    for (i, component) in direction.iter().enumerate() {
        let delta = check_guards(image.entry(i, 0)? - &lambda * component)?;
        if sign(&delta.without_conditions()) != Some(Ordering::Equal) {
            return Err(VibrationalError::Uncertified(
                "supplied direction is not an exact GF eigenvector",
            ));
        }
    }
    if sign(&lambda.without_conditions()) != Some(Ordering::Greater) {
        return Err(VibrationalError::Uncertified(
            "positive squared frequency for supplied mode",
        ));
    }
    Ok(lambda)
}

fn product(force: &SymbolicExprMatrix, metric: &SymbolicExprMatrix) -> Result<SymbolicExprMatrix> {
    if force.shape() != metric.shape() || force.rows() != force.columns() || force.rows() == 0 {
        return Err(VibrationalError::InvalidInput(
            "equal nonempty square F and G required",
        ));
    }
    for matrix in [force, metric] {
        for (i, j, x) in matrix.iter_stored() {
            if i != j
                && exact_equal(
                    &x.without_conditions(),
                    &matrix.entry(j, i)?.without_conditions(),
                ) != PredicateDecision::True
            {
                return Err(VibrationalError::Uncertified("GF inputs must be symmetric"));
            }
        }
    }
    Ok(real_matrix(metric)?.mul(&real_matrix(force)?)?)
}

fn real_matrix(matrix: &SymbolicExprMatrix) -> Result<SymbolicExprMatrix> {
    let mut entries = Vec::with_capacity(matrix.stored_entries() + 1);
    for (row, column, value) in matrix.iter_stored() {
        entries.push((row, column, real(value, "real matrix entries required")?));
    }
    if !matrix.domain_conditions().is_empty() {
        let guard_entry =
            Expr::integer(0).with_conditions(matrix.domain_conditions().iter().cloned());
        entries.push((0, 0, guard_entry));
    }
    Ok(SymbolicExprMatrix::from_triplets(
        matrix.rows(),
        matrix.columns(),
        entries,
    )?)
}
