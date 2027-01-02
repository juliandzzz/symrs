//! Standard exact K-matrices for Abelian phases.

use num_bigint::BigInt;

use crate::topological_order::error::{Result, TopologicalOrderError, TopologicalOrderLimits};

use super::{KMatrix, check_dimension};

/// Laughlin phase with filling 1/m, including the opposite chirality for m < 0.
pub fn laughlin(m: i64) -> Result<KMatrix> {
    if m == 0 {
        return Err(invalid_parameter("Laughlin exponent must be nonzero"));
    }
    KMatrix::from_i64(&[&[m]])?.with_charge_vector_i64(&[1])
}

/// Toric code, the untwisted ℤ₂ gauge theory.
pub fn toric_code() -> Result<KMatrix> {
    zn_gauge_theory(2)
}

/// Double-semion phase, with opposite-chirality semions.
pub fn double_semion() -> Result<KMatrix> {
    KMatrix::from_i64(&[&[2, 0], &[0, -2]])
}

/// Untwisted ℤₙ gauge theory, for n ≥ 1.
pub fn zn_gauge_theory(n: i64) -> Result<KMatrix> {
    twisted_zn_gauge_theory(n, 0)
}

/// Twisted ℤₙ gauge theory in the basis K = [[2 twist, n], [n, 0]].
pub fn twisted_zn_gauge_theory(n: i64, twist: i64) -> Result<KMatrix> {
    if n < 1 {
        return Err(invalid_parameter(
            "gauge group parameter n must be positive",
        ));
    }
    let n = BigInt::from(n);
    KMatrix::new(vec![
        vec![BigInt::from(twist) * 2, n.clone()],
        vec![n, 0.into()],
    ])
}

/// Jain hierarchy with p filled composite-fermion levels and filling p/(2p + 1).
pub fn jain_hierarchy(p: usize) -> Result<KMatrix> {
    let limits = TopologicalOrderLimits::default();
    check_dimension(p, limits.max_k_matrix_dim)?;
    let mut entries = vec![vec![BigInt::from(2); p]; p];
    for (i, row) in entries.iter_mut().enumerate() {
        row[i] += 1;
    }
    KMatrix::with_limits(entries, limits)?.with_charge_vector(vec![BigInt::from(1); p])
}

/// Two-component Halperin phase with diagonal exponents m, n and coupling l.
pub fn halperin(m: i64, n: i64, l: i64) -> Result<KMatrix> {
    KMatrix::from_i64(&[&[m, l], &[l, n]])?.with_charge_vector_i64(&[1, 1])
}

/// Bosonic invertible E₈ phase, using the Cartan matrix with arm lengths 2, 4 and 1.
pub fn e8_state() -> Result<KMatrix> {
    KMatrix::from_i64(&[
        &[2, -1, 0, 0, 0, 0, 0, 0],
        &[-1, 2, -1, 0, 0, 0, 0, 0],
        &[0, -1, 2, -1, 0, 0, 0, -1],
        &[0, 0, -1, 2, -1, 0, 0, 0],
        &[0, 0, 0, -1, 2, -1, 0, 0],
        &[0, 0, 0, 0, -1, 2, -1, 0],
        &[0, 0, 0, 0, 0, -1, 2, 0],
        &[0, 0, -1, 0, 0, 0, 0, 2],
    ])
}

fn invalid_parameter(detail: &str) -> TopologicalOrderError {
    TopologicalOrderError::InvalidParameter {
        detail: detail.into(),
    }
}
