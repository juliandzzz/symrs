//! Finite-range, Hermitian tight-binding models in the periodic orbital convention.

use std::collections::BTreeMap;
use symrs::math::SymbolicMatrixError;
use symrs::{ExactConstant, Expr, SymbolicExprMatrix, cos, sin};
use thiserror::Error;

/// One directed hopping, before adding its Hermitian conjugate.
pub struct Hopping<const D: usize> {
    pub orbitals: (usize, usize),
    pub cell: [i32; D],
    /// Real and imaginary parts of the hopping amplitude.
    pub amplitude: [Expr; 2],
}

#[derive(Debug, Error)]
pub enum BlochError {
    #[error("a hopping orbital is outside the onsite basis")]
    OrbitalIndex,
    #[error("no orbitals in the tight-binding model")]
    EmptyBasis,
    #[error(transparent)]
    Matrix(#[from] SymbolicMatrixError),
}

/// Builds H(k) from real onsite energies and t exp(i k·R) + h.c. hoppings.
/// Each undirected bond occurs once; a diagonal self-hop therefore contributes 2 Re(t).
pub fn fourier_hamiltonian<const D: usize>(
    onsite: &[Expr],
    hoppings: &[Hopping<D>],
    momentum: &[Expr; D],
) -> Result<SymbolicExprMatrix, BlochError> {
    let n = onsite.len();
    if n == 0 {
        return Err(BlochError::EmptyBasis);
    }
    let mut entries: BTreeMap<_, Vec<_>> = onsite
        .iter()
        .enumerate()
        .map(|(i, e)| ((i, i), vec![e.clone()]))
        .collect();
    let imaginary = Expr::exact_constant(ExactConstant::ImaginaryUnit);
    for Hopping {
        orbitals: (a, b),
        cell,
        amplitude: [re, im],
    } in hoppings
    {
        if *a >= n || *b >= n {
            return Err(BlochError::OrbitalIndex);
        }
        let angle = Expr::add(momentum.iter().zip(cell).map(|(k, r)| k * i64::from(*r)));
        let (c, s) = if angle.is_zero() {
            (1.into(), 0.into())
        } else {
            (cos(&angle), sin(&angle))
        };
        let real = re * &c - im * &s;
        let imag = &imaginary * (im * c + re * s);
        entries.entry((*a, *b)).or_default().push(&real + &imag);
        entries.entry((*b, *a)).or_default().push(real - imag);
    }
    Ok(SymbolicExprMatrix::from_triplets(
        n,
        n,
        entries
            .into_iter()
            .map(|((i, j), terms)| (i, j, Expr::add(terms))),
    )?)
}
