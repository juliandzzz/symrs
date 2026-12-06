use num_rational::BigRational;
use num_traits::{One, Zero};

use super::{BetheError, small_chain::validate_small_sector};

/// Independent exact diagonalization at `L = 4` or `L = 6` in the fixed-`M`
/// spin basis, for any rational anisotropy.
///
/// Returns the monic characteristic polynomial in ascending degree order. Its
/// real roots with their algebraic multiplicities give the entire exact
/// spectrum; the Hamiltonian is real symmetric. This does not choose eigenvectors.
/// No translation blocks, scattering data, or Bethe polynomial are used.
///
/// # Errors
/// Returns an error for an invalid magnon count or unsupported chain length.
pub fn exact_diagonalization(
    sites: usize,
    magnons: usize,
    delta: &BigRational,
) -> Result<Vec<BigRational>, BetheError> {
    validate_small_sector(sites, magnons)?;
    Ok(characteristic_polynomial(&spin_hamiltonian(
        sites, magnons, delta,
    )))
}

fn spin_hamiltonian(sites: usize, magnons: usize, delta: &BigRational) -> Vec<Vec<BigRational>> {
    let configurations: Vec<_> = (0..1_usize << sites)
        .filter(|spin| spin.count_ones() as usize == magnons)
        .collect();
    let mut index = vec![0; 1 << sites];
    for (i, &state) in configurations.iter().enumerate() {
        index[state] = i;
    }
    let dimension = configurations.len();
    let mut h = vec![vec![BigRational::zero(); dimension]; dimension];
    for (column, &state) in configurations.iter().enumerate() {
        for site in 0..sites {
            let bond = (1 << site) | (1 << ((site + 1) % sites));
            if (state & bond).count_ones() == 1 {
                h[index[state ^ bond]][column] += BigRational::one();
                h[column][column] -= delta;
            }
        }
    }
    h
}

fn characteristic_polynomial(matrix: &[Vec<BigRational>]) -> Vec<BigRational> {
    // Faddeev–LeVerrier, starting from the identity, with exact trace divisions.
    let n = matrix.len();
    let mut auxiliary = vec![vec![BigRational::zero(); n]; n];
    for (j, row) in auxiliary.iter_mut().enumerate() {
        row[j] = BigRational::one();
    }
    let mut coefficients = vec![BigRational::one(); n + 1];
    for i in 1..=n {
        let mut next = vec![vec![BigRational::zero(); n]; n];
        for (row, entries) in matrix.iter().zip(&mut next) {
            for (factor, auxiliary_row) in row
                .iter()
                .zip(&auxiliary)
                .filter(|(factor, _)| !factor.is_zero())
            {
                for (entry, value) in entries.iter_mut().zip(auxiliary_row) {
                    *entry += factor * value;
                }
            }
        }
        let trace: BigRational = next.iter().enumerate().map(|(j, row)| &row[j]).sum();
        let coefficient = -trace / BigRational::from_integer(i.into());
        for (j, row) in next.iter_mut().enumerate() {
            row[j] += &coefficient;
        }
        coefficients[n - i] = coefficient;
        auxiliary = next;
    }
    coefficients
}
