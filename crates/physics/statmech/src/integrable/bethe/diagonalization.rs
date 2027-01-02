use num_rational::BigRational;
use num_traits::{One, Zero};
use symrs_algebra::linear::{
    CanonicalRing,
    charpoly::characteristic_polynomial_with,
    normal_forms::{DenseMatrix, MatrixShapeError},
};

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
/// Returns an error for an invalid sector, unsupported chain length or interrupted computation.
pub fn exact_diagonalization(
    sites: usize,
    magnons: usize,
    delta: &BigRational,
) -> Result<Vec<BigRational>, BetheError> {
    validate_small_sector(sites, magnons)?;
    let h = spin_hamiltonian(sites, magnons, delta)?;
    let mut coefficients =
        characteristic_polynomial_with(&CanonicalRing, &h)?.expect("square spin Hamiltonian");
    coefficients.reverse();
    Ok(coefficients)
}

fn spin_hamiltonian(
    sites: usize,
    magnons: usize,
    delta: &BigRational,
) -> Result<DenseMatrix<BigRational>, MatrixShapeError> {
    let configurations: Vec<_> = (0..1_usize << sites)
        .filter(|spin| spin.count_ones() as usize == magnons)
        .collect();
    let mut index = vec![0; 1 << sites];
    for (i, &state) in configurations.iter().enumerate() {
        index[state] = i;
    }
    let dimension = configurations.len();
    let mut h = DenseMatrix::from_fn(dimension, dimension, |_, _| BigRational::zero())?;
    for (column, &state) in configurations.iter().enumerate() {
        for site in 0..sites {
            let bond = (1 << site) | (1 << ((site + 1) % sites));
            if (state & bond).count_ones() == 1 {
                h[(index[state ^ bond], column)] += BigRational::one();
                h[(column, column)] -= delta;
            }
        }
    }
    Ok(h)
}
