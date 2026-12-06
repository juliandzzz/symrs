//! Exact homology and cohomology of finite cellular chain complexes.

use num_bigint::BigInt;
use num_traits::{One, Zero};
use symrs_algebra::linear::normal_forms::{
    DenseMatrix, NormalFormLimits, integer_smith_form_with_limits,
};
use symrs_algebra::modular::number_theory::integer_gcd;

use crate::complex::CellularChains;
use crate::field::{ExactField, Zp64};
use crate::matrix::matrix;
use crate::matrix::reduction::rank;
use crate::{Result, TopologyError};

mod cup;
pub use cup::{
    CohomologyRing, field_cohomology_ring, integer_cohomology_ring,
    integer_cohomology_ring_with_limits,
};

/// An isomorphism type `Z^betti ⊕ Z/d₁ ⊕ ··· ⊕ Z/dᵣ`, with `1 < d₁ | ··· | dᵣ`.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct AbelianGroup {
    betti: usize,
    torsion: Vec<BigInt>,
}

impl AbelianGroup {
    /// Computes the cokernel of a presentation whose columns are relations.
    pub fn from_presentation(presentation: &DenseMatrix<BigInt>) -> Result<Self> {
        group_from_differentials(
            presentation.rows(),
            Some(presentation),
            None,
            NormalFormLimits::default(),
        )
    }

    #[must_use]
    pub const fn betti(&self) -> usize {
        self.betti
    }

    #[must_use]
    pub fn torsion(&self) -> &[BigInt] {
        &self.torsion
    }
}

/// Computes `H_degree(X; Z)` by exact integer Smith reduction.
pub fn integer_homology(chains: &CellularChains, degree: usize) -> Result<AbelianGroup> {
    integer_homology_with_limits(chains, degree, NormalFormLimits::default())
}

/// Computes `H_degree(X; Z)` subject to explicit Smith reduction limits.
pub fn integer_homology_with_limits(
    chains: &CellularChains,
    degree: usize,
    limits: NormalFormLimits,
) -> Result<AbelianGroup> {
    let Some(&size) = chains.cell_counts().get(degree) else {
        return Ok(AbelianGroup::default());
    };
    group_from_differentials(
        size,
        chains.boundary(degree + 1),
        chains.boundary(degree),
        limits,
    )
}

/// Computes `H_degree(X; Z/modulus)` as a finite abelian group.
///
/// # Errors
/// Returns an error if `modulus` is not positive or a Smith reduction fails.
pub fn cyclic_homology(
    chains: &CellularChains,
    degree: usize,
    modulus: &BigInt,
) -> Result<AbelianGroup> {
    if modulus <= &BigInt::ZERO {
        return Err(TopologyError::InvalidCoefficientModulus);
    }
    let Some(&size) = chains.cell_counts().get(degree) else {
        return Ok(AbelianGroup::default());
    };
    if modulus.is_one() {
        return Ok(AbelianGroup::default());
    }
    let limits = NormalFormLimits::default();
    let incoming = smith_factors(chains.boundary(degree + 1), limits)?;
    let outgoing = smith_factors(chains.boundary(degree), limits)?;
    let free_rank = size - incoming.len() - outgoing.len();
    // Each nonzero Smith factor contributes the kernel (outgoing) or cokernel
    // (incoming) of multiplication modulo n, of order gcd(factor, n).
    let mut torsion: Vec<_> = incoming
        .iter()
        .map(|a| integer_gcd(a, modulus))
        .filter(|a| !a.is_one())
        .collect();
    for factor in outgoing
        .iter()
        .map(|a| integer_gcd(a, modulus))
        .filter(|a| !a.is_one())
    {
        insert_cyclic_factor(&mut torsion, factor);
    }
    torsion.extend(std::iter::repeat_n(modulus.clone(), free_rank));
    Ok(AbelianGroup { betti: 0, torsion })
}

/// Computes `H^degree(X; Z)` by exact integer Smith reduction.
pub fn integer_cohomology(chains: &CellularChains, degree: usize) -> Result<AbelianGroup> {
    integer_cohomology_with_limits(chains, degree, NormalFormLimits::default())
}

/// Computes `H^degree(X; Z)` subject to explicit Smith reduction limits.
pub fn integer_cohomology_with_limits(
    chains: &CellularChains,
    degree: usize,
    limits: NormalFormLimits,
) -> Result<AbelianGroup> {
    let Some(&size) = chains.cell_counts().get(degree) else {
        return Ok(AbelianGroup::default());
    };
    // The transposes defining coboundary operators have the same Smith factors.
    group_from_differentials(
        size,
        chains.boundary(degree),
        chains.boundary(degree + 1),
        limits,
    )
}

/// Computes `dim H_degree(X; F_p)`, rejecting nonprime characteristics.
pub fn modular_homology(chains: &CellularChains, degree: usize, prime: u64) -> Result<usize> {
    let field = Zp64::new(prime).ok_or(TopologyError::InvalidPrime(prime))?;
    field_homology(chains, degree, field)
}

/// Computes the homology dimension over an exact field.
pub fn field_homology<F: ExactField>(
    chains: &CellularChains,
    degree: usize,
    field: F,
) -> Result<usize> {
    let Some(&size) = chains.cell_counts().get(degree) else {
        return Ok(0);
    };
    let mut dimension = size;
    for boundary in [chains.boundary(degree), chains.boundary(degree + 1)]
        .into_iter()
        .flatten()
    {
        dimension -= rank(field, &reduce_coefficients(field, boundary)?);
    }
    Ok(dimension)
}

/// Computes the cohomology dimension over an exact field (equal to the homology dimension).
pub fn field_cohomology<F: ExactField>(
    chains: &CellularChains,
    degree: usize,
    field: F,
) -> Result<usize> {
    field_homology(chains, degree, field)
}

fn insert_cyclic_factor(invariants: &mut Vec<BigInt>, mut order: BigInt) {
    for factor in invariants.iter_mut() {
        let gcd = integer_gcd(factor, &order);
        order = order / &gcd * &*factor;
        *factor = gcd;
    }
    if !order.is_one() {
        invariants.push(order);
    }
    let units = invariants.partition_point(One::is_one);
    invariants.drain(..units);
}

fn group_from_differentials(
    size: usize,
    incoming: Option<&DenseMatrix<BigInt>>,
    outgoing: Option<&DenseMatrix<BigInt>>,
    limits: NormalFormLimits,
) -> Result<AbelianGroup> {
    let image = smith_factors(incoming, limits)?;
    let outgoing_rank = smith_factors(outgoing, limits)?.len();
    // C/im(d_in) splits as homology ⊕ im(d_out), and the latter is free.
    let betti = size - outgoing_rank - image.len();
    let torsion = image.into_iter().skip_while(One::is_one).collect();
    Ok(AbelianGroup { betti, torsion })
}

fn smith_factors(
    boundary: Option<&DenseMatrix<BigInt>>,
    limits: NormalFormLimits,
) -> Result<Vec<BigInt>> {
    let Some(boundary) = boundary.filter(|matrix| matrix.rows() != 0 && matrix.cols() != 0) else {
        return Ok(Vec::new());
    };
    let (diagonal, _, _) = integer_smith_form_with_limits(boundary, limits)?;
    Ok(nonzero_diagonal(&diagonal).cloned().collect())
}

fn nonzero_diagonal(matrix: &DenseMatrix<BigInt>) -> impl Iterator<Item = &BigInt> {
    (0..matrix.rows().min(matrix.cols()))
        .map(|i| &matrix[(i, i)])
        .take_while(|x| !x.is_zero())
}

fn reduce_coefficients<F: ExactField>(
    field: F,
    input: &DenseMatrix<BigInt>,
) -> Result<DenseMatrix<F::Scalar>> {
    matrix(input.rows(), input.cols(), |row, col| {
        field.reduce_integer(&input[(row, col)])
    })
}

#[cfg(test)]
mod tests;
