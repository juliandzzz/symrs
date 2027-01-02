//! Exact homology and cohomology of finite cellular chain complexes.

use num_bigint::BigInt;
use num_traits::{One, Zero};
use symrs_algebra::linear::normal_forms::{
    DenseMatrix, NormalFormLimits, SparseIntegerMatrix, integer_smith_form,
};
use symrs_algebra::linear::online_basis::{OnlineBasis, PivotDirection};
use symrs_algebra::modular::number_theory::integer_gcd;

use crate::complex::CellularChains;
use crate::field::{ExactField, Zp64};
use crate::matrix::matrix;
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
        if presentation.rows() == 0 || presentation.cols() == 0 {
            return Ok(Self {
                betti: presentation.rows(),
                torsion: Vec::new(),
            });
        }
        let (diagonal, _, _) = integer_smith_form(presentation)?;
        let image = nonzero_diagonal(&diagonal).cloned().collect();
        quotient_group(presentation.rows(), image, 0)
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
    integer_homology_with_limits(chains, degree, NormalFormLimits::unbounded())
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
        chains.sparse_boundary(degree + 1),
        chains.sparse_boundary(degree),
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
    let limits = NormalFormLimits::unbounded();
    let incoming = smith_factors(chains.sparse_boundary(degree + 1), limits)?;
    let outgoing = smith_factors(chains.sparse_boundary(degree), limits)?;
    let free_rank = cycle_quotient_rank(size, incoming.len(), outgoing.len())?;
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
        symrs_core::check_cancelled()?;
        insert_cyclic_factor(&mut torsion, factor);
    }
    torsion
        .try_reserve_exact(free_rank)
        .map_err(|_| TopologyError::SizeOverflow)?;
    torsion.extend(std::iter::repeat_n(modulus.clone(), free_rank));
    Ok(AbelianGroup { betti: 0, torsion })
}

/// Computes `H^degree(X; Z)` by exact integer Smith reduction.
pub fn integer_cohomology(chains: &CellularChains, degree: usize) -> Result<AbelianGroup> {
    integer_cohomology_with_limits(chains, degree, NormalFormLimits::unbounded())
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
        chains.sparse_boundary(degree),
        chains.sparse_boundary(degree + 1),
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
    for boundary in [
        chains.sparse_boundary(degree),
        chains.sparse_boundary(degree + 1),
    ]
    .into_iter()
    .flatten()
    {
        let mut basis = OnlineBasis::rank_only(field.matrix_context(), PivotDirection::Ascending);
        for i in 0..boundary.shape().0 {
            symrs_core::check_cancelled()?;
            let row = boundary
                .row(i)
                .expect("valid row index")
                .iter()
                .filter_map(|(column, value)| {
                    let scalar = field.reduce_integer(value);
                    (!field.is_zero(&scalar)).then_some((*column, scalar))
                })
                .collect();
            basis.insert(row)?;
        }
        dimension = dimension
            .checked_sub(basis.rank())
            .ok_or(TopologyError::IncompatibleDimensions)?;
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
    incoming: Option<&SparseIntegerMatrix>,
    outgoing: Option<&SparseIntegerMatrix>,
    limits: NormalFormLimits,
) -> Result<AbelianGroup> {
    let image = smith_factors(incoming, limits)?;
    let outgoing_rank = smith_factors(outgoing, limits)?.len();
    quotient_group(size, image, outgoing_rank)
}

fn quotient_group(size: usize, image: Vec<BigInt>, outgoing_rank: usize) -> Result<AbelianGroup> {
    // C/im(d_in) splits as homology ⊕ im(d_out), and the latter is free.
    let betti = cycle_quotient_rank(size, image.len(), outgoing_rank)?;
    let torsion = image.into_iter().skip_while(One::is_one).collect();
    Ok(AbelianGroup { betti, torsion })
}

fn cycle_quotient_rank(size: usize, incoming: usize, outgoing: usize) -> Result<usize> {
    size.checked_sub(outgoing)
        .and_then(|n| n.checked_sub(incoming))
        .ok_or(TopologyError::IncompatibleDimensions)
}

fn smith_factors(
    boundary: Option<&SparseIntegerMatrix>,
    limits: NormalFormLimits,
) -> Result<Vec<BigInt>> {
    match boundary {
        Some(matrix) => Ok(matrix.smith_factors_with_limits(limits)?),
        None => Ok(Vec::new()),
    }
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
