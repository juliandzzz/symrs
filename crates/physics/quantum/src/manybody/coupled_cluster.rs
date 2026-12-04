//! Reference, singles and doubles projections of the exact CCSD similarity series.

use num_rational::BigRational;
use num_traits::One;
use thiserror::Error;

use super::bch::hausdorff;
use super::second_quant::{
    Index, Ladder, LadderKind, OperatorBlock, OrbitalSpace, SqError, SqExpr, SqLimits, SqTerm,
    Statistics, Vacuum,
};
use super::wick::{Projection, expand};

/// The Wick-normal-ordered CCSD similarity transform, ready for projection
/// onto any reference, single or double excitation of the same Fermi vacuum.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CcsdSimilarity {
    transformed: SqExpr,
}

#[derive(Clone, Debug, Error, Eq, PartialEq)]
pub enum CcsdError {
    #[error("CCSD requires fermionic Hamiltonian and cluster operators")]
    FermionicOnly,
    #[error("CCSD Hamiltonian terms must conserve particle number and be at most two-body")]
    HamiltonianBody,
    #[error("CCSD cluster terms must be pure single or double excitations")]
    ClusterRank,
    #[error("excitation projections require external occupied hole and virtual particle indices")]
    ExcitationIndices,
    #[error(transparent)]
    Algebra(#[from] SqError),
}

/// Computes e⁻ᵀ H eᵀ by the Wick-normal-ordered commutator series through order
/// four, where it terminates for a particle-number-preserving Hamiltonian of
/// at most two-body rank and a pure singles/doubles cluster operator. Indexed
/// tensors and deltas in H or T remain exact. This does not solve for T.
///
/// # Errors
/// Rejects invalid Hamiltonian or cluster terms, inconsistent Fermi-reference
/// input, and exhausted symbolic budgets.
pub fn ccsd(h: &SqExpr, t: &SqExpr, limits: SqLimits) -> Result<CcsdSimilarity, CcsdError> {
    if h.statistics() != Statistics::Fermionic || t.statistics() != Statistics::Fermionic {
        return Err(CcsdError::FermionicOnly);
    }
    for (term, _) in h.terms() {
        let degree = term.operator_degree();
        if degree > 4
            || degree % 2 != 0
            || operators(term)
                .filter(|op| op.kind() == LadderKind::Create)
                .count()
                != degree / 2
        {
            return Err(CcsdError::HamiltonianBody);
        }
    }
    for (term, _) in t.terms() {
        let degree = term.operator_degree();
        if !matches!(degree, 2 | 4) {
            return Err(CcsdError::ClusterRank);
        }
        let mut particles = 0;
        for op in operators(term) {
            match (op.kind(), op.index().space()) {
                (LadderKind::Create, OrbitalSpace::Virtual) => particles += 1,
                (LadderKind::Annihilate, OrbitalSpace::Occupied) => (),
                _ => return Err(CcsdError::ClusterRank),
            }
        }
        if particles != degree / 2 {
            return Err(CcsdError::ClusterRank);
        }
    }
    Ok(CcsdSimilarity {
        transformed: hausdorff(h, t, 4, Vacuum::Fermi, limits)?,
    })
}

impl CcsdSimilarity {
    /// Projects onto the Fermi reference: ⟨Φ|e⁻ᵀHeᵀ|Φ⟩.
    pub fn reference(&self) -> SqExpr {
        self.degree(0)
    }

    /// Projects onto a†ₐ aᵢ|Φ⟩ for occupied `hole` i and virtual `particle` a.
    ///
    /// # Errors
    /// Rejects dummy or incorrectly scoped indices and propagates Wick errors.
    pub fn single(
        &self,
        hole: &Index,
        particle: &Index,
        limits: SqLimits,
    ) -> Result<SqExpr, CcsdError> {
        self.project([hole], [particle], limits)
    }

    /// Projects onto a†ₐ a†ᵦ aⱼ aᵢ|Φ⟩ for holes `[i, j]` and particles `[a, b]`.
    /// Each array is alternating: swapping either pair changes the sign.
    ///
    /// # Errors
    /// Rejects dummy or incorrectly scoped indices and propagates Wick errors.
    pub fn double(
        &self,
        holes: [&Index; 2],
        particles: [&Index; 2],
        limits: SqLimits,
    ) -> Result<SqExpr, CcsdError> {
        self.project(holes, particles, limits)
    }

    fn project<const N: usize>(
        &self,
        holes: [&Index; N],
        particles: [&Index; N],
        limits: SqLimits,
    ) -> Result<SqExpr, CcsdError> {
        if holes
            .iter()
            .any(|i| i.is_dummy() || i.space() != OrbitalSpace::Occupied)
            || particles
                .iter()
                .any(|i| i.is_dummy() || i.space() != OrbitalSpace::Virtual)
        {
            return Err(CcsdError::ExcitationIndices);
        }
        let bra = holes.into_iter().map(|i| Ladder::create(i.clone())).chain(
            particles
                .into_iter()
                .rev()
                .map(|a| Ladder::annihilate(a.clone())),
        );
        let bra = SqExpr::from_terms(
            Statistics::Fermionic,
            [(
                SqTerm::new([], [], [OperatorBlock::normal(Vacuum::Fermi, bra)]),
                BigRational::one(),
            )],
        );
        // Each stored term has one Fermi-normal-ordered block; a complete
        // contraction with the pure de-excitation bra must pair across blocks.
        let mut budget = limits.budget();
        let product = bra.multiply_bounded(&self.degree(2 * N), &mut budget)?;
        Ok(expand(
            &product,
            Vacuum::Fermi,
            Projection::Vacuum,
            &mut budget,
        )?)
    }

    fn degree(&self, degree: usize) -> SqExpr {
        SqExpr::from_terms(
            Statistics::Fermionic,
            self.transformed
                .terms()
                .filter(|(term, _)| term.operator_degree() == degree)
                .map(|(term, coefficient)| (term.clone(), coefficient.clone())),
        )
    }
}

fn operators(term: &SqTerm) -> impl Iterator<Item = &Ladder> {
    term.blocks().iter().flat_map(|block| block.word())
}

#[cfg(test)]
#[path = "coupled_cluster_tests.rs"]
mod tests;
