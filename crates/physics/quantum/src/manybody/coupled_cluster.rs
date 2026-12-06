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
mod tests {
    use super::super::second_quant::IndexLabel;
    use super::*;
    use crate::manybody::second_quant::Tensor;
    use num_traits::Zero;

    const LIMITS: SqLimits = SqLimits::new(72, 1_000_000);

    #[test]
    fn reference_singles_and_doubles_match_exact_fock_space_exponentials() {
        use LadderKind::{Annihilate as A, Create as C};
        let indices = [
            Index::concrete(OrbitalSpace::Occupied, 0),
            Index::concrete(OrbitalSpace::Occupied, 1),
            Index::concrete(OrbitalSpace::Virtual, 2),
            Index::concrete(OrbitalSpace::Virtual, 3),
        ];
        let ops = |word: &[(usize, LadderKind)]| {
            word.iter()
                .map(|&(i, k)| match k {
                    C => Ladder::create(indices[i].clone()),
                    A => Ladder::annihilate(indices[i].clone()),
                })
                .collect::<Vec<_>>()
        };
        let excitation = [(2, C), (3, C), (1, A), (0, A)];
        let t = polynomial([
            (rational(1, 2), ops(&[(2, C), (0, A)])),
            (rational(-2, 3), ops(&[(3, C), (1, A)])),
            (rational(3, 7), ops(&excitation)),
        ]);
        let h = polynomial([
            (rational(5, 1), ops(&[])),
            (rational(-2, 1), ops(&[(1, C), (1, A)])),
            (rational(3, 2), ops(&[(2, C), (0, A)])),
            (rational(3, 2), ops(&[(0, C), (2, A)])),
            (rational(1, 1), ops(&[(3, C), (1, A)])),
            (rational(1, 1), ops(&[(1, C), (3, A)])),
            (rational(-1, 3), ops(&[(1, C), (2, A)])),
            (rational(-1, 3), ops(&[(2, C), (1, A)])),
            (rational(2, 1), ops(&excitation)),
            (rational(2, 1), ops(&[(0, C), (1, C), (3, A), (2, A)])),
            (rational(5, 3), ops(&[(2, C), (2, A), (3, C), (3, A)])),
        ]);
        let mut phi = zero_state();
        phi[0b0011] = BigRational::one();
        let right = exp_t(&t, &phi, 1);
        let expected = exp_t(&t, &apply(&h, &right), -1);

        // T³ vanishes, and the degree-four term T² H T²/4 is nonzero here.
        let t2_phi = apply(&t, &apply(&t, &phi));
        assert!(apply(&t, &t2_phi).iter().all(BigRational::is_zero));
        let via_h = apply(&h, &t2_phi);
        let quartic = &apply(&t, &apply(&t, &via_h))[0b1100] * rational(1, 4);
        assert_eq!(quartic, rational(2, 9));

        let ccsd = ccsd(&h, &t, LIMITS).unwrap();
        assert_eq!(ccsd.reference(), scalar(expected[0b0011].clone()));
        for i in 0..2 {
            for a in 2..4 {
                let (det, sign) = apply_word(&ops(&[(a, C), (i, A)]), 0b0011).unwrap();
                assert_eq!(
                    ccsd.single(&indices[i], &indices[a], LIMITS).unwrap(),
                    scalar(&expected[det] * rational(sign, 1))
                );
            }
        }
        let holes = [&indices[0], &indices[1]];
        let particles = [&indices[2], &indices[3]];
        let (det, sign) = apply_word(&ops(&excitation), 0b0011).unwrap();
        let doubles = &expected[det] * rational(sign, 1);
        assert_eq!(
            ccsd.double(holes, particles, LIMITS).unwrap(),
            scalar(doubles.clone())
        );
        assert_eq!(
            ccsd.double([holes[1], holes[0]], particles, LIMITS)
                .unwrap(),
            scalar(-doubles)
        );
        assert!(
            ccsd.double([holes[0], holes[0]], particles, LIMITS)
                .unwrap()
                .is_zero()
        );
    }

    #[test]
    fn general_summed_hamiltonian_indices_project_onto_external_orbitals() {
        let p = Index::dummy(OrbitalSpace::General, "p");
        let q = Index::dummy(OrbitalSpace::General, "q");
        let one = BigRational::one();
        let h = SqExpr::from_terms(
            Statistics::Fermionic,
            [(
                SqTerm::new(
                    [Tensor::new("F", [p.clone(), q.clone()])],
                    [],
                    [OperatorBlock::raw([
                        Ladder::create(p),
                        Ladder::annihilate(q),
                    ])],
                ),
                one.clone(),
            )],
        );
        let i = Index::free(OrbitalSpace::Occupied, "i");
        let a = Index::free(OrbitalSpace::Virtual, "a");
        let actual = ccsd(&h, &SqExpr::zero(Statistics::Fermionic), LIMITS).unwrap();
        let expected = SqExpr::from_terms(
            Statistics::Fermionic,
            [(
                SqTerm::new([Tensor::new("F", [a.clone(), i.clone()])], [], []),
                one,
            )],
        );
        assert_eq!(actual.single(&i, &a, LIMITS).unwrap(), expected);
        assert_eq!(
            actual.single(&a, &i, LIMITS),
            Err(CcsdError::ExcitationIndices)
        );
        assert_eq!(
            actual.single(&i, &a, SqLimits::new(72, 0)),
            Err(CcsdError::Algebra(SqError::StepLimit))
        );
    }

    #[test]
    fn invalid_hamiltonian_and_cluster_terms_fail_at_the_api_boundary() {
        let i = Index::free(OrbitalSpace::Occupied, "i");
        let a = Index::free(OrbitalSpace::Virtual, "a");
        let zero = SqExpr::zero(Statistics::Fermionic);
        let a_dag = Ladder::create(a.clone());
        let i_dag = Ladder::create(i.clone());
        let i_ann = Ladder::annihilate(i);
        let a_ann = Ladder::annihilate(a);
        let not_number_conserving =
            polynomial([(BigRational::one(), vec![a_dag.clone(), i_dag.clone()])]);
        assert_eq!(
            ccsd(&not_number_conserving, &zero, LIMITS),
            Err(CcsdError::HamiltonianBody)
        );
        let three_body = polynomial([(
            BigRational::one(),
            vec![
                a_dag.clone(),
                i_dag.clone(),
                a_dag,
                a_ann.clone(),
                i_ann.clone(),
                a_ann,
            ],
        )]);
        assert_eq!(
            ccsd(&three_body, &zero, LIMITS),
            Err(CcsdError::HamiltonianBody)
        );
        let occupied_number = polynomial([(BigRational::one(), vec![i_dag, i_ann])]);
        assert_eq!(
            ccsd(&zero, &occupied_number, LIMITS),
            Err(CcsdError::ClusterRank)
        );
        assert_eq!(
            ccsd(&SqExpr::zero(Statistics::Bosonic), &zero, LIMITS),
            Err(CcsdError::FermionicOnly)
        );
    }

    fn polynomial(terms: impl IntoIterator<Item = (BigRational, Vec<Ladder>)>) -> SqExpr {
        SqExpr::from_terms(
            Statistics::Fermionic,
            terms
                .into_iter()
                .map(|(value, word)| (SqTerm::new([], [], [OperatorBlock::raw(word)]), value)),
        )
    }

    fn scalar(value: BigRational) -> SqExpr {
        SqExpr::scalar(Statistics::Fermionic, value)
    }

    fn rational(numerator: i64, denominator: i64) -> BigRational {
        BigRational::new(numerator.into(), denominator.into())
    }

    type FockState = [BigRational; 16];

    fn zero_state() -> FockState {
        std::array::from_fn(|_| BigRational::zero())
    }

    fn exp_t(t: &SqExpr, state: &FockState, sign: i64) -> FockState {
        let t1 = apply(t, state);
        let t2 = apply(t, &t1);
        std::array::from_fn(|i| &state[i] + &t1[i] * rational(sign, 1) + &t2[i] * rational(1, 2))
    }

    fn apply(expr: &SqExpr, state: &FockState) -> FockState {
        let mut out = zero_state();
        for (term, coefficient) in expr.terms() {
            let word = term.blocks().first().map_or(&[][..], OperatorBlock::word);
            for (det, amplitude) in state.iter().enumerate().filter(|(_, amp)| !amp.is_zero()) {
                if let Some((new_det, sign)) = apply_word(word, det) {
                    out[new_det] += coefficient * amplitude * rational(sign, 1);
                }
            }
        }
        out
    }

    fn apply_word(word: &[Ladder], mut determinant: usize) -> Option<(usize, i64)> {
        let mut sign = 1;
        for op in word.iter().rev() {
            let IndexLabel::Concrete(orbital) = *op.index().label() else {
                unreachable!("concrete determinant ladder has concrete orbital");
            };
            let bit = 1 << orbital;
            if (determinant & bit != 0) == (op.kind() == LadderKind::Create) {
                return None;
            }
            if (determinant & (bit - 1)).count_ones() % 2 == 1 {
                sign = -sign;
            }
            determinant ^= bit;
        }
        Some((determinant, sign))
    }
}
