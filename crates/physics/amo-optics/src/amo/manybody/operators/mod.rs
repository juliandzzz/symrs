//! Operator definitions in reference-normal-ordered second quantization.

use num_rational::BigRational;
use symrs_quantum::manybody::second_quant::{
    Index, Ladder, OperatorBlock, OrbitalSpace, SqExpr, SqTerm, Statistics, Tensor, Vacuum,
};

use super::{DerivationError, TensorInput, ratio};

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SpinOrbitalOperators {
    pub f_n: SqExpr,
    pub v_n: SqExpr,
    pub t1: SqExpr,
    pub t2: SqExpr,
}

impl SpinOrbitalOperators {
    /// Constructs the normal Hamiltonian `H_N = F_N + V_N`.
    pub fn hamiltonian(&self) -> Result<SqExpr, DerivationError> {
        Ok(self.f_n.add(&self.v_n)?)
    }

    /// Constructs the connected excitation operator `T1 + T2`.
    pub fn cluster(&self) -> Result<SqExpr, DerivationError> {
        Ok(self.t1.add(&self.t2)?)
    }
}

/// A coefficient tensor times one or two spin-free excitations `E_pr = ∑σ a†_pσ a_rσ`.
/// Pairs are slot IDs of the creation and annihilation indices. The entire
/// excitation product is enclosed in one Fermi-normal-ordering colon.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SingletExcitationTerm {
    pub coefficient: BigRational,
    pub tensor: TensorInput,
    pub spaces: Vec<OrbitalSpace>,
    pub pairs: Vec<[usize; 2]>,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ClosedShellOperators {
    pub f_n: SingletExcitationTerm,
    pub v_n: SingletExcitationTerm,
    pub t1: SingletExcitationTerm,
    pub t2: SingletExcitationTerm,
}

/// Returns spin-orbital `F_N`, `V_N`, `T1`, `T2` with coefficients 1, ¼, 1, ¼.
pub fn spin_orbital_operators() -> Result<SpinOrbitalOperators, DerivationError> {
    use OrbitalSpace::{General as G, Occupied as O, Virtual as V};
    Ok(SpinOrbitalOperators {
        f_n: spin_operator("f", [G; 2])?,
        v_n: spin_operator("v", [G; 4])?,
        t1: spin_operator("t1", [V, O])?,
        t2: spin_operator("t2", [V, V, O, O])?,
    })
}

/// Returns the RHF operator tensors with explicit singlet-excitation products.
/// Both rank-four tensors are paired with `:E_pr E_qs:/2`, with appropriate
/// occupied/virtual ranges for T2. No Hermiticity of amplitudes is assumed.
pub fn closed_shell_operators() -> ClosedShellOperators {
    use OrbitalSpace::{General as G, Occupied as O, Virtual as V};
    use TensorInput::{Fock, Singles, SpatialDoubles, SpatialInteraction};
    ClosedShellOperators {
        f_n: singlet(Fock, [G; 2], [[0, 1]]),
        v_n: singlet(SpatialInteraction, [G; 4], [[0, 2], [1, 3]]),
        t1: singlet(Singles, [V, O], [[0, 1]]),
        t2: singlet(SpatialDoubles, [V, V, O, O], [[0, 2], [1, 3]]),
    }
}

fn spin_operator<const N: usize>(
    name: &str,
    spaces: [OrbitalSpace; N],
) -> Result<SqExpr, DerivationError> {
    let rank = N / 2;
    let labels = ["p", "q", "r", "s"];
    let indices: Vec<_> = spaces
        .into_iter()
        .zip(labels)
        .map(|(space, label)| Index::dummy(space, label))
        .collect();
    let word = indices[..rank].iter().cloned().map(Ladder::create).chain(
        indices[rank..]
            .iter()
            .rev()
            .cloned()
            .map(Ladder::annihilate),
    );
    let mut tensor = Tensor::new(name, indices.iter().cloned());
    if rank == 2 {
        tensor = tensor.alternating([vec![0, 1], vec![2, 3]])?;
    }
    Ok(SqExpr::from_terms(
        Statistics::Fermionic,
        [(
            SqTerm::new([tensor], [], [OperatorBlock::normal(Vacuum::Fermi, word)]),
            ratio(1, if rank == 2 { 4 } else { 1 }),
        )],
    ))
}

fn singlet<const N: usize, const P: usize>(
    tensor: TensorInput,
    spaces: [OrbitalSpace; N],
    pairs: [[usize; 2]; P],
) -> SingletExcitationTerm {
    SingletExcitationTerm {
        coefficient: ratio(1, if P == 2 { 2 } else { 1 }),
        tensor,
        spaces: spaces.into(),
        pairs: pairs.into(),
    }
}
