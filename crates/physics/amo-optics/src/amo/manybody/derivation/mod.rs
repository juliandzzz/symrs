//! MP2 and CCSD equations from reference-normal-ordered Wick/BCH projections.

use num_rational::BigRational;
use num_traits::One;
use symrs_quantum::manybody::{
    bch::hausdorff,
    coupled_cluster::ccsd,
    second_quant::{
        Index, Ladder, LadderKind, OperatorBlock, OrbitalSpace, SqExpr, SqLimits, SqTerm,
        Statistics, Vacuum,
    },
    wick::wick_vev,
};

use super::{
    DerivationError, DerivationLimits, Reference, TensorEquation, TensorFactor, TensorInput,
    canonical::lower, ratio, spin_orbital_operators,
};

/// Correlation energy and projected CCSD equations. Residuals are set to zero
/// at a solution. Output axes are `[]`, `[a,i]` and `[a,b,i,j]` respectively.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CcsdEquations {
    pub energy: TensorEquation,
    pub singles: TensorEquation,
    pub doubles: TensorEquation,
}

/// Coefficient tensors of the reference-normal-ordered similarity transform
/// used in EOM-EE-CCSD, not matrix elements between excited determinants.
/// Axes are `[m,i]`, `[a,e]`, `[m,e]`, `[m,a,i,e]` in that order.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct EomCcsdBlocks {
    pub oo: TensorEquation,
    pub vv: TensorEquation,
    pub ov: TensorEquation,
    pub ovov: TensorEquation,
    /// The αααα block for a restricted reference. `ovov` is then αβαβ.
    pub ovov_parallel: Option<TensorEquation>,
}

/// Computes one exact entry of the MP2 inverse-gap tensor, in `[a,b,i,j]`
/// order. Invalid rational input or a degenerate excitation returns an error.
pub fn mp2_inverse_gap([a, b, i, j]: [&BigRational; 4]) -> Result<BigRational, DerivationError> {
    use num_traits::Zero;
    if [a, b, i, j].into_iter().any(|e| e.denom().is_zero()) {
        return Err(DerivationError::InvalidOrbitalEnergy);
    }
    let gap = i + j - a - b;
    if gap.is_zero() {
        return Err(DerivationError::ZeroMp2Gap);
    }
    Ok(gap.recip())
}

/// Derives the canonical-orbital MP2 correlation energy by contracting
/// `⟨Φ|V_N T2^(1)|Φ⟩`. The supplied inverse-gap tensor in the resulting
/// equation requires nonzero orbital-energy denominators. Fock is assumed
/// diagonal in the chosen canonical reference basis.
pub fn mp2_correlation_energy(
    reference: Reference,
    limits: DerivationLimits,
) -> Result<TensorEquation, DerivationError> {
    let operators = spin_orbital_operators()?;
    let product = operators.v_n.multiply(&operators.t2, limits.wick)?;
    let projected = wick_vev(&product, Vacuum::Fermi, limits.wick)?;
    let mut equation = lower(
        &projected,
        &[],
        selected_spins(reference, &[]),
        limits.tensor,
    )?;
    for term in &mut equation.terms {
        let amplitude = term
            .factors
            .iter_mut()
            .find(|factor| {
                matches!(
                    factor.tensor,
                    TensorInput::SpinDoubles | TensorInput::SpatialDoubles
                )
            })
            .ok_or(DerivationError::ProjectionSignature)?;
        amplitude.tensor = match reference {
            Reference::SpinOrbital => TensorInput::SpinInteraction,
            Reference::RestrictedClosedShell => TensorInput::SpatialInteraction,
        };
        let axes = amplitude.axes.clone();
        term.factors.push(TensorFactor {
            tensor: TensorInput::InverseGap,
            axes,
        });
    }
    Ok(equation)
}

/// Derives exact CCSD energy and single/double residuals by Wick/BCH,
/// without assuming canonical Fock blocks or a converged cluster.
/// For RHF the projections are `α→α` and `αβ→αβ`; the contracted spin
/// sums are evaluated exactly and only spatial tensor inputs remain.
pub fn derive_ccsd(
    reference: Reference,
    limits: DerivationLimits,
) -> Result<CcsdEquations, DerivationError> {
    use OrbitalSpace::{Occupied as O, Virtual as V};
    let operators = spin_orbital_operators()?;
    let h = operators.hamiltonian()?;
    let t = operators.cluster()?;
    let similarity = ccsd(&h, &t, limits.wick)?;
    let [a, b, i, j] = indices([V, V, O, O]);
    let reference_projection = similarity.reference();
    let singles = similarity.single(&i, &a, limits.wick)?;
    let doubles = similarity.double([&i, &j], [&a, &b], limits.wick)?;
    Ok(CcsdEquations {
        energy: lower(
            &reference_projection,
            &[],
            selected_spins(reference, &[]),
            limits.tensor,
        )?,
        singles: lower(
            &singles,
            &[a.clone(), i.clone()],
            selected_spins(reference, &[false, false]),
            limits.tensor,
        )?,
        doubles: lower(
            &doubles,
            &[a, b, i, j],
            selected_spins(reference, &[false, true, false, true]),
            limits.tensor,
        )?,
    })
}

/// Derives the requested one- and two-body components of `e⁻ᵀ H_N eᵀ`.
/// The exact CCSD series terminates after four nested commutators.
pub fn derive_eom_ccsd(
    reference: Reference,
    limits: DerivationLimits,
) -> Result<EomCcsdBlocks, DerivationError> {
    use OrbitalSpace::{Occupied as O, Virtual as V};
    let operators = spin_orbital_operators()?;
    let h = operators.hamiltonian()?;
    let t = operators.cluster()?;
    let similarity = hausdorff(&h, &t, 4, Vacuum::Fermi, limits.wick)?;
    let project = |spaces: &[OrbitalSpace], spins: Option<&[bool]>| {
        let output = spaces
            .iter()
            .copied()
            .zip(["p", "q", "r", "s"])
            .map(|(space, label)| Index::free(space, label))
            .collect::<Vec<_>>();
        let component = project_block(&similarity, &output, limits.wick)?;
        lower(&component, &output, spins, limits.tensor)
    };
    let same = selected_spins(reference, &[false, false]);
    let ovov = [O, V, O, V];
    Ok(EomCcsdBlocks {
        oo: project(&[O, O], same)?,
        vv: project(&[V, V], same)?,
        ov: project(&[O, V], same)?,
        ovov: project(
            &ovov,
            selected_spins(reference, &[false, true, false, true]),
        )?,
        ovov_parallel: match reference {
            Reference::SpinOrbital => None,
            Reference::RestrictedClosedShell => Some(project(&ovov, Some(&[false; 4]))?),
        },
    })
}

fn selected_spins(reference: Reference, restricted_spins: &[bool]) -> Option<&[bool]> {
    (reference == Reference::RestrictedClosedShell).then_some(restricted_spins)
}

fn indices<const N: usize>(spaces: [OrbitalSpace; N]) -> [Index; N] {
    std::array::from_fn(|i| Index::free(spaces[i], ["p", "q", "r", "s"][i]))
}

/// Probe the matching body degree with exterior quasiparticle states. Wick
/// excludes contractions inside the central colon, so a fully contracted term
/// must pair every probe leg with that central block.
pub(super) fn project_block(
    similarity: &SqExpr,
    output: &[Index],
    limits: SqLimits,
) -> Result<SqExpr, DerivationError> {
    let (left, right, negative) = exterior_probes(output);
    let matching_degree = SqExpr::from_terms(
        Statistics::Fermionic,
        similarity
            .terms()
            .filter(|(term, _)| term.operator_degree() == output.len())
            .map(|(term, coefficient)| (term.clone(), coefficient.clone())),
    );
    let product = left
        .multiply(&matching_degree, limits)?
        .multiply(&right, limits)?;
    let value = wick_vev(&product, Vacuum::Fermi, limits)?;
    Ok(if negative {
        value.scale(&ratio(-1, 1))
    } else {
        value
    })
}

fn exterior_probes(output: &[Index]) -> (SqExpr, SqExpr, bool) {
    let rank = output.len() / 2;
    let word = output[..rank]
        .iter()
        .cloned()
        .map(Ladder::create)
        .chain(output[rank..].iter().rev().cloned().map(Ladder::annihilate));
    let mut left = Vec::new();
    let mut right = Vec::new();
    let mut negative = false;
    for ladder in word {
        let index = ladder.index().clone();
        let creation = ladder.kind() == LadderKind::Create;
        let adjoint = if creation {
            Ladder::annihilate(index.clone())
        } else {
            Ladder::create(index.clone())
        };
        if creation == (index.space() == OrbitalSpace::Virtual) {
            negative ^= right.len() % 2 == 1;
            left.push(adjoint);
        } else {
            right.push(adjoint);
        }
    }
    (probe(left), probe(right), negative)
}

fn probe(word: Vec<Ladder>) -> SqExpr {
    SqExpr::from_terms(
        Statistics::Fermionic,
        [(
            SqTerm::new(
                [],
                [],
                [OperatorBlock::normal(Vacuum::Fermi, word.into_iter().rev())],
            ),
            BigRational::one(),
        )],
    )
}
