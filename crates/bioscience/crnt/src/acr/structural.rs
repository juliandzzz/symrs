use std::collections::BTreeMap;

use num_rational::BigRational;
use symrs::math::SymbolicMatrixLimits;
use symrs::{Expr, Polynomial, Symbol, SymbolicExprMatrix};

use crate::CrntError;
use crate::deficiency::DeficiencyAnalysis;
use crate::dynamics::kinetic_laplacian;
use crate::network::{Complex, ReactionNetwork, Species};

use super::{AcrInvariant, AcrLimits, PositiveSteadyState, validate_species};

/// Two nonterminal complexes in a deficiency-one network that differ by one
/// copy of the target species. This does not certify positive steady-state existence.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ShinarFeinbergCandidate {
    species: Species,
    complexes: [usize; 2],
}

impl ShinarFeinbergCandidate {
    /// Species whose concentration would be robust.
    pub fn species(&self) -> &Species {
        &self.species
    }

    /// Complex indices ordered from the lower to the higher target stoichiometry.
    pub fn complex_indices(&self) -> [usize; 2] {
        self.complexes
    }
}

/// A deficiency-one Shinar–Feinberg certificate, with exact symbolic value and
/// a rational witness of existence at one rate point.
#[derive(Clone, Debug)]
pub struct ShinarFeinbergCertificate {
    candidate: ShinarFeinbergCandidate,
    invariant: AcrInvariant,
    witness: PositiveSteadyState,
}

impl ShinarFeinbergCertificate {
    /// Pair of complexes used by the theorem.
    pub fn candidate(&self) -> &ShinarFeinbergCandidate {
        &self.candidate
    }

    /// Parameter-only concentration shared by all positive steady states.
    /// This guard cannot vanish at positive rates that admit a positive steady state.
    pub fn invariant(&self) -> &AcrInvariant {
        &self.invariant
    }

    /// Existence evidence at the witness’s rates, not at arbitrary rates.
    pub fn witness(&self) -> &PositiveSteadyState {
        &self.witness
    }
}

/// Lists all pairs differing by a single copy of one species under the
/// structural deficiency-one Shinar–Feinberg hypotheses.
pub fn shinar_feinberg_candidates(
    network: &ReactionNetwork,
    limits: AcrLimits,
) -> Result<Vec<ShinarFeinbergCandidate>, CrntError> {
    let analysis = DeficiencyAnalysis::new(network, limits.matrix)?;
    if analysis.deficiency() != 1 {
        return Ok(Vec::new());
    }
    let transient = nonterminal_indices(network, &analysis);
    candidates(network, &transient, limits.max_complex_pairs)
}

/// Certifies ACR for `species` using a deficiency-one pair and a complete
/// strictly positive rational steady-state assignment. Returns `None` if the
/// required structural pair is absent; does not search for a witness.
pub fn certify_shinar_feinberg(
    network: &ReactionNetwork,
    species: &Species,
    point: &BTreeMap<Symbol, BigRational>,
    limits: AcrLimits,
) -> Result<Option<ShinarFeinbergCertificate>, CrntError> {
    validate_species(network, species)?;
    let analysis = DeficiencyAnalysis::new(network, limits.matrix)?;
    if analysis.deficiency() != 1 {
        return Ok(None);
    }
    let transient = nonterminal_indices(network, &analysis);
    let Some(candidate) = candidates(network, &transient, limits.max_complex_pairs)?
        .into_iter()
        .find(|candidate| candidate.species() == species)
    else {
        return Ok(None);
    };
    let equations = network.mass_action_polynomials()?;
    let witness = PositiveSteadyState::verify(network, &equations, point, limits)?;
    let invariant = concentration(network, &analysis, &transient, &candidate, limits.matrix)?;
    Ok(Some(ShinarFeinbergCertificate {
        candidate,
        invariant,
        witness,
    }))
}

fn nonterminal_indices(network: &ReactionNetwork, analysis: &DeficiencyAnalysis) -> Vec<usize> {
    let mut is_terminal = vec![false; network.complex_count()];
    for index in analysis
        .linkage_classes()
        .flat_map(|class| class.terminal_classes())
        .flatten()
    {
        is_terminal[*index] = true;
    }
    is_terminal
        .into_iter()
        .enumerate()
        .filter_map(|(index, is_terminal)| (!is_terminal).then_some(index))
        .collect()
}

fn candidates(
    network: &ReactionNetwork,
    transient: &[usize],
    max_pairs: usize,
) -> Result<Vec<ShinarFeinbergCandidate>, CrntError> {
    let mut found = Vec::new();
    let mut remaining = max_pairs;
    for (offset, &i) in transient.iter().enumerate() {
        let left = network.complex(i).expect("index from deficiency analysis");
        for &j in &transient[offset + 1..] {
            if remaining == 0 {
                return Err(CrntError::AcrLimitExceeded {
                    resource: "nonterminal complex pair count",
                    limit: max_pairs,
                });
            }
            remaining -= 1;
            let right = network.complex(j).expect("index from deficiency analysis");
            if let Some((species, ascending)) = unit_difference(network.species(), left, right) {
                found.push(ShinarFeinbergCandidate {
                    species: species.clone(),
                    complexes: if ascending { [i, j] } else { [j, i] },
                });
            }
        }
    }
    Ok(found)
}

fn unit_difference<'a>(
    species: impl Iterator<Item = &'a Species>,
    left: &Complex,
    right: &Complex,
) -> Option<(&'a Species, bool)> {
    let mut difference = None;
    for species in species {
        let a = left.coefficient(species);
        let b = right.coefficient(species);
        match a.abs_diff(b) {
            0 => (),
            1 if difference.is_none() => difference = Some((species, a < b)),
            _ => return None,
        }
    }
    difference
}

fn concentration(
    network: &ReactionNetwork,
    analysis: &DeficiencyAnalysis,
    transient: &[usize],
    candidate: &ShinarFeinbergCandidate,
    limits: SymbolicMatrixLimits,
) -> Result<AcrInvariant, CrntError> {
    // At steady state A_k Ψ = λ d, where d spans ker(Y) ∩ im(I_a).
    // Terminal SCCs have no outgoing edges to nonterminal complexes. The
    // nonterminal block is nonsingular at all positive rates (the transient
    // blocks of a finite Markov generator), so Ψ_N = λ (A_k)_{NN}^{-1} d_N.
    let direction = deficiency_direction(network, analysis, limits)?;
    let laplacian = kinetic_laplacian(network, limits)?;
    let mut coordinates = vec![None; network.complex_count()];
    for (local, &global) in transient.iter().enumerate() {
        coordinates[global] = Some(local);
    }
    // The common Cramer denominator and λ cancel in Ψ_high / Ψ_low.
    let cramer = |target: usize| {
        let local = coordinates[target].expect("candidate is nonterminal");
        let entries = laplacian
            .iter_stored()
            .filter_map(|(i, j, entry)| Some((coordinates[i]?, coordinates[j]?, entry)))
            .filter(|&(_, j, _)| j != local)
            .map(|(i, j, entry)| (i, j, entry.clone()))
            .chain(
                transient
                    .iter()
                    .enumerate()
                    .map(|(i, &global)| (i, local, direction[(global, 0)].clone())),
            );
        let n = transient.len();
        let matrix = SymbolicExprMatrix::from_triplets_with_limits(n, n, entries, limits)?;
        Ok::<_, CrntError>(Polynomial::from_expr(
            &matrix.determinant_with_limits(limits)?,
        )?)
    };
    let [low, high] = candidate.complexes;
    AcrInvariant::new(candidate.species(), cramer(high)?, cramer(low)?)
}

fn deficiency_direction(
    network: &ReactionNetwork,
    analysis: &DeficiencyAnalysis,
    limits: SymbolicMatrixLimits,
) -> Result<SymbolicExprMatrix, CrntError> {
    let composition = network.composition_matrix(limits)?;
    let classes = analysis.linkage_classes();
    let rows = composition.rows() + classes.len();
    // im(I_a) is exactly the vectors whose coordinates sum to zero on each linkage class.
    let linkage_rows = classes.enumerate().flat_map(|(i, class)| {
        let row = composition.rows() + i;
        class
            .complex_indices()
            .iter()
            .map(move |&j| (row, j, Expr::integer(1)))
    });
    let entries = composition.iter_stored().map(|(i, j, v)| (i, j, v.clone()));
    let matrix = SymbolicExprMatrix::from_triplets_with_limits(
        rows,
        composition.columns(),
        entries.chain(linkage_rows),
        limits,
    )?;
    let mut basis = matrix.nullspace_with_limits(limits)?;
    assert_eq!(basis.len(), 1, "deficiency is the dimension of this kernel");
    Ok(basis.pop().expect("one-dimensional kernel"))
}
