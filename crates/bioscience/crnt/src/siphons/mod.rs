//! Stoichiometric faces that are forward invariant under positive mass-action rates.

use std::collections::{BTreeSet, VecDeque};

use super::error::CrntError;
use super::network::{Complex, Reaction, ReactionNetwork, Species};

type Candidate = Vec<usize>;

struct ReactionSupport {
    reactants: Vec<usize>,
    products: Vec<usize>,
}

impl ReactionNetwork {
    /// Enumerates the minimal siphons with a search budget of 4096 candidate subsets.
    pub fn minimal_siphons(&self) -> Result<Vec<Vec<Species>>, CrntError> {
        self.minimal_siphons_with_limit(4_096)
    }

    /// Enumerates the inclusion-minimal nonempty siphons in species order.
    /// A set is a siphon if each reaction producing any of its species
    /// consumes at least one of its species. Every boundary equilibrium's
    /// zero set is a siphon, but need not be minimal or admit a boundary
    /// equilibrium in any positive stoichiometric compatibility class.
    ///
    /// # Errors
    ///
    /// Returns [`CrntError::SiphonSearchLimit`] before enqueuing more than
    /// `max_candidates` distinct candidate subsets. No partial result is returned.
    pub fn minimal_siphons_with_limit(
        &self,
        max_candidates: usize,
    ) -> Result<Vec<Vec<Species>>, CrntError> {
        let species: Vec<_> = self.species().collect();
        let supports = reaction_supports(self.reactions(), &species);
        let mut pending = VecDeque::new();
        let mut seen = BTreeSet::new();
        for i in 0..species.len() {
            enqueue(vec![i], &mut pending, &mut seen, max_candidates)?;
        }
        let mut minimal = Vec::new();
        // The FIFO frontier visits by cardinality, so a subset siphon
        // has already been found when a nonminimal candidate is visited.
        while let Some(candidate) = pending.pop_front() {
            if minimal
                .iter()
                .any(|siphon: &Candidate| is_subset(siphon, &candidate))
            {
                continue;
            }
            if let Some(reactants) = missing_reactants(&candidate, &supports) {
                // Every siphon extending this candidate must add a reactant
                // of the violated reaction. An inflow has no such extension.
                for &reactant in reactants {
                    let mut next = candidate.clone();
                    let index = next
                        .binary_search(&reactant)
                        .expect_err("missing reactant is outside the candidate");
                    next.insert(index, reactant);
                    enqueue(next, &mut pending, &mut seen, max_candidates)?;
                }
            } else {
                minimal.push(candidate);
            }
        }
        minimal.sort_unstable();
        Ok(minimal
            .into_iter()
            .map(|candidate| candidate.into_iter().map(|i| species[i].clone()).collect())
            .collect())
    }
}

fn reaction_supports<'a>(
    reactions: impl Iterator<Item = &'a Reaction>,
    species: &[&Species],
) -> Vec<ReactionSupport> {
    reactions
        .map(|reaction| {
            let (reactant, product) = reaction.endpoints();
            let support = |complex: &Complex| {
                species
                    .iter()
                    .enumerate()
                    .filter_map(|(i, s)| (complex.coefficient(s) > 0).then_some(i))
                    .collect()
            };
            ReactionSupport {
                reactants: support(reactant),
                products: support(product),
            }
        })
        .collect()
}

fn enqueue(
    candidate: Candidate,
    pending: &mut VecDeque<Candidate>,
    seen: &mut BTreeSet<Candidate>,
    limit: usize,
) -> Result<(), CrntError> {
    if !seen.contains(&candidate) {
        if seen.len() == limit {
            return Err(CrntError::SiphonSearchLimit { limit });
        }
        seen.insert(candidate.clone());
        pending.push_back(candidate);
    }
    Ok(())
}

fn missing_reactants<'a>(
    candidate: &[usize],
    supports: &'a [ReactionSupport],
) -> Option<&'a [usize]> {
    supports.iter().find_map(|reaction| {
        let touches =
            |species: &[usize]| species.iter().any(|i| candidate.binary_search(i).is_ok());
        (touches(&reaction.products) && !touches(&reaction.reactants))
            .then_some(reaction.reactants.as_slice())
    })
}

fn is_subset(small: &[usize], large: &[usize]) -> bool {
    small.iter().all(|i| large.binary_search(i).is_ok())
}
