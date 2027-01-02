use std::collections::BTreeSet;

use symrs::Symbol;

use super::jets::{Completion, LocalIdentifiability};
use super::{IdentifiabilityError, IdentifiabilityLimits, RationalOde, Result, check_limit};

/// The generic local goal of a state-measurement design.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum MeasurementGoal {
    /// Identify every parameter locally, allowing unobservable nuisance states.
    Parameters,
    /// Identify both parameters and initial states locally.
    AugmentedState,
}

impl RationalOde {
    /// Finds a minimum-cardinality subset of direct state readouts achieving `goal`.
    /// Ties follow candidate order. `None` certifies that no listed subset works;
    /// exhausting any analysis limit returns an error instead.
    pub fn minimal_state_measurements(
        &self,
        candidates: &[Symbol],
        goal: MeasurementGoal,
        limits: IdentifiabilityLimits,
    ) -> Result<Option<Vec<Symbol>>> {
        let mut seen = BTreeSet::new();
        let indices = candidates
            .iter()
            .map(|candidate| {
                self.states
                    .iter()
                    .position(|state| state == candidate)
                    .filter(|index| seen.insert(*index))
                    .ok_or_else(|| IdentifiabilityError::InvalidCandidate(candidate.clone()))
            })
            .collect::<Result<Vec<_>>>()?;
        let mut tested = 0;
        for count in 0..=indices.len() {
            let mut subset: Vec<_> = (0..count).collect();
            loop {
                check_limit(
                    tested >= limits.max_measurement_subsets,
                    "measurement subsets",
                    limits.max_measurement_subsets,
                )?;
                tested += 1;
                let additional: Vec<_> = subset.iter().map(|&i| indices[i]).collect();
                let local = self
                    .analyze_jets(&additional, Completion::LocalRank, limits)?
                    .local;
                let success = match goal {
                    MeasurementGoal::Parameters => local
                        .parameters()
                        .iter()
                        .all(|(_, class)| *class == LocalIdentifiability::LocallyIdentifiable),
                    MeasurementGoal::AugmentedState => {
                        local.augmented_rank() == local.augmented_dimension()
                    }
                };
                if success {
                    return Ok(Some(
                        subset.iter().map(|&i| candidates[i].clone()).collect(),
                    ));
                }
                if !next_subset(&mut subset, indices.len()) {
                    break;
                }
            }
        }
        Ok(None)
    }
}

fn next_subset(subset: &mut [usize], candidate_count: usize) -> bool {
    let offset = candidate_count - subset.len();
    let Some(index) = (0..subset.len()).rfind(|&index| subset[index] < offset + index) else {
        return false;
    };
    let first = subset[index] + 1;
    for (value, next) in subset[index..].iter_mut().zip(first..) {
        *value = next;
    }
    true
}
