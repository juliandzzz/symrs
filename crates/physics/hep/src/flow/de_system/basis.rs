use std::collections::{BTreeMap, BTreeSet};

use symrs_algebra::RationalFunction;

use crate::ibp::{
    CacheReductionOptions, CacheStats, IbpReductionCache, IbpRelation, IbpSystem, IntegralFamily,
    IntegralId, SeedBounds,
};

use super::{FlowError, invert_matrix};

type FlowMatrix = Vec<Vec<RationalFunction>>;

pub(in crate::flow) enum FamilyReduction<'a> {
    Direct(SeedBounds),
    Cached(&'a IbpReductionCache, &'a CacheReductionOptions),
}

impl FamilyReduction<'_> {
    pub(super) fn assemble_matrices(
        self,
        family: &IntegralFamily,
        basis: &[IntegralId],
        targets: &[IntegralId],
        differentiated: &[Vec<IbpRelation>],
    ) -> Result<(Vec<FlowMatrix>, Option<CacheStats>), FlowError> {
        symrs_core::check_cancelled()?;
        match self {
            Self::Direct(bounds) => {
                let reduction = IbpSystem::generate_for_derivatives(family, targets, bounds)?
                    .reduce_direct(targets)?;
                let matrices =
                    assemble_from_solutions(family, basis, reduction.solutions, differentiated)?;
                Ok((matrices, None))
            }
            Self::Cached(cache, options) => {
                let (cached, staged) = cache.reduce_with_generator_staged(
                    family,
                    targets,
                    options,
                    IbpSystem::generate_for_derivatives,
                )?;
                match assemble_from_solutions(family, basis, cached.solutions, differentiated) {
                    Ok(matrices) => {
                        staged.publish();
                        Ok((matrices, Some(cached.stats)))
                    }
                    Err(FlowError::MissingMaster(_))
                        if cached.stats.hits > 0 || cached.stats.recurrence_hits > 0 =>
                    {
                        let (full, full_staged) = cache.reduce_full_with_generator_staged(
                            family,
                            targets,
                            options,
                            IbpSystem::generate_for_derivatives,
                        )?;
                        let matrices =
                            assemble_from_solutions(family, basis, full.solutions, differentiated)?;
                        full_staged.publish();
                        Ok((matrices, Some(full.stats)))
                    }
                    Err(error) => Err(error),
                }
            }
        }
    }
}

fn assemble_from_solutions(
    family: &IntegralFamily,
    basis: &[IntegralId],
    mut solutions: BTreeMap<IntegralId, IbpRelation>,
    differentiated: &[Vec<IbpRelation>],
) -> Result<Vec<FlowMatrix>, FlowError> {
    let masters = solutions
        .values()
        .flat_map(|row| row.keys().cloned())
        .collect();
    let replacements = family.sector_replacements(basis, masters)?;
    if !replacements.is_empty() {
        for row in solutions.values_mut() {
            symrs_core::check_cancelled()?;
            for (id, value) in std::mem::take(row) {
                let image = replacements.get(&id).cloned().unwrap_or(id);
                let entry = row.entry(image).or_insert_with(RationalFunction::zero);
                *entry = entry.add(&value)?;
            }
            row.retain(|_, coefficient| !coefficient.is_zero());
        }
    }
    let reduction = BasisReduction::new(basis, solutions)?;
    let mut matrices = Vec::with_capacity(differentiated.len());
    for terms in differentiated {
        let mut matrix = Vec::with_capacity(basis.len());
        for row in terms {
            symrs_core::check_cancelled()?;
            matrix.push(reduction.assemble_row(row)?);
        }
        matrices.push(matrix);
    }
    Ok(matrices)
}

/// Exact change of basis shared by every parameter in one IBP reduction.
pub(super) struct BasisReduction {
    solutions: BTreeMap<IntegralId, IbpRelation>,
    master_index: BTreeMap<IntegralId, usize>,
    inverse: Vec<Vec<RationalFunction>>,
}

impl BasisReduction {
    fn new(
        basis: &[IntegralId],
        solutions: BTreeMap<IntegralId, IbpRelation>,
    ) -> Result<Self, FlowError> {
        let masters = basis
            .iter()
            .filter_map(|id| solutions.get(id))
            .flat_map(|row| row.keys().cloned())
            .collect::<BTreeSet<_>>();
        let order = basis.len();
        if masters.len() > order {
            let supplied = basis.iter().cloned().collect::<BTreeSet<_>>();
            let missing = masters
                .difference(&supplied)
                .next()
                .expect("more masters than supplied basis vectors")
                .clone();
            return Err(FlowError::MissingMaster(missing));
        }
        if masters.len() < order {
            return Err(FlowError::InvalidInput(format!(
                "supplied basis of {order} integrals reduces to only {} independent masters",
                masters.len()
            )));
        }

        let master_index = masters
            .into_iter()
            .enumerate()
            .map(|(index, master)| (master, index))
            .collect::<BTreeMap<_, _>>();
        let mut transformation = vec![vec![RationalFunction::zero(); order]; order];
        for (row, integral) in basis.iter().enumerate() {
            symrs_core::check_cancelled()?;
            let solution = solutions
                .get(integral)
                .ok_or_else(|| FlowError::MissingMaster(integral.clone()))?;
            for (master, coefficient) in solution {
                let column = *master_index
                    .get(master)
                    .ok_or_else(|| FlowError::MissingMaster(master.clone()))?;
                transformation[row][column] = transformation[row][column].add(coefficient)?;
            }
        }
        let inverse = invert_matrix(transformation, "basis transformation")?;
        Ok(Self {
            solutions,
            master_index,
            inverse,
        })
    }

    /// Reduces one differentiated integral to a matrix row in basis order.
    pub(super) fn assemble_row(
        &self,
        terms: &IbpRelation,
    ) -> Result<Vec<RationalFunction>, FlowError> {
        let order = self.inverse.len();
        // A derivative may lie in the basis even when its summands do not.
        let mut reduced = BTreeMap::new();
        for (target, weight) in terms {
            symrs_core::check_cancelled()?;
            let solution = self
                .solutions
                .get(target)
                .ok_or_else(|| FlowError::MissingMaster(target.clone()))?;
            for (master, coefficient) in solution {
                let entry = reduced.entry(master).or_insert_with(RationalFunction::zero);
                *entry = entry.add(&weight.mul(coefficient)?)?;
            }
        }
        let mut row = vec![RationalFunction::zero(); order];
        for (master, value) in reduced {
            symrs_core::check_cancelled()?;
            if value.is_zero() {
                continue;
            }
            let middle = *self
                .master_index
                .get(master)
                .ok_or_else(|| FlowError::MissingMaster(master.clone()))?;
            for (column, inverse) in self.inverse[middle].iter().enumerate() {
                row[column] = row[column].add(&value.mul(inverse)?)?;
            }
        }
        Ok(row)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn projection_waits_for_cancellation_across_the_derivative() {
        let basis = IntegralId::new(vec![1]);
        let outside = IntegralId::new(vec![0]);
        let first = IntegralId::new(vec![2]);
        let second = IntegralId::new(vec![3]);
        let one = RationalFunction::one();
        let solutions = BTreeMap::from([
            (
                basis.clone(),
                IbpRelation::from([(basis.clone(), one.clone())]),
            ),
            (
                first.clone(),
                IbpRelation::from([(basis.clone(), one.clone()), (outside.clone(), one.clone())]),
            ),
            (
                second.clone(),
                IbpRelation::from([(outside.clone(), one.clone())]),
            ),
        ]);
        let reduction = BasisReduction::new(&[basis], solutions).unwrap();
        let mut row = IbpRelation::from([(first, one.clone())]);
        assert!(
            matches!(reduction.assemble_row(&row), Err(FlowError::MissingMaster(id)) if id == outside)
        );
        row.insert(second, one.neg());
        assert_eq!(reduction.assemble_row(&row).unwrap(), [one]);
    }
}
