use std::collections::{BTreeMap, BTreeSet};

use symrs_algebra::RationalFunction;

use crate::ibp::{
    CacheReductionOptions, CacheStats, IbpReductionCache, IbpRelation, IbpSystem, IntegralFamily,
    IntegralId, SeedBounds,
};

use super::{FlowError, invert_matrix};

pub(in crate::flow) enum FamilyReduction<'a> {
    Direct(SeedBounds),
    Cached(&'a IbpReductionCache, &'a CacheReductionOptions),
}

impl FamilyReduction<'_> {
    pub(super) fn reduce(
        self,
        family: &IntegralFamily,
        basis: &[IntegralId],
        targets: &[IntegralId],
    ) -> Result<(BasisReduction, Option<CacheStats>), FlowError> {
        let (masters, solutions, cache_stats) = match self {
            Self::Direct(bounds) => {
                let reduction =
                    IbpSystem::generate(family, targets, bounds)?.reduce_direct(targets)?;
                (reduction.masters, reduction.solutions, None)
            }
            Self::Cached(cache, options) => {
                let reduction = cache.reduce_with_cache(family, targets, options)?;
                (
                    reduction.masters,
                    reduction.solutions,
                    Some(reduction.stats),
                )
            }
        };
        Ok((BasisReduction::new(basis, masters, solutions)?, cache_stats))
    }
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
        masters: Vec<IntegralId>,
        solutions: BTreeMap<IntegralId, IbpRelation>,
    ) -> Result<Self, FlowError> {
        let order = basis.len();
        if masters.len() > order {
            let supplied = basis.iter().cloned().collect::<BTreeSet<_>>();
            let missing = masters
                .iter()
                .find(|master| !supplied.contains(*master))
                .cloned()
                .unwrap_or_else(|| masters[0].clone());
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
        let mut reduced = vec![RationalFunction::zero(); order];
        for (target, weight) in terms {
            let solution = self
                .solutions
                .get(target)
                .ok_or_else(|| FlowError::MissingMaster(target.clone()))?;
            for (master, coefficient) in solution {
                let column = *self
                    .master_index
                    .get(master)
                    .ok_or_else(|| FlowError::MissingMaster(master.clone()))?;
                reduced[column] = reduced[column].add(&weight.mul(coefficient)?)?;
            }
        }
        let mut row = vec![RationalFunction::zero(); order];
        for (middle, value) in reduced.iter().enumerate() {
            if value.is_zero() {
                continue;
            }
            for (column, inverse) in self.inverse[middle].iter().enumerate() {
                row[column] = row[column].add(&value.mul(inverse)?)?;
            }
        }
        Ok(row)
    }
}
