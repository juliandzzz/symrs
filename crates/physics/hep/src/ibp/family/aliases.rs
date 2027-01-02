//! Scalar-sector relabeling at the DE projection boundary, after ordinary IBP.

use std::collections::{BTreeMap, BTreeSet};

use super::{IntegralFamily, IntegralFamilyError, IntegralId};
use crate::ibp::ReductionError;

impl IntegralFamily {
    /// Returns a family with an additional caller-asserted equivalence for DE projection.
    ///
    /// Each list names *all* active propagators of a sector by zero-based line
    /// index. The power on `source[i]` moves to `destination[i]`. This assertion
    /// is not verified against the kinematics. It never rewrites numerator
    /// insertions or the cached, independently certified Laporta identities.
    pub fn with_sector_alias(
        &self,
        source: Vec<usize>,
        destination: Vec<usize>,
    ) -> Result<Self, IntegralFamilyError> {
        let validate = |lines: &[usize]| {
            let mut mask = 0u64;
            for &line in lines {
                if line >= self.line_count() {
                    return Err(IntegralFamilyError::LineIndex {
                        line,
                        line_count: self.line_count(),
                    });
                }
                if self.is_scalar_product_line(line) || mask & (1 << line) != 0 {
                    return Err(IntegralFamilyError::InvalidSectorAlias);
                }
                mask |= 1 << line;
            }
            if self.is_zero_sector_mask(mask) {
                return Err(IntegralFamilyError::InvalidSectorAlias);
            }
            Ok(())
        };
        if source.is_empty() || source.len() != destination.len() {
            return Err(IntegralFamilyError::InvalidSectorAlias);
        }
        validate(&source)?;
        validate(&destination)?;
        let mut family = self.clone();
        family.sector_aliases.push((source, destination));
        Ok(family)
    }

    pub(crate) fn sector_replacements(
        &self,
        basis: &[IntegralId],
        mut masters: BTreeSet<IntegralId>,
    ) -> Result<BTreeMap<IntegralId, IntegralId>, ReductionError> {
        masters.retain(|id| {
            id.sector() != 0
                && id.powers().iter().enumerate().all(|(line, &power)| {
                    power == 0 || (power > 0 && !self.is_scalar_product_line(line))
                })
        });
        let anchors = basis
            .iter()
            .map(|id| self.canonical(id))
            .collect::<BTreeSet<_>>();
        if masters.is_subset(&anchors) {
            return Ok(BTreeMap::new());
        }
        let sectors = masters
            .iter()
            .map(IntegralId::sector)
            .collect::<BTreeSet<_>>();
        let discovered = self.discover_sector_aliases(&sectors.into_iter().collect::<Vec<_>>())?;
        let mut maps = BTreeMap::new();
        for (src, dst) in self.sector_aliases.iter().chain(&discovered) {
            for (from, to) in [(src, dst), (dst, src)] {
                let mask = from.iter().fold(0u64, |mask, line| mask | (1 << line));
                maps.entry(mask)
                    .or_insert_with(Vec::new)
                    .push((from.as_slice(), to.as_slice()));
            }
        }
        // Keep explicitly supplied labels distinct. The projection only needs
        // to eliminate extra masters, not to choose a different user basis.
        let mut replacements = BTreeMap::new();
        for master in masters.difference(&anchors) {
            symrs_core::check_cancelled()?;
            if !maps.contains_key(&master.sector()) {
                continue;
            }
            let mut seen = BTreeSet::from([master.clone()]);
            let mut pending = vec![master.clone()];
            while let Some(id) = pending.pop() {
                symrs_core::check_cancelled()?;
                for &(from, to) in maps.get(&id.sector()).into_iter().flatten() {
                    let mut powers = vec![0; self.line_count()];
                    for (&i, &j) in from.iter().zip(to) {
                        powers[j] = id.power(i);
                    }
                    let other = IntegralId::new(powers);
                    if seen.insert(other.clone()) {
                        pending.push(other);
                    }
                }
            }
            let representative = seen
                .intersection(&masters)
                .min_by_key(|id| (!anchors.contains(*id), *id))
                .expect("the orbit contains its starting master");
            if representative != master {
                replacements.insert(master.clone(), representative.clone());
            }
        }
        Ok(replacements)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ibp::family::{Propagator, integer};

    #[test]
    fn declared_alias_is_local_to_scalar_projection() {
        // The user identifies two masses on a kinematic slice; the generic
        // polynomials differ, so automatic discovery must not infer the map.
        let family = IntegralFamily::builder(
            1,
            vec![vec![integer(1), integer(0)], vec![integer(0), integer(1)]],
        )
        .base_propagator(Propagator::new(
            vec![integer(1)],
            vec![integer(0), integer(0)],
            integer(2),
        ))
        .base_propagator(Propagator::new(
            vec![integer(1)],
            vec![integer(1), integer(0)],
            integer(3),
        ))
        .complete_basis_with(vec![])
        .build()
        .unwrap();
        assert!(family.discover_sector_aliases(&[1, 2]).unwrap().is_empty());
        for (src, dst) in [
            (vec![], vec![]),
            (vec![0], vec![0, 1]),
            (vec![0, 0], vec![0, 1]),
            (vec![0], vec![2]),
            (vec![3], vec![0]),
        ] {
            assert!(family.with_sector_alias(src, dst).is_err());
        }
        let mapped = family.with_sector_alias(vec![0], vec![1]).unwrap();
        let target = family.integral(&[2, 0, 0]).unwrap();
        let anchor = family.integral(&[0, 2, 0]).unwrap();
        let isp = family.integral(&[2, 0, -1]).unwrap();
        let numerator = family.integral(&[2, -1, 0]).unwrap();
        let masters = [target.clone(), anchor.clone(), isp, numerator]
            .into_iter()
            .collect();
        let replacements = mapped
            .sector_replacements(std::slice::from_ref(&anchor), masters)
            .unwrap();
        assert_eq!(replacements, BTreeMap::from([(target, anchor)]));
        assert_eq!(family.fingerprint(), mapped.fingerprint());
    }
}
