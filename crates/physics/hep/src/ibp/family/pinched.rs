//! Exact pinched-sector equivalence from the two Symanzik polynomials.

use std::collections::{HashMap, HashSet};
use std::hash::Hash;

use symrs_algebra::RationalFunction;
use symrs_core::check_cancelled;

use super::propagator::LineDefinition;
use super::{IntegralFamily, SectorAlias};
use crate::ibp::ReductionError;

impl IntegralFamily {
    /// Identifies pinches with identical U and F up to a parameter permutation.
    ///
    /// Each distinct nonrepresentative maps directly to the smallest supplied
    /// sector mask in its class. Source indices are ascending; corresponding
    /// target indices give the permutation to apply to propagator powers.
    /// This does not identify numerator insertions on inactive lines.
    /// Known zero sectors, rank-deficient pinches and masks containing anything
    /// other than physical propagators are skipped.
    pub fn discover_sector_aliases(
        &self,
        sectors: &[u64],
    ) -> Result<Vec<SectorAlias>, ReductionError> {
        check_cancelled()?;
        let mut masks = Vec::new();
        masks
            .try_reserve_exact(sectors.len())
            .map_err(|_| ReductionError::Allocation)?;
        let physical = (0..self.line_count())
            .filter(|&i| !self.is_scalar_product_line(i))
            .fold(0, |mask, i| mask | (1 << i));
        for &mask in sectors {
            check_cancelled()?;
            if mask & !physical == 0
                && !self.is_zero_sector_mask(mask)
                && mask.count_ones() as usize >= self.loop_count()
            {
                masks.push(mask);
            }
        }
        masks.sort_unstable_by_key(|mask| (mask.count_ones(), *mask));
        masks.dedup();
        let mut aliases = Vec::new();
        for group in masks.chunk_by(|a, b| a.count_ones() == b.count_ones()) {
            if group.len() > 1 {
                self.match_sectors(group, &mut aliases)?;
            }
        }
        Ok(aliases)
    }

    fn match_sectors(
        &self,
        masks: &[u64],
        aliases: &mut Vec<SectorAlias>,
    ) -> Result<(), ReductionError> {
        let mut labels = Labels::default();
        let mut classes = HashMap::<Vec<usize>, Vec<Sector>>::new();
        'sector: for &mask in masks {
            check_cancelled()?;
            let Some(sector) = self.symanzik_sector(mask, &mut labels)? else {
                continue;
            };
            let mut profile: Vec<_> = sector.lines.iter().map(|&(_, label)| label).collect();
            profile.sort_unstable();
            classes
                .try_reserve(1)
                .map_err(|_| ReductionError::Allocation)?;
            let representatives = classes.entry(profile).or_default();
            for target in representatives.iter() {
                if let Some(alias) = sector.permutation_to(target)? {
                    aliases
                        .try_reserve(1)
                        .map_err(|_| ReductionError::Allocation)?;
                    aliases.push(alias);
                    continue 'sector;
                }
            }
            representatives
                .try_reserve(1)
                .map_err(|_| ReductionError::Allocation)?;
            representatives.push(sector);
        }
        Ok(())
    }

    // Cauchy–Binet: U is the sum of squared maximal minors times x_S.
    // Extend only nonzero minors of the first k loop columns: every nonzero
    // (k+1)-minor has such a cofactor. One more extension gives F supports.
    fn symanzik_sector(
        &self,
        mask: u64,
        labels: &mut Labels,
    ) -> Result<Option<Sector>, ReductionError> {
        let loops = self.loop_count();
        let mut layer = HashSet::from([0_u64]);
        let mut terms = Vec::new();
        let mut covered = 0;
        for column in 0..=loops {
            let mut next = HashSet::new();
            for minor in layer {
                check_cancelled()?;
                for line in indices(mask & !minor) {
                    if column < loops && self.route(line).0[column].is_zero() {
                        continue;
                    }
                    let support = minor | (1 << line);
                    if next.contains(&support) {
                        continue;
                    }
                    let mut value = self.symanzik_coefficient(support)?;
                    if value.is_zero() {
                        continue;
                    }
                    next.try_reserve(1)
                        .map_err(|_| ReductionError::Allocation)?;
                    next.insert(support);
                    if column + 1 < loops {
                        continue;
                    }
                    if column < loops {
                        covered |= support;
                        value = value.mul(&value)?;
                    }
                    let label = intern(&mut labels.terms, (support.count_ones(), value))?;
                    terms
                        .try_reserve(1)
                        .map_err(|_| ReductionError::Allocation)?;
                    terms.push((support, label));
                }
            }
            if column < loops && next.is_empty() {
                return Ok(None);
            }
            layer = next;
        }

        let mut lines = Vec::with_capacity(mask.count_ones() as usize);
        for line in indices(mask) {
            let bit = 1 << line;
            let mut incident = Vec::new();
            for &(support, label) in &terms {
                check_cancelled()?;
                if support & bit != 0 {
                    incident
                        .try_reserve(1)
                        .map_err(|_| ReductionError::Allocation)?;
                    incident.push(label);
                }
            }
            incident.sort_unstable();
            // Every repeated-power term x_i x_S in F, i ∈ S, has coefficient
            // m_i² U_S. Storing that mass once per covered line is equivalent.
            let mass = (covered & bit != 0).then(|| self.lines[line].mass_squared.clone());
            let label = intern(&mut labels.lines, (mass, incident))?;
            lines.push((line, label));
        }
        Ok(Some(Sector { lines, terms }))
    }

    fn route(&self, line: usize) -> (&[RationalFunction], &[RationalFunction]) {
        let LineDefinition::Square { loops, externals } = &self.lines[line].definition else {
            unreachable!("sector masks contain only physical propagators");
        };
        (loops, externals)
    }

    fn symanzik_coefficient(&self, support: u64) -> Result<RationalFunction, ReductionError> {
        if support == 0 {
            return Ok(RationalFunction::one());
        }
        let cache = &self.sector_alias_cache.coefficients;
        if let Some(value) = cache
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(&support)
        {
            return Ok(value.clone());
        }
        check_cancelled()?;
        let degree = support.count_ones() as usize;
        let value = if degree > self.loop_count() {
            self.second_symanzik(support)?
        } else if degree == 1 {
            self.route(support.trailing_zeros() as usize).0[0].clone()
        } else {
            let mut det = RationalFunction::zero();
            for (row, line) in indices(support).enumerate() {
                let entry = &self.route(line).0[degree - 1];
                if entry.is_zero() {
                    continue;
                }
                let minor = self.symanzik_coefficient(support ^ (1 << line))?;
                let term = minor.mul(entry)?;
                det = if (degree - 1 - row).is_multiple_of(2) {
                    det.add(&term)?
                } else {
                    det.sub(&term)?
                };
            }
            det
        };
        let mut cache = cache.lock().unwrap_or_else(|e| e.into_inner());
        cache
            .try_reserve(1)
            .map_err(|_| ReductionError::Allocation)?;
        cache.insert(support, value.clone());
        Ok(value)
    }

    // For |T| = L+1 let d_i be the alternating loop minor omitting row i.
    // Completing the square gives F_T = Σ m_i² d_i² − (Σ d_i p_i)².
    fn second_symanzik(&self, support: u64) -> Result<RationalFunction, ReductionError> {
        let mut momentum = vec![RationalFunction::zero(); self.external_count()];
        let mut coefficient = RationalFunction::zero();
        for (row, line) in indices(support).enumerate() {
            let minor = self.symanzik_coefficient(support ^ (1 << line))?;
            if minor.is_zero() {
                continue;
            }
            let mass = &self.lines[line].mass_squared;
            if !mass.is_zero() {
                coefficient = coefficient.add(&mass.mul(&minor.mul(&minor)?)?)?;
            }
            let signed = if row.is_multiple_of(2) {
                minor
            } else {
                minor.neg()
            };
            for (component, shift) in momentum.iter_mut().zip(self.route(line).1) {
                if !shift.is_zero() {
                    *component = component.add(&signed.mul(shift)?)?;
                }
            }
        }
        for (i, a) in momentum.iter().enumerate() {
            if a.is_zero() {
                continue;
            }
            for (j, b) in momentum.iter().enumerate() {
                let gram = self.external_product(i, j);
                if !b.is_zero() && !gram.is_zero() {
                    coefficient = coefficient.sub(&a.mul(b)?.mul(gram)?)?;
                }
            }
        }
        Ok(coefficient)
    }
}

#[derive(Default)]
struct Labels {
    terms: HashMap<(u32, RationalFunction), usize>,
    lines: HashMap<(Option<RationalFunction>, Vec<usize>), usize>,
}

fn intern<K: Eq + Hash>(table: &mut HashMap<K, usize>, key: K) -> Result<usize, ReductionError> {
    table
        .try_reserve(1)
        .map_err(|_| ReductionError::Allocation)?;
    let id = table.len();
    Ok(*table.entry(key).or_insert(id))
}

fn indices(mut mask: u64) -> impl Iterator<Item = usize> {
    std::iter::from_fn(move || {
        if mask == 0 {
            return None;
        }
        let line = mask.trailing_zeros() as usize;
        mask &= mask - 1;
        Some(line)
    })
}

struct Sector {
    lines: Vec<(usize, usize)>, // (family index, line label)
    terms: Vec<(u64, usize)>,   // (support, exact coefficient label)
}

impl Sector {
    fn permutation_to(&self, target: &Self) -> Result<Option<SectorAlias>, ReductionError> {
        // Match equal labels in line order first: one comparison suffices
        // for distinct labels and for fully interchangeable lines.
        let mut order = self.lines.clone();
        let mut image = target.lines.clone();
        let by_label = |&(line, label): &(usize, usize)| (label, line);
        order.sort_unstable_by_key(by_label);
        image.sort_unstable_by_key(by_label);
        if self.projection(&order)? != target.projection(&image)? {
            if order.windows(2).all(|pair| pair[0].1 != pair[1].1) {
                return Ok(None);
            }
            order.sort_unstable_by_key(|&(line, label)| {
                (
                    self.lines.iter().filter(|&&(_, l)| l == label).count(),
                    line,
                )
            });
            image.clear();
            if !self.extend(target, &order, &mut image, 0)? {
                return Ok(None);
            }
        }
        let mut pairs: Vec<_> = order
            .into_iter()
            .zip(image)
            .map(|((i, _), (j, _))| (i, j))
            .collect();
        pairs.sort_unstable();
        Ok(Some(pairs.into_iter().unzip()))
    }

    fn extend(
        &self,
        target: &Self,
        order: &[(usize, usize)],
        image: &mut Vec<(usize, usize)>,
        used: u64,
    ) -> Result<bool, ReductionError> {
        check_cancelled()?;
        let Some(&(_, label)) = order.get(image.len()) else {
            return Ok(true);
        };
        let expected = self.projection(&order[..=image.len()])?;
        for &(line, color) in &target.lines {
            let bit = 1 << line;
            if color != label || used & bit != 0 {
                continue;
            }
            image.push((line, color));
            if target.projection(image)? == expected
                && self.extend(target, order, image, used | bit)?
            {
                return Ok(true);
            }
            image.pop();
        }
        Ok(false)
    }

    // Keep distinct terms even if forgetting unmapped lines would merge them.
    // A mismatch rules out every completion; the last projection is exact.
    fn projection(&self, lines: &[(usize, usize)]) -> Result<Vec<(u64, usize)>, ReductionError> {
        let mut projected = Vec::new();
        projected
            .try_reserve_exact(self.terms.len())
            .map_err(|_| ReductionError::Allocation)?;
        for &(support, label) in &self.terms {
            check_cancelled()?;
            let prefix = lines
                .iter()
                .fold(0, |bits, &(i, _)| (bits << 1) | ((support >> i) & 1));
            projected.push((prefix, label));
        }
        projected.sort_unstable();
        Ok(projected)
    }
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use symrs_algebra::{RationalFunction as RF, Symbol};
    use symrs_core::with_timeout;

    use super::*;
    use crate::graph::FeynmanGraph;
    use crate::ibp::family::{Propagator, fraction, integer};

    #[test]
    fn translated_kite_tadpole_preserves_the_dotted_line() {
        let mut builder = IntegralFamily::builder(2, vec![vec![RF::variable(Symbol::new("x"))]]);
        for (a, b, shift, mass) in [
            (1, 0, 0, 1),
            (0, 1, 0, 0),
            (1, 0, -1, 0),
            (0, 1, -1, 1),
            (1, -1, 0, 1),
        ] {
            builder = builder.base_propagator(Propagator::new(
                vec![integer(a), integer(b)],
                vec![integer(shift)],
                integer(mass),
            ));
        }
        let family = builder.build().unwrap();
        // 5 and 10 each lose one loop. 17 and 24 must both go directly to 9.
        let sectors = [21, 17, 5, 11, 24, 10, 9, 21];
        let aliases = family.discover_sector_aliases(&sectors).unwrap();
        assert_eq!(
            aliases,
            vec![
                (vec![0, 4], vec![0, 3]),
                (vec![3, 4], vec![0, 3]),
                (vec![0, 2, 4], vec![3, 1, 0]),
            ]
        );
        assert!(
            matches!(with_timeout(Duration::ZERO, || family.discover_sector_aliases(&sectors)),
            Err(ReductionError::Cancelled(e)) if e.is_timeout())
        );
        assert_eq!(
            family.clone().discover_sector_aliases(&[24, 17]).unwrap(),
            vec![(vec![3, 4], vec![0, 4])]
        );
    }

    #[test]
    fn crossed_box_recovers_all_four_scalar_aliases_without_isps() {
        let s = RF::variable(Symbol::new("s")).mul(&fraction(1, 2)).unwrap();
        let t = RF::variable(Symbol::new("t")).mul(&fraction(1, 2)).unwrap();
        let u = s.add(&t).unwrap().neg();
        let gram = vec![
            vec![RF::zero(), s.clone(), t.clone()],
            vec![s, RF::zero(), u.clone()],
            vec![t, u, RF::zero()],
        ];
        let mut builder = IntegralFamily::builder(2, gram).complete_basis_with(Vec::new());
        for line in FeynmanGraph::crossed_double_box()
            .route_momenta()
            .unwrap()
            .to_propagators()
            .unwrap()
        {
            builder = builder.base_propagator(line);
        }
        let family = builder.build().unwrap();
        let sectors = [
            19,
            42,
            73,
            54,
            59,
            62,
            91,
            93,
            107,
            119,
            127,
            100,
            110,
            109,
            85,
            19 | 128,
            19 | 256,
        ];
        let mask = |lines: Vec<usize>| lines.iter().fold(0_u64, |m, i| m | (1 << i));
        let aliases: Vec<_> = family
            .discover_sector_aliases(&sectors)
            .unwrap()
            .into_iter()
            .map(|(from, to)| (mask(from), mask(to)))
            .collect();
        assert_eq!(aliases, [(100, 19), (85, 54), (109, 91), (110, 59)]);
    }

    #[test]
    fn equality_requires_loop_jacobian_repeated_powers_and_symbolic_kinematics() {
        let x = RF::variable(Symbol::new("x"));
        let line =
            |scale, shift, mass| Propagator::new(vec![integer(scale)], vec![shift], integer(mass));
        let family = IntegralFamily::builder(1, vec![vec![x.clone()]])
            .base_propagator(line(1, integer(0), 0))
            .base_propagator(line(1, integer(1), 2))
            // Same square-free F as 0,1; different x_i² terms.
            .propagator(line(1, integer(0), 1))
            .propagator(line(1, integer(1), 1))
            // Momentum reversal and a permutation preserve U and F.
            .propagator(line(1, integer(-1), 2))
            .propagator(line(1, integer(0), 0))
            // Coincides at x=1 only.
            .propagator(line(1, integer(0), 0))
            .propagator(line(1, x, 2))
            .propagator(line(2, integer(0), 1))
            .build()
            .unwrap();
        assert_eq!(
            family
                .discover_sector_aliases(&[3, 12, 48, 192, 4, 256])
                .unwrap(),
            vec![(vec![4, 5], vec![1, 0])]
        );
    }

    #[test]
    fn identical_line_profiles_do_not_certify_an_isomorphism() {
        // U = Σ x_i in both sectors. The edges of F form either a six-cycle
        // or two disjoint triangles, with exactly two incidences per line.
        let mut gram = vec![vec![RF::zero(); 12]; 12];
        for cycle in [&[0, 1, 2, 3, 4, 5][..], &[6, 7, 8], &[9, 10, 11]] {
            for (&i, &j) in cycle.iter().zip(cycle.iter().cycle().skip(1)) {
                gram[i][j] = fraction(1, 2);
                gram[j][i] = fraction(1, 2);
            }
        }
        let mut builder = IntegralFamily::builder(1, gram).complete_basis_with(vec![]);
        let edge = |line: usize| {
            let mut shift = vec![RF::zero(); 12];
            shift[line] = RF::one();
            Propagator::massless(vec![RF::one()], shift)
        };
        for line in 0..12 {
            builder = builder.base_propagator(edge(line));
        }
        // The completion ISP occupies slot 12. Relabel a third copy so that
        // matching its vertices in ascending order would fail.
        for line in [0, 2, 1, 3, 4, 5] {
            builder = builder.propagator(edge(line));
        }
        let family = builder.build().unwrap();
        let aliases = family
            .discover_sector_aliases(&[63, 63 << 6, 63 << 13])
            .unwrap();
        assert_eq!(aliases.len(), 1);
        let (source, image) = &aliases[0];
        assert_eq!(source, &[13, 14, 15, 16, 17, 18]);
        let cycle = [0, 2, 1, 3, 4, 5].map(|i| image[i]);
        for (i, j) in cycle.iter().zip(cycle.iter().cycle().skip(1)) {
            assert!(matches!(i.abs_diff(*j), 1 | 5));
        }
    }

    #[test]
    fn symmetric_sectors_reach_the_highest_mask_bit() {
        let tadpole = Propagator::new(vec![RF::one()], Vec::new(), RF::one());
        let mut builder = IntegralFamily::builder(1, Vec::new()).base_propagator(tadpole.clone());
        for _ in 1..64 {
            builder = builder.propagator(tadpole.clone());
        }
        let family = builder.build().unwrap();
        for n in [8, 24, 63] {
            let low = (1_u64 << n) - 1;
            assert_eq!(
                family.discover_sector_aliases(&[low << 1, low]).unwrap(),
                vec![((1..=n).collect(), (0..n).collect())]
            );
        }
    }
}
