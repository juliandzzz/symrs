//! Enumerate sector supports before assigning concrete propagator powers.

use std::collections::{BTreeMap, BTreeSet, HashSet};

use super::family::SeedOrbit;
use super::{IntegralFamily, IntegralId, ReductionError};

/// Bounds for the seed integrals around a target.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SeedBounds {
    /// Maximum positive propagator power in a seed.
    pub positive: u32,
    /// Maximum number of numerator insertions below zero on any line.
    pub negative: u32,
}

impl SeedBounds {
    /// Creates seed bounds.
    pub const fn new(positive: u32, negative: u32) -> Self {
        Self { positive, negative }
    }

    /// Applies a caller-selected seed budget without changing the box dimensions.
    #[must_use]
    pub const fn with_max_seeds(self, max_seeds: usize) -> SeedOptions {
        SeedOptions {
            bounds: self,
            max_seeds,
        }
    }
}

impl Default for SeedBounds {
    fn default() -> Self {
        Self {
            positive: 2,
            negative: 1,
        }
    }
}

/// Laporta seed box and its maximum number of surviving seeds.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SeedOptions {
    /// Power bounds for the seed box.
    pub bounds: SeedBounds,
    /// Maximum number of seeds after zero-sector and applicable symmetry pruning.
    pub max_seeds: usize,
}

impl Default for SeedOptions {
    fn default() -> Self {
        SeedBounds::default().into()
    }
}

impl From<SeedBounds> for SeedOptions {
    fn from(bounds: SeedBounds) -> Self {
        bounds.with_max_seeds(usize::MAX)
    }
}

/// Kira-style aggregate bounds for one physical sector and its subsectors.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SectorSeed {
    /// Bit `i` specifies a positive power on propagator `i` (zero-based).
    pub sector: u64,
    /// Maximum sum of positive powers, including one per active line.
    pub r: u32,
    /// Maximum sum of absolute numerator powers over all inactive lines.
    pub s: u32,
    /// Optional bound on `r - t`, where `t` counts active lines.
    pub dots: Option<u32>,
}

/// Aggregate rather than per-line seeding (Kira 3, arXiv:2505.20197).
///
/// The maxima of all applicable rules are inherited separately. Only a rule
/// for the exact sector supplies an explicit `s` for the truncation formula.
/// This is a finite window, not a proof of master-basis completeness.
#[derive(Clone, Copy, Debug)]
pub struct SectorSeedPlan<'a> {
    rules: &'a [SectorSeed],
    truncate_sp: Option<i32>,
    max_seeds: usize,
}

impl<'a> SectorSeedPlan<'a> {
    /// Visit the union of the specified sectors and their nonempty subsectors.
    #[must_use]
    pub const fn new(rules: &'a [SectorSeed]) -> Self {
        Self {
            rules,
            truncate_sp: None,
            max_seeds: usize::MAX,
        }
    }

    /// Further restrict `s` to `max(1, t - l + 1, explicit_s)`; `l` may be negative.
    #[must_use]
    pub const fn with_truncate_sp(mut self, l: i32) -> Self {
        self.truncate_sp = Some(l);
        self
    }

    /// Count all surviving seeds, including those in mapped sectors.
    #[must_use]
    pub const fn with_max_seeds(mut self, max_seeds: usize) -> Self {
        self.max_seeds = max_seeds;
        self
    }

    pub(super) fn enumerate(
        self,
        family: &IntegralFamily,
    ) -> Result<Vec<IntegralId>, ReductionError> {
        symrs_core::check_cancelled()?;
        let slots: Vec<_> = (0..family.line_count()).collect();
        let physical = slots
            .iter()
            .filter(|&&i| !family.is_scalar_product_line(i))
            .fold(0u64, |mask, &i| mask | (1 << i));
        for rule in self.rules {
            if rule.sector == 0 || rule.sector & !physical != 0 || rule.r < rule.sector.count_ones()
            {
                return Err(ReductionError::InvalidSeedSector(rule.sector));
            }
            // One corner per live, nonempty support, even with s=d=0.
            let lower = family
                .live_support_lower_bound(rule.sector)
                .saturating_sub(1);
            if lower > self.max_seeds as u128 {
                return Err(ReductionError::SeedLimit(
                    usize::try_from(lower).unwrap_or(usize::MAX),
                ));
            }
            if lower > (isize::MAX as usize / size_of::<IntegralId>()) as u128 {
                return Err(ReductionError::Allocation);
            }
        }
        let mut seeds = Seeds {
            family,
            max_seeds: self.max_seeds,
            symmetric: false,
            values: Vec::new(),
            seen: None,
        };
        self.visit(0, physical, &slots, &mut seeds)?;
        Ok(seeds.values)
    }

    // Extend strictly increasing line sets. Taking the union only after
    // matching the prefix avoids both duplicate sectors and mixed supports.
    fn visit(
        self,
        mask: u64,
        remaining: u64,
        slots: &[usize],
        seeds: &mut Seeds<'_>,
    ) -> Result<(), ReductionError> {
        symrs_core::check_cancelled()?;
        let mut available = 0;
        let (mut r, mut s, mut dots, mut explicit) = (0, 0, 0, 0);
        for rule in self.rules.iter().filter(|rule| rule.sector & mask == mask) {
            available |= rule.sector;
            r = r.max(rule.r);
            s = s.max(rule.s);
            dots = dots.max(rule.dots.unwrap_or(u32::MAX));
            if rule.sector == mask {
                explicit = explicit.max(rule.s);
            }
        }
        available &= remaining;
        if seeds.family.is_scaleless_support(mask | available) {
            return Ok(());
        }
        if mask != 0 && !seeds.family.is_zero_sector_mask(mask) {
            let t = mask.count_ones();
            if let Some(l) = self.truncate_sp {
                let cap = (i64::from(t) - i64::from(l) + 1).max(1);
                s = s.min(explicit.max(cap as u32));
            }
            seeds.sector_simplex(mask, slots, dots.min(r - t), s)?;
        }
        while available != 0 {
            let bit = 1u64 << available.trailing_zeros();
            available ^= bit;
            self.visit(mask | bit, available, slots, seeds)?;
        }
        Ok(())
    }
}

pub(super) enum SeedSelection {
    Ordinary,
    /// The generator protects particular lines, not their whole symmetry orbit.
    Syzygy,
    /// Projected master-rank computation on a single cut.
    Cut(u64),
    /// Derivatives can raise different lines, but never all those lines at once.
    Derivative,
}

pub(super) fn seed_integrals(
    family: &IntegralFamily,
    targets: &[IntegralId],
    options: SeedOptions,
    selection: SeedSelection,
) -> Result<Vec<IntegralId>, ReductionError> {
    symrs_core::check_cancelled()?;
    let positive =
        i32::try_from(options.bounds.positive).map_err(|_| ReductionError::IndexOverflow)?;
    let negative =
        i32::try_from(options.bounds.negative).map_err(|_| ReductionError::IndexOverflow)?;
    let mut bounds: Vec<_> = (0..family.line_count())
        .map(|line| {
            (
                -negative,
                if family.is_scalar_product_line(line) {
                    0
                } else {
                    positive
                },
            )
        })
        .collect();
    let pad = |ranges: &mut [(i32, i32)], target: &IntegralId| {
        symrs_core::check_cancelled()?;
        if target.len() != family.line_count() {
            return Err(ReductionError::MissingTarget(target.clone()));
        }
        for (line, ((low, high), &power)) in ranges.iter_mut().zip(target.powers()).enumerate() {
            *low = (*low).min(power);
            if !family.is_scalar_product_line(line) {
                *high = (*high).max(power);
            }
        }
        Ok(())
    };
    let mut windows = BTreeSet::new();
    if matches!(selection, SeedSelection::Derivative) {
        for target in targets {
            let mut local = bounds.clone();
            pad(&mut local, target)?;
            // IBP shifts never create a new denominator. Inactive lines are
            // numerator slots, even when the caller pads the positive window.
            for (line, ((low, high), &power)) in local.iter_mut().zip(target.powers()).enumerate() {
                // Only inversion lines can enter an IBP as new numerators.
                if line >= family.base_line_count() {
                    *low = power.min(0);
                }
                if power <= 0 {
                    *high = 0;
                }
            }
            windows.insert(local);
        }
    } else {
        for target in targets {
            pad(&mut bounds, target)?;
        }
        windows.insert(bounds);
    }
    let mut seeds = Seeds {
        family,
        max_seeds: options.max_seeds,
        symmetric: false,
        values: Vec::new(),
        seen: matches!(selection, SeedSelection::Derivative).then(HashSet::new),
    };
    for ranges in windows {
        symrs_core::check_cancelled()?;
        // Leave room for ±1 IBP shifts before enumerating a huge invalid box.
        if ranges
            .iter()
            .any(|&(low, high)| low == i32::MIN || high == i32::MAX)
        {
            return Err(ReductionError::IndexOverflow);
        }
        let orbit = match selection {
            SeedSelection::Syzygy => None,
            _ => family.seed_orbit(&ranges),
        };
        if orbit.is_some() {
            seeds.symmetric = true;
            seeds.seen.get_or_insert_default();
        }
        let support = ranges
            .iter()
            .enumerate()
            .fold(0u64, |mask, (i, &(_, high))| {
                mask | (u64::from(high > 0) << i)
            });
        if orbit.is_none() && !matches!(selection, SeedSelection::Cut(_)) {
            let lower = family.live_support_lower_bound(support);
            if lower > options.max_seeds as u128 {
                return Err(ReductionError::SeedLimit(
                    usize::try_from(lower).unwrap_or(usize::MAX),
                ));
            }
            if lower > (isize::MAX as usize / size_of::<IntegralId>()) as u128 {
                return Err(ReductionError::Allocation);
            }
        }
        let window = Window {
            ranges,
            orbit,
            support,
        };
        if let SeedSelection::Cut(mask) = selection {
            window.visit_sector(mask, &mut seeds, false)?;
        } else {
            window.visit_supports(0, 0, &mut seeds)?;
        }
    }
    if matches!(selection, SeedSelection::Derivative) {
        seeds.complete_moments(targets)?;
    }
    Ok(match seeds.seen {
        Some(unique) => {
            let mut ids = Vec::new();
            ids.try_reserve_exact(unique.len())
                .map_err(|_| ReductionError::Allocation)?;
            ids.extend(unique);
            ids.sort_unstable();
            ids
        }
        None => seeds.values,
    })
}

// Number of weak compositions with sum at most depth: C(depth + slots, slots).
fn simplex_count(slots: usize, depth: u32) -> Result<usize, ReductionError> {
    (1..=slots).try_fold(1usize, |n, i| {
        let count = n as u128 * (u128::from(depth) + i as u128) / i as u128;
        usize::try_from(count).map_err(|_| ReductionError::Allocation)
    })
}

struct Seeds<'a> {
    family: &'a IntegralFamily,
    max_seeds: usize,
    symmetric: bool,
    values: Vec<IntegralId>,
    seen: Option<HashSet<IntegralId>>,
}

impl Seeds<'_> {
    fn complete_moments(&mut self, targets: &[IntegralId]) -> Result<(), ReductionError> {
        // A pinch turns each removed propagator into another possible numerator.
        // Complete the dot and numerator simplices separately, never their product.
        let mut depths = BTreeMap::<u64, (u32, u32)>::new();
        for target in targets {
            symrs_core::check_cancelled()?;
            let sector = self.family.canonical(target).sector();
            let entry = depths.entry(sector).or_default();
            let mut dots = 0u32;
            let mut moments = 0u32;
            for &power in target.powers() {
                let (depth, increment) = if power > 0 {
                    (&mut dots, power.unsigned_abs() - 1)
                } else {
                    (&mut moments, power.unsigned_abs())
                };
                *depth = depth
                    .checked_add(increment)
                    .ok_or(ReductionError::IndexOverflow)?;
            }
            entry.0 = entry.0.max(dots);
            entry.1 = entry.1.max(moments);
        }
        let sectors = self
            .seen
            .as_ref()
            .expect("derivative seed set")
            .iter()
            .map(IntegralId::sector)
            .collect::<BTreeSet<_>>();
        for sector in sectors {
            symrs_core::check_cancelled()?;
            let (dots, moments) = depths
                .iter()
                .filter(|(mask, _)| sector & **mask == sector)
                .fold((0, 0), |(d, m), (_, &(dots, moments))| {
                    (d.max(dots), m.max(moments))
                });
            let (active, absent): (Vec<_>, Vec<_>) =
                (0..self.family.line_count()).partition(|i| sector & (1 << i) != 0);
            let absent = &absent[..absent.partition_point(|&i| i < self.family.base_line_count())];
            let mut powers = vec![0; self.family.line_count()];
            for &i in &active {
                powers[i] = 1;
            }
            if dots != 0 {
                self.visit_simplex(&mut powers, &active, dots, 0)?;
            }
            if moments != 0 {
                self.visit_simplex(&mut powers, absent, 0, moments)?;
            }
        }
        Ok(())
    }

    fn sector_simplex(
        &mut self,
        mask: u64,
        slots: &[usize],
        dots: u32,
        moments: u32,
    ) -> Result<(), ReductionError> {
        let active = mask.count_ones() as usize;
        let absent = slots.len() - active;
        // Leave room for ±1 in an IBP identity. No numerator can be
        // generated from a fully occupied family, regardless of s_max.
        if dots > i32::MAX as u32 - 2 || (absent != 0 && moments > i32::MAX as u32) {
            return Err(ReductionError::IndexOverflow);
        }
        let count = simplex_count(active, dots)?
            .checked_mul(simplex_count(absent, moments)?)
            .and_then(|n| n.checked_add(self.values.len()))
            .ok_or(ReductionError::Allocation)?;
        if count > self.max_seeds {
            return Err(ReductionError::SeedLimit(count));
        }
        self.values
            .try_reserve(count - self.values.len())
            .map_err(|_| ReductionError::Allocation)?;
        let mut powers: Vec<_> = slots
            .iter()
            .map(|&i| i32::from(mask & (1 << i) != 0))
            .collect();
        self.visit_simplex(&mut powers, slots, dots, moments)
    }

    fn visit_simplex(
        &mut self,
        powers: &mut [i32],
        slots: &[usize],
        dots: u32,
        moments: u32,
    ) -> Result<(), ReductionError> {
        let Some((&line, remaining)) = slots.split_first() else {
            return self.push(powers);
        };
        let active = powers[line] > 0;
        let depth = if active { dots } else { moments };
        for n in 0..=depth {
            symrs_core::check_cancelled()?;
            let (power, d, s) = if active {
                (1 + i64::from(n), dots - n, moments)
            } else {
                (-i64::from(n), dots, moments - n)
            };
            powers[line] = i32::try_from(power).map_err(|_| ReductionError::IndexOverflow)?;
            self.visit_simplex(powers, remaining, d, s)?;
        }
        powers[line] = i32::from(active);
        Ok(())
    }

    fn push(&mut self, powers: &[i32]) -> Result<(), ReductionError> {
        symrs_core::check_cancelled()?;
        let mut id = IntegralId::new(powers.to_vec());
        if self.symmetric {
            id = self.family.canonical(&id);
        }
        let count = if let Some(unique) = &mut self.seen {
            unique
                .try_reserve(1)
                .map_err(|_| ReductionError::Allocation)?;
            unique.insert(id);
            unique.len()
        } else {
            self.values
                .try_reserve(1)
                .map_err(|_| ReductionError::Allocation)?;
            self.values.push(id);
            self.values.len()
        };
        if count > self.max_seeds {
            return Err(ReductionError::SeedLimit(count));
        }
        Ok(())
    }
}

struct Window<'a> {
    orbit: Option<SeedOrbit<'a>>,
    ranges: Vec<(i32, i32)>,
    support: u64,
}

impl Window<'_> {
    fn predecessor(&self, line: usize) -> Option<usize> {
        self.orbit.as_ref()?.predecessor(line)
    }

    fn visit_supports(
        &self,
        line: usize,
        mask: u64,
        seeds: &mut Seeds<'_>,
    ) -> Result<(), ReductionError> {
        if line == self.ranges.len() {
            return self.visit_sector(mask, seeds, true);
        }
        let remaining = self.support & (u64::MAX << line);
        if mask != 0 && seeds.family.is_scaleless_support(mask | remaining) {
            return Ok(());
        }
        self.visit_supports(line + 1, mask, seeds)?;
        // Within freely permutable slots the minimum sector has its ones first.
        if self.ranges[line].1 > 0 && self.predecessor(line).is_none_or(|p| mask & (1 << p) != 0) {
            self.visit_supports(line + 1, mask | (1 << line), seeds)?;
        }
        Ok(())
    }

    fn visit_sector(
        &self,
        mask: u64,
        seeds: &mut Seeds<'_>,
        prune_images: bool,
    ) -> Result<(), ReductionError> {
        symrs_core::check_cancelled()?;
        if seeds.family.is_zero_sector_mask(mask) {
            return Ok(());
        }
        let stabilizer = match &self.orbit {
            Some(orbit) => match orbit.stabilizer(mask, prune_images) {
                Some(stabilizer) => stabilizer,
                None => return Ok(()),
            },
            None => Vec::new(),
        };
        let mut count = 1_usize;
        for line in 0..self.ranges.len() {
            let (low, high) = self.range(line, mask);
            let width = (i64::from(high) - i64::from(low) + 1) as usize;
            // Varying just one power already gives `width` distinct power sums.
            if width > seeds.max_seeds {
                return Err(ReductionError::SeedLimit(width));
            }
            if seeds.seen.is_none() {
                count = count
                    .checked_mul(width)
                    .ok_or(ReductionError::SeedLimit(usize::MAX))?;
            }
        }
        if seeds.seen.is_none() && count > seeds.max_seeds - seeds.values.len() {
            return Err(ReductionError::SeedLimit(
                count.saturating_add(seeds.values.len()),
            ));
        }
        self.visit_powers(
            mask,
            &mut Vec::with_capacity(self.ranges.len()),
            &stabilizer,
            seeds,
        )
    }

    fn range(&self, line: usize, mask: u64) -> (i32, i32) {
        let (low, high) = self.ranges[line];
        if mask & (1 << line) == 0 {
            (low, 0)
        } else {
            (1, high)
        }
    }

    fn visit_powers(
        &self,
        mask: u64,
        powers: &mut Vec<i32>,
        stabilizer: &[&[usize]],
        seeds: &mut Seeds<'_>,
    ) -> Result<(), ReductionError> {
        let line = powers.len();
        if line == self.ranges.len() {
            return seeds.push(powers);
        }
        let (mut low, high) = self.range(line, mask);
        if let Some(p) = self.predecessor(line)
            && powers[p].is_positive() == low.is_positive()
        {
            low = low.max(powers[p]);
        }
        for power in low..=high {
            symrs_core::check_cancelled()?;
            powers.push(power);
            // Reject a prefix only if its image is already strictly smaller.
            if stabilizer.iter().all(|permutation| {
                let image = permutation.iter().map_while(|&i| powers.get(i));
                image
                    .zip(powers.iter())
                    .find(|(a, b)| a != b)
                    .is_none_or(|(a, b)| a > b)
            }) {
                self.visit_powers(mask, powers, stabilizer, seeds)?;
            }
            powers.pop();
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::FeynmanGraph;
    use crate::ibp::IbpSystem;
    use crate::ibp::family::{fraction, integer};
    use symrs_algebra::{RationalFunction, Symbol};

    #[test]
    fn sector_rules_match_a_cartesian_oracle_and_keep_mapped_equations() {
        let family = IntegralFamily::equal_mass_bubble(integer(2), integer(5)).unwrap();
        let rules = [SectorSeed {
            sector: 3,
            r: 3,
            s: 3,
            dots: Some(1),
        }];
        let plan = SectorSeedPlan::new(&rules).with_truncate_sp(i32::MAX);
        let mut seeds = plan.enumerate(&family).unwrap();
        seeds.sort_unstable();
        let mut oracle = Vec::new();
        for a in -3..=3 {
            for b in -3..=3 {
                let id = IntegralId::new(vec![a, b]);
                let t = id.positive_line_count();
                if t != 0
                    && id.positive_power_sum() <= 3
                    && id.positive_power_sum() - t <= 1
                    && id.negative_power_sum() <= 1
                {
                    oracle.push(id);
                }
            }
        }
        oracle.sort_unstable();
        assert_eq!(seeds, oracle);
        assert_eq!(seeds.len(), 11);
        assert!(matches!(
            plan.with_max_seeds(10).enumerate(&family),
            Err(ReductionError::SeedLimit(11))
        ));
        let targets = [IntegralId::new(vec![2, 1]), IntegralId::new(vec![0, 2])];
        let system =
            IbpSystem::generate_sectors(&family, &targets, plan.with_max_seeds(11)).unwrap();
        let generator = crate::ibp::IbpGenerator::new(system.family()).unwrap();
        let mut expected = oracle
            .iter()
            .flat_map(|seed| generator.identities(seed).unwrap())
            .filter(|row| !row.is_empty())
            .collect::<Vec<_>>();
        for row in system.relations() {
            let index = expected.iter().position(|other| other == row).unwrap();
            expected.swap_remove(index);
        }
        assert!(expected.is_empty());
        let baseline = IbpSystem::generate(&family, &targets, SeedBounds::new(2, 1)).unwrap();
        let point = BTreeMap::from([(family.dimension(), integer(7))]);
        let exact = baseline
            .reduce_direct_specialized(&targets, &point)
            .unwrap();
        assert_eq!(
            system
                .reduce_direct_specialized(&targets, &point)
                .unwrap()
                .solutions,
            exact.solutions
        );
        assert_eq!(
            system
                .reduce_modular(&targets, &point, 2)
                .unwrap()
                .solutions,
            exact.solutions
        );
    }

    #[test]
    fn explicit_sector_survives_truncation_but_its_numerator_floor_does_not_propagate() {
        let family = IntegralFamily::massive_kite(integer(2), integer(5)).unwrap();
        let rules = [
            SectorSeed {
                sector: 31,
                r: 5,
                s: 4,
                dots: Some(0),
            },
            SectorSeed {
                sector: 11,
                r: 4,
                s: 3,
                dots: Some(1),
            },
        ];
        let plan = SectorSeedPlan::new(&rules);
        let full = plan.enumerate(&family).unwrap();
        let limited = plan.with_truncate_sp(3).enumerate(&family).unwrap();
        assert!(limited.len() < full.len());
        assert_eq!(
            plan.with_truncate_sp(i32::MIN).enumerate(&family).unwrap(),
            full
        );
        assert!(limited.iter().any(|id| id.sector() == 11
            && id.negative_power_sum() == 3
            && id.positive_power_sum() == 4));
        assert!(limited.iter().any(|id| id.sector() != 11
            && id.sector() & 11 == id.sector()
            && id.positive_power_sum() > id.positive_line_count()));
        let expected = full
            .into_iter()
            .filter(|id| {
                let t = id.positive_line_count();
                let cap = if id.sector() == 11 {
                    3
                } else {
                    t.saturating_sub(2).max(1)
                };
                id.negative_power_sum() <= cap
            })
            .collect::<Vec<_>>();
        assert_eq!(limited, expected);
    }

    #[test]
    fn sector_limits_reject_invalid_support_and_overflow_without_padding() {
        let family = IntegralFamily::massless_sunrise(integer(2)).unwrap();
        let mut rule = SectorSeed {
            sector: 7,
            r: 3,
            s: 4,
            dots: None,
        };
        for mask in [0, 8, 15, 32, 1 << 63] {
            let bad = SectorSeed {
                sector: mask,
                ..rule
            };
            assert!(matches!(
                SectorSeedPlan::new(&[bad]).enumerate(&family),
                Err(ReductionError::InvalidSeedSector(_))
            ));
        }
        assert_eq!(
            SectorSeedPlan::new(&[rule, rule])
                .with_truncate_sp(99)
                .enumerate(&family)
                .unwrap()
                .len(),
            15
        );
        rule.r = u32::MAX;
        assert!(matches!(
            SectorSeedPlan::new(&[rule]).enumerate(&family),
            Err(ReductionError::IndexOverflow)
        ));
    }

    #[test]
    fn kira_double_box_tuning_applies_dots_but_not_explicit_s_to_descendants() {
        // Kira 3 topo7 masks and tuning. Keep all supports live to check
        // the complete nine-slot combinatorics independently of zero cuts.
        let line = crate::ibp::Propagator::new(vec![integer(1)], vec![], integer(1));
        let mut builder = IntegralFamily::builder(1, vec![]).base_propagator(line.clone());
        for _ in 1..9 {
            builder = builder.propagator(line.clone());
        }
        let family = builder.build().unwrap();
        let rules = [
            SectorSeed {
                sector: 127,
                r: 7,
                s: 5,
                dots: Some(0),
            },
            SectorSeed {
                sector: 78,
                r: 5,
                s: 3,
                dots: Some(1),
            },
        ];
        let seeds = SectorSeedPlan::new(&rules)
            .with_truncate_sp(3)
            .enumerate(&family)
            .unwrap();
        let mut counts = BTreeMap::<u64, usize>::new();
        for id in seeds {
            *counts.entry(id.sector()).or_default() += 1;
        }
        assert_eq!(counts.len(), 127);
        assert_eq!(counts[&127], 21); // C(2+5,5)
        assert_eq!(counts[&78], 5 * 56); // (1+4) C(5+3,3)
        assert_eq!(counts[&14], 4 * 7); // (1+3) C(6+1,1)
        assert_eq!(counts[&15], 21); // C(5+2,2), no extra dot
        let inherited_r = [SectorSeed {
            sector: 3,
            r: 3,
            s: 0,
            dots: None,
        }];
        let seeds = SectorSeedPlan::new(&inherited_r)
            .enumerate(&family)
            .unwrap();
        assert!(seeds.iter().any(|id| id.power(0) == 3 && id.sector() == 1));
    }

    fn crossed_cut(s: RationalFunction, t: RationalFunction) -> IntegralFamily {
        let h = s.mul(&fraction(1, 2)).unwrap();
        let k = t.mul(&fraction(1, 2)).unwrap();
        let other = h.add(&k).unwrap().neg();
        let gram = vec![
            vec![integer(0), h.clone(), k.clone()],
            vec![h, integer(0), other.clone()],
            vec![k, other, integer(0)],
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
        for sector in 0..127 {
            builder = builder.zero_sector(sector);
        }
        builder.build().unwrap()
    }

    fn moment(i: i32, j: i32) -> IntegralId {
        IntegralId::new(vec![1, 1, 1, 1, 1, 1, 1, i, j])
    }

    #[test]
    fn exchangeable_slots_do_not_visit_two_to_the_sixty_four_supports() {
        let line = crate::ibp::Propagator::new(vec![integer(1)], vec![], integer(1));
        let mut builder = IntegralFamily::builder(1, vec![]).base_propagator(line.clone());
        for i in 1..64 {
            let mut permutation: Vec<_> = (0..64).collect();
            permutation.swap(i - 1, i);
            builder = builder.propagator(line.clone()).symmetry(permutation);
        }
        let family = builder.build().unwrap();
        let options = SeedBounds::new(1, 0).with_max_seeds(65);
        let seeds = seed_integrals(&family, &[], options, SeedSelection::Ordinary).unwrap();
        assert_eq!(seeds.len(), 65);
        assert!(
            seeds
                .iter()
                .enumerate()
                .all(|(i, seed)| seed.positive_line_count() as usize == i)
        );
        assert!(matches!(
            seed_integrals(&family, &[], options, SeedSelection::Syzygy),
            Err(ReductionError::SeedLimit(_))
        ));
    }

    #[test]
    fn crossed_cut_budget_counts_surviving_seeds() {
        let family = crossed_cut(integer(2), integer(3))
            .try_with_discovered_symmetries()
            .unwrap();
        for r in [1_u32, 2, 4] {
            let expected = 4 * (r as usize).pow(7);
            let bounds = SeedBounds::new(r, 1);
            let start = std::time::Instant::now();
            let seeds = seed_integrals(
                &family,
                &[moment(0, 0)],
                bounds.with_max_seeds(expected),
                SeedSelection::Ordinary,
            )
            .unwrap();
            eprintln!(
                "crossed cut ({r},1): {} seeds in {:?}",
                seeds.len(),
                start.elapsed()
            );
            assert_eq!(seeds.len(), expected);
            assert!(seeds.iter().all(|seed| seed.sector() == 127));
            assert!(matches!(
                seed_integrals(
                    &family,
                    &[moment(0, 0)],
                    bounds.with_max_seeds(expected - 1),
                    SeedSelection::Ordinary
                ),
                Err(ReductionError::SeedLimit(_))
            ));
        }
    }

    #[test]
    fn cut_rank_checks_the_same_targets_across_seed_windows() {
        let family = crossed_cut(integer(2), integer(3));
        let targets = [moment(0, 0), moment(-1, 0), moment(0, -1), moment(-1, -1)];
        let ranks = [0, 2].map(|s| {
            IbpSystem::top_sector_rank(&family, &targets, SeedBounds::new(0, s).with_max_seeds(9))
                .unwrap()
        });
        assert_eq!(ranks, [4, 2]);
        let mut wrong_cut = targets;
        wrong_cut[0] = IntegralId::new(vec![1, 1, 1, 1, 1, 1, 0, 0, 0]);
        assert!(matches!(
            IbpSystem::top_sector_rank(&family, &wrong_cut, SeedOptions::default()),
            Err(ReductionError::InvalidCut)
        ));
    }

    #[test]
    fn derivative_windows_do_not_combine_unrelated_dots() {
        let family = crossed_cut(integer(2), integer(3));
        let targets = (0..7)
            .map(|line| {
                let mut powers = moment(0, 0).powers().to_vec();
                powers[line] += 1;
                IntegralId::new(powers)
            })
            .collect::<Vec<_>>();
        let options = SeedBounds::new(0, 0).with_max_seeds(8);
        let seeds = seed_integrals(&family, &targets, options, SeedSelection::Derivative).unwrap();
        assert_eq!(seeds.len(), 8);
        assert!(targets.iter().all(|target| seeds.contains(target)));
        assert!(matches!(
            seed_integrals(&family, &targets, options, SeedSelection::Ordinary),
            Err(ReductionError::SeedLimit(_))
        ));
    }

    #[test]
    fn derivative_padding_stays_inside_each_target_sector() {
        let line = crate::ibp::Propagator::new(vec![integer(1)], vec![], integer(1));
        let mut builder = IntegralFamily::builder(1, vec![]).base_propagator(line.clone());
        for _ in 1..64 {
            builder = builder.propagator(line.clone());
        }
        let family = builder.build().unwrap();
        let targets = [0, 63].map(|i| {
            let mut powers = vec![0; 64];
            powers[i] = 1;
            IntegralId::new(powers)
        });
        let options = SeedBounds::new(2, 1).with_max_seeds(8);
        let seeds = seed_integrals(&family, &targets, options, SeedSelection::Derivative).unwrap();
        assert_eq!(seeds.len(), 8);
        assert!(
            seeds.iter().all(|id| id.sector() == 0
                || targets.iter().any(|target| target.sector() == id.sector()))
        );
    }

    #[test]
    fn symmetry_pruning_preserves_asymmetrically_padded_orbits() {
        let family = IntegralFamily::equal_mass_bubble(integer(1), integer(2)).unwrap();
        for powers in [[1, 1], [1, 3], [-2, 1]] {
            let target = IntegralId::new(powers.to_vec());
            let full = seed_integrals(
                &family,
                std::slice::from_ref(&target),
                SeedOptions::default(),
                SeedSelection::Syzygy,
            )
            .unwrap();
            let expected: BTreeSet<_> = full.iter().map(|seed| family.canonical(seed)).collect();
            let options = SeedBounds::default().with_max_seeds(expected.len());
            let actual =
                seed_integrals(&family, &[target], options, SeedSelection::Ordinary).unwrap();
            assert_eq!(actual.len(), expected.len());
            assert_eq!(actual.into_iter().collect::<BTreeSet<_>>(), expected);
        }
    }

    #[test]
    fn crossed_cut_exact_flow_closes_on_two_moments() {
        let x = Symbol::new("x");
        let family = crossed_cut(integer(1), RationalFunction::variable(x.clone()));
        let basis = [moment(0, 0), moment(-1, 0)];
        let start = std::time::Instant::now();
        let flow = crate::flow::DifferentialEquationSystem::from_family(
            &family,
            &basis,
            x,
            Symbol::new("eps"),
            SeedBounds::new(0, 0),
        )
        .unwrap();
        eprintln!("crossed cut exact flow in {:?}", start.elapsed());
        assert_eq!(flow.dimension(), 2);
        // At x=2, eps=1/3 this follows from W' + W M = eps (A/x+B/(1+x)) W
        // for the logarithmic cut basis W = [[-(1+x)/4,(1+x)/2],[0,x/2]].
        let point = std::collections::HashMap::from([
            (Symbol::new("x"), integer(2)),
            (Symbol::new("eps"), fraction(1, 3)),
        ]);
        let matrix = flow
            .matrix()
            .iter()
            .flatten()
            .map(|value| value.substitute(&point).unwrap())
            .collect::<Vec<_>>();
        assert_eq!(
            matrix,
            [
                fraction(-2, 9),
                fraction(-7, 9),
                fraction(1, 12),
                fraction(-8, 9)
            ]
        );
    }
}
