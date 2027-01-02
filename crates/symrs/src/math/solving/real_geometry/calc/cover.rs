//! Exact one-dimensional sections, sectors, and minimal interval covers shared with NLSAT.

use super::super::limits::{GeometryError, GeometryResource, exceeded};
use crate::math::solving::real_algebraic::{RealAlgebraic, RealAlgebraicLimits};
use num_rational::BigRational;
use num_traits::{One, Signed, Zero};

/// An open sector or a root section in one specialized fiber.
#[derive(Clone)]
pub enum Cell {
    #[non_exhaustive]
    Section(RealAlgebraic),
    #[non_exhaustive]
    Sector {
        lower: Option<RealAlgebraic>,
        upper: Option<RealAlgebraic>,
    },
}

impl Cell {
    pub(super) fn contains(
        &self,
        point: &RealAlgebraic,
        limits: RealAlgebraicLimits,
    ) -> Result<bool, GeometryError> {
        match self {
            Self::Section(value) => Ok(compare(value, point, limits)?.is_eq()),
            Self::Sector { lower, upper } => {
                if let Some(lo) = lower
                    && !compare(lo, point, limits)?.is_lt()
                {
                    return Ok(false);
                }
                if let Some(hi) = upper
                    && !compare(hi, point, limits)?.is_gt()
                {
                    return Ok(false);
                }
                Ok(true)
            }
        }
    }

    /// Maximal sign-invariant interval around a point given sorted root lists.
    pub fn around<'a>(
        sample: &RealAlgebraic,
        root_lists: impl IntoIterator<Item = &'a [RealAlgebraic]>,
        limits: RealAlgebraicLimits,
    ) -> Result<Self, GeometryError> {
        let mut lower = None;
        let mut upper = None;
        for roots in root_lists {
            symrs_core::check_cancelled()?;
            let index = match locate(roots, sample, limits)? {
                Ok(_) => return Ok(Self::Section(sample.clone())),
                Err(index) => index,
            };
            if index > 0 {
                let root = &roots[index - 1];
                if fresher(lower, root, true, limits)? {
                    lower = Some(root);
                }
            }
            if let Some(root) = roots.get(index)
                && fresher(upper, root, false, limits)?
            {
                upper = Some(root);
            }
        }
        Ok(Self::Sector {
            lower: lower.cloned(),
            upper: upper.cloned(),
        })
    }
}

/// Sorted endpoints partition the fiber. Even strata are open sectors and
/// odd strata are root sections. Each stratum remembers a covering interval
/// reaching farthest right, including any inherited coverage after a split.
pub struct Cover<T> {
    cuts: Vec<RealAlgebraic>,
    owners: Vec<Option<usize>>,
    cells: Vec<(usize, T)>,
    first_available: usize,
}

impl<T> Default for Cover<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T> Cover<T> {
    /// An empty covering of the real line.
    pub fn new() -> Self {
        Self {
            cuts: Vec::new(),
            owners: vec![None],
            cells: Vec::new(),
            first_available: 0,
        }
    }

    /// Prefer rational points; `None` certifies that every stratum is covered.
    pub fn sample(
        &self,
        limits: RealAlgebraicLimits,
    ) -> Result<Option<RealAlgebraic>, GeometryError> {
        let mut section = None;
        for index in self.first_available..self.owners.len() {
            symrs_core::check_cancelled()?;
            if self.owners[index].is_some() {
                continue;
            }
            let cut = index / 2;
            if index.is_multiple_of(2) {
                let lower = cut.checked_sub(1).map(|left| &self.cuts[left]);
                return sample_between(lower, self.cuts.get(cut), limits).map(Some);
            }
            let root = &self.cuts[cut];
            if root.exact_rational().is_some() || root.is_zero() {
                return Ok(Some(root.clone()));
            }
            section.get_or_insert(root);
        }
        Ok(section.cloned())
    }

    /// Record the reason covering one interval. Discard this search on error.
    pub fn ban(
        &mut self,
        cell: Cell,
        reason: T,
        limits: RealAlgebraicLimits,
    ) -> Result<(), GeometryError> {
        let (start, end) = match cell {
            Cell::Section(point) => {
                let section = 2 * self.insert(point, limits)? + 1;
                (section, section + 1)
            }
            Cell::Sector { lower, upper } => {
                let start = match lower {
                    Some(lower) => 2 * self.insert(lower, limits)? + 2,
                    None => 0,
                };
                let end = match upper {
                    Some(upper) => 2 * self.insert(upper, limits)? + 1,
                    None => self.owners.len(),
                };
                (start, end)
            }
        };
        for owner in &mut self.owners[start..end] {
            symrs_core::check_cancelled()?;
            if owner.is_none_or(|id| self.cells[id].0 < end) {
                *owner = Some(self.cells.len());
            }
        }
        self.cells.push((end, reason));
        while self
            .owners
            .get(self.first_available)
            .is_some_and(Option::is_some)
        {
            self.first_available += 1;
        }
        Ok(())
    }

    /// Greedy interval cover: at the leftmost uncovered stratum, no replacement
    /// can reach farther. Touching open ends never cover their shared section.
    pub fn into_minimal_cover(self) -> Result<impl Iterator<Item = T>, GeometryError> {
        let mut selected = vec![false; self.cells.len()];
        let mut next = 0;
        while next < self.owners.len() {
            symrs_core::check_cancelled()?;
            let id =
                self.owners[next].ok_or(GeometryError::Invariant("incomplete interval cover"))?;
            selected[id] = true;
            next = self.cells[id].0;
        }
        Ok(self
            .cells
            .into_iter()
            .zip(selected)
            .filter_map(|((_, reason), keep)| keep.then_some(reason)))
    }

    fn insert(
        &mut self,
        point: RealAlgebraic,
        limits: RealAlgebraicLimits,
    ) -> Result<usize, GeometryError> {
        match locate(&self.cuts, &point, limits)? {
            Ok(index) => Ok(index),
            Err(index) => {
                self.cuts.insert(index, point);
                let sector = 2 * index;
                let inherited = self.owners[sector];
                self.owners.splice(sector..sector, [inherited; 2]);
                for (end, _) in &mut self.cells {
                    symrs_core::check_cancelled()?;
                    if *end > sector {
                        *end += 2;
                    }
                }
                if sector < self.first_available {
                    self.first_available += 2;
                }
                Ok(index)
            }
        }
    }
}

fn compare(
    left: &RealAlgebraic,
    right: &RealAlgebraic,
    limits: RealAlgebraicLimits,
) -> Result<std::cmp::Ordering, GeometryError> {
    if left.isolating_interval().upper() <= right.isolating_interval().lower() {
        return Ok(std::cmp::Ordering::Less);
    }
    if right.isolating_interval().upper() <= left.isolating_interval().lower() {
        return Ok(std::cmp::Ordering::Greater);
    }
    if let Some(a) = left.exact_rational()
        && let Some(b) = right.exact_rational()
    {
        return Ok(a.cmp(&b));
    }
    Ok(left.compare_with_limits(right, limits)?)
}

fn locate(
    cuts: &[RealAlgebraic],
    key: &RealAlgebraic,
    limits: RealAlgebraicLimits,
) -> Result<Result<usize, usize>, GeometryError> {
    let (mut lo, mut hi) = (0, cuts.len());
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        match compare(&cuts[mid], key, limits)? {
            std::cmp::Ordering::Less => lo = mid + 1,
            std::cmp::Ordering::Equal => return Ok(Ok(mid)),
            std::cmp::Ordering::Greater => hi = mid,
        }
    }
    Ok(Err(lo))
}

fn fresher(
    bound: Option<&RealAlgebraic>,
    root: &RealAlgebraic,
    lower: bool,
    limits: RealAlgebraicLimits,
) -> Result<bool, GeometryError> {
    let Some(bound) = bound else { return Ok(true) };
    let order = compare(root, bound, limits)?;
    Ok(if lower { order.is_gt() } else { order.is_lt() })
}

fn sample_between(
    lower: Option<&RealAlgebraic>,
    upper: Option<&RealAlgebraic>,
    limits: RealAlgebraicLimits,
) -> Result<RealAlgebraic, GeometryError> {
    let sample = match (lower, upper) {
        (None, None) => BigRational::zero(),
        (Some(lower), None) => rational_value(lower)
            .map(|r| r.floor() + BigRational::one())
            .unwrap_or_else(|| lower.isolating_interval().upper().ceil())
            .max(BigRational::zero()),
        (None, Some(upper)) => rational_value(upper)
            .map(|r| r.ceil() - BigRational::one())
            .unwrap_or_else(|| upper.isolating_interval().lower().floor())
            .min(BigRational::zero()),
        (Some(lower), Some(upper)) => rational_between(lower, upper, limits)?,
    };
    Ok(RealAlgebraic::from_rational_with_limits(sample, limits)?)
}
fn rational_between(
    lower: &RealAlgebraic,
    upper: &RealAlgebraic,
    limits: RealAlgebraicLimits,
) -> Result<BigRational, GeometryError> {
    let mut lower = lower.clone();
    let mut upper = upper.clone();
    for refinement in 0..=limits.max_refinements {
        symrs_core::check_cancelled()?;
        let left = lower.isolating_interval();
        let right = upper.isolating_interval();
        assert!(
            left.lower() < right.upper(),
            "sector bounds must be ordered"
        );
        if left.upper() <= right.lower() {
            return Ok(simple_gap(left.upper(), right.lower()));
        }
        if refinement == limits.max_refinements {
            break;
        }
        if left.upper() - left.lower() >= right.upper() - right.lower() {
            lower.refine_with_limits(limits)?;
        } else {
            upper.refine_with_limits(limits)?;
        }
    }
    Err(exceeded(
        GeometryResource::Refinements,
        limits.max_refinements,
    ))
}

/// Isolating intervals are open. Prefer an integer or half-integer in the
/// closed gap they certify before using the (possibly high-bit) midpoint.
fn simple_gap(left: &BigRational, right: &BigRational) -> BigRational {
    if left <= &BigRational::zero() && right >= &BigRational::zero() {
        return BigRational::zero();
    }
    let integer = if left.is_positive() {
        left.ceil()
    } else {
        right.floor()
    };
    if &integer >= left && &integer <= right {
        return integer;
    }
    let two = BigRational::from_integer(2.into());
    let half = (left * &two).ceil() / &two;
    if &half <= right {
        return half;
    }
    (left + right) / two
}
fn rational_value(value: &RealAlgebraic) -> Option<BigRational> {
    value
        .exact_rational()
        .or_else(|| value.is_zero().then(BigRational::zero))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::solving::real_algebraic::real_roots;
    use crate::{Expr, Polynomial};
    use std::cmp::Ordering;
    fn rational(value: i64) -> RealAlgebraic {
        RealAlgebraic::from_rational(BigRational::from_integer(value.into())).unwrap()
    }

    #[test]
    fn minimal_cover_drops_overlaps_but_keeps_a_tangent_section() {
        let mut cover = Cover::new();
        let limits = RealAlgebraicLimits::default();
        for (lower, upper, reason) in [
            (Some(-1), Some(1), "interior"),
            (None, Some(2), "left"),
            (Some(2), None, "right"),
        ] {
            let cell = Cell::Sector {
                lower: lower.map(rational),
                upper: upper.map(rational),
            };
            cover.ban(cell, reason, limits).unwrap();
        }
        let point = cover.sample(limits).unwrap().unwrap();
        assert!(point.equals(&rational(2)).unwrap());
        cover.ban(Cell::Section(point), "touch", limits).unwrap();
        assert!(cover.sample(limits).unwrap().is_none());
        assert_eq!(
            cover.into_minimal_cover().unwrap().collect::<Vec<_>>(),
            ["left", "right", "touch"]
        );
    }

    #[test]
    fn sectors_and_rational_sections_precede_irrational_sections() {
        let limits = RealAlgebraicLimits::default();
        let mut cover = Cover::new();
        let root = real_roots(
            &Polynomial::from_expr(&(Expr::pow(Expr::symbol("x"), 2).unwrap() - Expr::integer(2)))
                .unwrap(),
        )
        .unwrap()
        .pop()
        .unwrap();
        let left = Cell::Sector {
            lower: None,
            upper: Some(root.clone()),
        };
        cover.ban(left, (), limits).unwrap();
        let sample = cover.sample(limits).unwrap().unwrap();
        assert!(sample.exact_rational().is_some());
        assert!(sample.compare(&root).unwrap().is_gt());
        let middle = Cell::Sector {
            lower: Some(root.clone()),
            upper: Some(rational(3)),
        };
        let right = Cell::Sector {
            lower: Some(rational(3)),
            upper: None,
        };
        cover.ban(middle, (), limits).unwrap();
        cover.ban(right, (), limits).unwrap();
        let sample = cover.sample(limits).unwrap().unwrap();
        assert!(sample.equals(&rational(3)).unwrap());
        cover.ban(Cell::Section(sample), (), limits).unwrap();
        assert!(
            cover
                .sample(limits)
                .unwrap()
                .unwrap()
                .equals(&root)
                .unwrap()
        );
    }
    #[test]
    fn overlapping_certificates_give_an_exact_rational_sector_or_a_typed_limit() {
        let lower = RealAlgebraic::from_rational(BigRational::zero()).unwrap();
        let upper = RealAlgebraic::from_rational(BigRational::one()).unwrap();
        let sample =
            sample_between(Some(&lower), Some(&upper), RealAlgebraicLimits::default()).unwrap();
        assert_eq!(sample.compare(&lower).unwrap(), Ordering::Greater);
        assert_eq!(sample.compare(&upper).unwrap(), Ordering::Less);
        assert!(rational_value(&sample).is_some());

        let limits = RealAlgebraicLimits {
            max_refinements: 0,
            ..RealAlgebraicLimits::default()
        };
        assert!(matches!(
            sample_between(Some(&lower), Some(&upper), limits),
            Err(GeometryError::ResourceLimit {
                resource: GeometryResource::Refinements,
                limit: 0
            })
        ));
    }
    #[test]
    fn simple_sector_samples_stay_small() {
        let half = BigRational::new(1.into(), 2.into());
        let left = BigRational::new(123.into(), 256.into());
        let right = BigRational::new(135.into(), 256.into());
        assert_eq!(simple_gap(&left, &right), half);
        let near = RealAlgebraic::from_rational(left).unwrap();
        let upper = sample_between(Some(&near), None, RealAlgebraicLimits::default()).unwrap();
        assert_eq!(upper.exact_rational(), Some(BigRational::one()));
    }
}
