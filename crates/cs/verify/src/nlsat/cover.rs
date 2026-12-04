use symrs::math::RealAlgebraic;
use symrs::math::real_geometry::GeometryError;
use symrs::math::solving::real_algebraic::RealAlgebraicLimits;

use super::{NlsatLimits, fiber};

/// An open sector or a root section in one specialized fiber.
pub(super) enum Cell {
    Section(RealAlgebraic),
    Sector {
        lower: Option<RealAlgebraic>,
        upper: Option<RealAlgebraic>,
    },
}

impl Cell {
    pub(super) fn around<'a>(
        sample: &RealAlgebraic,
        root_lists: impl IntoIterator<Item = &'a [RealAlgebraic]>,
        limits: RealAlgebraicLimits,
    ) -> Result<Self, GeometryError> {
        let mut lower = None;
        let mut upper = None;
        for roots in root_lists {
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
/// odd strata are root sections; splitting a sector preserves its coverage.
pub(super) struct Cover {
    cuts: Vec<RealAlgebraic>,
    forbidden: Vec<bool>,
    first_available: usize,
}

impl Cover {
    pub(super) fn new() -> Self {
        Self {
            cuts: Vec::new(),
            forbidden: vec![false],
            first_available: 0,
        }
    }

    pub(super) fn sample(
        &self,
        limits: NlsatLimits,
    ) -> Result<Option<RealAlgebraic>, GeometryError> {
        let index = self.first_available;
        if index == self.forbidden.len() {
            return Ok(None);
        }
        let cut = index / 2;
        if !index.is_multiple_of(2) {
            return Ok(Some(self.cuts[cut].clone()));
        }
        let lower = cut.checked_sub(1).map(|left| &self.cuts[left]);
        fiber::sample_between(lower, self.cuts.get(cut), limits).map(Some)
    }

    pub(super) fn ban(
        &mut self,
        cell: Cell,
        limits: RealAlgebraicLimits,
    ) -> Result<(), GeometryError> {
        match cell {
            Cell::Section(point) => {
                let index = self.insert(point, limits)?;
                self.forbidden[2 * index + 1] = true;
            }
            Cell::Sector { lower, upper } => {
                let start = match lower {
                    Some(lower) => 2 * self.insert(lower, limits)? + 2,
                    None => 0,
                };
                let end = match upper {
                    Some(upper) => 2 * self.insert(upper, limits)? + 1,
                    None => self.forbidden.len(),
                };
                self.forbidden[start..end].fill(true);
            }
        }
        while self.forbidden.get(self.first_available) == Some(&true) {
            self.first_available += 1;
        }
        Ok(())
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
                let inherited = self.forbidden[sector];
                self.forbidden.splice(sector..sector, [inherited; 2]);
                if sector < self.first_available {
                    self.first_available += 2;
                }
                Ok(index)
            }
        }
    }
}

fn locate(
    cuts: &[RealAlgebraic],
    key: &RealAlgebraic,
    limits: RealAlgebraicLimits,
) -> Result<Result<usize, usize>, GeometryError> {
    let (mut lo, mut hi) = (0, cuts.len());
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        match cuts[mid].compare_with_limits(key, limits)? {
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
    let order = root.compare_with_limits(bound, limits)?;
    Ok(if lower { order.is_gt() } else { order.is_lt() })
}
