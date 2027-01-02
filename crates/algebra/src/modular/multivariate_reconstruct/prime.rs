//! One finite-field image: anchor search, radial fitting, then held-out probes.

use std::ops::ControlFlow;
use std::sync::Arc;

use super::factors::Factors;
use super::grid::{Grid, GridStep};
use super::lift::{PrimeRationalImage, Support};
use super::rays::Rays;
use super::{BlackBoxReconstructLimits, PrimeProbeBatch, Responses, Zp64};
use crate::modular::ff_kernel::splitmix64;

pub(super) struct PrimeReconstructState {
    batch: PrimeProbeBatch,
    arity: usize,
    limits: BlackBoxReconstructLimits,
    remaining: usize,
    remaining_singular: usize,
    seed: u64,
    stage: Stage,
}

enum Stage {
    Anchor(Option<Arc<Support>>),
    Scan {
        rays: Rays,
        shift: Vec<u64>,
        anchor: Vec<u64>,
    },
    Reanchor(Factors),
    Lines {
        rays: Rays,
        grid: Option<Box<Grid>>,
    },
    Check {
        image: PrimeRationalImage,
        remaining: usize,
    },
}

impl PrimeReconstructState {
    pub(super) fn new(
        field: Zp64,
        arity: usize,
        limits: BlackBoxReconstructLimits,
        support: Option<Arc<Support>>,
    ) -> Option<Self> {
        let mut state = Self::initial(field, arity, limits);
        state.stage = Stage::Anchor(support);
        if arity == 1 {
            // No common projective scale is needed in one variable; a pole
            // at zero is just another point to skip.
            let rays = Rays::new(
                field,
                vec![vec![1]],
                None,
                limits.max_total_degree,
                None,
                &mut state.seed,
            );
            state.stage = Stage::Lines { rays, grid: None };
        }
        state.request()?;
        Some(state)
    }

    pub(super) fn verify(
        field: Zp64,
        arity: usize,
        limits: BlackBoxReconstructLimits,
        image: PrimeRationalImage,
    ) -> Option<Self> {
        let mut state = Self::initial(field, arity, limits);
        state.stage = Stage::Check {
            image,
            remaining: 1,
        };
        state.request()?;
        Some(state)
    }

    pub(super) fn batch(&self) -> &PrimeProbeBatch {
        &self.batch
    }

    pub(super) fn valid_responses(&self, values: &Responses, outputs: usize) -> bool {
        values.len() == self.batch.points.len()
            && values.iter().flatten().all(|row| {
                row.len() == outputs && row.iter().all(|&v| v < self.batch.field.characteristic())
            })
    }
    pub(super) fn evaluate(
        mut self,
        oracle: impl Fn(&[u64]) -> Option<Vec<u64>> + Sync,
    ) -> Option<PrimeRationalImage> {
        loop {
            symrs_core::check_cancelled().ok()?;
            let Ok(values) = self
                .batch
                .evaluate(|point| Ok::<_, std::convert::Infallible>(oracle(point)));
            if let ControlFlow::Break(image) = self.accept(values)? {
                return Some(image);
            }
        }
    }

    /// `None` discards only this field. `Break` yields a checked image.
    pub(super) fn accept(
        &mut self,
        mut values: Responses,
    ) -> Option<ControlFlow<PrimeRationalImage>> {
        if let Stage::Lines {
            grid: Some(grid), ..
        } = &self.stage
        {
            for (point, row) in self.batch.points.iter().zip(&mut values) {
                if let Some(raw) = row
                    && grid.factors.divide(self.batch.field, point, raw).is_none()
                {
                    *row = None;
                }
            }
        }
        let singular = values.iter().filter(|row| row.is_none()).count();
        self.remaining_singular = self.remaining_singular.checked_sub(singular)?;
        let field = self.batch.field;
        let max_terms = self.limits.max_terms;
        let stage = std::mem::replace(&mut self.stage, Stage::Anchor(None));
        self.stage = match stage {
            Stage::Anchor(support) => {
                let Some(row) = values.into_iter().next()? else {
                    if self.arity == 0 {
                        return None;
                    }
                    self.stage = Stage::Anchor(support);
                    self.request()?;
                    return Some(ControlFlow::Continue(()));
                };
                if self.arity == 0 {
                    let columns = row
                        .into_iter()
                        .flat_map(|value| [value, 1])
                        .map(|c| (c != 0).then_some((Vec::new(), c)).into_iter().collect())
                        .collect();
                    return Some(ControlFlow::Break(PrimeRationalImage::new(
                        field, columns, max_terms,
                    )?));
                }
                let shift = self.batch.points.pop()?;
                if support.is_some() {
                    self.start_grid(shift, row, support, Factors::default())
                } else {
                    Stage::Scan {
                        rays: Rays::axes(
                            field,
                            self.arity,
                            self.limits.max_total_degree,
                            &mut self.seed,
                        )?,
                        shift,
                        anchor: row,
                    }
                }
            }
            Stage::Scan {
                mut rays,
                shift,
                anchor,
            } => match rays.accept(field, values)? {
                ControlFlow::Continue(()) => Stage::Scan {
                    rays,
                    shift,
                    anchor,
                },
                ControlFlow::Break(lines) => {
                    self.start_grid(shift, anchor, None, Factors::extract(field, &lines)?)
                }
            },
            Stage::Reanchor(factors) => match values.into_iter().next()? {
                None => Stage::Reanchor(factors),
                Some(row) => {
                    let shift = self.batch.points.pop()?;
                    self.start_grid(shift, row, None, factors)
                }
            },
            Stage::Lines { mut rays, grid } => match rays.accept(field, values)? {
                ControlFlow::Continue(()) => Stage::Lines { rays, grid },
                ControlFlow::Break(mut lines) => {
                    if let Some(mut grid) = grid {
                        match grid.advance(field, lines, self.limits, self.remaining)? {
                            GridStep::Probe(directions) => self.lines(directions, grid),
                            GridStep::Finished(image) => self.check(image),
                        }
                    } else {
                        self.check(PrimeRationalImage::univariate(
                            field,
                            lines.pop()?.columns,
                            max_terms,
                        )?)
                    }
                }
            },
            Stage::Check {
                image,
                mut remaining,
            } => {
                for (point, row) in self.batch.points.iter().zip(values) {
                    symrs_core::check_cancelled().ok()?;
                    if let Some(row) = row {
                        if !image.matches(point, &row) {
                            return None;
                        }
                        remaining -= 1;
                    }
                }
                if remaining == 0 {
                    return Some(ControlFlow::Break(image));
                }
                if self.arity == 0 {
                    return None;
                }
                Stage::Check { image, remaining }
            }
        };
        self.request()?;
        Some(ControlFlow::Continue(()))
    }

    fn initial(field: Zp64, arity: usize, limits: BlackBoxReconstructLimits) -> Self {
        Self {
            batch: PrimeProbeBatch {
                field,
                points: Vec::new(),
            },
            arity,
            limits,
            remaining: limits.max_samples_per_prime,
            remaining_singular: limits.max_singular_samples_per_prime,
            seed: field.characteristic(),
            stage: Stage::Anchor(None),
        }
    }

    fn start_grid(
        &mut self,
        shift: Vec<u64>,
        mut anchor: Vec<u64>,
        support: Option<Arc<Support>>,
        factors: Factors,
    ) -> Stage {
        let field = self.batch.field;
        if factors.divide(field, &shift, &mut anchor).is_none() {
            return Stage::Reanchor(factors);
        }
        let grid = Box::new(Grid::new(
            field,
            shift,
            anchor,
            &mut self.seed,
            support,
            factors,
        ));
        self.lines(grid.pilots(), grid)
    }

    fn lines(&mut self, directions: Vec<Vec<u64>>, grid: Box<Grid>) -> Stage {
        let rays = Rays::new(
            self.batch.field,
            directions,
            Some(&grid.anchor),
            self.limits.max_total_degree,
            grid.samples,
            &mut self.seed,
        );
        Stage::Lines {
            rays,
            grid: Some(grid),
        }
    }

    fn check(&self, image: PrimeRationalImage) -> Stage {
        Stage::Check {
            image,
            remaining: self.limits.verification_probes.max(1),
        }
    }

    fn request(&mut self) -> Option<()> {
        if self.remaining == 0 {
            return None;
        }
        let field = self.batch.field;
        let capacity = self.remaining.min(1024);
        let random_point = || {
            (0..self.arity)
                .map(|_| field.normalize(splitmix64(&mut self.seed)))
                .collect()
        };
        self.batch.points = match &mut self.stage {
            Stage::Anchor(_) if self.remaining == self.limits.max_samples_per_prime => {
                vec![vec![0; self.arity]]
            }
            Stage::Anchor(_) | Stage::Reanchor(_) => std::iter::once_with(random_point).collect(),
            Stage::Scan { rays, .. } => rays.request(field, &[], capacity)?,
            Stage::Lines { rays, grid } => {
                let shift = grid.as_ref().map_or(&[0][..], |g| g.shift.as_slice());
                rays.request(field, shift, capacity)?
            }
            Stage::Check { remaining, .. } => std::iter::repeat_with(random_point)
                .take((*remaining).min(capacity))
                .collect(),
        };
        self.remaining -= self.batch.points.len();
        Some(())
    }
}
