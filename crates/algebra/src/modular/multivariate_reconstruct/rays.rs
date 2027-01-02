//! Adaptive univariate interpolation, sharing each line across all outputs.

use std::ops::ControlFlow;

use super::Zp64;
use crate::modular::{ff_kernel::splitmix64, reconstruction::interpolate_line};

pub(super) struct Line {
    pub direction: Vec<u64>,
    pub columns: Vec<Vec<u64>>,
}

pub(super) struct Rays {
    lines: Vec<Samples>,
    scheduled: Vec<(usize, u64)>,
    target: usize,
    maximum: usize,
    geometry: Geometry,
}

enum Geometry {
    Axes([Vec<u64>; 2]),
    Radial,
    Univariate,
}

impl Rays {
    pub(super) fn axes(field: Zp64, arity: usize, max_degree: u32, seed: &mut u64) -> Option<Self> {
        // Specialize every axis against the same two independent points.
        // Keep only the two origins, not a quadratic matrix of copies.
        let origins = std::array::from_fn(|_| {
            (0..arity)
                .map(|_| 1 + splitmix64(seed) % (field.characteristic() - 1))
                .collect()
        });
        let directions = vec![Vec::new(); arity.checked_mul(2)?];
        let mut rays = Self::new(field, directions, None, max_degree, None, seed);
        rays.geometry = Geometry::Axes(origins);
        Some(rays)
    }

    pub(super) fn new(
        field: Zp64,
        directions: Vec<Vec<u64>>,
        anchor: Option<&[u64]>,
        max_degree: u32,
        known_samples: Option<usize>,
        seed: &mut u64,
    ) -> Self {
        let maximum = known_samples
            .unwrap_or_else(|| (max_degree as usize).saturating_add(2))
            .min(usize::try_from(field.characteristic()).unwrap_or(usize::MAX));
        let lines = directions
            .into_iter()
            .map(|direction| Samples {
                direction,
                next: field.normalize(splitmix64(seed)),
                attempts: 0,
                values: anchor.map_or_else(Vec::new, |row| vec![(0, row.to_vec())]),
                fitted: None,
            })
            .collect();
        Self {
            lines,
            scheduled: Vec::new(),
            target: known_samples.unwrap_or(4).min(maximum),
            maximum,
            geometry: if anchor.is_some() {
                Geometry::Radial
            } else {
                Geometry::Univariate
            },
        }
    }

    pub(super) fn request(
        &mut self,
        field: Zp64,
        shift: &[u64],
        capacity: usize,
    ) -> Option<Vec<Vec<u64>>> {
        let mut points = Vec::new();
        for (index, line) in self.lines.iter_mut().enumerate() {
            if line.fitted.is_some() {
                continue;
            }
            for _ in line.values.len()..self.target {
                if points.len() == capacity {
                    return (!points.is_empty()).then_some(points);
                }
                let t = line.next_coordinate(field, matches!(self.geometry, Geometry::Radial))?;
                let point = match &self.geometry {
                    Geometry::Axes(origins) => {
                        let mut point = origins[index % 2].clone();
                        point[index / 2] = t;
                        point
                    }
                    Geometry::Univariate => vec![t],
                    Geometry::Radial => shift
                        .iter()
                        .zip(&line.direction)
                        .map(|(&s, &y)| field.add(s, field.mul(t, y)))
                        .collect(),
                };
                points.push(point);
                self.scheduled.push((index, t));
            }
        }
        (!points.is_empty()).then_some(points)
    }

    pub(super) fn accept(
        &mut self,
        field: Zp64,
        values: super::Responses,
    ) -> Option<ControlFlow<Vec<Line>>> {
        for ((index, t), row) in self.scheduled.drain(..).zip(values) {
            if let Some(row) = row {
                self.lines[index].values.push((t, row));
            }
        }
        if self
            .lines
            .iter()
            .any(|line| line.fitted.is_none() && line.values.len() < self.target)
        {
            return Some(ControlFlow::Continue(()));
        }
        for line in &mut self.lines {
            if line.fitted.is_none() {
                symrs_core::check_cancelled().ok()?;
                line.fitted = line.fit(field, matches!(self.geometry, Geometry::Radial));
            }
        }
        if self.lines.iter().all(|line| line.fitted.is_some()) {
            return Some(ControlFlow::Break(
                self.lines
                    .iter_mut()
                    .map(|line| line.fitted.take())
                    .collect::<Option<_>>()?,
            ));
        }
        if self.target == self.maximum {
            return None;
        }
        self.target = self.maximum.min((self.target - 1).saturating_mul(2));
        Some(ControlFlow::Continue(()))
    }
}

struct Samples {
    direction: Vec<u64>,
    next: u64,
    attempts: u64,
    values: Vec<(u64, Vec<u64>)>,
    fitted: Option<Line>,
}

impl Samples {
    fn next_coordinate(&mut self, field: Zp64, radial: bool) -> Option<u64> {
        while self.attempts < field.characteristic() {
            let t = self.next;
            self.next = field.add(t, 1);
            self.attempts += 1;
            // A regular anchor has already supplied the t=0 sample.
            if !radial || t != 0 {
                return Some(t);
            }
        }
        None
    }

    fn fit(&self, field: Zp64, radial: bool) -> Option<Line> {
        let ((probe, expected), samples) = self.values.split_last()?;
        let mut columns = Vec::new();
        columns
            .try_reserve_exact(expected.len().checked_mul(2)?)
            .ok()?;
        let mut fit = Vec::with_capacity(samples.len());
        for (column, &value) in expected.iter().enumerate() {
            fit.clear();
            fit.extend(samples.iter().map(|(t, row)| (*t, row[column])));
            let (mut n, mut d) = interpolate_line(field, &fit, (*probe, value))?;
            if radial {
                let inverse = field.inv(d[0])?;
                for c in n.iter_mut().chain(&mut d) {
                    *c = field.mul(*c, inverse);
                }
            }
            columns.extend([n, d]);
        }
        Some(Line {
            direction: self.direction.clone(),
            columns,
        })
    }
}
