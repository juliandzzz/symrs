//! Sparse interpolation of homogeneous slices on a nested geometric grid.

use std::collections::HashMap;
use std::sync::Arc;

use super::factors::Factors;
use super::lift::{PrimeRationalImage, Support};
use super::race::{self, Vandermonde};
use super::rays::Line;
use super::{BlackBoxReconstructLimits, Zp64};
use crate::modular::ff_kernel::splitmix64;

pub(super) enum GridStep {
    Probe(Vec<Vec<u64>>),
    Finished(PrimeRationalImage),
}

pub(super) struct Grid {
    pub shift: Vec<u64>,
    pub anchor: Vec<u64>,
    pub samples: Option<usize>,
    pub(super) factors: Factors,
    target: usize,
    base: Vec<u64>,
    check: Vec<u64>,
    cache: HashMap<Vec<u64>, Ray>,
    degree: usize,
    prefixes: Vec<Vec<Vec<u32>>>,
    depth: usize,
    terms: Vec<Term>,
    counts: Vec<usize>,
    translated: bool,
    support: Option<Arc<Support>>,
}

impl Grid {
    pub(super) fn new(
        field: Zp64,
        shift: Vec<u64>,
        anchor: Vec<u64>,
        seed: &mut u64,
        support: Option<Arc<Support>>,
        factors: Factors,
    ) -> Self {
        let mut direction = || {
            let mut y: Vec<_> = (1..shift.len())
                .map(|_| 1 + splitmix64(seed) % (field.characteristic() - 1))
                .collect();
            // Homogeneity determines the final exponent, so use the chart y_last=1.
            y.push(1);
            y
        };
        let base = direction();
        let check = direction();
        let translated = shift.iter().any(|&s| s != 0);
        Self {
            shift,
            counts: Vec::new(),
            anchor,
            samples: None,
            factors,
            target: 3,
            base,
            check,
            cache: HashMap::new(),
            degree: 0,
            prefixes: Vec::new(),
            depth: 0,
            terms: Vec::new(),
            translated,
            support,
        }
    }

    pub(super) fn pilots(&self) -> Vec<Vec<u64>> {
        vec![self.base.clone(), self.check.clone()]
    }

    pub(super) fn advance(
        &mut self,
        field: Zp64,
        lines: Vec<Line>,
        limits: BlackBoxReconstructLimits,
        remaining: usize,
    ) -> Option<GridStep> {
        if self.samples.is_none() {
            let degrees: Vec<_> = lines[0]
                .columns
                .iter()
                .zip(&lines[1].columns)
                .map(|(a, b)| a.len().max(b.len()).saturating_sub(1))
                .collect();
            self.counts = vec![0; degrees.len()];
            self.degree = *degrees.iter().max()?;
            if self.factors.total_degree(&degrees)? > limits.max_total_degree as usize {
                return None;
            }
            self.samples = Some(
                degrees
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|pair| pair[0] + pair[1])
                    .max()?
                    .checked_add(2)?,
            );
        }
        for line in lines {
            self.cache.insert(
                line.direction,
                Ray {
                    columns: line.columns,
                    corrected: 0,
                },
            );
        }
        if let Some(support) = &self.support {
            if let Some(step) = self.with_support(field, support, limits.max_terms, remaining) {
                return Some(step);
            }
            self.support = None;
        }
        loop {
            symrs_core::check_cancelled().ok()?;
            if self.prefixes.is_empty() {
                self.start_slice(field)?;
            }
            while self.depth + 1 < self.base.len() {
                let width = self.prefixes.iter().map(Vec::len).max()?;
                if width == 0 {
                    break;
                }
                let directions = self.directions(field, width, remaining)?;
                let missing: Vec<_> = directions
                    .iter()
                    .filter(|y| !self.cache.contains_key(*y))
                    .cloned()
                    .collect();
                if !missing.is_empty() {
                    return Some(GridStep::Probe(missing));
                }
                if self.extend(field, &directions, width, limits.max_terms)? {
                    self.depth += 1;
                    self.target = 3;
                } else {
                    // Double the fitted moments, retaining one independent check.
                    self.target = (self.target - 1).checked_mul(2)?.checked_add(1)?;
                }
            }
            if self.degree == 0 {
                let terms = std::mem::take(&mut self.terms);
                return self.finish(field, terms, limits.max_terms);
            }
            self.prefixes.clear();
            self.depth = 0;
            self.degree -= 1;
        }
    }

    // Reuse a previous field's support, not its coefficients. Distinct
    // powers of one direction separate all monomials in a slice at once.
    // The second pilot is independent; on disagreement leave the cache
    // untouched and perform ordinary Zippel discovery in this same field.
    fn with_support(
        &self,
        field: Zp64,
        support: &Support,
        limit: usize,
        remaining: usize,
    ) -> Option<GridStep> {
        let mut slices = vec![vec![Vec::new(); support.len()]; self.degree + 1];
        let mut width = 1;
        for (i, column) in support.iter().enumerate() {
            for powers in column {
                let degree = powers
                    .iter()
                    .try_fold(0_u32, |sum, &e| sum.checked_add(e))?;
                let slice = &mut slices.get_mut(degree as usize)?[i];
                slice.push(powers.as_slice());
                width = width.max(slice.len());
            }
        }
        let mut y = self.base.clone();
        let mut directions = Vec::with_capacity(width);
        for _ in 0..width {
            directions.push(y.clone());
            for (v, &base) in y.iter_mut().zip(&self.base) {
                *v = field.mul(*v, base);
            }
        }
        let missing: Vec<_> = directions
            .iter()
            .filter(|y| !self.cache.contains_key(*y))
            .cloned()
            .collect();
        if missing.len() > remaining / (self.samples? - 1) {
            return None;
        }
        if !missing.is_empty() {
            return Some(GridStep::Probe(missing));
        }
        let mut rays: Vec<_> = directions.iter().map(|y| self.cache[y].clone()).collect();
        let mut check = self.cache[&self.check].clone();
        let mut terms = Vec::new();
        for (degree, slice) in slices.into_iter().enumerate().rev() {
            symrs_core::check_cancelled().ok()?;
            if self.translated {
                check.correct(field, &self.shift, &self.check, &terms)?;
                for (ray, y) in rays.iter_mut().zip(&directions) {
                    ray.correct(field, &self.shift, y, &terms)?;
                }
            }
            for (column, powers) in slice.into_iter().enumerate() {
                let mut predicted = 0;
                if !powers.is_empty() {
                    let system = Vandermonde::new(
                        field,
                        powers.iter().map(|exps| monomial(field, exps, &self.base)),
                    )?;
                    let samples = rays[..powers.len()]
                        .iter()
                        .map(|ray| ray.value(column, degree));
                    for (exps, value) in powers.into_iter().zip(system.solve(samples)?) {
                        if value == 0 {
                            continue;
                        }
                        let v = field.mul(value, monomial(field, exps, &self.check));
                        predicted = field.add(predicted, v);
                        terms.push(Term {
                            column,
                            powers: exps.to_vec(),
                            value,
                        });
                    }
                }
                if predicted != check.value(column, degree) {
                    return None;
                }
            }
        }
        self.finish(field, terms, limit)
    }

    fn finish(&self, field: Zp64, terms: Vec<Term>, limit: usize) -> Option<GridStep> {
        let mut columns = vec![std::collections::BTreeMap::new(); self.counts.len()];
        for term in terms {
            columns[term.column].insert(term.powers, term.value);
        }
        self.factors.restore(field, &mut columns, limit)?;
        Some(GridStep::Finished(PrimeRationalImage::new(
            field, columns, limit,
        )?))
    }

    fn start_slice(&mut self, field: Zp64) -> Option<()> {
        let mut active = vec![false; self.counts.len()];
        for y in [&self.base, &self.check] {
            let ray = self.cache.get_mut(y)?;
            if self.translated {
                ray.correct(field, &self.shift, y, &self.terms)?;
            }
            for (i, flag) in active.iter_mut().enumerate() {
                *flag |= ray.value(i, self.degree) != 0;
            }
        }
        self.prefixes = active
            .into_iter()
            .map(|nonzero| {
                if nonzero {
                    vec![Vec::new()]
                } else {
                    Vec::new()
                }
            })
            .collect();
        Some(())
    }

    fn directions(&self, field: Zp64, width: usize, remaining: usize) -> Option<Vec<Vec<u64>>> {
        // For each new-coordinate value, k=1..width separates the known
        // prefix monomials. Both grids use the same nodes across degrees.
        let nodes = self
            .target
            .min(self.factors.bound(self.depth, self.degree).checked_add(1)?);
        let size = width.checked_mul(nodes)?;
        let cost = self.samples? - 1;
        if size > self.cache.len().saturating_add(remaining / cost) {
            return None;
        }
        let mut directions = Vec::new();
        directions.try_reserve_exact(size).ok()?;
        for m in 1..=nodes {
            symrs_core::check_cancelled().ok()?;
            let mut y = self.base.clone();
            y[self.depth] = field.pow(y[self.depth], m as u64);
            for _ in 0..width {
                directions.push(y.clone());
                for (value, &base) in y[..self.depth].iter_mut().zip(&self.base) {
                    *value = field.mul(*value, base);
                }
            }
        }
        Some(directions)
    }

    fn extend(
        &mut self,
        field: Zp64,
        directions: &[Vec<u64>],
        width: usize,
        limit: usize,
    ) -> Option<bool> {
        if self.translated {
            for y in directions {
                self.cache
                    .get_mut(y)?
                    .correct(field, &self.shift, y, &self.terms)?;
            }
        }
        let final_axis = self.depth + 2 == self.base.len();
        let mut next = vec![Vec::new(); self.prefixes.len()];
        let mut terms = Vec::new();
        let mut counts = self.counts.clone();
        for (column, prefixes) in self.prefixes.iter().enumerate() {
            if prefixes.is_empty() {
                continue;
            }
            let prefix = Vandermonde::new(
                field,
                prefixes
                    .iter()
                    .map(|powers| monomial(field, powers, &self.base)),
            )?;
            let mut rows = vec![Vec::new(); prefixes.len()];
            for probes in directions.chunks_exact(width) {
                let samples = probes[..prefixes.len()]
                    .iter()
                    .map(|y| self.cache[y].value(column, self.degree));
                for (row, value) in rows.iter_mut().zip(prefix.solve(samples)?) {
                    row.push(value);
                }
            }
            for (powers, row) in prefixes.iter().zip(rows) {
                let remaining = u32::try_from(self.degree)
                    .ok()?
                    .checked_sub(powers.iter().sum())?;
                let bound = self.factors.bound(self.depth, remaining as usize);
                let Some(coefficients) =
                    race::interpolate(field, self.base[self.depth], bound, &row)
                else {
                    return (row.len() <= bound).then_some(false);
                };
                for (exponent, value) in coefficients {
                    let mut powers = powers.clone();
                    powers.push(exponent);
                    if final_axis {
                        powers.push(remaining.checked_sub(exponent)?);
                        if counts[column] == limit {
                            return None;
                        }
                        counts[column] += 1;
                        terms.push(Term {
                            column,
                            powers,
                            value,
                        });
                    } else {
                        if next[column].len() == limit {
                            return None;
                        }
                        next[column].push(powers);
                    }
                }
            }
        }
        // No partial rows may escape: a later column can request more probes.
        self.counts = counts;
        self.prefixes = next;
        self.terms.extend(terms);
        Some(true)
    }
}

fn monomial(field: Zp64, powers: &[u32], point: &[u64]) -> u64 {
    powers
        .iter()
        .zip(point)
        .fold(1, |v, (&e, &x)| field.mul(v, field.pow(x, u64::from(e))))
}

struct Term {
    column: usize,
    powers: Vec<u32>,
    value: u64,
}

#[derive(Clone)]
struct Ray {
    columns: Vec<Vec<u64>>,
    corrected: usize,
}

impl Ray {
    fn value(&self, column: usize, degree: usize) -> u64 {
        self.columns[column].get(degree).copied().unwrap_or(0)
    }

    // A degree-d term agrees with its translate in degree d. Subtract its
    // lower coefficients only when this ray is needed again. The residual
    // degree-(d-1) data then refer to the original, not shifted, support.
    fn correct(&mut self, field: Zp64, shift: &[u64], y: &[u64], terms: &[Term]) -> Option<()> {
        let mut coefficients = Vec::new();
        for term in &terms[self.corrected..] {
            coefficients.clear();
            coefficients.push(term.value);
            for ((&power, &s), &x) in term.powers.iter().zip(shift).zip(y) {
                for _ in 0..power {
                    symrs_core::check_cancelled().ok()?;
                    coefficients.push(0);
                    for i in (1..coefficients.len()).rev() {
                        coefficients[i] = field.add(
                            field.mul(s, coefficients[i]),
                            field.mul(x, coefficients[i - 1]),
                        );
                    }
                    coefficients[0] = field.mul(s, coefficients[0]);
                }
            }
            coefficients.pop();
            let polynomial = &mut self.columns[term.column];
            if polynomial.len() < coefficients.len() {
                polynomial.resize(coefficients.len(), 0);
            }
            for (v, &c) in polynomial.iter_mut().zip(&coefficients) {
                *v = field.sub(*v, c);
            }
        }
        self.corrected = terms.len();
        Some(())
    }
}
