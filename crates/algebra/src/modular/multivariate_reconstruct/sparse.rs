//! Sparse keyed images: discover keys on a pilot line, then share the dense
//! interpolation grid only across the active outputs, never the key universe.

use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::sync::Arc;

use symrs_core::{check_cancelled, check_cancelled_now};

use super::factors::Factors;
use super::grid::{Grid, GridStep};
use super::lift::{PrimeRationalImage, Support, evaluate_terms};
use super::rays::Line;
use super::{BlackBoxReconstructLimits, Zp64};
use crate::modular::{
    ff_kernel::splitmix64, reconstruct_univariate_rational_zp64, reconstruction::evaluate,
};

/// One nonzero output, with lexicographically leading denominator coefficient one.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PrimeFunction {
    /// Nonzero numerator terms in probe-coordinate order.
    pub numerator: BTreeMap<Vec<u32>, u64>,
    /// Nonzero denominator terms in probe-coordinate order.
    pub denominator: BTreeMap<Vec<u32>, u64>,
}

impl PrimeFunction {
    /// Evaluate at canonical coordinates in the reconstruction field. A pole returns `None`.
    pub fn evaluate(&self, field: Zp64, point: &[u64]) -> Option<u64> {
        field.div(
            evaluate_terms(field, &self.numerator, point),
            evaluate_terms(field, &self.denominator, point),
        )
    }
}

/// Immutable, coefficient-free support for replay at another prime. The grid
/// keeps exponents in original coordinates, so even the shift may change.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SupportPlan<K> {
    keys: Vec<K>,
    columns: Arc<Support>,
}

impl<K: Ord + Clone> SupportPlan<K> {
    /// Learn the ordered keys and numerator/denominator monomials of a checked image.
    pub fn learn(image: &BTreeMap<K, PrimeFunction>) -> Self {
        let columns = image
            .values()
            .flat_map(|f| [&f.numerator, &f.denominator])
            .map(|terms| terms.keys().cloned().collect())
            .collect();
        Self {
            keys: image.keys().cloned().collect(),
            columns: Arc::new(columns),
        }
    }
}

/// Fitting and independent checks can have different accounting or executors.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SparseProbe {
    /// Includes regular-center and both line holdout probes.
    Fit,
    /// Fresh point not used in any fit on this reconstructor.
    Verify,
}

/// Only an unusable image is a reason to retry a shift or drop a field.
#[derive(Debug, thiserror::Error)]
pub enum SparseError<E> {
    #[error("unusable sparse image or exhausted probe budget")]
    Unusable,
    #[error(transparent)]
    Cancelled(#[from] symrs_core::Cancelled),
    #[error("sparse oracle error: {0}")]
    Oracle(E),
}

type Sample<K> = BTreeMap<K, u64>;
type Batch<K> = Vec<Option<Sample<K>>>;
type Degrees<K> = BTreeMap<K, (usize, usize)>;
type Fit<K> = BTreeMap<K, (Vec<u64>, Vec<u64>)>;

/// One field's deterministic probe stream and fitting budget, shared across shifts.
#[derive(Debug)]
pub struct SparsePrimeReconstructor {
    field: Zp64,
    max_line_degree: u32,
    fit_budget: usize,
    retries: usize,
    samples: usize,
    visited: HashSet<Vec<u64>>,
    seed: u64,
}

impl SparsePrimeReconstructor {
    /// Bound each numerator and denominator separately. `retries` allows extra
    /// singular probes per line and extra attempts to find two fresh check points.
    pub fn new(field: Zp64, max_line_degree: u32, fit_budget: usize, retries: usize) -> Self {
        Self {
            field,
            max_line_degree,
            fit_budget,
            retries,
            samples: 0,
            visited: HashSet::new(),
            seed: field.characteristic(),
        }
    }

    /// Attempted fitting probes, including singular points, excluding fresh checks.
    pub fn samples(&self) -> usize {
        self.samples
    }

    /// Reconstruct one sparse rational image, optionally replaying a previous support.
    /// The length of `shift` sets the arity. Multivariate shifts must be regular;
    /// constants need only a single probe and univariate fits skip poles directly.
    /// Return one ordered response per point: `None` for singular, `Some(map)` for
    /// canonical residues with omitted keys equal to zero (even an empty map).
    /// Each line has two holdouts. Nonconstant-arity images additionally require
    /// two fresh checks; these probabilistic checks are not a proof of equality.
    ///
    /// On [`SparseError::Unusable`], retry without the plan or with another shift.
    pub fn reconstruct<K: Ord + Clone, E>(
        &mut self,
        shift: &[u64],
        support: Option<&SupportPlan<K>>,
        mut oracle: impl FnMut(SparseProbe, &[Vec<u64>]) -> Result<Batch<K>, E>,
    ) -> Result<BTreeMap<K, PrimeFunction>, SparseError<E>> {
        check_cancelled_now()?;
        if shift.iter().any(|&v| v >= self.field.characteristic()) {
            return Err(SparseError::Unusable);
        }
        let image = match shift.len() {
            0 => {
                let values = self.center(shift, &mut oracle)?;
                return Ok(values
                    .into_iter()
                    .map(|(key, value)| {
                        (
                            key,
                            PrimeFunction {
                                numerator: BTreeMap::from([(vec![], value)]),
                                denominator: BTreeMap::from([(vec![], 1)]),
                            },
                        )
                    })
                    .collect());
            }
            1 => {
                let fit = self.fit_line(&[0], &[1], None, None, &mut oracle)?;
                let keys = fit.keys().cloned().collect();
                let image = PrimeRationalImage::univariate(self.field, columns(fit), usize::MAX)
                    .ok_or(SparseError::Unusable)?;
                keyed(keys, image)
            }
            _ => self.multivariate(shift, support, &mut oracle)?,
        };
        self.verify(&image, shift.len(), &mut oracle)?;
        Ok(image)
    }

    fn multivariate<K: Ord + Clone, E>(
        &mut self,
        shift: &[u64],
        support: Option<&SupportPlan<K>>,
        oracle: &mut impl FnMut(SparseProbe, &[Vec<u64>]) -> Result<Batch<K>, E>,
    ) -> Result<BTreeMap<K, PrimeFunction>, SparseError<E>> {
        // A pole may cancel on every radial line but not in the full function.
        let center = self.center(shift, oracle)?;
        let field = self.field;
        let mut grid = Grid::new(
            field,
            shift.to_vec(),
            Vec::new(),
            &mut self.seed,
            support.map(|plan| Arc::clone(&plan.columns)),
            Factors::default(),
        );
        let mut directions = grid.pilots().into_iter();
        let first = directions.next().expect("grid has two pilots");
        let pilot = self.fit_line(shift, &first, Some(&center), None, oracle)?;
        if pilot.is_empty() {
            return Ok(BTreeMap::new());
        }
        let degrees: Degrees<_> = pilot
            .iter()
            .map(|(key, (n, d))| (key.clone(), (n.len() - 1, d.len() - 1)))
            .collect();
        if let Some(plan) = support
            && (plan.keys.iter().ne(degrees.keys())
                || plan
                    .columns
                    .iter()
                    .flatten()
                    .any(|powers| powers.len() != shift.len()))
        {
            return Err(SparseError::Unusable);
        }
        let mut lines = vec![Line {
            direction: first,
            columns: columns(pilot),
        }];
        loop {
            for direction in directions {
                let fit =
                    self.fit_line(shift, &direction, Some(&center), Some(&degrees), oracle)?;
                lines.push(Line {
                    direction,
                    columns: columns(fit),
                });
            }
            let step = grid.advance(
                field,
                lines,
                BlackBoxReconstructLimits::unbounded(),
                self.fit_budget - self.samples,
            );
            check_cancelled_now()?;
            match step.ok_or(SparseError::Unusable)? {
                GridStep::Finished(image) => {
                    return Ok(keyed(degrees.into_keys().collect(), image));
                }
                GridStep::Probe(next) => {
                    directions = next.into_iter();
                    lines = Vec::new();
                }
            }
        }
    }

    fn center<K: Ord, E>(
        &mut self,
        shift: &[u64],
        oracle: &mut impl FnMut(SparseProbe, &[Vec<u64>]) -> Result<Batch<K>, E>,
    ) -> Result<Sample<K>, SparseError<E>> {
        self.probe(SparseProbe::Fit, &[shift.to_vec()], oracle)?
            .pop()
            .flatten()
            .ok_or(SparseError::Unusable)
    }

    fn fit_line<K: Ord + Clone, E>(
        &mut self,
        shift: &[u64],
        direction: &[u64],
        center: Option<&Sample<K>>,
        known: Option<&Degrees<K>>,
        oracle: &mut impl FnMut(SparseProbe, &[Vec<u64>]) -> Result<Batch<K>, E>,
    ) -> Result<Fit<K>, SparseError<E>> {
        let field = self.field;
        let mut data = Vec::new();
        if let Some(center) = center {
            data.push((0, center.clone()));
        }
        let mut next = field.normalize(splitmix64(&mut self.seed));
        let stride = 1 + splitmix64(&mut self.seed) % (field.characteristic() - 1);
        let mut remaining = field.characteristic();
        let mut retries = self.retries;
        let mut degree = 0_usize;
        loop {
            let total = known.map_or(degree.saturating_mul(2), |bounds| {
                bounds.values().map(|(n, d)| n + d).max().unwrap_or(0)
            });
            let required = total.checked_add(3).ok_or(SparseError::Unusable)?;
            while data.len() < required {
                check_cancelled()?;
                let batch = (required - data.len())
                    .min(64)
                    .min(self.fit_budget - self.samples);
                let mut nodes = Vec::with_capacity(batch);
                while nodes.len() < batch && remaining > 0 {
                    if center.is_none() || next != 0 {
                        nodes.push(next);
                    }
                    next = field.add(next, stride);
                    remaining -= 1;
                }
                if nodes.is_empty() {
                    break;
                }
                let points: Vec<_> = nodes
                    .iter()
                    .map(|&t| {
                        let mut point = shift.to_vec();
                        field.vec_fma_mod(&mut point, direction, t);
                        point
                    })
                    .collect();
                let values = self.probe(SparseProbe::Fit, &points, oracle)?;
                for (t, value) in nodes.into_iter().zip(values) {
                    if let Some(row) = value {
                        data.push((t, row));
                    } else {
                        retries = retries.checked_sub(1).ok_or(SparseError::Unusable)?;
                    }
                }
            }
            if data.len() < 3 || (known.is_some() && data.len() < required) {
                return Err(SparseError::Unusable);
            }
            if let Some(fit) = fit_columns(field, &data, known, center.is_some()) {
                return Ok(fit);
            }
            check_cancelled_now()?;
            if known.is_some() || data.len() < required || degree == self.max_line_degree as usize {
                return Err(SparseError::Unusable);
            }
            degree = degree
                .saturating_mul(2)
                .max(1)
                .min(self.max_line_degree as usize);
        }
    }

    fn verify<K: Ord, E>(
        &mut self,
        image: &BTreeMap<K, PrimeFunction>,
        arity: usize,
        oracle: &mut impl FnMut(SparseProbe, &[Vec<u64>]) -> Result<Batch<K>, E>,
    ) -> Result<(), SparseError<E>> {
        let mut passed = 0;
        for _ in 0..self.retries.saturating_add(2) {
            check_cancelled()?;
            let point: Vec<_> = (0..arity)
                .map(|_| self.field.normalize(splitmix64(&mut self.seed)))
                .collect();
            if self.visited.contains(&point) {
                continue;
            }
            let Some(mut observed) = self
                .probe(SparseProbe::Verify, std::slice::from_ref(&point), oracle)?
                .pop()
                .flatten()
            else {
                continue;
            };
            for (key, function) in image {
                check_cancelled()?;
                let value = function
                    .evaluate(self.field, &point)
                    .ok_or(SparseError::Unusable)?;
                if observed.remove(key).unwrap_or(0) != value {
                    return Err(SparseError::Unusable);
                }
            }
            if !observed.is_empty() {
                return Err(SparseError::Unusable);
            }
            passed += 1;
            if passed == 2 {
                return Ok(());
            }
        }
        Err(SparseError::Unusable)
    }

    fn probe<K: Ord, E>(
        &mut self,
        kind: SparseProbe,
        points: &[Vec<u64>],
        oracle: &mut impl FnMut(SparseProbe, &[Vec<u64>]) -> Result<Batch<K>, E>,
    ) -> Result<Batch<K>, SparseError<E>> {
        check_cancelled()?;
        if kind == SparseProbe::Fit {
            if points.len() > self.fit_budget - self.samples {
                return Err(SparseError::Unusable);
            }
            self.samples += points.len();
        }
        self.visited.extend(points.iter().cloned());
        let mut rows = oracle(kind, points).map_err(SparseError::Oracle)?;
        check_cancelled()?;
        if rows.len() != points.len() {
            return Err(SparseError::Unusable);
        }
        for row in rows.iter_mut().flatten() {
            if row.values().any(|&v| v >= self.field.characteristic()) {
                return Err(SparseError::Unusable);
            }
            row.retain(|_, v| *v != 0);
        }
        Ok(rows)
    }
}

fn fit_columns<K: Ord + Clone>(
    field: Zp64,
    data: &[(u64, Sample<K>)],
    known: Option<&Degrees<K>>,
    radial: bool,
) -> Option<Fit<K>> {
    // The union includes both holdouts: a previously unseen key must also fit.
    // A known output may vanish on an entire direction. Its zero line must
    // still occupy the same grid columns as on the pilot.
    let keys: BTreeSet<_> = data
        .iter()
        .flat_map(|(_, row)| row.keys())
        .chain(known.into_iter().flat_map(BTreeMap::keys))
        .collect();
    let bound = (data.len() - 3) / 2;
    let mut fit = BTreeMap::new();
    let mut samples = Vec::with_capacity(data.len());
    for key in keys {
        check_cancelled().ok()?;
        let (n, d) = match known {
            Some(bounds) => *bounds.get(key)?,
            None => (bound, bound),
        };
        samples.clear();
        samples.extend(
            data.iter()
                .map(|(x, row)| (*x, row.get(key).copied().unwrap_or(0))),
        );
        let (x, y) = samples.pop()?;
        let check = samples.pop()?;
        let (mut num, mut den) =
            reconstruct_univariate_rational_zp64(field, &samples, n, d, check)?;
        let value = evaluate(field, &den, x);
        if value == 0 || evaluate(field, &num, x) != field.mul(y, value) {
            return None;
        }
        if radial {
            let inverse = field.inv(den[0])?;
            field.vec_mul_scalar_mod(&mut num, inverse);
            field.vec_mul_scalar_mod(&mut den, inverse);
        }
        fit.insert(key.clone(), (num, den));
    }
    Some(fit)
}

fn columns<K>(fit: Fit<K>) -> Vec<Vec<u64>> {
    fit.into_values().flat_map(|(n, d)| [n, d]).collect()
}

fn keyed<K: Ord>(keys: Vec<K>, image: PrimeRationalImage) -> BTreeMap<K, PrimeFunction> {
    let mut columns = image.into_columns().into_iter();
    keys.into_iter()
        .filter_map(|key| {
            let numerator = columns.next()?;
            let denominator = columns.next()?;
            (!numerator.is_empty()).then_some((
                key,
                PrimeFunction {
                    numerator,
                    denominator,
                },
            ))
        })
        .collect()
}
