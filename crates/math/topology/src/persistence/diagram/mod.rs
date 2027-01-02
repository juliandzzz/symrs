//! Graded barcodes and their matching distances.

mod matching;

use std::collections::BTreeMap;

use super::{FiltrationValue, compare};
use crate::{Result, TopologyError};
use matching::MatchingCosts;

/// A persistence class on `[birth, death)`, or `[birth, +∞)` if essential.
#[derive(Clone, Debug, PartialEq)]
pub struct PersistenceInterval<F> {
    pub(super) degree: usize,
    pub(super) birth: F,
    pub(super) death: Option<F>,
}

impl<F> PersistenceInterval<F> {
    pub fn degree(&self) -> usize {
        self.degree
    }

    pub fn birth(&self) -> &F {
        &self.birth
    }

    pub fn death(&self) -> Option<&F> {
        self.death.as_ref()
    }
}

/// A multiset of nonzero-length persistence intervals grouped by homological degree.
#[derive(Clone, Debug, PartialEq)]
pub struct PersistenceDiagram<F> {
    intervals: Vec<PersistenceInterval<F>>,
}

impl<F: FiltrationValue> PersistenceDiagram<F> {
    /// Constructs a diagram from `(degree, birth, death)` triples.
    /// `None` represents an essential interval. Zero-length intervals are omitted.
    ///
    /// # Errors
    /// Returns [`TopologyError::InvalidPersistenceInterval`] for a nonfinite/invalid
    /// endpoint or a death that precedes its birth.
    pub fn new(intervals: impl IntoIterator<Item = (usize, F, Option<F>)>) -> Result<Self> {
        let intervals = intervals
            .into_iter()
            .map(|(degree, birth, death)| {
                let birth = canonical_endpoint(birth)?;
                let death = death.map(canonical_endpoint).transpose()?;
                if death.as_ref().is_some_and(|end| end < &birth) {
                    return Err(TopologyError::InvalidPersistenceInterval);
                }
                Ok(PersistenceInterval {
                    degree,
                    birth,
                    death,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Self::from_intervals(intervals))
    }

    /// Intervals in ascending order of degree, birth and death (essential deaths last).
    pub fn intervals(&self) -> &[PersistenceInterval<F>] {
        &self.intervals
    }

    /// The intervals of one homological degree.
    pub fn in_degree(&self, degree: usize) -> &[PersistenceInterval<F>] {
        let start = self.intervals.partition_point(|bar| bar.degree < degree);
        let end = self.intervals.partition_point(|bar| bar.degree <= degree);
        &self.intervals[start..end]
    }

    pub(super) fn from_intervals(
        intervals: impl IntoIterator<Item = PersistenceInterval<F>>,
    ) -> Self {
        let mut intervals: Vec<_> = intervals
            .into_iter()
            .filter(|bar| bar.death.as_ref() != Some(&bar.birth))
            .collect();
        intervals.sort_unstable_by(|a, b| {
            a.degree
                .cmp(&b.degree)
                .then_with(|| compare(&a.birth, &b.birth))
                .then_with(|| match (&a.death, &b.death) {
                    (Some(a), Some(b)) => compare(a, b),
                    _ => a.death.is_none().cmp(&b.death.is_none()),
                })
        });
        Self { intervals }
    }
}

/// Bottleneck distance between graded diagrams, using the `L∞` ground cost.
/// Essential intervals match only essential intervals of the same degree. An
/// essential multiplicity mismatch returns `+∞`. Finite intervals may match the diagonal.
///
/// # Errors
/// Returns [`TopologyError::SizeOverflow`] if the finite matching problem is too large to allocate.
pub fn bottleneck_distance(
    left: &PersistenceDiagram<f64>,
    right: &PersistenceDiagram<f64>,
) -> Result<f64> {
    compare_diagrams(left, right, DiagramMetric::Bottleneck)
}

/// `p`-Wasserstein distance between graded diagrams with the `L∞` ground cost.
/// Finite intervals may match the diagonal. Essential intervals match only
/// essential intervals of the same degree, and mismatched counts return `+∞`.
/// Costs and the result are computed in `f64`; results above its range return `+∞`.
///
/// # Errors
/// Returns [`TopologyError::InvalidWassersteinOrder`] unless `order` is finite and at least one,
/// and [`TopologyError::SizeOverflow`] if the finite matching problem is too large to allocate.
pub fn wasserstein_distance(
    left: &PersistenceDiagram<f64>,
    right: &PersistenceDiagram<f64>,
    order: f64,
) -> Result<f64> {
    if !order.is_finite() || order < 1.0 {
        return Err(TopologyError::InvalidWassersteinOrder);
    }
    compare_diagrams(left, right, DiagramMetric::Wasserstein(order))
}

fn canonical_endpoint<F: FiltrationValue>(endpoint: F) -> Result<F> {
    endpoint
        .canonical()
        .ok_or(TopologyError::InvalidPersistenceInterval)
}

#[derive(Clone, Copy)]
enum DiagramMetric {
    Bottleneck,
    Wasserstein(f64),
}

#[derive(Default)]
struct Degree {
    finite: Vec<(f64, f64)>,
    essential: Vec<f64>,
}

fn compare_diagrams(
    left: &PersistenceDiagram<f64>,
    right: &PersistenceDiagram<f64>,
    metric: DiagramMetric,
) -> Result<f64> {
    let mut grades = BTreeMap::<usize, [Degree; 2]>::new();
    for (side, diagram) in [left, right].into_iter().enumerate() {
        for bar in diagram.intervals() {
            let grade = &mut grades.entry(bar.degree).or_default()[side];
            if let Some(death) = bar.death {
                grade.finite.push((bar.birth, death));
            } else {
                grade.essential.push(bar.birth);
            }
        }
    }
    if grades
        .values()
        .any(|[a, b]| a.essential.len() != b.essential.len())
    {
        return Ok(f64::INFINITY);
    }

    let mut distances = Vec::new();
    for [left, right] in grades.into_values() {
        // The birth sequences are sorted; monotone matching minimizes both norms on the line.
        distances.extend(
            left.essential
                .iter()
                .zip(&right.essential)
                .map(|(a, b)| (a - b).abs()),
        );
        let matching = MatchingCosts::new(&left.finite, &right.finite)?;
        let radius = matching.bottleneck()?;
        match metric {
            DiagramMetric::Bottleneck => distances.push(radius),
            DiagramMetric::Wasserstein(p) if radius > 0.0 => {
                distances.extend(matching.wasserstein_costs(radius, p)?);
            }
            DiagramMetric::Wasserstein(_) => {}
        }
    }
    let scale = distances.iter().copied().fold(0.0, f64::max);
    match metric {
        DiagramMetric::Wasserstein(p) if scale > 0.0 && scale.is_finite() => {
            let sum: f64 = distances.into_iter().map(|d| (d / scale).powf(p)).sum();
            Ok(scale * sum.powf(p.recip()))
        }
        _ => Ok(scale),
    }
}
