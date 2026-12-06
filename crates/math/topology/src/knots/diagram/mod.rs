//! Signed planar diagrams and the circle decompositions of their resolutions.

use std::collections::BTreeMap;

use crate::{Result, TopologyError};

use super::{KnotsLimits, check_limit};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CrossingSign {
    Positive,
    Negative,
}

/// A crossing in signed PD notation, with oriented arcs ordered
/// `[incoming under, incoming over, outgoing under, outgoing over]`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct PdCrossing {
    sign: CrossingSign,
    arcs: [usize; 4],
}

impl PdCrossing {
    pub const fn new(sign: CrossingSign, arcs: [usize; 4]) -> Self {
        Self { sign, arcs }
    }

    pub const fn into_signed_arcs(self) -> (CrossingSign, [usize; 4]) {
        (self.sign, self.arcs)
    }
}

/// A nonempty planar oriented link diagram. The crossing order labels cube directions.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct LinkDiagram {
    signs: Vec<CrossingSign>,
    arcs: Vec<usize>,
    free_circles: usize,
}

impl LinkDiagram {
    /// Each label must occur exactly once incoming and once outgoing. The signed
    /// rotation system must have genus zero on every projection component.
    pub fn from_pd(crossings: &[PdCrossing], free_circles: usize) -> Result<Self> {
        if crossings.is_empty() && free_circles == 0 {
            return Err(TopologyError::InvalidLinkDiagram);
        }
        let ports = crossings
            .len()
            .checked_mul(4)
            .ok_or(TopologyError::SizeOverflow)?;
        let mut labels = BTreeMap::<usize, [Option<usize>; 2]>::new();
        for (crossing, pd) in crossings.iter().enumerate() {
            for (slot, &label) in pd.arcs.iter().enumerate() {
                if labels.entry(label).or_default()[slot / 2]
                    .replace(4 * crossing + slot)
                    .is_some()
                {
                    return Err(TopologyError::InvalidLinkDiagram);
                }
            }
        }
        let mut arcs = vec![0; ports];
        for pair in labels.into_values() {
            let [Some(incoming), Some(outgoing)] = pair else {
                return Err(TopologyError::InvalidLinkDiagram);
            };
            arcs[incoming] = outgoing;
            arcs[outgoing] = incoming;
        }
        let result = Self {
            signs: crossings.iter().map(|pd| pd.sign).collect(),
            arcs,
            free_circles,
        };
        if !result.is_planar() {
            return Err(TopologyError::NonPlanarLinkDiagram);
        }
        Ok(result)
    }

    pub fn crossing_count(&self) -> usize {
        self.signs.len()
    }

    /// Number of components that do not meet a crossing.
    pub const fn free_circles(&self) -> usize {
        self.free_circles
    }

    /// Returns signed PD data with canonical arc labels.
    pub fn pd_code(&self) -> Vec<PdCrossing> {
        self.signs
            .iter()
            .enumerate()
            .map(|(i, &sign)| {
                let port = 4 * i;
                PdCrossing::new(
                    sign,
                    [port, port + 1, self.arcs[port + 2], self.arcs[port + 3]],
                )
            })
            .collect()
    }

    pub fn writhe(&self) -> i64 {
        let (positive, negative) = self.sign_counts();
        positive as i64 - negative as i64
    }

    pub(super) fn sign(&self, crossing: usize) -> CrossingSign {
        self.signs[crossing]
    }

    pub(super) fn sign_counts(&self) -> (usize, usize) {
        let positive = self
            .signs
            .iter()
            .filter(|&&s| s == CrossingSign::Positive)
            .count();
        (positive, self.signs.len() - positive)
    }

    pub(super) fn downstream(&self, strand: usize) -> usize {
        let incoming = self.arcs[4 * (strand / 2) + 2 + strand % 2];
        2 * (incoming / 4) + incoming % 4
    }

    pub(super) fn checked_cube_size(&self, limits: KnotsLimits) -> Result<usize> {
        let count = self.crossing_count();
        check_limit(
            "crossings",
            count,
            limits.max_crossings.min(usize::BITS as usize - 1),
        )?;
        Ok(1 << count)
    }

    pub(super) fn resolve(&self, state: usize) -> Result<Resolution> {
        let mut circles = self.free_circles;
        let mut labels = vec![usize::MAX; self.arcs.len()];
        for start in 0..labels.len() {
            if labels[start] != usize::MAX {
                continue;
            }
            let mut port = start;
            loop {
                let crossing = port / 4;
                let bit = state >> crossing & 1 != 0;
                let oriented = bit == (self.sign(crossing) == CrossingSign::Negative);
                let local = port ^ if oriented { 3 } else { 1 };
                labels[port] = circles;
                labels[local] = circles;
                port = self.arcs[local];
                if port == start {
                    break;
                }
            }
            circles = circles.checked_add(1).ok_or(TopologyError::SizeOverflow)?;
        }
        Ok(Resolution { circles, labels })
    }

    fn is_planar(&self) -> bool {
        let mut seen = vec![false; self.arcs.len()];
        let mut faces = 0;
        for start in 0..seen.len() {
            if seen[start] {
                continue;
            }
            faces += 1;
            let mut port = start;
            while !seen[port] {
                seen[port] = true;
                let adjacent = self.arcs[port];
                let step = if self.sign(adjacent / 4) == CrossingSign::Positive {
                    3
                } else {
                    1
                };
                port = (adjacent & !3) + ((adjacent + step) & 3);
            }
        }
        faces == self.crossing_count() + 2 * self.projection_components()
    }

    fn projection_components(&self) -> usize {
        let mut seen = vec![false; self.crossing_count()];
        let mut todo = Vec::new();
        let mut components = 0;
        for start in 0..seen.len() {
            if std::mem::replace(&mut seen[start], true) {
                continue;
            }
            components += 1;
            todo.push(start);
            while let Some(crossing) = todo.pop() {
                for &port in &self.arcs[4 * crossing..4 * crossing + 4] {
                    let next = port / 4;
                    if !std::mem::replace(&mut seen[next], true) {
                        todo.push(next);
                    }
                }
            }
        }
        components
    }
}

pub(super) struct Resolution {
    circles: usize,
    labels: Vec<usize>,
}

impl Resolution {
    pub(super) fn circles(&self) -> usize {
        self.circles
    }

    pub(super) fn saddle_to(&self, target: &Self, crossing: usize) -> Saddle {
        let ports = 4 * crossing..4 * crossing + 4;
        let source = self.distinct_at(ports.clone());
        let destination = target.distinct_at(ports);
        let mut preserved = vec![None; self.circles];
        let free = self.labels.iter().copied().min().unwrap_or(self.circles);
        for (i, label) in preserved.iter_mut().take(free).enumerate() {
            *label = Some(i);
        }
        for (&before, &after) in self.labels.iter().zip(&target.labels) {
            if !source.contains(&before) {
                preserved[before] = Some(after);
            }
        }
        Saddle {
            source,
            destination,
            preserved,
        }
    }

    fn distinct_at(&self, ports: std::ops::Range<usize>) -> Vec<usize> {
        let mut circles = self.labels[ports].to_vec();
        circles.sort_unstable();
        circles.dedup();
        circles
    }
}

/// A saddle with the two affected local circle sets and a bijection on the rest.
pub(super) struct Saddle {
    source: Vec<usize>,
    destination: Vec<usize>,
    preserved: Vec<Option<usize>>,
}

impl Saddle {
    /// Nonzero summands of the Frobenius saddle, with a set bit denoting X.
    pub(super) fn image(&self, labels: usize) -> [Option<usize>; 2] {
        let is_x = |i: usize| (labels >> i) & 1;
        let rest = self
            .preserved
            .iter()
            .enumerate()
            .filter_map(|(i, j)| j.map(|j| is_x(i) << j))
            .fold(0, |mask, bit| mask | bit);
        match (self.source.as_slice(), self.destination.as_slice()) {
            (&[a, b], &[c]) => {
                let x = is_x(a) + is_x(b);
                [(x < 2).then_some(rest | ((x & 1) << c)), None]
            }
            (&[a], &[b, c]) if is_x(a) == 1 => [Some(rest | (1 << b) | (1 << c)), None],
            (&[_], &[b, c]) => [Some(rest | (1 << b)), Some(rest | (1 << c))],
            _ => unreachable!("a planar saddle either merges or splits circles"),
        }
    }
}
