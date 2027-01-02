//! Structural classification of the labeled multigraph of hadron vertices.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

/// The operator furnishing a field.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Side {
    Sink,
    Source,
}

impl Side {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Sink => "sink",
            Self::Source => "source",
        }
    }
}

/// A named hadron vertex, qualified by its operator side.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Vertex {
    pub(super) side: Side,
    pub(super) label: Arc<str>,
}

impl Vertex {
    pub fn side(&self) -> Side {
        self.side
    }
    pub fn label(&self) -> &str {
        &self.label
    }
}

/// Flavor on a propagator after the optional isospin-degeneracy substitution.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub enum PropagatorFlavor {
    Exact(Arc<str>),
    Light,
}

impl PropagatorFlavor {
    pub fn label(&self) -> &str {
        match self {
            Self::Exact(name) => name,
            Self::Light => "light",
        }
    }
}

/// Labels are descriptive, never used to assign a Wick sign. Special four-vertex
/// labels require exactly two bilinears per side.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Topology {
    Scalar,
    Connected,
    Disconnected,
    Direct,
    Crossed,
    Box,
    Rectangle,
    Vacuum,
}

impl Topology {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Scalar => "scalar",
            Self::Connected => "connected",
            Self::Disconnected => "disconnected",
            Self::Direct => "direct",
            Self::Crossed => "crossed",
            Self::Box => "box",
            Self::Rectangle => "rectangle",
            Self::Vacuum => "vacuum",
        }
    }

    pub const fn connected(self) -> bool {
        matches!(self, Self::Connected | Self::Box | Self::Rectangle)
    }
}

pub(super) fn classify<'a>(
    edges: impl Iterator<Item = (&'a Vertex, &'a Vertex, &'a PropagatorFlavor)>,
) -> Topology {
    let edges: Vec<_> = edges.map(|(q, bar, _)| (q, bar)).collect();
    let Some(&(start, _)) = edges.first() else {
        return Topology::Scalar;
    };
    let mut degree = BTreeMap::<_, (usize, usize)>::new();
    for &(q, bar) in &edges {
        degree.entry(q).or_default().0 += 1;
        degree.entry(bar).or_default().1 += 1;
    }
    let connected = reaches_all(start, &edges, degree.len());
    if degree.len() == 4
        && degree.values().all(|d| *d == (1, 1))
        && degree.keys().filter(|v| v.side == Side::Sink).count() == 2
    {
        let same_side = edges.iter().filter(|(q, bar)| q.side == bar.side).count();
        let self_loops = edges.iter().any(|(q, bar)| q == bar);
        match (connected, same_side) {
            (true, 0) => return Topology::Box,
            (true, 2) => return Topology::Rectangle,
            (false, 4) if !self_loops => return Topology::Vacuum,
            (false, 0) => {
                let same_label = edges.iter().filter(|(q, bar)| q.label == bar.label).count();
                let labels_match = degree.keys().filter(|v| v.side == Side::Sink).all(|v| {
                    degree.contains_key(&Vertex {
                        side: Side::Source,
                        label: v.label.clone(),
                    })
                });
                if same_label == 4 {
                    return Topology::Direct;
                }
                if labels_match && same_label == 0 {
                    return Topology::Crossed;
                }
            }
            _ => {}
        }
    }
    if connected {
        Topology::Connected
    } else {
        Topology::Disconnected
    }
}

fn reaches_all<'a>(start: &'a Vertex, edges: &[(&'a Vertex, &'a Vertex)], order: usize) -> bool {
    let mut seen = BTreeSet::from([start]);
    let mut queue = vec![start];
    while let Some(current) = queue.pop() {
        for &(q, bar) in edges {
            let next = if q == current {
                bar
            } else if bar == current {
                q
            } else {
                continue;
            };
            if seen.insert(next) {
                queue.push(next);
            }
        }
    }
    seen.len() == order
}
