//! Exact directed maximum flow and minimum-cut certificates.

use std::alloc::Layout;
use std::collections::VecDeque;

use num_bigint::{BigInt, Sign};
use num_traits::Zero;

use crate::{Result, TcsError, TcsLimits};
use symrs_core::WorkGuard;

/// An independently capacitated directed arc, addressed by its input index.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FlowArc {
    pub from: usize,
    pub to: usize,
    pub capacity: BigInt,
}

impl FlowArc {
    pub fn new(from: usize, to: usize, capacity: impl Into<BigInt>) -> Self {
        Self {
            from,
            to,
            capacity: capacity.into(),
        }
    }
}

/// A feasible flow and an equal-capacity source–sink cut.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FlowCertificate {
    /// Net flow out of the source.
    pub value: BigInt,
    /// Flow in input arc order, including arcs with zero flow.
    pub arc_flows: Vec<BigInt>,
    /// Membership in the source side, in vertex order.
    pub source_side: Vec<bool>,
}

impl FlowCertificate {
    /// Check capacity bounds, flow conservation, terminal balances, and cut equality
    /// without running a maximum-flow algorithm.
    ///
    /// # Errors
    /// Returns an error for an invalid network, excessive resource use, or a malformed
    /// or suboptimal certificate.
    pub fn verify(
        &self,
        order: usize,
        arcs: &[FlowArc],
        source: usize,
        sink: usize,
        limits: TcsLimits,
    ) -> Result<()> {
        let mut work = FlowWork::for_network(order, arcs, source, sink, limits)?;
        if self.arc_flows.len() != arcs.len()
            || self.source_side.len() != order
            || !self.source_side[source]
            || self.source_side[sink]
        {
            return Err(TcsError::InvalidCertificate("flow or cut shape"));
        }
        work.charge_arithmetic(arcs.len())?;
        let mut net_out = vec![BigInt::zero(); order];
        let mut cut = BigInt::zero();
        for (arc, flow) in arcs.iter().zip(&self.arc_flows) {
            if flow.sign() == Sign::Minus || flow > &arc.capacity {
                return Err(TcsError::InvalidCertificate("arc flow outside capacity"));
            }
            net_out[arc.from] += flow;
            net_out[arc.to] -= flow;
            if self.source_side[arc.from] && !self.source_side[arc.to] {
                cut += &arc.capacity;
            }
        }
        if cut != self.value
            || net_out[source] != self.value
            || net_out[sink] != -cut
            || net_out
                .iter()
                .enumerate()
                .any(|(v, net)| v != source && v != sink && !net.is_zero())
        {
            return Err(TcsError::InvalidCertificate("flow balance or cut value"));
        }
        Ok(())
    }
}

/// Compute a maximum integral flow by Edmonds–Karp, with a matching minimum cut.
///
/// Vertices are indexed by `0..order`. Parallel arcs, opposite arcs, and loops
/// are allowed. Each arc has an exact, nonnegative capacity.
/// Work accounts for residual searches and exact arithmetic, using the magnitude
/// of the largest possible sum of capacities to bound the cost of arithmetic.
///
/// # Errors
/// Returns an error if terminals are not distinct vertices, an arc is out of
/// range or has negative capacity, or the network or computation exceeds `limits`.
pub fn max_flow(
    order: usize,
    arcs: &[FlowArc],
    source: usize,
    sink: usize,
    limits: TcsLimits,
) -> Result<FlowCertificate> {
    let mut work = FlowWork::for_network(order, arcs, source, sink, limits)?;
    work.charge_arithmetic(arcs.len())?;
    let mut residual = ResidualNetwork::new(order, arcs);
    let mut value = BigInt::zero();
    let source_side = loop {
        let predecessor = residual.search(source, sink, &mut work)?;
        if predecessor[sink].is_none() {
            break predecessor
                .into_iter()
                .enumerate()
                .map(|(v, p)| v == source || p.is_some())
                .collect();
        }
        value += residual.augment(source, sink, &predecessor, &mut work)?;
    };
    Ok(FlowCertificate {
        value,
        arc_flows: residual.into_flows(),
        source_side,
    })
}

struct ResidualNetwork {
    outgoing: Vec<Vec<usize>>,
    // Each input arc owns consecutive forward and reverse entries, including loops.
    arcs: Vec<ResidualArc>,
}

struct ResidualArc {
    to: usize,
    capacity: BigInt,
}

impl ResidualNetwork {
    fn new(order: usize, arcs: &[FlowArc]) -> Self {
        let mut residual = Self {
            outgoing: vec![Vec::new(); order],
            arcs: Vec::with_capacity(2 * arcs.len()),
        };
        for arc in arcs {
            let id = residual.arcs.len();
            residual.outgoing[arc.from].push(id);
            residual.outgoing[arc.to].push(id + 1);
            residual.arcs.push(ResidualArc {
                to: arc.to,
                capacity: arc.capacity.clone(),
            });
            residual.arcs.push(ResidualArc {
                to: arc.from,
                capacity: BigInt::zero(),
            });
        }
        residual
    }

    fn into_flows(self) -> Vec<BigInt> {
        self.arcs
            .into_iter()
            .skip(1)
            .step_by(2)
            .map(|reverse| reverse.capacity)
            .collect()
    }

    fn search(
        &self,
        source: usize,
        sink: usize,
        work: &mut FlowWork,
    ) -> Result<Vec<Option<usize>>> {
        work.charge_traversal(self.outgoing.len())?;
        let mut predecessor = vec![None; self.outgoing.len()];
        let mut queue = VecDeque::from([source]);
        while let Some(u) = queue.pop_front() {
            work.charge_traversal(self.outgoing[u].len())?;
            for &id in &self.outgoing[u] {
                let arc = &self.arcs[id];
                if arc.to != source && predecessor[arc.to].is_none() && !arc.capacity.is_zero() {
                    predecessor[arc.to] = Some(id);
                    if arc.to == sink {
                        return Ok(predecessor);
                    }
                    queue.push_back(arc.to);
                }
            }
        }
        Ok(predecessor)
    }

    fn augment(
        &mut self,
        source: usize,
        sink: usize,
        predecessor: &[Option<usize>],
        work: &mut FlowWork,
    ) -> Result<BigInt> {
        let mut v = sink;
        let mut bottleneck = &self.arcs[predecessor[sink].expect("sink is reachable")].capacity;
        while v != source {
            work.charge_arithmetic(1)?;
            let id = predecessor[v].expect("path vertices have predecessors");
            bottleneck = bottleneck.min(&self.arcs[id].capacity);
            v = self.arcs[id ^ 1].to;
        }
        let bottleneck = bottleneck.clone();
        v = sink;
        while v != source {
            let id = predecessor[v].expect("path vertices have predecessors");
            self.arcs[id].capacity -= &bottleneck;
            self.arcs[id ^ 1].capacity += &bottleneck;
            v = self.arcs[id ^ 1].to;
        }
        Ok(bottleneck)
    }
}

struct FlowWork {
    work: WorkGuard,
    value_words: usize,
}

impl FlowWork {
    fn for_network(
        order: usize,
        arcs: &[FlowArc],
        source: usize,
        sink: usize,
        limits: TcsLimits,
    ) -> Result<Self> {
        if source >= order || sink >= order || source == sink {
            return Err(TcsError::InvalidInput("distinct flow terminals in range"));
        }
        let residual_arcs = arcs
            .len()
            .checked_mul(2)
            .ok_or(TcsError::LimitExceeded("flow network size"))?;
        let states = order
            .checked_add(residual_arcs)
            .ok_or(TcsError::LimitExceeded("flow network size"))?;
        limits.require_states(states)?;
        let mut work = limits.work_guard();
        work.charge(states)?;
        Layout::array::<BigInt>(order)
            .and_then(|_| Layout::array::<ResidualArc>(residual_arcs))
            .map_err(|_| TcsError::LimitExceeded("flow allocation size"))?;
        let mut max_bits = 0;
        for arc in arcs {
            if arc.from >= order || arc.to >= order {
                return Err(TcsError::InvalidInput("flow arc endpoint out of range"));
            }
            if arc.capacity.sign() == Sign::Minus {
                return Err(TcsError::InvalidInput("negative arc capacity"));
            }
            max_bits = max_bits.max(arc.capacity.bits());
        }
        let count_bits = u64::from(usize::BITS - arcs.len().leading_zeros());
        let words = max_bits
            .checked_add(count_bits)
            .and_then(|bits| usize::try_from(bits.div_ceil(u64::from(usize::BITS))).ok())
            .ok_or(TcsError::LimitExceeded("flow capacity size"))?;
        Ok(Self {
            work,
            value_words: words.max(1),
        })
    }

    fn charge_traversal(&mut self, items: usize) -> Result<()> {
        self.work.charge(items).map_err(Into::into)
    }

    fn charge_arithmetic(&mut self, operations: usize) -> Result<()> {
        let units = operations
            .checked_mul(self.value_words)
            .ok_or(TcsError::LimitExceeded("flow arithmetic work"))?;
        self.work.charge(units).map_err(Into::into)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exact_parallel_arcs_and_noncontributing_arcs() {
        let huge = BigInt::from(1u8) << 130usize;
        let arcs = [
            FlowArc::new(0, 1, u64::MAX),
            FlowArc::new(0, 1, huge.clone()),
            FlowArc::new(1, 0, huge.clone()),
            FlowArc::new(1, 1, huge.clone()),
            FlowArc::new(0, 1, 0),
        ];
        let limits = TcsLimits::default();
        let result = max_flow(2, &arcs, 0, 1, limits).unwrap();
        assert_eq!(result.value, &huge + u64::MAX);
        assert_eq!(
            result.arc_flows,
            [u64::MAX.into(), huge, 0.into(), 0.into(), 0.into()],
        );
        assert_eq!(result.source_side, [true, false]);
        result.verify(2, &arcs, 0, 1, limits).unwrap();
    }

    #[test]
    fn reverse_residual_arc_repairs_first_augmentation() {
        let arcs = [(0, 1), (0, 2), (1, 3), (1, 4), (2, 3), (3, 5), (4, 5)]
            .map(|(u, v)| FlowArc::new(u, v, 1));
        let limits = TcsLimits::default();
        let result = max_flow(6, &arcs, 0, 5, limits).unwrap();
        assert_eq!(result.value, 2.into());
        assert!(result.arc_flows[2].is_zero());
        result.verify(6, &arcs, 0, 5, limits).unwrap();
    }

    #[test]
    fn verifier_rejects_bad_flows_and_cuts() {
        let arcs = [(0, 1), (1, 2)].map(|(u, v)| FlowArc::new(u, v, 2));
        let limits = TcsLimits::default();
        let result = max_flow(3, &arcs, 0, 2, limits).unwrap();
        let forged = [
            FlowCertificate {
                arc_flows: vec![3.into(), 2.into()],
                ..result.clone()
            },
            FlowCertificate {
                arc_flows: vec![2.into(), 1.into()],
                ..result.clone()
            },
            FlowCertificate {
                value: 1.into(),
                arc_flows: vec![1.into(); 2],
                ..result.clone()
            },
            FlowCertificate {
                source_side: vec![false, true, true],
                ..result
            },
        ];
        for certificate in forged {
            assert!(matches!(
                certificate.verify(3, &arcs, 0, 2, limits),
                Err(TcsError::InvalidCertificate(_))
            ));
        }
    }

    #[test]
    fn validates_terminals_arcs_and_budgets() {
        let limits = TcsLimits::default();
        assert!(matches!(
            max_flow(2, &[], 0, 0, limits),
            Err(TcsError::InvalidInput(_))
        ));
        assert!(matches!(
            max_flow(2, &[], 0, 2, limits),
            Err(TcsError::InvalidInput(_))
        ));
        for arc in [FlowArc::new(0, 2, 1), FlowArc::new(0, 1, -1)] {
            assert!(matches!(
                max_flow(2, &[arc], 0, 1, limits),
                Err(TcsError::InvalidInput(_))
            ));
        }
        let huge = BigInt::from(1u8) << 4096usize;
        let arcs = [FlowArc::new(0, 1, huge)];
        let result = max_flow(2, &arcs, 0, 1, limits).unwrap();
        assert!(matches!(
            max_flow(2, &arcs, 0, 1, limits.with_max_states(3)),
            Err(TcsError::LimitExceeded(_))
        ));
        let low_work = limits.with_max_work(32);
        assert!(matches!(
            max_flow(2, &arcs, 0, 1, low_work),
            Err(TcsError::LimitExceeded(_))
        ));
        assert!(matches!(
            result.verify(2, &arcs, 0, 1, low_work),
            Err(TcsError::LimitExceeded(_))
        ));
        let unlimited = limits.with_max_states(usize::MAX).with_max_work(usize::MAX);
        assert!(matches!(
            max_flow(usize::MAX, &[], 0, 1, unlimited),
            Err(TcsError::LimitExceeded("flow allocation size"))
        ));
    }

    #[test]
    fn all_directed_graphs_on_four_vertices_match_cut_enumeration() {
        let limits = TcsLimits::default();
        let endpoints: Vec<_> = (0..4)
            .flat_map(|u| (0..4).filter(move |&v| u != v).map(move |v| (u, v)))
            .collect();
        for mask in 0..(1 << endpoints.len()) {
            let arcs: Vec<_> = endpoints
                .iter()
                .enumerate()
                .filter(|(i, _)| mask & (1 << i) != 0)
                .map(|(i, &(u, v))| FlowArc::new(u, v, 1 + i % 3))
                .collect();
            let min_cut: BigInt = [1, 3, 5, 7]
                .into_iter()
                .map(|side| {
                    arcs.iter()
                        .filter(|arc| side & (1 << arc.from) != 0 && side & (1 << arc.to) == 0)
                        .map(|arc| &arc.capacity)
                        .sum()
                })
                .min()
                .unwrap();
            let certificate = max_flow(4, &arcs, 0, 3, limits).unwrap();
            assert_eq!(certificate.value, min_cut, "arc mask {mask:#x}");
            certificate.verify(4, &arcs, 0, 3, limits).unwrap();
        }
    }
}
