use std::collections::VecDeque;

use num_rational::BigRational;
use num_traits::Zero;

use super::model::{FlowEdge, FlowError, FlowLimits, FlowResource};

pub(super) struct ResidualOptimum {
    pub(super) edge_flows: Vec<BigRational>,
    pub(super) source_side: Vec<bool>,
    pub(super) potentials: Vec<BigRational>,
}

pub(super) struct Residual {
    arcs: Vec<Arc>,
    outgoing: Vec<Vec<usize>>,
    augmentations: usize,
    limits: FlowLimits,
}

struct Arc {
    from: usize,
    to: usize,
    capacity: BigRational,
    cost: BigRational,
}

enum ResidualOptimality {
    NegativeCycle(Vec<usize>),
    Potentials(Vec<BigRational>),
}

impl Residual {
    pub(super) fn optimize(
        vertices: usize,
        edges: &[FlowEdge],
        source: usize,
        sink: usize,
        limits: FlowLimits,
    ) -> Result<ResidualOptimum, FlowError> {
        let mut residual = Self::new(vertices, edges, limits);
        residual.maximize(source, sink)?;
        let potentials = residual.minimize_cost()?;
        let (source_side, _) = residual.breadth_first(source);
        let edge_flows = residual
            .arcs
            .into_iter()
            .skip(1)
            .step_by(2)
            .map(|arc| arc.capacity)
            .collect();
        Ok(ResidualOptimum {
            edge_flows,
            source_side,
            potentials,
        })
    }

    fn maximize(&mut self, source: usize, sink: usize) -> Result<(), FlowError> {
        loop {
            let (seen, predecessors) = self.breadth_first(source);
            if !seen[sink] {
                return Ok(());
            }
            let mut path = Vec::new();
            let mut vertex = sink;
            while vertex != source {
                let arc = predecessors[vertex].expect("BFS recorded the path from the source");
                path.push(arc);
                vertex = self.arcs[arc].from;
            }
            self.augment(&path)?;
        }
    }

    fn minimize_cost(&mut self) -> Result<Vec<BigRational>, FlowError> {
        loop {
            match self.bellman_ford()? {
                ResidualOptimality::NegativeCycle(cycle) => self.augment(&cycle)?,
                ResidualOptimality::Potentials(potentials) => return Ok(potentials),
            }
        }
    }

    fn new(vertices: usize, edges: &[FlowEdge], limits: FlowLimits) -> Self {
        let mut arcs = Vec::with_capacity(edges.len() * 2);
        let mut outgoing = vec![Vec::new(); vertices];
        for edge in edges {
            let index = arcs.len();
            outgoing[edge.from].push(index);
            outgoing[edge.to].push(index + 1);
            arcs.push(Arc {
                from: edge.from,
                to: edge.to,
                capacity: edge.capacity.clone(),
                cost: edge.cost.clone(),
            });
            arcs.push(Arc {
                from: edge.to,
                to: edge.from,
                capacity: BigRational::zero(),
                cost: -&edge.cost,
            });
        }
        Self {
            arcs,
            outgoing,
            augmentations: 0,
            limits,
        }
    }

    fn breadth_first(&self, source: usize) -> (Vec<bool>, Vec<Option<usize>>) {
        let mut seen = vec![false; self.outgoing.len()];
        let mut predecessors = vec![None; self.outgoing.len()];
        seen[source] = true;
        let mut queue = VecDeque::from([source]);
        while let Some(vertex) = queue.pop_front() {
            for &index in &self.outgoing[vertex] {
                let arc = &self.arcs[index];
                if !seen[arc.to] && !arc.capacity.is_zero() {
                    seen[arc.to] = true;
                    predecessors[arc.to] = Some(index);
                    queue.push_back(arc.to);
                }
            }
        }
        (seen, predecessors)
    }

    fn augment(&mut self, arcs: &[usize]) -> Result<(), FlowError> {
        if self.augmentations == self.limits.max_augmentations {
            return Err(FlowError::limit(
                FlowResource::Augmentations,
                self.limits.max_augmentations,
            ));
        }
        let amount = arcs
            .iter()
            .map(|&index| &self.arcs[index].capacity)
            .min()
            .expect("a path or cycle is nonempty")
            .clone();
        for &index in arcs {
            let forward = &mut self.arcs[index].capacity;
            *forward = self.limits.checked(&*forward - &amount)?;
            let reverse = &mut self.arcs[index ^ 1].capacity;
            *reverse = self.limits.checked(&*reverse + &amount)?;
        }
        self.augmentations += 1;
        Ok(())
    }

    fn bellman_ford(&self) -> Result<ResidualOptimality, FlowError> {
        let vertices = self.outgoing.len();
        // Zero initialization is equivalent to a super-source reaching every component.
        let mut distance = vec![BigRational::zero(); vertices];
        let mut predecessors = vec![None; vertices];
        let mut last = None;
        for _ in 0..vertices {
            last = None;
            for (index, arc) in self
                .arcs
                .iter()
                .enumerate()
                .filter(|(_, arc)| !arc.capacity.is_zero())
            {
                let proposed = self.limits.checked(&distance[arc.from] + &arc.cost)?;
                if proposed < distance[arc.to] {
                    distance[arc.to] = proposed;
                    predecessors[arc.to] = Some(index);
                    last = Some(arc.to);
                }
            }
            if last.is_none() {
                return Ok(ResidualOptimality::Potentials(distance));
            }
        }
        let mut vertex = last.expect("relaxation on the last pass reaches a negative cycle");
        for _ in 0..vertices {
            vertex =
                self.arcs[predecessors[vertex].expect("negative cycle predecessor chain")].from;
        }
        let start = vertex;
        let mut cycle = Vec::new();
        loop {
            let edge = predecessors[vertex].expect("negative cycle predecessor");
            cycle.push(edge);
            vertex = self.arcs[edge].from;
            if vertex == start {
                return Ok(ResidualOptimality::NegativeCycle(cycle));
            }
        }
    }
}
