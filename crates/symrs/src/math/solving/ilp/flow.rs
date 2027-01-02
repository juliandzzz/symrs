//! Exact minimum-cost maximum flow on a finite directed network.

use std::collections::VecDeque;

use num_rational::BigRational;
use num_traits::{Signed, Zero};
use thiserror::Error;

/// A maximum flow, matching cut, and a dual certificate of its minimum cost.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct FlowOptimality {
    /// The flow on each edge in input order.
    pub edge_flows: Vec<BigRational>,
    /// The net flow from the source to the sink.
    pub value: BigRational,
    /// The total cost, including every circulation.
    pub cost: BigRational,
    /// The source side of a cut whose capacity equals `value`.
    pub source_side: Vec<bool>,
    /// Vertex potentials defining reduced costs `cost + potential[from] - potential[to]`.
    pub potentials: Vec<BigRational>,
    /// The certified lower bound on the cost of any flow of the reported value.
    pub cost_lower_bound: BigRational,
}

/// A directed edge; parallel edges and self-loops are allowed.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct FlowEdge {
    /// The tail vertex.
    pub from: usize,
    /// The head vertex.
    pub to: usize,
    /// The finite nonnegative capacity.
    pub capacity: BigRational,
    /// The (possibly negative) cost per unit of flow.
    pub cost: BigRational,
}

/// A finite directed network with distinct terminals and exact rational edge data.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct FlowNetwork {
    vertices: usize,
    source: usize,
    sink: usize,
    edges: Vec<FlowEdge>,
}

impl FlowNetwork {
    /// Constructs a network whose vertices are numbered from `0` to `vertices - 1`.
    ///
    /// # Errors
    /// Returns an error for invalid terminals, out-of-range endpoints, or negative capacities.
    pub fn new(
        vertices: usize,
        source: usize,
        sink: usize,
        edges: Vec<FlowEdge>,
    ) -> Result<Self, FlowError> {
        if source == sink || source >= vertices || sink >= vertices {
            return Err(FlowError::InvalidTerminals);
        }
        for (index, edge) in edges.iter().enumerate() {
            if edge.from >= vertices || edge.to >= vertices {
                return Err(FlowError::InvalidEndpoint(index));
            }
            if edge.capacity.is_negative() {
                return Err(FlowError::NegativeCapacity(index));
            }
        }
        Ok(Self {
            vertices,
            source,
            sink,
            edges,
        })
    }

    fn check(&self, limits: FlowLimits) -> Result<(), FlowError> {
        crate::check_cancelled()?;
        if self.vertices > limits.max_vertices {
            return Err(FlowError::limit(
                FlowResource::Vertices,
                limits.max_vertices,
            ));
        }
        if self.edges.len() > limits.max_edges {
            return Err(FlowError::limit(FlowResource::Edges, limits.max_edges));
        }
        for edge in &self.edges {
            limits.check_coefficient(&edge.capacity)?;
            limits.check_coefficient(&edge.cost)?;
        }
        Ok(())
    }

    /// Computes a minimum-cost maximum flow with the default finite limits.
    ///
    /// # Errors
    /// Returns an error when the exact flow computation exceeds its resource limits.
    pub fn solve(&self) -> Result<FlowOptimality, FlowError> {
        self.solve_with_limits(FlowLimits::default())
    }

    /// Runs Edmonds–Karp, then cancels negative-cost residual cycles anywhere in the network.
    ///
    /// # Errors
    /// Returns an error when the exact flow computation exceeds the supplied limits.
    pub fn solve_with_limits(&self, limits: FlowLimits) -> Result<FlowOptimality, FlowError> {
        self.check(limits)?;
        let ResidualOptimum {
            edge_flows,
            source_side,
            potentials,
        } = Residual::optimize(self.vertices, &self.edges, self.source, self.sink, limits)?;
        let (balance, cost) = self.measure(&edge_flows, limits)?;
        let value = balance[self.source].clone();
        let cost_lower_bound = self.dual_bound(&potentials, &value, limits)?;
        Ok(FlowOptimality {
            edge_flows,
            value,
            cost,
            source_side,
            potentials,
            cost_lower_bound,
        })
    }

    /// Checks feasibility, max-flow/min-cut equality, and fixed-value cost duality.
    ///
    /// # Errors
    /// Returns an error when verification exceeds the supplied dimension or arithmetic limits.
    pub fn verify_outcome(
        &self,
        outcome: &FlowOptimality,
        limits: FlowLimits,
    ) -> Result<bool, FlowError> {
        self.check(limits)?;
        if outcome.edge_flows.len() != self.edges.len()
            || outcome.source_side.len() != self.vertices
            || outcome.potentials.len() != self.vertices
            || !outcome.source_side[self.source]
            || outcome.source_side[self.sink]
            || outcome.value.is_negative()
        {
            return Ok(false);
        }
        for (flow, edge) in outcome.edge_flows.iter().zip(&self.edges) {
            limits.check_coefficient(flow)?;
            if flow.is_negative() || flow > &edge.capacity {
                return Ok(false);
            }
        }
        for potential in &outcome.potentials {
            limits.check_coefficient(potential)?;
        }
        let (balance, cost) = self.measure(&outcome.edge_flows, limits)?;
        if cost != outcome.cost
            || balance[self.source] != outcome.value
            || balance[self.sink] != -&outcome.value
            || balance
                .iter()
                .enumerate()
                .any(|(vertex, net)| vertex != self.source && vertex != self.sink && !net.is_zero())
        {
            return Ok(false);
        }
        let cut = self
            .edges
            .iter()
            .filter(|edge| outcome.source_side[edge.from] && !outcome.source_side[edge.to])
            .try_fold(BigRational::zero(), |sum, edge| {
                limits.checked(sum + &edge.capacity)
            })?;
        let dual = self.dual_bound(&outcome.potentials, &outcome.value, limits)?;
        Ok(cut == outcome.value && dual == outcome.cost_lower_bound && dual == cost)
    }

    fn measure(
        &self,
        flows: &[BigRational],
        limits: FlowLimits,
    ) -> Result<(Vec<BigRational>, BigRational), FlowError> {
        let mut balance = vertex_buffer(self.vertices, BigRational::zero())?;
        let mut cost = BigRational::zero();
        for (edge, flow) in self.edges.iter().zip(flows) {
            if edge.from != edge.to {
                balance[edge.from] = limits.checked(&balance[edge.from] + flow)?;
                balance[edge.to] = limits.checked(&balance[edge.to] - flow)?;
            }
            cost = limits.checked(cost + &edge.cost * flow)?;
        }
        Ok((balance, cost))
    }

    fn dual_bound(
        &self,
        potentials: &[BigRational],
        value: &BigRational,
        limits: FlowLimits,
    ) -> Result<BigRational, FlowError> {
        // Minimize each reduced-cost term over its independent [0, capacity] box.
        // Conservation turns the potential contribution into a fixed terminal term.
        let mut bound =
            limits.checked(value * (&potentials[self.sink] - &potentials[self.source]))?;
        for edge in &self.edges {
            let reduced =
                limits.checked(&edge.cost + &potentials[edge.from] - &potentials[edge.to])?;
            if reduced.is_negative() {
                bound = limits.checked(bound + &edge.capacity * reduced)?;
            }
        }
        Ok(bound)
    }
}

/// Optional dimension, augmentation, and arithmetic limits for network flow.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct FlowLimits {
    max_vertices: usize,
    max_edges: usize,
    max_augmentations: usize,
    max_coefficient_bits: u64,
}

impl Default for FlowLimits {
    fn default() -> Self {
        Self::unbounded()
    }
}

impl FlowLimits {
    /// Removes configured resource ceilings; cancellation and checked arithmetic still apply.
    #[must_use]
    pub const fn unbounded() -> Self {
        Self {
            max_vertices: usize::MAX,
            max_edges: usize::MAX,
            max_augmentations: usize::MAX,
            max_coefficient_bits: u64::MAX,
        }
    }

    /// Sets the maximum number of vertices.
    #[must_use]
    pub const fn with_max_vertices(mut self, max_vertices: usize) -> Self {
        self.max_vertices = max_vertices;
        self
    }

    /// Sets the maximum number of input edges.
    #[must_use]
    pub const fn with_max_edges(mut self, max_edges: usize) -> Self {
        self.max_edges = max_edges;
        self
    }

    /// Sets the combined limit on augmenting paths and negative-cycle cancellations.
    #[must_use]
    pub const fn with_max_augmentations(mut self, max_augmentations: usize) -> Self {
        self.max_augmentations = max_augmentations;
        self
    }

    /// Sets the maximum numerator or denominator bit length of rationals.
    #[must_use]
    pub const fn with_max_coefficient_bits(mut self, max_coefficient_bits: u64) -> Self {
        self.max_coefficient_bits = max_coefficient_bits;
        self
    }

    fn check_coefficient(self, value: &BigRational) -> Result<(), FlowError> {
        crate::check_cancelled()?;
        if value.numer().bits().max(value.denom().bits()) > self.max_coefficient_bits {
            return Err(FlowError::ResourceLimit {
                resource: FlowResource::CoefficientBits,
                limit: self.max_coefficient_bits,
            });
        }
        Ok(())
    }

    fn checked(self, value: BigRational) -> Result<BigRational, FlowError> {
        self.check_coefficient(&value)?;
        Ok(value)
    }
}

/// A resource bound reached by the exact flow algorithm or verifier.
#[derive(Clone, Copy, Debug, Eq, Error, PartialEq)]
pub enum FlowResource {
    /// Input vertex count.
    #[error("vertex count")]
    Vertices,
    /// Input edge count.
    #[error("edge count")]
    Edges,
    /// Combined number of augmenting paths and negative-cycle cancellations.
    #[error("augmentation count")]
    Augmentations,
    /// Numerator or denominator bit size.
    #[error("coefficient bit length")]
    CoefficientBits,
}

/// Invalid network input or an exhausted exact-flow resource.
#[derive(Clone, Debug, Eq, Error, PartialEq)]
#[non_exhaustive]
pub enum FlowError {
    /// The caller requested cancellation or a deadline expired.
    #[error(transparent)]
    Cancelled(#[from] crate::Cancelled),
    /// The graph exceeds addressable or available memory.
    #[error("cannot allocate the network flow workspace")]
    Allocation,
    /// The source and sink must be distinct vertices of the network.
    #[error("expected distinct, in-range flow terminals")]
    InvalidTerminals,
    /// An edge has an endpoint outside the vertex set.
    #[error("edge {0} has an out-of-range endpoint")]
    InvalidEndpoint(usize),
    /// An edge has a negative capacity.
    #[error("edge {0} has a negative capacity")]
    NegativeCapacity(usize),
    /// The solver or verifier exceeded a configured finite bound.
    #[error("network flow reached its {resource} limit ({limit})")]
    ResourceLimit {
        /// The exhausted resource.
        resource: FlowResource,
        /// The configured bound.
        limit: u64,
    },
}

impl FlowError {
    fn limit(resource: FlowResource, limit: usize) -> Self {
        Self::ResourceLimit {
            resource,
            limit: u64::try_from(limit).unwrap_or(u64::MAX),
        }
    }
}

struct ResidualOptimum {
    edge_flows: Vec<BigRational>,
    source_side: Vec<bool>,
    potentials: Vec<BigRational>,
}

struct Residual {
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

struct Reachability {
    seen: Vec<bool>,
    predecessors: Vec<Option<usize>>,
}

impl Residual {
    fn optimize(
        vertices: usize,
        edges: &[FlowEdge],
        source: usize,
        sink: usize,
        limits: FlowLimits,
    ) -> Result<ResidualOptimum, FlowError> {
        let mut residual = Self::new(vertices, edges, limits)?;
        residual.maximize(source, sink)?;
        let potentials = residual.minimize_cost()?;
        let source_side = residual.breadth_first(source)?.seen;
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
            crate::check_cancelled()?;
            let Reachability { seen, predecessors } = self.breadth_first(source)?;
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

    fn new(vertices: usize, edges: &[FlowEdge], limits: FlowLimits) -> Result<Self, FlowError> {
        let mut arcs = Vec::new();
        arcs.try_reserve_exact(edges.len().saturating_mul(2))
            .map_err(|_| FlowError::Allocation)?;
        let mut outgoing = vertex_buffer(vertices, Vec::new())?;
        for edge in edges {
            crate::check_cancelled()?;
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
        Ok(Self {
            arcs,
            outgoing,
            augmentations: 0,
            limits,
        })
    }

    fn breadth_first(&self, source: usize) -> Result<Reachability, FlowError> {
        let mut seen = vertex_buffer(self.outgoing.len(), false)?;
        let mut predecessors = vertex_buffer(self.outgoing.len(), None)?;
        seen[source] = true;
        let mut queue = VecDeque::from([source]);
        while let Some(vertex) = queue.pop_front() {
            for &index in &self.outgoing[vertex] {
                crate::check_cancelled()?;
                let arc = &self.arcs[index];
                if !seen[arc.to] && !arc.capacity.is_zero() {
                    seen[arc.to] = true;
                    predecessors[arc.to] = Some(index);
                    queue.push_back(arc.to);
                }
            }
        }
        Ok(Reachability { seen, predecessors })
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
        let mut distance = vertex_buffer(vertices, BigRational::zero())?;
        let mut predecessors = vertex_buffer(vertices, None)?;
        let mut last = None;
        for _ in 0..vertices {
            crate::check_cancelled()?;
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

fn vertex_buffer<T: Clone>(vertices: usize, initial: T) -> Result<Vec<T>, FlowError> {
    let mut buffer = Vec::new();
    buffer
        .try_reserve_exact(vertices)
        .map_err(|_| FlowError::Allocation)?;
    buffer.resize(vertices, initial);
    Ok(buffer)
}

#[cfg(test)]
mod tests {
    use num_rational::BigRational;
    use num_traits::{One, Zero};

    use crate::math::solving::linear_program::{LinearProgramOutcome, StandardFormLinearProgram};

    use super::{FlowEdge, FlowError, FlowLimits, FlowNetwork, FlowResource};

    #[test]
    fn larger_network_honors_vertex_limits_and_cancellation() {
        const LIMITS: FlowLimits = FlowLimits::unbounded();
        let graph = FlowNetwork::new(300, 0, 299, vec![edge(0, 299, q(3), 1)]).unwrap();
        let outcome = graph.solve().unwrap();
        assert_eq!(outcome.value, q(3));
        assert!(graph.verify_outcome(&outcome, LIMITS).unwrap());
        assert!(matches!(
            graph.solve_with_limits(LIMITS.with_max_vertices(256)),
            Err(FlowError::ResourceLimit {
                resource: FlowResource::Vertices,
                limit: 256
            })
        ));
        let token = crate::CancellationToken::new();
        token.cancel();
        assert_eq!(
            crate::with_cancellation(&token, || graph.solve_with_limits(LIMITS)),
            Err(FlowError::Cancelled(crate::Cancelled::requested()))
        );
        let oversized = FlowNetwork::new(usize::MAX, 0, 1, vec![]).unwrap();
        assert_eq!(
            oversized.solve_with_limits(LIMITS),
            Err(FlowError::Allocation)
        );
    }

    #[test]
    fn matches_min_cut_and_exact_lp_duality_with_disconnected_negative_cycles() {
        let graph = FlowNetwork::new(
            5,
            0,
            2,
            vec![
                edge(0, 1, ratio(3, 2), 10),
                edge(0, 1, ratio(3, 2), 0),
                edge(1, 2, ratio(3, 2), 0),
                edge(3, 4, ratio(1, 2), -5),
                edge(4, 3, q(2), 1),
                edge(3, 3, ratio(1, 3), -3),
            ],
        )
        .unwrap();
        let limits = FlowLimits::default();
        let mut result = graph.solve().unwrap();
        assert_eq!(
            result.edge_flows,
            vec![
                q(0),
                ratio(3, 2),
                ratio(3, 2),
                ratio(1, 2),
                ratio(1, 2),
                ratio(1, 3)
            ]
        );
        assert_eq!(result.value, ratio(3, 2));
        assert_eq!(result.cost, q(-3));
        assert_eq!(result.cost, result.cost_lower_bound);
        assert_eq!(result.value, lp_optimum(&graph, None));
        assert_eq!(result.cost, -lp_optimum(&graph, Some(&result.value)));
        assert!(graph.verify_outcome(&result, limits).unwrap());
        result.potentials.fill(q(0));
        assert!(!graph.verify_outcome(&result, limits).unwrap());
    }

    #[test]
    fn zero_value_still_requires_cost_optimization_and_cycle_budget() {
        let graph = FlowNetwork::new(3, 0, 1, vec![edge(2, 2, q(1), -3)]).unwrap();
        let limits = FlowLimits::default();
        let result = graph.solve().unwrap();
        assert_eq!(result.value, q(0));
        assert_eq!(result.cost, q(-3));
        assert!(graph.verify_outcome(&result, limits).unwrap());
        assert_eq!(
            graph.solve_with_limits(limits.with_max_augmentations(0)),
            Err(FlowError::ResourceLimit {
                resource: FlowResource::Augmentations,
                limit: 0
            })
        );
        assert_eq!(
            graph.solve_with_limits(limits.with_max_vertices(2)),
            Err(FlowError::ResourceLimit {
                resource: FlowResource::Vertices,
                limit: 2
            })
        );
        assert_eq!(
            graph.solve_with_limits(limits.with_max_coefficient_bits(1)),
            Err(FlowError::ResourceLimit {
                resource: FlowResource::CoefficientBits,
                limit: 1
            })
        );
        assert_eq!(
            FlowNetwork::new(2, 0, 0, vec![]),
            Err(FlowError::InvalidTerminals)
        );
        assert_eq!(
            FlowNetwork::new(2, 0, 1, vec![edge(0, 2, q(1), 0)]),
            Err(FlowError::InvalidEndpoint(0))
        );
        assert_eq!(
            FlowNetwork::new(2, 0, 1, vec![edge(0, 1, q(-1), 0)]),
            Err(FlowError::NegativeCapacity(0))
        );
    }

    #[test]
    fn agrees_with_exact_lp_on_generated_networks_with_self_loops_and_antiparallel_arcs() {
        let mut seed = 41_u32;
        let mut sample = |modulus| {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            ((seed >> 16) as usize) % modulus
        };
        for _ in 0..40 {
            let edges = (0..7)
                .map(|_| {
                    edge(
                        sample(4),
                        sample(4),
                        q(sample(3) as i64),
                        sample(5) as i64 - 2,
                    )
                })
                .collect();
            let graph = FlowNetwork::new(4, 0, 3, edges).unwrap();
            let result = graph.solve().unwrap();
            assert!(
                graph
                    .verify_outcome(&result, FlowLimits::default())
                    .unwrap()
            );
            assert_eq!(result.value, lp_optimum(&graph, None));
            assert_eq!(result.cost, -lp_optimum(&graph, Some(&result.value)));
        }
    }

    fn lp_optimum(graph: &FlowNetwork, fixed_value: Option<&BigRational>) -> BigRational {
        let edges = graph.edges.len();
        let flow = 2 * edges;
        let mut matrix = vec![vec![q(0); flow + 1]; graph.vertices + edges];
        let mut rhs = vec![q(0); graph.vertices + edges];
        let mut objective = vec![q(0); flow + 1];
        matrix[graph.source][flow] -= q(1);
        matrix[graph.sink][flow] += q(1);
        for (i, edge) in graph.edges.iter().enumerate() {
            matrix[edge.from][i] += q(1);
            matrix[edge.to][i] -= q(1);
            matrix[graph.vertices + i][i] = BigRational::one();
            matrix[graph.vertices + i][edges + i] = BigRational::one();
            rhs[graph.vertices + i] = edge.capacity.clone();
            if fixed_value.is_some() {
                objective[i] = -&edge.cost;
            }
        }
        if let Some(value) = fixed_value {
            let mut row = vec![BigRational::zero(); flow + 1];
            row[flow] = BigRational::one();
            matrix.push(row);
            rhs.push(value.clone());
        } else {
            objective[flow] = BigRational::one();
        }
        let lp = StandardFormLinearProgram::new(matrix, rhs, objective).unwrap();
        let LinearProgramOutcome::Optimal(optimum) = lp.solve().unwrap() else {
            panic!("expected finite LP optimum")
        };
        optimum.objective_value
    }

    fn edge(from: usize, to: usize, capacity: BigRational, cost: i64) -> FlowEdge {
        FlowEdge {
            from,
            to,
            capacity,
            cost: q(cost),
        }
    }

    fn q(n: i64) -> BigRational {
        ratio(n, 1)
    }

    fn ratio(n: i64, d: i64) -> BigRational {
        BigRational::new(n.into(), d.into())
    }
}
