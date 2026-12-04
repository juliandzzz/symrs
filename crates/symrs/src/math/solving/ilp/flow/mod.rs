//! Exact minimum-cost maximum flow on a finite directed network.

mod model;
mod residual;

pub use model::{FlowEdge, FlowError, FlowLimits, FlowNetwork, FlowResource};

use num_rational::BigRational;
use num_traits::{Signed, Zero};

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

impl FlowNetwork {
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
        let residual::ResidualOptimum {
            edge_flows,
            source_side,
            potentials,
        } = residual::Residual::optimize(
            self.vertices,
            &self.edges,
            self.source,
            self.sink,
            limits,
        )?;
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
        let mut balance = vec![BigRational::zero(); self.vertices];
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

#[cfg(test)]
mod tests;
