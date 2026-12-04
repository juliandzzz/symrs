use num_rational::BigRational;
use num_traits::{One, Signed, Zero};
use symrs_algebra::{RationalFunction, RationalFunctionMatrix};

use super::{EXACT_MATRIX_FAILURE, WeightedGraph, rational_matrix, require_graph_work};
use crate::{TcsError, TcsLimits};

/// A claimed effective resistance and a potential at every vertex for unit current
/// injected at the source and removed at the sink. Potentials are in vertex order.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResistanceCertificate {
    pub resistance: BigRational,
    pub potentials: Vec<BigRational>,
}

impl WeightedGraph {
    /// Effective resistance for nonnegative edge conductances. Zero-weight edges
    /// and loops carry no current. The two-terminal resistance at one vertex is zero.
    ///
    /// # Errors
    /// Returns an error for invalid terminals, negative conductances, distinct
    /// terminals with no positive-weight path (infinite resistance), or exceeded limits.
    pub fn effective_resistance(
        &self,
        source: usize,
        sink: usize,
        limits: TcsLimits,
    ) -> Result<BigRational, TcsError> {
        Ok(self
            .resistance_certificate(source, sink, limits)?
            .resistance)
    }

    /// Expected round-trip time in the walk with transition matrix `D⁻¹A`,
    /// equal to resistance times the total weighted degree of the terminals' component.
    /// The hitting time from a vertex to itself is zero, including at isolated vertices.
    ///
    /// # Errors
    /// Returns an error for invalid terminals, negative conductances, distinct
    /// terminals with no positive-weight path (infinite commute time), or exceeded limits.
    pub fn commute_time(
        &self,
        source: usize,
        sink: usize,
        limits: TcsLimits,
    ) -> Result<BigRational, TcsError> {
        let (certificate, volume) = self.solve_electrical(source, sink, limits)?;
        Ok(certificate.resistance * volume)
    }

    /// Returns the exact resistance and a potential vector grounded at `sink`
    /// and zero on components not containing `source`.
    ///
    /// # Errors
    /// Returns the same domain and resource errors as [`Self::effective_resistance`].
    pub fn resistance_certificate(
        &self,
        source: usize,
        sink: usize,
        limits: TcsLimits,
    ) -> Result<ResistanceCertificate, TcsError> {
        self.solve_electrical(source, sink, limits)
            .map(|(certificate, _)| certificate)
    }

    /// Checks the voltage drop and Kirchhoff equations directly, without solving
    /// a matrix system. Constant potential shifts on any component are immaterial.
    /// Invalid certificate data is rejected with `Ok(false)`.
    ///
    /// # Errors
    /// Returns an error for invalid terminals, negative conductances, or exceeded limits.
    pub fn verify_resistance_certificate(
        &self,
        source: usize,
        sink: usize,
        certificate: &ResistanceCertificate,
        limits: TcsLimits,
    ) -> Result<bool, TcsError> {
        self.check_terminals(source, sink)?;
        limits.require_states(self.order)?;
        require_graph_work(
            limits,
            &[self.order.checked_mul(3), self.edges.len().checked_mul(5)],
        )?;
        self.require_conductances()?;
        let potentials = &certificate.potentials;
        if potentials.len() != self.order
            || certificate.resistance.denom().is_zero()
            || potentials
                .iter()
                .any(|potential| potential.denom().is_zero())
            || certificate.resistance != &potentials[source] - &potentials[sink]
        {
            return Ok(false);
        }
        let mut current = vec![BigRational::zero(); self.order];
        for (u, v, w) in &self.edges {
            if u != v {
                let flow = w * (&potentials[*u] - &potentials[*v]);
                current[*u] += &flow;
                current[*v] -= flow;
            }
        }
        current[source] -= BigRational::one();
        current[sink] += BigRational::one();
        Ok(current.iter().all(Zero::is_zero))
    }

    fn solve_electrical(
        &self,
        source: usize,
        sink: usize,
        limits: TcsLimits,
    ) -> Result<(ResistanceCertificate, BigRational), TcsError> {
        self.check_terminals(source, sink)?;
        limits.require_states(self.order)?;
        require_graph_work(limits, &[Some(self.order), Some(self.edges.len())])?;
        self.require_conductances()?;
        if source == sink {
            return Ok((
                ResistanceCertificate {
                    resistance: BigRational::zero(),
                    potentials: vec![BigRational::zero(); self.order],
                },
                BigRational::zero(),
            ));
        }
        let component_work = self.component_work(limits)?;
        let component = self.color_positive_component(source);
        if component.colors[sink].is_none() {
            return Err(TcsError::Unsupported(
                "distinct terminals are in disconnected components",
            ));
        }
        let size = component
            .colors
            .iter()
            .filter(|color| color.is_some())
            .count()
            - 1;
        self.require_square_matrix(size, limits)?;
        require_graph_work(
            limits,
            &[
                Some(component_work),
                self.order.checked_mul(4),
                self.edges.len().checked_mul(6),
                size.checked_pow(2).and_then(|n| n.checked_mul(3)),
                size.checked_pow(3),
            ],
        )?;
        let potentials = self.grounded_potentials(source, sink, &component.colors, size)?;
        let resistance = potentials[source].clone();
        let edge_weight: BigRational = self
            .edges
            .iter()
            .filter(|(u, _, _)| component.colors[*u].is_some())
            .map(|(_, _, weight)| weight)
            .sum();
        Ok((
            ResistanceCertificate {
                resistance,
                potentials,
            },
            &edge_weight + &edge_weight,
        ))
    }

    fn grounded_potentials(
        &self,
        source: usize,
        sink: usize,
        colors: &[Option<bool>],
        size: usize,
    ) -> Result<Vec<BigRational>, TcsError> {
        let active = |vertex: usize| vertex != sink && colors[vertex].is_some();
        let mut indices = 0..size;
        let local: Vec<_> = (0..self.order)
            .map(|vertex| if active(vertex) { indices.next() } else { None })
            .collect();
        let matrix = rational_matrix(self.laplacian_minor(size, |v| local[v]))?;
        let rhs = RationalFunctionMatrix::new(
            size,
            1,
            (0..self.order)
                .filter(|&v| active(v))
                .map(|v| {
                    if v == source {
                        RationalFunction::one()
                    } else {
                        RationalFunction::zero()
                    }
                })
                .collect(),
        )
        .map_err(|_| EXACT_MATRIX_FAILURE)?;
        let solution = matrix.solve(&rhs).map_err(|_| EXACT_MATRIX_FAILURE)?;
        local
            .into_iter()
            .map(|index| match index {
                Some(row) => solution.entries()[row]
                    .as_rational()
                    .ok_or(EXACT_MATRIX_FAILURE),
                None => Ok(BigRational::zero()),
            })
            .collect()
    }

    fn check_terminals(&self, source: usize, sink: usize) -> Result<(), TcsError> {
        if source >= self.order || sink >= self.order {
            return Err(TcsError::InvalidInput("terminal vertex out of range"));
        }
        Ok(())
    }

    fn require_conductances(&self) -> Result<(), TcsError> {
        if self.edges.iter().any(|(_, _, w)| w.is_negative()) {
            return Err(TcsError::Unsupported(
                "electrical graph requires nonnegative conductances",
            ));
        }
        Ok(())
    }
}
