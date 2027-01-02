//! T-count reduction for ZX diagrams over the eighth cyclotomic field.

use std::collections::BTreeMap;
use std::sync::LazyLock;

use thiserror::Error;

use super::{EdgeKind, Phase, VertexId, ZxDiagram, ZxError};

/// Failure to optimize or compare exact Clifford+T ZX tensors.
#[derive(Clone, Debug, Error, Eq, PartialEq)]
#[non_exhaustive]
pub enum ZxCliffordTError {
    #[error("spider {0:?} has a phase that is not an exact multiple of π/4")]
    UnsupportedSpiderPhase(VertexId),
    #[error("the difference between the global scalar phases is not an exact multiple of π/4")]
    UnsupportedRelativeScalarPhase,
    #[error("rewriting changed the exact Clifford+T boundary tensor")]
    CertificationMismatch,
    #[error(transparent)]
    Diagram(#[from] ZxError),
}

/// A certified non-increasing change in the number of odd π/4 spiders.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub struct ZxTCountOptimization {
    pub t_before: usize,
    pub t_after: usize,
    pub rewrite_steps: usize,
}

impl ZxDiagram {
    /// Counts spiders whose phase is an odd multiple of π/4, in either color.
    /// This is a diagram cost, not the T-count of a circuit extracted from it.
    /// Global phase is not counted.
    ///
    /// # Errors
    /// Rejects spider phases not represented as exact multiples of π/4.
    pub fn t_count(&self) -> Result<usize, ZxCliffordTError> {
        let mut count = 0;
        for (id, spider) in self.active_spiders() {
            let index =
                root_index(&spider.phase).ok_or(ZxCliffordTError::UnsupportedSpiderPhase(id))?;
            count += index % 2;
        }
        Ok(count)
    }

    /// Compares the ordered boundary tensors exactly, including their global scalars.
    /// Both tensors are divided by the same nonzero global phase factor before comparison
    /// in Q(exp(iπ/4)); the result is absolute equality, not equality up to global phase.
    /// The comparison is of amplitudes, not any attached domain conditions.
    ///
    /// # Errors
    /// Rejects non-π/4 spider phases or a global scalar phase difference not represented as
    /// a multiple of π/4. Incomplete boundaries and contractions exceeding the exact work
    /// budget or the cap of 12 combined boundary bits per diagram are also rejected.
    pub fn clifford_t_tensor_eq(&self, rhs: &Self) -> Result<bool, ZxCliffordTError> {
        self.t_count()?;
        rhs.t_count()?;
        self.compare_validated_tensors(rhs)
    }

    /// Reduces T-spiders by local ZX identities, including Pauli phase transport
    /// and fusion of equal-support parity gadgets.
    /// Commits only after exact comparison of the full tensor, including the global scalar.
    /// This deterministic heuristic guarantees no T-count increase, not a global minimum
    /// or that the resulting diagram can be extracted as a circuit.
    ///
    /// # Errors
    /// Leaves the diagram unchanged if a phase is unsupported, the rewrite or contraction
    /// budget is exceeded, a diagram is incomplete, or exact certification fails.
    pub fn optimize_t_count(
        &mut self,
        max_steps: usize,
    ) -> Result<ZxTCountOptimization, ZxCliffordTError> {
        let t_before = self.t_count()?;
        let mut candidate = self.clone();
        let rewrite_steps = candidate.rewrite_to_fixed_point(max_steps, |diagram| {
            Ok(diagram.combine_phases_across_pauli()?
                || diagram.fuse_phase_gadgets()?
                || diagram.simplify_step()?)
        })?;
        let t_after = candidate
            .active_spiders()
            .filter(|(_, spider)| is_t_phase(&spider.phase))
            .count();
        assert!(t_after <= t_before, "the rewrite pass introduced T-spiders");
        if !self.compare_validated_tensors(&candidate)? {
            return Err(ZxCliffordTError::CertificationMismatch);
        }
        *self = candidate;
        Ok(ZxTCountOptimization {
            t_before,
            t_after,
            rewrite_steps,
        })
    }

    fn compare_validated_tensors(&self, rhs: &Self) -> Result<bool, ZxCliffordTError> {
        let relative_phase = rhs
            .scalar
            .phase
            .added(&self.scalar.phase.scaled(-1, 1))
            .modulo_pi_multiple(2);
        root_index(&relative_phase).ok_or(ZxCliffordTError::UnsupportedRelativeScalarPhase)?;
        Ok(self.tensor_eq_within_budget(rhs, relative_phase)?)
    }

    fn combine_phases_across_pauli(&mut self) -> Result<bool, ZxError> {
        let pi = Phase::pi(1, 1);
        let pair = self.active_spiders().find_map(|(center, spider)| {
            if spider.phase != pi {
                return None;
            }
            let mut incident = self.incidents(center);
            let (left_edge, left, _) = incident.next()?;
            let (right_edge, right, _) = incident.next()?;
            (left != right
                && left != center
                && right != center
                && incident.next().is_none()
                && self.effective_hadamard(self.edges[left_edge])
                && self.effective_hadamard(self.edges[right_edge])
                && is_t_phase(&self.spider(left)?.phase)
                && is_t_phase(&self.spider(right)?.phase))
            .then_some((left, right))
        });
        let Some((left, right)) = pair else {
            return Ok(false);
        };
        let phase = self.spider(left).expect("matched a T-spider").phase.clone();
        let inverse = phase.scaled(-1, 1);
        // The two effective Hadamards turn the bivalent π spider into a bit flip.
        // On x ⊕ y = 1, e^{iαx+iβy} = e^{iα} e^{i(β−α)y}.
        self.add_phase(left, &inverse);
        self.add_phase(right, &inverse);
        self.scalar.multiply(0, &phase)?;
        Ok(true)
    }

    fn fuse_phase_gadgets(&mut self) -> Result<bool, ZxError> {
        let mut gadgets = BTreeMap::new();
        let twins = self.active_spiders().find_map(|(leaf, spider)| {
            if !is_t_phase(&spider.phase) {
                return None;
            }
            let (hub, support) = self.phase_gadget_support(leaf)?;
            let arity = support.len();
            gadgets
                .insert(support, leaf)
                .map(|keep| (keep, hub, leaf, arity))
        });
        let Some((keep, hub, leaf, arity)) = twins else {
            return Ok(false);
        };
        let phase = self.remove_spider(leaf).phase;
        self.remove_spider(hub);
        self.add_phase(keep, &phase);
        // Summing a degree-(arity + 1) hub and its phase leaf contributes
        // (√2)^(1 - arity) times the phase on the XOR of its support bits.
        let arity = i32::try_from(arity).expect("arity bounded by vertex limit");
        self.scalar.multiply(1 - arity, &Phase::default())?;
        Ok(true)
    }

    fn phase_gadget_support(&self, leaf: VertexId) -> Option<(VertexId, Vec<VertexId>)> {
        let mut edges = self.incidents(leaf);
        let (_, hub, EdgeKind::Hadamard) = edges.next()? else {
            return None;
        };
        if edges.next().is_some() || !self.spider(hub)?.phase.is_zero() {
            return None;
        }
        let mut support = self.graph_neighbors(hub)?;
        let leaf_index = support
            .binary_search(&leaf)
            .expect("gadget hub connects to leaf");
        support.remove(leaf_index);
        // A single-target hub is already a bivalent identity.
        (support.len() >= 2).then_some((hub, support))
    }
}

fn root_index(phase: &Phase) -> Option<usize> {
    static ROOT_PHASES: LazyLock<[Phase; 8]> =
        LazyLock::new(|| std::array::from_fn(|k| Phase::pi(k as i32, 4)));
    ROOT_PHASES.iter().position(|root| root == phase)
}

fn is_t_phase(phase: &Phase) -> bool {
    root_index(phase).expect("Clifford+T rewrites preserve phase support") % 2 == 1
}
