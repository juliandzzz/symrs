//! Exact contraction by summing spider basis labels after fusing delta components.

use symrs::SymbolicExprMatrix;
use symrs_core::WorkGuard;

use super::{Phase, VertexId, ZxDiagram, ZxError};
use crate::qinfo::spectrum::Amplitude;

const MAX_MATRIX_BITS: usize = 12;
const MAX_CONTRACTION_WORK: usize = 1_000_000;

impl ZxDiagram {
    /// Contracts the diagram, including its global scalar and all disconnected components.
    /// Ports are little-endian. Up to 12 combined boundary bits are supported.
    pub fn to_matrix(&self) -> Result<SymbolicExprMatrix, ZxError> {
        let model = self.prepare_matrix_contraction(self.scalar.phase.clone())?;
        let rows = 1 << self.outputs;
        let cols = 1 << self.inputs;
        let mut work = WorkGuard::with_limit(Some(MAX_CONTRACTION_WORK));
        let mut entries = Vec::new();
        for row in 0..rows {
            for col in 0..cols {
                let value = model.entry(col | (row << self.inputs), &mut work)?;
                if !value.is_zero() || !self.conditions.is_empty() {
                    let value = value
                        .to_expr()
                        .with_conditions(self.conditions.iter().cloned());
                    entries.push((row, col, value));
                }
            }
        }
        Ok(SymbolicExprMatrix::from_triplets(rows, cols, entries)?)
    }

    pub(super) fn tensor_eq_within_budget(
        &self,
        rhs: &Self,
        rhs_relative_phase: Phase,
    ) -> Result<bool, ZxError> {
        let left = self.prepare_matrix_contraction(Phase::default())?;
        let right = rhs.prepare_matrix_contraction(rhs_relative_phase)?;
        if (self.inputs, self.outputs) != (rhs.inputs, rhs.outputs) {
            return Ok(false);
        }
        let mut work = WorkGuard::with_limit(Some(MAX_CONTRACTION_WORK));
        for bits in 0..(1 << self.boundary_count()) {
            // Validated π/4 phases give canonical coefficients in 1, ζ, ζ², ζ³.
            if left.entry(bits, &mut work)? != right.entry(bits, &mut work)? {
                return Ok(false);
            }
        }
        Ok(true)
    }
}

struct Contraction {
    phases: Vec<Phase>,
    boundary: Vec<usize>,
    signs: Vec<[usize; 2]>,
    scalar: Amplitude,
}

impl ZxDiagram {
    fn prepare_matrix_contraction(&self, scalar_phase: Phase) -> Result<Contraction, ZxError> {
        if self.boundary_count() > MAX_MATRIX_BITS {
            return Err(ZxError::ContractionLimit);
        }
        let diagram = self;
        let mut sets = DeltaComponents::new(diagram.capacity());
        let mut hadamards = Vec::new();
        let mut connected = vec![false; diagram.boundary_count()];
        for edge in &diagram.edges {
            let [a, b] = edge.vertices.map(|id| id.0);
            for id in [a, b] {
                if let Some(flag) = connected.get_mut(id) {
                    *flag = true;
                }
            }
            if diagram.effective_hadamard(*edge) {
                hadamards.push([a, b]);
            } else {
                sets.union(a, b);
            }
        }
        if let Some(index) = connected.iter().position(|seen| !seen) {
            return Err(ZxError::BoundaryDegree(VertexId(index)));
        }
        let mut phase_indices = vec![None; diagram.capacity()];
        let mut phases = Vec::with_capacity(diagram.vertex_count());
        let mut group = |id| {
            *phase_indices[sets.root(id)].get_or_insert_with(|| {
                phases.push(Phase::default());
                phases.len() - 1
            })
        };
        let boundary = (0..diagram.boundary_count()).map(&mut group).collect();
        let spiders = diagram
            .active_spiders()
            .map(|(id, spider)| (group(id.0), &spider.phase))
            .collect::<Vec<_>>();
        let signs: Vec<_> = hadamards
            .into_iter()
            .map(|ends| ends.map(&mut group))
            .collect();
        for (index, phase) in spiders {
            phases[index] = phases[index].added(phase);
        }
        let scalar = Amplitude::sqrt_two_power(diagram.scalar.exponent - signs.len() as i32)
            .product(
                &Amplitude::cis(scalar_phase),
                &mut WorkGuard::with_limit(Some(1)),
            )?;
        Ok(Contraction {
            phases,
            boundary,
            signs,
            scalar,
        })
    }
}

impl Contraction {
    fn entry(&self, port_bits: usize, work: &mut WorkGuard) -> Result<Amplitude, ZxError> {
        let mut bits = vec![None; self.phases.len()];
        work.charge(self.phases.len() + self.boundary.len() + 1)?;
        for (port, group) in self.boundary.iter().copied().enumerate() {
            let bit = port_bits & (1 << port) != 0;
            if bits[group]
                .replace(bit)
                .is_some_and(|previous| previous != bit)
            {
                return Ok(Amplitude::default());
            }
        }
        let free = bits
            .iter()
            .enumerate()
            .filter(|(_, b)| b.is_none())
            .map(|(i, _)| i)
            .collect::<Vec<_>>();
        let assignments = 1_usize
            .checked_shl(free.len() as u32)
            .ok_or(ZxError::ContractionLimit)?;
        let operations = assignments
            .checked_mul(1 + self.phases.len() + self.signs.len())
            .ok_or(ZxError::ContractionLimit)?;
        work.charge(operations)?;
        let mut bits = bits
            .into_iter()
            .map(|b| b == Some(true))
            .collect::<Vec<_>>();
        let mut sum = Amplitude::default();
        for mask in 0..assignments {
            for (position, group) in free.iter().copied().enumerate() {
                bits[group] = mask & (1 << position) != 0;
            }
            let mut phase = Phase::default();
            for (term, &bit) in self.phases.iter().zip(&bits) {
                if bit {
                    phase = phase.added(term);
                }
            }
            let negative = self
                .signs
                .iter()
                .fold(false, |s, &[a, b]| s ^ (bits[a] && bits[b]));
            sum.add(&Amplitude::cis(phase).scaled(if negative { -1 } else { 1 }, 1));
        }
        Ok(self.scalar.product(&sum, work)?)
    }
}

struct DeltaComponents(Vec<usize>);

impl DeltaComponents {
    fn new(len: usize) -> Self {
        Self((0..len).collect())
    }

    fn root(&mut self, mut id: usize) -> usize {
        while self.0[id] != id {
            let parent = self.0[id];
            self.0[id] = self.0[parent];
            id = self.0[id];
        }
        id
    }

    fn union(&mut self, lhs: usize, rhs: usize) {
        let lhs = self.root(lhs);
        let rhs = self.root(rhs);
        self.0[lhs] = rhs;
    }
}
