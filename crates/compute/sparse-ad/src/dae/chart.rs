//! Mattsson–Söderlind nested dummy selection at a reference point.

use std::collections::{BTreeMap, BTreeSet};

use crate::ad::{SparseMatrix, sparse_jacobian};
use symrs::{Expr, Symbol, check_cancelled};

use super::alias;
use super::blt::BltDecomposition;
use super::pantelides::{DaeSystem, PantelidesError, PantelidesLimits, ReducedDae};
use super::tearing::{TornSystem, sample};

/// Local first-order chart. The square algebraic system retains the original
/// constraints at every evaluation, not just at initialization. Regularity
/// is numerical and local; reselect at a new point if the chart loses rank.
#[derive(Clone, Debug)]
pub struct IndexOneDae {
    index: usize,
    states: Vec<(Symbol, Symbol)>,
    dummy: Vec<Symbol>,
    aliases: BTreeMap<Symbol, Expr>,
    residuals: Vec<Expr>,
    unknowns: Vec<Symbol>,
    system: TornSystem,
}

impl DaeSystem {
    /// Prolong the equations, select independent states at `point`, eliminate
    /// exact aliases and compile a nonlinear BLT solve. Supply the time, parameters
    /// and reference values needed by the Jacobian. Unspecified jets start at zero.
    pub fn reduce_at(
        &self,
        point: &BTreeMap<Symbol, f64>,
        limits: PantelidesLimits,
    ) -> Result<IndexOneDae, PantelidesError> {
        let reduced = self.reduce(limits)?;
        let mut unknowns = reduced.highest_jets().cloned().collect::<Vec<_>>();
        let mut residuals = reduced.residuals().to_vec();
        let jacobian = sparse_jacobian(&residuals, &unknowns)?;
        let mut seed = point.clone();
        for jet in reduced.chains().iter().flatten() {
            seed.entry(jet.clone()).or_default();
        }
        let values = sample(jacobian.values(), &seed)?;
        let dummy = select(&reduced, &jacobian, &values, &mut unknowns, &mut residuals)?;
        let dependent = unknowns.iter().collect::<BTreeSet<_>>();
        let states = reduced
            .state_derivatives()
            .filter(|(state, _)| !dependent.contains(state))
            .map(|(s, d)| (s.clone(), d.clone()))
            .collect();
        // Work on the full array so a kinematic alias also removes each
        // differentiated copy, without losing the index or a recovery equation.
        let aliases = alias::eliminate(&mut residuals, &mut unknowns, limits)?;
        let system = TornSystem::compile(&residuals, &unknowns, &aliases, &seed, limits)?;
        Ok(IndexOneDae {
            index: reduced.structural_index(),
            states,
            dummy,
            aliases,
            residuals,
            unknowns,
            system,
        })
    }
}

impl IndexOneDae {
    /// Differentiation index of the input before alias elimination.
    pub fn structural_index(&self) -> usize {
        self.index
    }

    /// Zero if only independent rates remain, one if algebraic slots remain.
    pub fn reduced_index(&self) -> usize {
        let rates = self
            .states
            .iter()
            .map(|(_, rate)| rate)
            .collect::<BTreeSet<_>>();
        usize::from(self.unknowns.iter().any(|jet| !rates.contains(jet)))
    }

    /// Independent coordinates and their rates, both in input chain order.
    pub fn state_derivatives(&self) -> &[(Symbol, Symbol)] {
        &self.states
    }

    /// Rates detached from their dependent coordinates, before alias folding.
    pub fn dummy_derivatives(&self) -> &[Symbol] {
        &self.dummy
    }

    /// Simultaneous reconstruction of eliminated jets from retained slots.
    pub fn aliases(&self) -> &BTreeMap<Symbol, Expr> {
        &self.aliases
    }

    /// All original and prolonged rows after exact alias elimination.
    pub fn residuals(&self) -> &[Expr] {
        &self.residuals
    }

    /// Column order for the BLT of `residuals()`.
    pub fn unknowns(&self) -> &[Symbol] {
        &self.unknowns
    }

    pub fn blt(&self) -> &BltDecomposition {
        self.system.blt()
    }

    /// Compute all algebraic variables, rates and aliases, updating `point`
    /// only on success. Supply independent states, time and parameters; unknowns
    /// are warm starts (default zero). `tolerance` bounds absolute residuals.
    pub fn solve(
        &self,
        point: &mut BTreeMap<Symbol, f64>,
        tolerance: f64,
    ) -> Result<(), PantelidesError> {
        for (state, _) in &self.states {
            if !point.get(state).is_some_and(|x| x.is_finite()) {
                return Err(PantelidesError::InvalidValue(state.clone()));
            }
        }
        self.system.solve(point, tolerance)
    }
}

fn select(
    reduced: &ReducedDae,
    jacobian: &SparseMatrix,
    values: &[f64],
    unknowns: &mut Vec<Symbol>,
    residuals: &mut Vec<Expr>,
) -> Result<Vec<Symbol>, PantelidesError> {
    let chains = reduced.chains();
    let history = (0..chains.len())
        .map(|i| {
            reduced
                .consistency_residuals(i)
                .expect("one history per residual")
        })
        .collect::<Vec<_>>();
    let mut allowed = vec![true; chains.len()];
    let mut dummy = Vec::new();
    // At depth k the leading derivatives of F_i^(c_i-k) with respect to
    // x_j^(d_j-k) equal the top Jacobian entries. Restrict to the columns
    // selected one level above so every free coordinate has a contiguous jet.
    for depth in 0..=history.iter().map(|h| h.len()).max().unwrap_or(0) {
        let mut pivots = Pivots::default();
        for (row, prior) in history.iter().enumerate() {
            if prior.len() < depth {
                continue;
            }
            check_cancelled()?;
            let pattern = jacobian.pattern();
            let entries = pattern.row_offsets()[row]..pattern.row_offsets()[row + 1];
            let coefficients = entries
                .filter_map(|index| {
                    let column = pattern.column_indices()[index];
                    (allowed[column] && chains[column].len() > depth && values[index] != 0.0)
                        .then_some((column, values[index]))
                })
                .collect();
            pivots.insert(coefficients, depth)?;
            if depth > 0 {
                residuals.push(prior[prior.len() - depth].clone());
            }
        }
        allowed.fill(false);
        for column in pivots.0.into_keys() {
            allowed[column] = true;
            if depth > 0 {
                let chain = &chains[column];
                let split = chain.len() - depth;
                unknowns.push(chain[split - 1].clone());
                dummy.push(chain[split].clone());
            }
        }
    }
    Ok(dummy)
}

type Row = BTreeMap<usize, f64>;

/// Sparse column pivoting with row scaling. Each pivot must identify an
/// original jet, not just a basis vector of the constraint image.
#[derive(Default)]
struct Pivots(BTreeMap<usize, (usize, Row)>);

impl Pivots {
    fn insert(&mut self, mut row: Row, depth: usize) -> Result<(), PantelidesError> {
        let scale = row.values().map(|x| x.abs()).fold(0.0, f64::max);
        if scale == 0.0 {
            return Err(PantelidesError::SingularChart(depth));
        }
        for x in row.values_mut() {
            *x /= scale;
        }
        // Eliminate in insertion order, visiting only pivots present in this row.
        while let Some((&col, _)) = row
            .keys()
            .filter_map(|j| self.0.get(j).map(|(i, _)| (j, i)))
            .min_by_key(|(_, i)| *i)
        {
            check_cancelled()?;
            let factor = row.remove(&col).expect("occupied pivot");
            for (&j, &value) in &self.0[&col].1 {
                let x = row.entry(j).or_default();
                *x = (-factor).mul_add(value, *x);
            }
        }
        let Some((&col, &pivot)) = row
            .iter()
            .max_by(|(i, a), (j, b)| a.abs().total_cmp(&b.abs()).then(j.cmp(i)))
        else {
            return Err(PantelidesError::SingularChart(depth));
        };
        if !pivot.is_finite() || pivot.abs() <= f64::EPSILON * (self.0.len() + 1) as f64 {
            return Err(PantelidesError::SingularChart(depth));
        }
        row.remove(&col);
        row.retain(|_, x| *x != 0.0);
        for x in row.values_mut() {
            *x /= pivot;
        }
        self.0.insert(col, (self.0.len(), row));
        Ok(())
    }
}
