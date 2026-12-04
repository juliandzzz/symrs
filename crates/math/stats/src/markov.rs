//! Symbolic finite-state discrete-time and continuous-time Markov chains.

mod algebra;
mod error;
mod models;
mod passage;
mod spectral;
mod topology;

pub use error::MarkovError;
pub use models::{MmQueue, PoissonProcess, QueueMetrics, birth_death_stationary, erlang_b};
pub use passage::{Absorption, MeanTime};
pub use spectral::{ConductanceBounds, MixingTimeBounds, SpectralGapBounds};
pub use topology::{ChainStructure, CommunicatingClass};

use symrs::SymbolicExprMatrix;
use symrs_core::{DomainCondition, Expr, Symbol};

/// A row-stochastic transition matrix.
pub type DiscreteMarkovChain = MarkovChain<false>;
/// A row-sum-zero continuous-time generator.
pub type ContinuousMarkovChain = MarkovChain<true>;

/// A finite Markov chain with a fixed positive support. Use one of the time-specific aliases.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct MarkovChain<const CONTINUOUS: bool> {
    matrix: SymbolicExprMatrix,
    structure: ChainStructure,
}

/// Result of checking detailed balance for a unique stationary law.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum Reversibility {
    Reversible,
    NotReversible,
    /// Each tuple contains the two states and a residual that must be zero.
    Conditional(Vec<(usize, usize, Expr)>),
}

impl<const CONTINUOUS: bool> MarkovChain<CONTINUOUS> {
    /// Validates shape, sign, and row normalization. Unresolved row equations
    /// are assumptions. Symbolic entries not proven zero are assumed strictly
    /// positive for graph edges; substitute before construction to use a zero-edge stratum.
    pub fn new(matrix: SymbolicExprMatrix) -> Result<Self, MarkovError> {
        let (matrix, structure) = algebra::validate(&matrix, CONTINUOUS)?;
        Ok(Self { matrix, structure })
    }

    /// The transition (`P`) or generator (`Q`), with each diagonal calculated
    /// from the row equation on the recorded parameter domain.
    pub fn matrix(&self) -> &SymbolicExprMatrix {
        &self.matrix
    }

    /// Source restrictions, sign assumptions, and row equalities not proved symbolically.
    pub fn domain_conditions(&self) -> &[DomainCondition] {
        self.matrix.domain_conditions()
    }

    /// Graph structure on the domain recorded by this chain.
    pub fn structure(&self) -> &ChainStructure {
        &self.structure
    }

    /// The unique stationary law, if there is exactly one closed class.
    pub fn stationary_distribution(&self) -> Result<Vec<Expr>, MarkovError> {
        let states = self
            .structure
            .unique_closed_states()
            .ok_or(MarkovError::NonUniqueStationaryLaw)?;
        algebra::stationary(&self.matrix, CONTINUOUS, states)
    }

    /// A basis of extremal stationary laws, one per closed class.
    pub fn stationary_distributions(&self) -> Result<Vec<Vec<Expr>>, MarkovError> {
        self.structure
            .closed_states()
            .map(|states| algebra::stationary(&self.matrix, CONTINUOUS, states))
            .collect()
    }

    /// Checks each pairwise stationary flux balance, without assuming uncertain equalities.
    pub fn reversibility(&self) -> Result<Reversibility, MarkovError> {
        self.balance_for(&self.stationary_distribution()?)
    }

    /// Expected visits before absorption (`I-P_T`)⁻¹ or expected occupation times (`-Q_T`)⁻¹.
    /// Rows and columns follow [`ChainStructure::transient_states`].
    pub fn fundamental_matrix(&self) -> Result<SymbolicExprMatrix, MarkovError> {
        passage::fundamental(&self.matrix, &self.structure, CONTINUOUS)
    }

    /// Probabilities of reaching each absorbing state from each transient state.
    pub fn absorption_probabilities(&self) -> Result<Absorption, MarkovError> {
        passage::absorption(&self.matrix, &self.structure, CONTINUOUS)
    }

    /// Unconditional expected times to hit `target`; its own entry is zero.
    pub fn expected_hitting_times(&self, target: usize) -> Result<Vec<MeanTime>, MarkovError> {
        if target >= self.matrix.rows() {
            return Err(MarkovError::State {
                state: target,
                states: self.matrix.rows(),
            });
        }
        passage::hitting_times(&self.matrix, &self.structure, CONTINUOUS, target)
    }

    /// Mean first-passage times, indexed by source and then target.
    /// Diagonal entries are first returns (after departure for a CTMC, including initial holding).
    pub fn mean_first_passage_times(&self) -> Result<Vec<Vec<MeanTime>>, MarkovError> {
        passage::first_passage(&self.matrix, &self.structure, CONTINUOUS)
    }

    /// Kemeny’s constant with zero self-hitting times; time units for a CTMC.
    pub fn kemeny_constant(&self) -> Result<Expr, MarkovError> {
        self.require_irreducible()?;
        passage::kemeny(&self.matrix, CONTINUOUS, &self.stationary_distribution()?)
    }

    /// Exact gap for an irreducible reversible chain: absolute gap for a DTMC,
    /// the smallest positive eigenvalue of `-Q` for a CTMC. `variable` must be fresh.
    pub fn spectral_gap(&self, variable: &Symbol) -> Result<Expr, MarkovError> {
        self.reversible_stationary()?;
        spectral::exact_gap(&self.matrix, &self.structure, CONTINUOUS, variable)
    }

    /// Rational enclosure of the gap for a chain with exact rational entries.
    pub fn numeric_spectral_gap(&self) -> Result<SpectralGapBounds, MarkovError> {
        self.reversible_stationary()?;
        spectral::numeric_gap(&self.matrix, &self.structure, CONTINUOUS)
    }

    /// Exact conductance and Cheeger bounds for the non-absolute spectral gap.
    /// Intended for small, rational, irreducible reversible chains.
    pub fn cheeger_bounds(&self) -> Result<ConductanceBounds, MarkovError> {
        let stationary = self.reversible_stationary()?;
        spectral::cheeger(&self.matrix, CONTINUOUS, &stationary)
    }

    /// Numerical bounds on worst-start total-variation mixing time at tolerance `epsilon`.
    /// Uses the reversible spectral gap of a rational chain without rounding eigenvalues inward.
    pub fn mixing_time_bounds(&self, epsilon: f64) -> Result<MixingTimeBounds, MarkovError> {
        let stationary = self.reversible_stationary()?;
        spectral::mixing(
            &self.matrix,
            &self.structure,
            CONTINUOUS,
            &stationary,
            epsilon,
        )
    }

    /// Symbolic bounds from the reversible gap and the least stationary mass.
    /// In discrete time these use the exponential relaxation bound and an extra
    /// unit for the integer ceiling. The bounds apply for `0 < epsilon < 1/2`.
    pub fn symbolic_mixing_time_bounds(
        &self,
        variable: &Symbol,
        epsilon: Expr,
    ) -> Result<MixingTimeBounds, MarkovError> {
        let stationary = self.reversible_stationary()?;
        if !CONTINUOUS && self.structure.has_single_periodic_class() {
            return Err(MarkovError::Periodic);
        }
        let gap = if self.matrix.rows() == 1 {
            crate::expressions::one()
        } else {
            spectral::exact_gap(&self.matrix, &self.structure, CONTINUOUS, variable)?
        };
        spectral::symbolic_mixing(gap, &stationary, CONTINUOUS, epsilon)
    }

    fn reversible_stationary(&self) -> Result<Vec<Expr>, MarkovError> {
        self.require_irreducible()?;
        let law = self.stationary_distribution()?;
        match self.balance_for(&law)? {
            Reversibility::Reversible => Ok(law),
            Reversibility::NotReversible => Err(MarkovError::NotReversible),
            Reversibility::Conditional(_) => Err(MarkovError::UndecidedReversibility),
        }
    }

    fn balance_for(&self, law: &[Expr]) -> Result<Reversibility, MarkovError> {
        let residuals = algebra::detail_residuals(&self.matrix, law)?;
        if residuals.is_empty() {
            Ok(Reversibility::Reversible)
        } else if residuals
            .iter()
            .any(|(_, _, residual)| residual.as_rational().is_some())
        {
            Ok(Reversibility::NotReversible)
        } else {
            Ok(Reversibility::Conditional(residuals))
        }
    }

    fn require_irreducible(&self) -> Result<(), MarkovError> {
        if self.structure.is_irreducible() {
            Ok(())
        } else {
            Err(MarkovError::Reducible)
        }
    }
}

#[cfg(test)]
mod tests;
