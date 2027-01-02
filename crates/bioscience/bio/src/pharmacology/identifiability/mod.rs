//! Structural identifiability of rational ODEs with free initial states.
//!
//! Conclusions apply to generic complex fibers, with known inputs treated as
//! differential indeterminates. They do not specialize to fixed dose schedules,
//! constrained initial conditions, or a positive-real parameter chamber.

use std::collections::BTreeSet;

use symrs::math::diffeq::diff_algebra::{
    DiffAlgebraError, DiffAlgebraLimits, DifferentialRing, Ranking,
};
use symrs::math::{RationalFunctionError, SparseMatrixError, SparseMatrixLimits};
use symrs::{PolynomialError, RationalFunction, Symbol};
use symrs_stats::algebraic::{AlgebraicStatisticsError, AlgebraicStatisticsLimits};
use thiserror::Error;

mod combinations;
mod differential;
mod global;
mod jets;
mod measurements;

pub use differential::InputOutputCharacteristicSet;
pub use global::{GlobalAnalysis, GlobalIdentifiability};
pub use jets::{LocalAnalysis, LocalIdentifiability};
pub use measurements::MeasurementGoal;

#[cfg(test)]
mod tests;

const INTERNAL_SYMBOL_PREFIX: &str = "@bio-ident:";

/// A rational ODE with constant unknown parameters and known free inputs.
#[derive(Clone, Debug)]
pub struct RationalOde {
    time: Symbol,
    states: Vec<Symbol>,
    dynamics: Vec<RationalFunction>,
    parameters: Vec<Symbol>,
    inputs: Vec<Symbol>,
    outputs: Vec<Symbol>,
    readouts: Vec<RationalFunction>,
    ring: DifferentialRing,
}

impl RationalOde {
    /// Declares named state derivatives and readouts. All names must be distinct.
    /// The `@bio-ident:` namespace is reserved for generated symbols.
    ///
    /// Right-hand sides and readouts may depend only on time, states, parameters,
    /// and undifferentiated inputs. Elements are taken in the rational-function
    /// field, so only normalized denominators determine the open domain.
    pub fn new(
        time: Symbol,
        dynamics: Vec<(Symbol, RationalFunction)>,
        parameters: Vec<Symbol>,
        inputs: Vec<Symbol>,
        readouts: Vec<(Symbol, RationalFunction)>,
    ) -> Result<Self> {
        if dynamics.is_empty() || readouts.is_empty() {
            return Err(IdentifiabilityError::InvalidModel(
                "at least one state and readout are required",
            ));
        }
        let (states, dynamics): (Vec<_>, Vec<_>) = dynamics.into_iter().unzip();
        let (outputs, readouts): (Vec<_>, Vec<_>) = readouts.into_iter().unzip();
        let fields = parameters
            .iter()
            .chain(&inputs)
            .chain(&outputs)
            .chain(&states);
        if fields
            .clone()
            .chain([&time])
            .any(|symbol| symbol.name().starts_with(INTERNAL_SYMBOL_PREFIX))
        {
            return Err(IdentifiabilityError::InvalidModel(
                "a symbol uses the reserved @bio-ident: namespace",
            ));
        }
        let ring = DifferentialRing::new(
            vec![time.clone()],
            fields.cloned().collect(),
            Ranking::Elimination,
        )?;
        let allowed: BTreeSet<_> = [&time]
            .into_iter()
            .chain(&states)
            .chain(&parameters)
            .chain(&inputs)
            .collect();
        for function in dynamics.iter().chain(&readouts) {
            validate_function(function, &allowed)?;
        }
        Ok(Self {
            time,
            states,
            dynamics,
            parameters,
            inputs,
            outputs,
            readouts,
            ring,
        })
    }

    fn augmented_symbols(&self) -> impl Iterator<Item = &Symbol> {
        self.states.iter().chain(&self.parameters)
    }
}

/// Resource limits for structural analyses. Exhausting a limit is an error.
#[derive(Clone, Copy, Debug)]
pub struct IdentifiabilityLimits {
    max_jet_order: usize,
    max_polynomial_terms: usize,
    max_symbolic_work: usize,
    max_measurement_subsets: usize,
    matrix: SparseMatrixLimits,
    differential: DiffAlgebraLimits,
    algebraic: AlgebraicStatisticsLimits,
}

impl Default for IdentifiabilityLimits {
    fn default() -> Self {
        Self {
            max_jet_order: 12,
            max_polynomial_terms: 4_096,
            max_symbolic_work: 2_000_000,
            max_measurement_subsets: 1_024,
            matrix: SparseMatrixLimits::default(),
            differential: DiffAlgebraLimits::default(),
            algebraic: AlgebraicStatisticsLimits::default(),
        }
    }
}

impl IdentifiabilityLimits {
    /// Highest allowed output or verification derivative order (order zero is a readout).
    #[must_use]
    pub const fn with_max_jet_order(mut self, limit: usize) -> Self {
        self.max_jet_order = limit;
        self
    }

    /// Maximum number of terms in a polynomial handled by the jet and certificate layer.
    #[must_use]
    pub const fn with_max_polynomial_terms(mut self, limit: usize) -> Self {
        self.max_polynomial_terms = limit;
        self
    }

    /// Bounds counted differentiation and multiplication work before field normalization.
    #[must_use]
    pub const fn with_max_symbolic_work(mut self, limit: usize) -> Self {
        self.max_symbolic_work = limit;
        self
    }

    /// Maximum number of measurement subsets tested, including the empty subset.
    #[must_use]
    pub const fn with_max_measurement_subsets(mut self, limit: usize) -> Self {
        self.max_measurement_subsets = limit;
        self
    }

    #[must_use]
    pub const fn with_matrix(mut self, limits: SparseMatrixLimits) -> Self {
        self.matrix = limits;
        self
    }

    #[must_use]
    pub const fn with_differential(mut self, limits: DiffAlgebraLimits) -> Self {
        self.differential = limits;
        self
    }

    #[must_use]
    pub const fn with_algebraic(mut self, limits: AlgebraicStatisticsLimits) -> Self {
        self.algebraic = limits;
        self
    }
}

/// The analysis could not be completed with its input and resource limits.
#[non_exhaustive]
#[derive(Clone, Debug, Eq, Error, PartialEq)]
pub enum IdentifiabilityError {
    #[error("invalid identifiability model: {0}")]
    InvalidModel(&'static str),
    #[error("undeclared symbol in rational function: {0}")]
    UndeclaredSymbol(Symbol),
    #[error("invalid or duplicate candidate state: {0}")]
    InvalidCandidate(Symbol),
    #[error("identifiability exceeded {resource} limit {limit}")]
    ResourceLimit {
        resource: &'static str,
        limit: usize,
    },
    #[error("identifiability certificate invariant failed: {0}")]
    Certificate(&'static str),
    #[error(transparent)]
    Polynomial(#[from] PolynomialError),
    #[error(transparent)]
    Differentiation(#[from] symrs::math::DifferentiationError),
    #[error(transparent)]
    RationalFunction(#[from] RationalFunctionError),
    #[error(transparent)]
    Matrix(#[from] SparseMatrixError),
    #[error(transparent)]
    Differential(#[from] DiffAlgebraError),
    #[error(transparent)]
    Algebraic(#[from] AlgebraicStatisticsError),
}

pub type Result<T> = std::result::Result<T, IdentifiabilityError>;

fn validate_function(function: &RationalFunction, allowed: &BTreeSet<&Symbol>) -> Result<()> {
    for symbol in function
        .numerator()
        .variables()
        .iter()
        .chain(function.denominator().variables())
    {
        if !allowed.contains(symbol) {
            return Err(IdentifiabilityError::UndeclaredSymbol(symbol.clone()));
        }
    }
    Ok(())
}

fn check_limit(exceeded: bool, resource: &'static str, limit: usize) -> Result<()> {
    if exceeded {
        return Err(IdentifiabilityError::ResourceLimit { resource, limit });
    }
    Ok(())
}
