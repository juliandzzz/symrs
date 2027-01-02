//! Absolute concentration robustness (ACR) of positive mass-action equilibria.

use std::collections::{BTreeMap, HashMap};

use num_rational::BigRational;
use num_traits::{Signed, Zero};
use symrs::math::SymbolicMatrixLimits;
use symrs::{Polynomial, RationalFunction, Symbol};
use symrs_algebra::ideal::ideals::ModuleIdealLimits;

use crate::CrntError;
use crate::network::{ReactionNetwork, Species};

mod algebraic;
mod structural;
#[cfg(test)]
mod tests;

pub use algebraic::{AlgebraicAcrCertificate, AlgebraicAcrOutcome, certify_algebraic_acr};
pub use structural::{
    ShinarFeinbergCandidate, ShinarFeinbergCertificate, certify_shinar_feinberg,
    shinar_feinberg_candidates,
};

/// Finite computation limits for structural and algebraic ACR analysis.
#[derive(Clone, Copy, Debug)]
pub struct AcrLimits {
    matrix: SymbolicMatrixLimits,
    ideal: ModuleIdealLimits,
    max_complex_pairs: usize,
    max_witness_bits: u64,
}

impl Default for AcrLimits {
    fn default() -> Self {
        Self {
            matrix: SymbolicMatrixLimits::default(),
            ideal: ModuleIdealLimits::default(),
            max_complex_pairs: 32_768,
            max_witness_bits: 4_096,
        }
    }
}

impl AcrLimits {
    /// Bounds the exact structural linear algebra.
    #[must_use]
    pub const fn with_matrix(mut self, limits: SymbolicMatrixLimits) -> Self {
        self.matrix = limits;
        self
    }

    /// Bounds Gröbner basis computations in saturation and elimination.
    #[must_use]
    pub const fn with_ideal(mut self, limits: ModuleIdealLimits) -> Self {
        self.ideal = limits;
        self
    }

    /// Bounds the number of nonterminal complex pairs examined.
    #[must_use]
    pub const fn with_max_complex_pairs(mut self, limit: usize) -> Self {
        self.max_complex_pairs = limit;
        self
    }

    /// Bounds each numerator and denominator of the supplied witness coordinates.
    #[must_use]
    pub const fn with_max_witness_bits(mut self, limit: u64) -> Self {
        self.max_witness_bits = limit;
        self
    }
}

/// Parameter-only formula shared by all positive steady states wherever its guard holds.
///
/// This implication alone does not assert existence of positive steady states. Both the
/// rates and species concentrations are assumed strictly positive; conservation totals
/// are not fixed. The guard is the uncancelled coefficient used to solve the invariant.
#[derive(Clone, Debug)]
pub struct AcrInvariant {
    species: Species,
    value: RationalFunction,
    guard: Polynomial,
}

impl AcrInvariant {
    /// Species whose concentration is given by the formula.
    pub fn species(&self) -> &Species {
        &self.species
    }

    /// Exact concentration as a rational function of the rate parameters.
    /// The function is certified only where [`Self::guard`] is nonzero.
    pub fn value(&self) -> &RationalFunction {
        &self.value
    }

    /// Parameter polynomial that must not vanish, even when cancellation in
    /// [`Self::value`] makes the reduced rational function defined there.
    pub fn guard(&self) -> &Polynomial {
        &self.guard
    }

    /// Evaluates the guarded formula at exact rate values, returning `None` when
    /// the guard vanishes. Does not check positivity or existence at these rates.
    pub fn evaluate(
        &self,
        rates: &HashMap<Symbol, BigRational>,
    ) -> Result<Option<BigRational>, CrntError> {
        if evaluate_polynomial(&self.guard, rates)?.is_zero() {
            return Ok(None);
        }
        Ok(Some(self.value.evaluate(rates)?))
    }

    fn new(species: &Species, numerator: Polynomial, guard: Polynomial) -> Result<Self, CrntError> {
        let value = RationalFunction::new(numerator, guard.clone())?;
        Ok(Self {
            species: species.clone(),
            value,
            guard,
        })
    }
}

/// A verified strictly positive rational steady state at its recorded rates.
#[derive(Clone, Debug)]
pub struct PositiveSteadyState {
    point: HashMap<Symbol, BigRational>,
}

impl PositiveSteadyState {
    /// Complete assignment of species concentrations and symbolic rate parameters.
    pub fn point(&self) -> &HashMap<Symbol, BigRational> {
        &self.point
    }

    fn verify(
        network: &ReactionNetwork,
        equations: &[Polynomial],
        point: &BTreeMap<Symbol, BigRational>,
        limits: AcrLimits,
    ) -> Result<Self, CrntError> {
        let point = network
            .species()
            .map(|species| species.symbol().clone())
            .chain(network.parameters())
            .map(|symbol| {
                let value = point
                    .get(&symbol)
                    .ok_or_else(|| CrntError::MissingValue(symbol.clone()))?;
                if !value.is_positive() {
                    return Err(CrntError::NonPositiveValue(symbol));
                }
                if value.numer().bits().max(value.denom().bits()) > limits.max_witness_bits {
                    return Err(CrntError::PointValueLimit {
                        symbol,
                        limit: limits.max_witness_bits,
                    });
                }
                Ok((symbol, value.clone()))
            })
            .collect::<Result<_, _>>()?;
        for equation in equations {
            if !evaluate_polynomial(equation, &point)?.is_zero() {
                return Err(CrntError::InvalidSteadyStateWitness {
                    reason: "a mass-action ODE residual is nonzero",
                });
            }
        }
        Ok(Self { point })
    }
}

fn validate_species(network: &ReactionNetwork, species: &Species) -> Result<(), CrntError> {
    if !network.species().any(|member| member == species) {
        return Err(CrntError::UnknownAcrSpecies(species.symbol().clone()));
    }
    Ok(())
}

fn evaluate_polynomial(
    polynomial: &Polynomial,
    point: &HashMap<Symbol, BigRational>,
) -> Result<BigRational, CrntError> {
    Ok(RationalFunction::from_polynomial(polynomial.clone()).evaluate(point)?)
}
