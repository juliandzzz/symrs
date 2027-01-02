use std::collections::{HashMap, HashSet};

use symrs::math::diffeq::diff_algebra::{
    CharacteristicSet, DifferentialRing, Ranking, characteristic_set,
};
use symrs::{Expr, Polynomial, RationalFunction, Symbol};

use super::jets::Derivation;
use super::{
    INTERNAL_SYMBOL_PREFIX, IdentifiabilityError, IdentifiabilityLimits, RationalOde, Result,
    check_limit,
};

/// The input-output part of a generic differential characteristic chain.
///
/// Coefficients may involve the unknown constant parameters and time. The chain
/// is not a classification of singular trajectories or a positive-real solution
/// set. Its input-output equations represent differential relations of the
/// rational model, not assertions that arbitrary solutions lift pointwise.
#[derive(Clone, Debug)]
pub struct InputOutputCharacteristicSet {
    ring: DifferentialRing,
    chain: CharacteristicSet,
    equations: Vec<Polynomial>,
    denominators: Vec<Polynomial>,
}

impl InputOutputCharacteristicSet {
    /// The differential ring used to construct named jet coordinates.
    pub const fn ring(&self) -> &DifferentialRing {
        &self.ring
    }

    /// The full chain, including parameter constancy, hidden-state equations and
    /// denominator localizations. Its initials and separants define its regular locus.
    pub const fn chain(&self) -> &CharacteristicSet {
        &self.chain
    }

    /// The characteristic equations with output leaders. No hidden-state or
    /// localization jets occur in them.
    pub fn equations(&self) -> &[Polynomial] {
        &self.equations
    }

    /// Normalized, nonconstant model denominators that have been localized.
    pub fn source_denominators(&self) -> &[Polynomial] {
        &self.denominators
    }
}

impl RationalOde {
    /// Differentially eliminates hidden state jets after clearing and localizing
    /// denominators. Checks that the resulting regular locus contains the generic
    /// rational model before returning the input-output characteristic equations.
    pub fn input_output_characteristic_set(
        &self,
        limits: IdentifiabilityLimits,
    ) -> Result<InputOutputCharacteristicSet> {
        let mut derivation = self.derivation(limits);
        let mut seen = HashSet::new();
        let mut denominators = Vec::new();
        for function in self.dynamics.iter().chain(&self.readouts) {
            derivation.work.polynomial(function.numerator())?;
            let denominator = function.denominator();
            derivation.work.polynomial(denominator)?;
            if !denominator.variables().is_empty() && seen.insert(denominator) {
                denominators.push(denominator.clone());
            }
        }
        let mut fields: Vec<_> = self
            .parameters
            .iter()
            .chain(&self.inputs)
            .chain(&self.outputs)
            .chain(&self.states)
            .cloned()
            .collect();
        let inverse_symbols: Vec<_> = (0..denominators.len())
            .map(|i| Symbol::new(format!("{INTERNAL_SYMBOL_PREFIX}inverse:{i}")))
            .collect();
        fields.extend(inverse_symbols.iter().cloned());
        let ring = DifferentialRing::new(vec![self.time.clone()], fields, Ranking::Elimination)?;
        let mut equations = Vec::new();
        for parameter in &self.parameters {
            equations.push(ring.polynomial(&ring.coordinate(parameter, &[1])?)?);
        }
        for ((symbol, value), order) in self
            .states
            .iter()
            .zip(&self.dynamics)
            .map(|pair| (pair, 1))
            .chain(
                self.outputs
                    .iter()
                    .zip(&self.readouts)
                    .map(|pair| (pair, 0)),
            )
        {
            let leader = ring.polynomial(&ring.coordinate(symbol, &[order])?)?;
            equations
                .push(derivation.work.product(&leader, value.denominator())? - value.numerator());
        }
        for (inverse, denominator) in inverse_symbols.iter().zip(&denominators) {
            let symbol = Polynomial::from_expr(&Expr::from(inverse))?;
            equations.push(derivation.work.product(&symbol, denominator)? - Polynomial::one());
        }
        let chain = characteristic_set(&ring, &equations, limits.differential)?;
        if chain.is_unit() {
            return Err(IdentifiabilityError::Certificate(
                "the differential chain rejected a nonempty rational graph",
            ));
        }
        let output_start = self.parameters.len() + self.inputs.len();
        let output_end = output_start + self.outputs.len();
        let variable = |symbol: &Symbol| RationalFunction::variable(symbol.clone());
        let initial_values = self
            .parameters
            .iter()
            .chain(&self.inputs)
            .map(variable)
            .chain(self.readouts.iter().cloned())
            .chain(self.states.iter().map(variable));
        let mut interpretation = Interpretation::new(initial_values, derivation, &denominators)?;
        for factor in chain.non_degeneracy_conditions() {
            interpretation.verify_nonzero(&ring, factor, limits)?;
        }
        let mut equations = Vec::new();
        for polynomial in chain.equations() {
            if ring
                .leader(polynomial)?
                .is_some_and(|jet| (output_start..output_end).contains(&jet.field()))
            {
                equations.push(polynomial.clone());
            }
        }
        Ok(InputOutputCharacteristicSet {
            ring,
            chain,
            equations,
            denominators,
        })
    }
}

struct Interpretation<'a> {
    jets: Vec<Vec<RationalFunction>>,
    derivation: Derivation<'a>,
}

impl<'a> Interpretation<'a> {
    fn new(
        initial_values: impl Iterator<Item = RationalFunction>,
        derivation: Derivation<'a>,
        denominators: &[Polynomial],
    ) -> Result<Self> {
        let mut jets: Vec<_> = initial_values.map(|value| vec![value]).collect();
        for denominator in denominators {
            jets.push(vec![RationalFunction::new(
                Polynomial::one(),
                denominator.clone(),
            )?]);
        }
        Ok(Self { jets, derivation })
    }

    fn verify_nonzero(
        &mut self,
        ring: &DifferentialRing,
        factor: Polynomial,
        limits: IdentifiabilityLimits,
    ) -> Result<()> {
        self.derivation.work.polynomial(&factor)?;
        let mut replacements = HashMap::new();
        for symbol in factor.variables() {
            let coordinate = Polynomial::from_expr(&Expr::from(symbol))?;
            if let Some(jet) = ring.leader(&coordinate)? {
                check_limit(
                    jet.order() > limits.max_jet_order,
                    "certificate jet order",
                    limits.max_jet_order,
                )?;
                let values = &mut self.jets[jet.field()];
                while values.len() <= jet.order() {
                    values.push(
                        self.derivation
                            .derive(values.last().expect("field has an order-zero value"))?,
                    );
                }
                replacements.insert(symbol.clone(), values[jet.order()].clone());
            }
        }
        let value = RationalFunction::from_polynomial(factor).substitute(&replacements)?;
        self.derivation.work.polynomial(value.numerator())?;
        self.derivation.work.polynomial(value.denominator())?;
        if value.is_zero() {
            return Err(IdentifiabilityError::Certificate(
                "differential initial or separant vanishes on the generic model",
            ));
        }
        Ok(())
    }
}
