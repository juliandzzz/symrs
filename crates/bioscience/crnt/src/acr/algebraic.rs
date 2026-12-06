use std::collections::BTreeMap;

use num_rational::BigRational;
use symrs::{Expr, Polynomial, Symbol};
use symrs_algebra::ideal::ideals::PolynomialIdeal;
use symrs_algebra::polynomial::Monomial;

use crate::CrntError;
use crate::network::{ReactionNetwork, Species};

use super::{AcrInvariant, AcrLimits, PositiveSteadyState, validate_species};

/// An exact saturated-ideal invariant and existence evidence off its exceptional locus.
#[derive(Clone, Debug)]
pub struct AlgebraicAcrCertificate {
    invariant: AcrInvariant,
    witness: PositiveSteadyState,
}

impl AlgebraicAcrCertificate {
    /// A concentration formula valid at strictly positive steady states wherever
    /// its parameter guard is nonzero.
    pub fn invariant(&self) -> &AcrInvariant {
        &self.invariant
    }

    /// Exact existence evidence at one rate point outside the exceptional locus.
    pub fn witness(&self) -> &PositiveSteadyState {
        &self.witness
    }
}

/// Analysis of the species-product saturation of the steady-state ideal.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub enum AlgebraicAcrOutcome {
    /// The saturated ideal is the unit ideal: there are no positive steady states.
    EmptyTorus,
    /// No linear relation was extracted from the eliminated basis. This is not a
    /// proof of non-robustness; nonlinear relations or positivity can force ACR.
    NoLinearInvariant,
    /// A guarded relationship was proved, but no positive witness was supplied.
    Conditional(AcrInvariant),
    /// The supplied positive state satisfies the ODEs, but every extracted
    /// linear relation has zero leading coefficient at its rates.
    ExceptionalWitness {
        /// One of the proved conditional invariants for the species.
        invariant: AcrInvariant,
        /// Verified positive steady state, outside the invariant’s asserted domain.
        witness: PositiveSteadyState,
    },
    /// A guarded relationship and a positive witness within its domain.
    Certified(AlgebraicAcrCertificate),
}

/// Computes ACR by saturating by the product of all species and using the
/// exact Gröbner backend (certified modular F4 with exact fallback) to eliminate
/// all other species. Rate parameters are variables over Q throughout, not
/// invertible elements of a coefficient field.
///
/// For `a(k) x + b(k)` in the projected basis, the certified value is
/// `-b(k)/a(k)` only on the locus `a(k) != 0`. A supplied witness is verified
/// exactly; without one the result is conditional and asserts no existence.
pub fn certify_algebraic_acr(
    network: &ReactionNetwork,
    species: &Species,
    point: Option<&BTreeMap<Symbol, BigRational>>,
    limits: AcrLimits,
) -> Result<AlgebraicAcrOutcome, CrntError> {
    validate_species(network, species)?;
    let equations = network.mass_action_polynomials()?;
    let witness = point
        .map(|point| PositiveSteadyState::verify(network, &equations, point, limits))
        .transpose()?;
    let elimination = saturated_elimination(network, species, equations, limits.ideal)?;
    if elimination.is_unit_ideal() {
        return Ok(AlgebraicAcrOutcome::EmptyTorus);
    }
    let mut first_exception = None;
    for relation in elimination.generators() {
        let Some([offset, guard]) = affine_coefficients(&relation, species.symbol()) else {
            continue;
        };
        let invariant = AcrInvariant::new(species, -offset, guard)?;
        let Some(witness) = &witness else {
            return Ok(AlgebraicAcrOutcome::Conditional(invariant));
        };
        if invariant.evaluate(witness.point())?.is_some() {
            return Ok(AlgebraicAcrOutcome::Certified(AlgebraicAcrCertificate {
                invariant,
                witness: witness.clone(),
            }));
        }
        first_exception.get_or_insert(invariant);
    }
    Ok(match (first_exception, witness) {
        (Some(invariant), Some(witness)) => {
            AlgebraicAcrOutcome::ExceptionalWitness { invariant, witness }
        }
        _ => AlgebraicAcrOutcome::NoLinearInvariant,
    })
}

fn saturated_elimination(
    network: &ReactionNetwork,
    target: &Species,
    equations: Vec<Polynomial>,
    limits: symrs_algebra::ideal::ideals::ModuleIdealLimits,
) -> Result<PolynomialIdeal, CrntError> {
    let concentrations = || network.species().map(|species| species.symbol());
    let ring = concentrations().cloned().chain(network.parameters());
    let product = Polynomial::from_expr(&Expr::mul(
        concentrations().map(|symbol| Expr::symbol(symbol.name())),
    ))?;
    let ideal = PolynomialIdeal::new_with_limits(equations, ring, limits)?;
    let saturated = ideal.saturate_with_limits(&product, limits)?;
    let eliminate = concentrations()
        .filter(|&symbol| symbol != target.symbol())
        .cloned()
        .collect::<Vec<_>>();
    Ok(saturated.eliminate_with_limits(&eliminate, limits)?)
}

fn affine_coefficients(polynomial: &Polynomial, target: &Symbol) -> Option<[Polynomial; 2]> {
    let index = polynomial.variables().binary_search(target).ok()?;
    let mut coefficients = [BTreeMap::new(), BTreeMap::new()];
    for (exponents, coefficient) in polynomial.terms() {
        let terms = coefficients.get_mut(exponents[index] as usize)?;
        let powers = exponents[..index].iter().chain(&exponents[index + 1..]);
        terms.insert(Monomial(powers.copied().collect()), coefficient.clone());
    }
    if coefficients[1].is_empty() {
        return None;
    }
    let mut variables = polynomial.variables().to_vec();
    variables.remove(index);
    Some(coefficients.map(|terms| Polynomial {
        variables: variables.clone(),
        terms,
    }))
}
