//! Exact parameter regions and positive equilibrium witnesses.

use std::collections::{BTreeMap, BTreeSet};

use num_rational::BigRational;
use symrs::real_geometry::CadLimits;
use symrs::real_geometry::formula::RealFormula;
use symrs::{Expr, RealAlgebraic, RealAlgebraicLimits, Symbol, SymbolicMatrixLimits};
use symrs_core::substitute;

use crate::dynamics::{HurwitzAnalysis, reduced_jacobian};
use crate::network::ReactionNetwork;
use crate::{CrntError, require_positive};

mod cubic;
mod fibers;
mod fold;

use fibers::{matching_cells, specialize};

/// Bounds for exact symbolic linear algebra, real projection and root isolation.
#[derive(Clone, Copy, Debug, Default)]
pub struct BifurcationLimits {
    matrix: SymbolicMatrixLimits,
    cad: CadLimits,
    roots: RealAlgebraicLimits,
}

impl BifurcationLimits {
    #[must_use]
    pub const fn with_matrix(mut self, matrix: SymbolicMatrixLimits) -> Self {
        self.matrix = matrix;
        self
    }

    #[must_use]
    pub const fn with_cad(mut self, cad: CadLimits) -> Self {
        self.cad = cad;
        self
    }

    #[must_use]
    pub const fn with_roots(mut self, roots: RealAlgebraicLimits) -> Self {
        self.roots = roots;
        self
    }
}

/// An existential projection of a positive equilibrium locus onto rates and
/// supplied symbolic conservation totals.
#[derive(Clone, Debug)]
pub struct BifurcationRegion {
    locus: RealFormula,
    parameters: BTreeSet<Symbol>,
    species: Vec<Symbol>,
    other_species: Vec<Symbol>,
    closed_form: Option<RealFormula>,
}

/// A CAD sample with exact algebraic coordinates. States are indexed by the
/// original species symbols, including both states for multistationarity.
#[derive(Clone, Debug)]
pub struct BifurcationWitness {
    pub parameters: BTreeMap<Symbol, RealAlgebraic>,
    pub states: Vec<EquilibriumPoint>,
}

/// A positive equilibrium in the original network species coordinates.
pub type EquilibriumPoint = BTreeMap<Symbol, RealAlgebraic>;

/// A complete count and exact samples of a positive steady-state fiber.
#[derive(Clone, Debug)]
pub enum PositiveSteadyStates {
    /// One point per distinct equilibrium, regardless of multiplicity.
    Finite(Vec<EquilibriumPoint>),
    /// The fiber includes a positive-dimensional real cell.
    Infinite { sample: EquilibriumPoint },
}

/// The parameter region with at least two distinct positive equilibria in the
/// same class. `totals` follow `SteadyStateSystem::conservation_forms`.
pub fn multistationarity_region(
    network: &ReactionNetwork,
    totals: &[Expr],
    limits: BifurcationLimits,
) -> Result<BifurcationRegion, CrntError> {
    let mut region = BifurcationRegion::positive(network, totals, limits)?;
    let mut used = region.parameters.clone();
    used.extend(region.species.iter().cloned());
    region.other_species = (0..region.species.len())
        .map(|index| fresh_symbol(&mut used, &format!("_crnt_second_{index}")))
        .collect();
    let pairs = region.species.iter().zip(&region.other_species);
    let other = rename(&region.locus, pairs.clone())?;
    let different = pairs
        .map(|(x, y)| RealFormula::expr_ne(&Expr::symbol(x.name()), &Expr::symbol(y.name())))
        .collect::<Result<Vec<_>, _>>()?;
    region.locus = RealFormula::and_all([region.locus, other, RealFormula::or_all(different)]);
    if let Some(discriminant) = cubic::AlternatingCubic::from_network(network)? {
        region.closed_form = Some(require_positive(
            vec![discriminant.multistationarity()?],
            &region.parameters,
        )?);
    }
    Ok(region)
}

/// The simple equilibrium fold locus for a chosen rate parameter, with the
/// class totals held fixed. Certifies a simple zero eigenvalue and both
/// nonzero fold contractions; does not exclude other imaginary eigenvalues.
pub fn saddle_node_region(
    network: &ReactionNetwork,
    totals: &[Expr],
    varying_rate: &Symbol,
    limits: BifurcationLimits,
) -> Result<BifurcationRegion, CrntError> {
    if !network.parameters().contains(varying_rate)
        || totals
            .iter()
            .any(|total| total.as_symbol() == Some(varying_rate))
    {
        return Err(CrntError::InvalidBifurcation {
            reason: "fold direction must vary a rate parameter independently of the totals",
        });
    }
    let mut region = BifurcationRegion::positive(network, totals, limits)?;
    region.locus = RealFormula::and_all([
        region.locus,
        fold::conditions(network, varying_rate, limits.matrix)?,
    ]);
    if let Some(discriminant) = cubic::AlternatingCubic::from_network(network)? {
        region.closed_form = Some(require_positive(
            vec![discriminant.fold(varying_rate)?],
            &region.parameters,
        )?);
    }
    Ok(region)
}

/// The spectral Hopf locus: one simple imaginary pair and all other
/// stoichiometric eigenvalues strictly in the left half-plane. This locus
/// alone does not certify transversality, nonlinear nondegeneracy or cycles.
pub fn spectral_hopf_region(
    network: &ReactionNetwork,
    totals: &[Expr],
    limits: BifurcationLimits,
) -> Result<BifurcationRegion, CrntError> {
    let mut region = BifurcationRegion::positive(network, totals, limits)?;
    let mut used = region.parameters.clone();
    used.extend(region.species.iter().cloned());
    let lambda = fresh_symbol(&mut used, "_crnt_lambda");
    let jacobian = reduced_jacobian(network, limits.matrix)?;
    let hurwitz = HurwitzAnalysis::from_jacobian(&jacobian, &lambda, limits.matrix)?;
    region.locus = RealFormula::and_all([region.locus, hurwitz.spectral_hopf_conditions()?]);
    Ok(region)
}

/// Certifies the complete positive equilibrium fiber for exact rational rates
/// and totals. One-dimensional fibers use real root isolation; general
/// fibers are counted by the dimensions of certified sign-invariant CAD cells.
pub fn positive_steady_states(
    network: &ReactionNetwork,
    totals: &[Expr],
    parameters: &BTreeMap<Symbol, BigRational>,
    limits: BifurcationLimits,
) -> Result<PositiveSteadyStates, CrntError> {
    let region = BifurcationRegion::positive(network, totals, limits)?;
    region.validate_assignment(parameters)?;
    if let [species] = region.species.as_slice()
        && totals.is_empty()
    {
        return fibers::univariate(network, species, parameters, limits.roots);
    }
    let locus = specialize(&region.locus, parameters)?;
    let mut points = Vec::new();
    let (tree, predicate) = matching_cells(&locus, &region.species, limits.cad)?;
    for cell in tree.cells_at(region.species.len()) {
        if predicate.holds(cell) {
            let sample = cell.sample().iter().cloned().collect();
            if cell.dimension() > 0 {
                return Ok(PositiveSteadyStates::Infinite { sample });
            }
            points.push(sample);
        }
    }
    Ok(PositiveSteadyStates::Finite(points))
}

impl BifurcationRegion {
    /// Positive equilibrium constraints before eliminating species coordinates.
    pub fn lifted_locus(&self) -> &RealFormula {
        &self.locus
    }

    pub fn parameters(&self) -> impl ExactSizeIterator<Item = &Symbol> {
        self.parameters.iter()
    }

    /// An exact parameter-only formula, with species existentially quantified
    /// unless a closed-form discriminant criterion is available.
    pub fn predicate(&self) -> RealFormula {
        self.closed_form.clone().unwrap_or_else(|| {
            self.species
                .iter()
                .chain(&self.other_species)
                .rev()
                .fold(self.locus.clone(), |body, variable| {
                    RealFormula::exists(variable.clone(), body)
                })
        })
    }

    /// Eliminates all species quantifiers over the reals.
    pub fn quantifier_free(&self, limits: CadLimits) -> Result<RealFormula, CrntError> {
        Ok(self.predicate().eliminate_quantifiers_with_limits(limits)?)
    }

    /// Returns an exact joint parameter/state witness, or certifies emptiness.
    pub fn witness(&self, limits: CadLimits) -> Result<Option<BifurcationWitness>, CrntError> {
        let variables: Vec<_> = self
            .parameters
            .iter()
            .chain(&self.species)
            .chain(&self.other_species)
            .cloned()
            .collect();
        let (tree, predicate) = matching_cells(&self.locus, &variables, limits)?;
        Ok(tree
            .cells_at(variables.len())
            .find(|cell| predicate.holds(cell))
            .map(|cell| self.witness_from_sample(cell.sample().iter().cloned().collect())))
    }

    /// Certifies membership and reconstructs steady-state witnesses in one
    /// rational parameter fiber, avoiding a CAD of unrelated fibers.
    pub fn witness_at(
        &self,
        parameters: &BTreeMap<Symbol, BigRational>,
        limits: CadLimits,
    ) -> Result<Option<BifurcationWitness>, CrntError> {
        self.validate_assignment(parameters)?;
        let locus = specialize(&self.locus, parameters)?;
        let variables: Vec<_> = self
            .species
            .iter()
            .chain(&self.other_species)
            .cloned()
            .collect();
        let (tree, predicate) = matching_cells(&locus, &variables, limits)?;
        let Some(cell) = tree
            .cells_at(variables.len())
            .find(|cell| predicate.holds(cell))
        else {
            return Ok(None);
        };
        let mut sample: BTreeMap<_, _> = cell.sample().iter().cloned().collect();
        for (symbol, value) in parameters {
            sample.insert(symbol.clone(), RealAlgebraic::from_rational(value.clone())?);
        }
        Ok(Some(self.witness_from_sample(sample)))
    }

    fn positive(
        network: &ReactionNetwork,
        totals: &[Expr],
        limits: BifurcationLimits,
    ) -> Result<Self, CrntError> {
        let locus = network
            .steady_state_system_with_limits(limits.matrix)?
            .positive_locus(totals)?;
        let mut parameters = network.parameters();
        parameters.extend(totals.iter().filter_map(|total| total.as_symbol().cloned()));
        Ok(Self {
            locus,
            parameters,
            species: network
                .species()
                .map(|species| species.symbol().clone())
                .collect(),
            other_species: Vec::new(),
            closed_form: None,
        })
    }

    fn validate_assignment(&self, point: &BTreeMap<Symbol, BigRational>) -> Result<(), CrntError> {
        if let Some(symbol) = self
            .parameters
            .iter()
            .find(|symbol| !point.contains_key(*symbol))
        {
            return Err(CrntError::MissingValue(symbol.clone()));
        }
        if point.len() != self.parameters.len() {
            return Err(CrntError::InvalidBifurcation {
                reason: "unknown parameter in specialization",
            });
        }
        Ok(())
    }

    fn witness_from_sample(
        &self,
        mut sample: BTreeMap<Symbol, RealAlgebraic>,
    ) -> BifurcationWitness {
        let mut states = vec![
            self.species
                .iter()
                .map(|x| {
                    (
                        x.clone(),
                        sample.remove(x).expect("CAD sampled every species"),
                    )
                })
                .collect(),
        ];
        if !self.other_species.is_empty() {
            states.push(
                self.species
                    .iter()
                    .zip(&self.other_species)
                    .map(|(x, y)| {
                        (
                            x.clone(),
                            sample.remove(y).expect("CAD sampled every second species"),
                        )
                    })
                    .collect(),
            );
        }
        BifurcationWitness {
            parameters: sample,
            states,
        }
    }
}

fn rename<'a>(
    formula: &RealFormula,
    pairs: impl Iterator<Item = (&'a Symbol, &'a Symbol)>,
) -> Result<RealFormula, CrntError> {
    #[expect(
        clippy::mutable_key_type,
        reason = "Expr only caches its immutable structural hash"
    )]
    let replacements = pairs
        .map(|(x, y)| (Expr::symbol(x.name()), Expr::symbol(y.name())))
        .collect();
    fibers::map_atoms(formula, &mut |expression| {
        Ok(substitute(expression, &replacements)?)
    })
}

fn fresh_symbol(used: &mut BTreeSet<Symbol>, base: &str) -> Symbol {
    let mut name = base.to_owned();
    while !used.insert(Symbol::new(&name)) {
        name.push('_');
    }
    Symbol::new(name)
}

#[cfg(test)]
mod tests;
