//! Exact parameter regions and positive equilibrium witnesses.

use std::collections::{BTreeMap, BTreeSet};

use num_rational::BigRational;
use num_traits::Signed;
use symrs::math::{RealAlgebraicLimits, SymbolicMatrixLimits};
use symrs::real_geometry::CadLimits;
use symrs::real_geometry::formula::RealFormula;
use symrs::{Expr, RealAlgebraic, Symbol};
use symrs_core::substitute;
use symrs_verify::smt::{self, SmtFormula, SmtLimits, SmtResult};

use crate::dynamics::{DeterminantSign, HurwitzAnalysis, newton, reduced_jacobian};
use crate::network::{ConservationChart, ReactionNetwork};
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
    pub const fn unbounded() -> Self {
        Self {
            matrix: SymbolicMatrixLimits::unbounded(),
            cad: CadLimits::unbounded(),
            roots: RealAlgebraicLimits::unbounded(),
        }
    }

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
    conservation: Option<(RealFormula, ConservationChart)>,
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
    let system = network.steady_state_system_with_limits(limits.matrix)?;
    let locus = system.positive_locus(totals)?;
    let mut region = BifurcationRegion::from_locus(network, totals, locus);
    let mut used = region.parameters.clone();
    used.extend(region.species.iter().cloned());
    region.other_species = (0..region.species.len())
        .map(|index| fresh_symbol(&mut used, &format!("_crnt_second_{index}")))
        .collect();
    region.locus = pair_locus(region.locus, &region.species, &region.other_species)?;
    let chart = system.equilibrium_chart(totals, &BTreeMap::new(), limits.matrix)?;
    let coordinates = chart.coordinates();
    if coordinates.is_empty() {
        // Each parameter tuple determines at most one state.
        region.closed_form = Some(RealFormula::False);
        return Ok(region);
    }
    if !chart.reconstruction().is_empty() {
        // Preserve the names of the second copy used in the public lifted locus.
        region.other_species = region
            .species
            .iter()
            .zip(region.other_species)
            .filter_map(|(x, y)| coordinates.binary_search(x).is_ok().then_some(y))
            .collect();
        region.species = coordinates.to_vec();
        let reduced = pair_locus(chart.positive_locus()?, coordinates, &region.other_species)?;
        let lifted = std::mem::replace(&mut region.locus, reduced);
        region.conservation = Some((lifted, chart));
    }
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
    // The last Hurwitz determinant must vanish. All its variables are
    // concentrations or rate parameters, both strictly positive here.
    if let Some(last) = hurwitz.determinants().last()
        && matches!(
            newton::coefficient_sign(last),
            Some(DeterminantSign::StrictlyPositive | DeterminantSign::StrictlyNegative)
        )
    {
        region.closed_form = Some(RealFormula::False);
    }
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
    let system = network.steady_state_system_with_limits(limits.matrix)?;
    let region = BifurcationRegion::from_locus(network, totals, system.positive_locus(totals)?);
    region.validate_assignment(parameters)?;
    if let [species] = region.species.as_slice()
        && totals.is_empty()
    {
        return fibers::univariate(network, species, parameters, limits.roots);
    }
    if network
        .parameters()
        .iter()
        .any(|x| !parameters[x].is_positive())
    {
        return Ok(PositiveSteadyStates::Finite(Vec::new()));
    }
    let chart = system.equilibrium_chart(totals, parameters, limits.matrix)?;
    let locus = chart.positive_locus()?;
    let coordinates = chart.coordinates();
    let constants = BTreeMap::new();
    let mut points = Vec::new();
    if coordinates.is_empty() {
        if locus.evaluate(&[], limits.cad)? {
            points.push(chart.reconstruct(BTreeMap::new(), &constants, limits.roots)?);
        }
        return Ok(PositiveSteadyStates::Finite(points));
    }
    let (tree, predicate) = matching_cells(&locus, coordinates, limits.cad)?;
    for cell in tree.cells_at(coordinates.len()) {
        if predicate.holds(cell) {
            let sample = chart.reconstruct(
                cell.sample().iter().cloned().collect(),
                &constants,
                limits.roots,
            )?;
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
        self.conservation
            .as_ref()
            .map_or(&self.locus, |(lifted, _)| lifted)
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

    /// Decide whether this region intersects a quantifier-free parameter domain.
    /// A SAT model may include independent concentration coordinates; `Unknown`
    /// is not a proof of disjointness. Use `witness_at` for full state vectors.
    pub fn verify_intersection(
        &self,
        domain: &RealFormula,
        limits: SmtLimits,
    ) -> crate::Result<SmtResult> {
        if !domain.free_variables().is_subset(&self.parameters) {
            return Err(CrntError::InvalidBifurcation {
                reason: "parameter domain contains an unknown variable",
            });
        }
        let locus = self.closed_form.as_ref().unwrap_or(&self.locus);
        let query = SmtFormula::from_real_formula(locus)? & SmtFormula::from_real_formula(domain)?;
        Ok(smt::solve(&query, limits))
    }

    /// Returns an exact joint parameter/state witness, or certifies emptiness.
    pub fn witness(&self, limits: CadLimits) -> Result<Option<BifurcationWitness>, CrntError> {
        if matches!(self.closed_form, Some(RealFormula::False)) {
            return Ok(None);
        }
        let variables: Vec<_> = self
            .parameters
            .iter()
            .chain(&self.species)
            .chain(&self.other_species)
            .cloned()
            .collect();
        let (tree, predicate) = matching_cells(&self.locus, &variables, limits)?;
        tree.cells_at(variables.len())
            .find(|cell| predicate.holds(cell))
            .map(|cell| self.witness_from_sample(cell.sample().iter().cloned().collect(), limits))
            .transpose()
    }

    /// Certifies membership and reconstructs steady-state witnesses in one
    /// rational parameter fiber, avoiding a CAD of unrelated fibers.
    pub fn witness_at(
        &self,
        parameters: &BTreeMap<Symbol, BigRational>,
        limits: CadLimits,
    ) -> Result<Option<BifurcationWitness>, CrntError> {
        self.validate_assignment(parameters)?;
        if matches!(self.closed_form, Some(RealFormula::False)) {
            return Ok(None);
        }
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
        self.witness_from_sample(sample, limits).map(Some)
    }

    fn positive(
        network: &ReactionNetwork,
        totals: &[Expr],
        limits: BifurcationLimits,
    ) -> Result<Self, CrntError> {
        let locus = network
            .steady_state_system_with_limits(limits.matrix)?
            .positive_locus(totals)?;
        Ok(Self::from_locus(network, totals, locus))
    }

    fn from_locus(network: &ReactionNetwork, totals: &[Expr], locus: RealFormula) -> Self {
        let mut parameters = network.parameters();
        parameters.extend(totals.iter().filter_map(|total| total.as_symbol().cloned()));
        Self {
            locus,
            parameters,
            species: network
                .species()
                .map(|species| species.symbol().clone())
                .collect(),
            other_species: Vec::new(),
            closed_form: None,
            conservation: None,
        }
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
        limits: CadLimits,
    ) -> Result<BifurcationWitness, CrntError> {
        let parameters = self
            .parameters
            .iter()
            .map(|symbol| {
                let value = sample.remove(symbol).expect("CAD sampled every parameter");
                (symbol.clone(), value)
            })
            .collect();
        let mut states = Vec::new();
        for names in [&self.species, &self.other_species] {
            if names.is_empty() && !states.is_empty() {
                break;
            }
            let state = self
                .species
                .iter()
                .zip(names)
                .map(|(x, name)| {
                    let value = sample
                        .remove(name)
                        .expect("CAD sampled every concentration coordinate");
                    (x.clone(), value)
                })
                .collect();
            states.push(match &self.conservation {
                Some((_, chart)) => {
                    chart.reconstruct(state, &parameters, limits.real_algebraic_limits())?
                }
                None => state,
            });
        }
        Ok(BifurcationWitness { parameters, states })
    }
}

fn pair_locus(
    first: RealFormula,
    species: &[Symbol],
    other_species: &[Symbol],
) -> Result<RealFormula, CrntError> {
    let pairs = species.iter().zip(other_species);
    let replacements = pairs
        .clone()
        .map(|(x, y)| (Expr::symbol(x.name()), Expr::symbol(y.name())))
        .collect();
    let other = fibers::map_atoms(&first, &mut |expression| {
        Ok(substitute(expression, &replacements)?)
    })?;
    let different = pairs
        .map(|(x, y)| RealFormula::expr_ne(&Expr::symbol(x.name()), &Expr::symbol(y.name())))
        .collect::<Result<Vec<_>, _>>()?;
    Ok(RealFormula::and_all([
        first,
        other,
        RealFormula::or_all(different),
    ]))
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
