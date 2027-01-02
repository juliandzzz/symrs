//! Finite reaction graphs and their exact mass-action equations.

use std::collections::{BTreeMap, BTreeSet};

use symrs::math::SymbolicMatrixLimits;
use symrs::real_geometry::{CadLimits, qe::RealDecision};
use symrs::{Expr, Polynomial, Symbol, SymbolicExprMatrix};

use super::error::{CrntError, NetworkResource};
use super::stoichiometry::{ConservationLaw, StoichiometricSpace};

/// A concentration coordinate identified by an unambiguous species name.
#[derive(Clone, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub struct Species(Symbol);

/// A formal sum of species with nonnegative integral multiplicities.
#[derive(Clone, Debug, Default, Eq, Ord, PartialEq, PartialOrd)]
pub struct Complex(BTreeMap<Species, u32>);

/// One directed mass-action reaction with a strictly positive rate constant.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Reaction {
    reactant: Complex,
    product: Complex,
    rate: Expr,
}

/// Construction bounds; matrix and decision operations have separate limits.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct NetworkLimits {
    species: usize,
    reactions: usize,
    complexes: usize,
    molecularity: u64,
    rate_bits: u64,
}

/// A mass-action network; species and complexes are sorted, reactions retain input order.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ReactionNetwork {
    species: Vec<Species>,
    complexes: Vec<Complex>,
    reactions: Vec<Reaction>,
}

/// The mass-action steady-state equations and all conserved linear forms.
#[derive(Clone, Debug)]
pub struct SteadyStateSystem {
    concentrations: Vec<Symbol>,
    rate_parameters: BTreeSet<Symbol>,
    odes: Vec<Polynomial>,
    laws: Vec<ConservationLaw>,
    pivots: Vec<usize>,
}

mod equilibria;
mod reaction;

pub use equilibria::ConservationChart;

impl NetworkLimits {
    #[must_use]
    pub const fn new(
        species: usize,
        reactions: usize,
        complexes: usize,
        molecularity: u64,
        rate_bits: u64,
    ) -> Self {
        Self {
            species,
            reactions,
            complexes,
            molecularity,
            rate_bits,
        }
    }

    #[must_use]
    pub const fn with_species(mut self, species: usize) -> Self {
        self.species = species;
        self
    }

    #[must_use]
    pub const fn with_reactions(mut self, reactions: usize) -> Self {
        self.reactions = reactions;
        self
    }

    #[must_use]
    pub const fn with_complexes(mut self, complexes: usize) -> Self {
        self.complexes = complexes;
        self
    }

    #[must_use]
    pub const fn with_molecularity(mut self, molecularity: u64) -> Self {
        self.molecularity = molecularity;
        self
    }

    #[must_use]
    pub const fn with_rate_bits(mut self, rate_bits: u64) -> Self {
        self.rate_bits = rate_bits;
        self
    }
}

impl Default for NetworkLimits {
    fn default() -> Self {
        Self::new(128, 256, 256, 128, 4096)
    }
}

impl ReactionNetwork {
    pub fn new(reactions: impl IntoIterator<Item = Reaction>) -> Result<Self, CrntError> {
        Self::new_with_limits(reactions, NetworkLimits::default())
    }

    pub fn new_with_limits(
        reactions: impl IntoIterator<Item = Reaction>,
        limits: NetworkLimits,
    ) -> Result<Self, CrntError> {
        let (mut entries, mut complexes, mut species) =
            (Vec::new(), BTreeSet::new(), BTreeSet::new());
        for reaction in reactions {
            check_bound(
                NetworkResource::Reactions,
                entries.len() as u64 + 1,
                limits.reactions as u64,
            )?;
            for complex in [&reaction.reactant, &reaction.product] {
                check_bound(
                    NetworkResource::Molecularity,
                    complex.molecularity()?,
                    limits.molecularity,
                )?;
                for coordinate in complex.0.keys() {
                    species.insert(coordinate.clone());
                    check_bound(
                        NetworkResource::Species,
                        species.len() as u64,
                        limits.species as u64,
                    )?;
                }
                complexes.insert(complex.clone());
                check_bound(
                    NetworkResource::Complexes,
                    complexes.len() as u64,
                    limits.complexes as u64,
                )?;
            }
            if let Some(rate) = reaction.rate.as_rational() {
                check_bound(
                    NetworkResource::RateBits,
                    rate.numer().bits().max(rate.denom().bits()),
                    limits.rate_bits,
                )?;
            }
            entries.push(reaction);
        }
        for parameter in entries
            .iter()
            .filter_map(|reaction| reaction.rate.as_symbol())
        {
            if species.contains(&Species(parameter.clone())) {
                return Err(CrntError::SpeciesParameterConflict(parameter.clone()));
            }
        }
        Ok(Self {
            species: species.into_iter().collect(),
            complexes: complexes.into_iter().collect(),
            reactions: entries,
        })
    }

    /// Constructs the steady-state equations and conservation forms.
    pub fn steady_state_system(&self) -> Result<SteadyStateSystem, CrntError> {
        self.steady_state_system_with_limits(SymbolicMatrixLimits::default())
    }

    /// Constructs the steady-state system under explicit symbolic matrix limits.
    pub fn steady_state_system_with_limits(
        &self,
        limits: SymbolicMatrixLimits,
    ) -> Result<SteadyStateSystem, CrntError> {
        SteadyStateSystem::new(self, limits)
    }

    /// Tests for a boundary equilibrium with exactly the specified species at zero.
    /// Totals follow the order of [`SteadyStateSystem::conservation_forms`].
    /// The equilibrium must share a compatibility class with a strictly positive point.
    pub fn decide_boundary_equilibria(
        &self,
        totals: &[Expr],
        zero_species: &[Species],
    ) -> Result<bool, CrntError> {
        self.decide_boundary_equilibria_with_limits(
            totals,
            zero_species,
            SymbolicMatrixLimits::default(),
            CadLimits::default(),
        )
    }

    /// Tests the specified face under explicit matrix and CAD limits.
    pub fn decide_boundary_equilibria_with_limits(
        &self,
        totals: &[Expr],
        zero_species: &[Species],
        matrix_limits: SymbolicMatrixLimits,
        cad_limits: CadLimits,
    ) -> Result<bool, CrntError> {
        self.steady_state_system_with_limits(matrix_limits)?
            .decide_boundary_steady_state(totals, zero_species, cad_limits)
    }

    /// Decides whether a positive compatibility class admits distinct positive steady states.
    pub fn decide_multistationarity(&self) -> Result<RealDecision, CrntError> {
        self.decide_multistationarity_with_limits(
            SymbolicMatrixLimits::default(),
            CadLimits::default(),
        )
    }

    /// Makes the decision under explicit matrix and CAD limits; exhaustion is an error.
    pub fn decide_multistationarity_with_limits(
        &self,
        matrix_limits: SymbolicMatrixLimits,
        cad_limits: CadLimits,
    ) -> Result<RealDecision, CrntError> {
        self.steady_state_system_with_limits(matrix_limits)?
            .decide_multistationarity(cad_limits)
    }

    /// Returns a basis of rational conservation laws in steady-state total order.
    pub fn conservation_laws(&self) -> Result<Vec<ConservationLaw>, CrntError> {
        self.conservation_laws_with_limits(SymbolicMatrixLimits::default())
    }

    /// Returns the conservation laws under explicit symbolic matrix limits.
    pub fn conservation_laws_with_limits(
        &self,
        limits: SymbolicMatrixLimits,
    ) -> Result<Vec<ConservationLaw>, CrntError> {
        Ok(self
            .stoichiometric_space(limits)?
            .conservation_laws(self.species().map(|species| species.symbol())))
    }
    pub fn species(&self) -> impl ExactSizeIterator<Item = &Species> {
        self.species.iter()
    }

    pub fn complex_count(&self) -> usize {
        self.complexes.len()
    }

    pub fn complex(&self, index: usize) -> Option<&Complex> {
        self.complexes.get(index)
    }

    pub fn reactions(&self) -> impl ExactSizeIterator<Item = &Reaction> {
        self.reactions.iter()
    }

    pub fn parameters(&self) -> BTreeSet<Symbol> {
        self.reactions
            .iter()
            .filter_map(|reaction| reaction.rate.as_symbol().cloned())
            .collect()
    }

    /// True if every reaction has its own freely variable positive parameter.
    pub fn has_independent_rates(&self) -> bool {
        self.parameters().len() == self.reactions.len()
    }

    /// N: species by reaction, product minus reactant.
    pub fn stoichiometric_matrix(
        &self,
        limits: SymbolicMatrixLimits,
    ) -> Result<SymbolicExprMatrix, CrntError> {
        self.reaction_matrix(false, true, limits)
    }

    /// Ia: complexes by reaction, target +1 and source -1 (zero for a loop).
    pub fn incidence_matrix(
        &self,
        limits: SymbolicMatrixLimits,
    ) -> Result<SymbolicExprMatrix, CrntError> {
        let triplets = self
            .complex_edges()
            .enumerate()
            .flat_map(|(r, (a, b))| {
                if a == b {
                    None
                } else {
                    Some([(a, r, Expr::integer(-1)), (b, r, Expr::integer(1))])
                }
            })
            .flatten();
        Ok(SymbolicExprMatrix::from_triplets_with_limits(
            self.complexes.len(),
            self.reactions.len(),
            triplets,
            limits,
        )?)
    }

    /// Y: species by complex; N = Y Ia.
    pub fn composition_matrix(
        &self,
        limits: SymbolicMatrixLimits,
    ) -> Result<SymbolicExprMatrix, CrntError> {
        let triplets = self
            .complexes
            .iter()
            .enumerate()
            .flat_map(|(column, complex)| {
                self.species
                    .iter()
                    .enumerate()
                    .filter_map(move |(row, species)| {
                        let count = complex.coefficient(species);
                        (count != 0).then(|| (row, column, Expr::integer(count)))
                    })
            });
        Ok(SymbolicExprMatrix::from_triplets_with_limits(
            self.species.len(),
            self.complexes.len(),
            triplets,
            limits,
        )?)
    }

    /// Species by reaction: the kinetic exponent of each reactant species.
    pub fn kinetic_order_matrix(
        &self,
        limits: SymbolicMatrixLimits,
    ) -> Result<SymbolicExprMatrix, CrntError> {
        self.reaction_matrix(false, false, limits)
    }

    pub fn rates(&self) -> Result<Vec<Expr>, CrntError> {
        self.reactions
            .iter()
            .map(|reaction| {
                Ok(Expr::mul([
                    reaction.rate.clone(),
                    reaction.reactant.monomial()?,
                ]))
            })
            .collect()
    }

    /// N v, in species order.
    pub fn mass_action_odes(&self) -> Result<Vec<Expr>, CrntError> {
        let rates = self.rates()?;
        let mut terms = vec![Vec::new(); self.species.len()];
        for (s, r, count) in self.reaction_entries(true) {
            terms[s].push(Expr::mul([Expr::integer(count), rates[r].clone()]));
        }
        Ok(terms.into_iter().map(Expr::add).collect())
    }

    pub fn mass_action_polynomials(&self) -> Result<Vec<Polynomial>, CrntError> {
        self.mass_action_odes()?
            .iter()
            .map(|ode| Ok(Polynomial::from_expr(ode)?))
            .collect()
    }

    pub(super) fn complex_edges(&self) -> impl ExactSizeIterator<Item = (usize, usize)> + '_ {
        let index = |complex: &Complex| {
            self.complexes
                .binary_search(complex)
                .expect("reaction endpoint in network")
        };
        self.reactions
            .iter()
            .map(move |reaction| (index(&reaction.reactant), index(&reaction.product)))
    }

    pub(super) fn stoichiometric_space(
        &self,
        limits: SymbolicMatrixLimits,
    ) -> Result<StoichiometricSpace, CrntError> {
        StoichiometricSpace::new(self.transposed_stoichiometry(limits)?, limits)
    }

    pub(super) fn transposed_stoichiometry(
        &self,
        limits: SymbolicMatrixLimits,
    ) -> Result<SymbolicExprMatrix, CrntError> {
        self.reaction_matrix(true, true, limits)
    }

    pub(super) fn linkage_rank(
        &self,
        group: &[usize],
        limits: SymbolicMatrixLimits,
    ) -> Result<usize, CrntError> {
        // The vertex differences from one fixed vertex span the edge differences.
        let root = &self.complexes[group[0]];
        let triplets = group[1..].iter().enumerate().flat_map(|(row, &index)| {
            let complex = &self.complexes[index];
            self.species
                .iter()
                .enumerate()
                .filter_map(move |(column, species)| {
                    let difference = i64::from(complex.coefficient(species))
                        - i64::from(root.coefficient(species));
                    (difference != 0).then(|| (row, column, Expr::integer(difference)))
                })
        });
        let matrix = SymbolicExprMatrix::from_triplets_with_limits(
            group.len() - 1,
            self.species.len(),
            triplets,
            limits,
        )?;
        Ok(matrix.rref_with_limits(limits)?.rank())
    }

    // Walk only incident species. Catalysts occur on both sides but contribute once.
    fn reaction_entries(&self, net: bool) -> impl Iterator<Item = (usize, usize, i64)> {
        self.reactions
            .iter()
            .enumerate()
            .flat_map(move |(r, reaction)| {
                let reactants = &reaction.reactant.0;
                let products = reaction
                    .product
                    .0
                    .keys()
                    .filter(move |s| net && !reactants.contains_key(*s));
                reactants.keys().chain(products).filter_map(move |species| {
                    let count = if net {
                        change(reaction, species)
                    } else {
                        i64::from(reactants[species])
                    };
                    (count != 0).then(|| {
                        let s = self
                            .species
                            .binary_search(species)
                            .expect("species in network");
                        (s, r, count)
                    })
                })
            })
    }

    fn reaction_matrix(
        &self,
        transpose: bool,
        net: bool,
        limits: SymbolicMatrixLimits,
    ) -> Result<SymbolicExprMatrix, CrntError> {
        let triplets = self.reaction_entries(net).map(|(s, r, count)| {
            let (row, column) = if transpose { (r, s) } else { (s, r) };
            (row, column, Expr::integer(count))
        });
        let dimensions = (self.species.len(), self.reactions.len());
        let (rows, columns) = if transpose {
            (dimensions.1, dimensions.0)
        } else {
            dimensions
        };
        Ok(SymbolicExprMatrix::from_triplets_with_limits(
            rows, columns, triplets, limits,
        )?)
    }
}

impl SteadyStateSystem {
    pub fn new(network: &ReactionNetwork, limits: SymbolicMatrixLimits) -> Result<Self, CrntError> {
        let space = network.stoichiometric_space(limits)?;
        Ok(Self {
            concentrations: network
                .species()
                .map(|species| species.symbol().clone())
                .collect(),
            rate_parameters: network.parameters(),
            odes: network.mass_action_polynomials()?,
            laws: space.conservation_laws(network.species().map(Species::symbol)),
            pivots: space.pivot_indices().to_vec(),
        })
    }
}

pub(super) fn change(reaction: &Reaction, species: &Species) -> i64 {
    i64::from(reaction.product.coefficient(species))
        - i64::from(reaction.reactant.coefficient(species))
}

fn check_bound(resource: NetworkResource, used: u64, limit: u64) -> Result<(), CrntError> {
    if used > limit {
        return Err(CrntError::NetworkLimit { resource, limit });
    }
    Ok(())
}
