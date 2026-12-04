//! Finite reaction graphs and their exact mass-action equations.

use std::collections::{BTreeMap, BTreeSet};
use std::str::FromStr;

use num_traits::Signed;
use symrs::real_geometry::{CadLimits, qe::RealDecision};
use symrs::{Expr, Polynomial, Symbol, SymbolicExprMatrix, SymbolicMatrixLimits};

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
}

impl Species {
    pub fn new(name: &str) -> Result<Self, CrntError> {
        let mut chars = name.chars();
        if !chars.next().is_some_and(|c| c == '_' || c.is_alphabetic())
            || !chars.all(|c| c == '_' || c.is_alphanumeric())
        {
            return Err(CrntError::InvalidSpecies(name.into()));
        }
        Ok(Self(Symbol::new(name)))
    }

    pub fn symbol(&self) -> &Symbol {
        &self.0
    }
}

impl Complex {
    /// Empty and zero entries are equivalent; repeated species are added exactly.
    pub fn new(entries: impl IntoIterator<Item = (Species, u32)>) -> Result<Self, CrntError> {
        let mut complex = Self::default();
        for (species, count) in entries {
            complex.add_species(species, count)?;
        }
        Ok(complex)
    }

    pub fn coefficient(&self, species: &Species) -> u32 {
        self.0.get(species).copied().unwrap_or(0)
    }

    /// The mass-action monomial, with the empty complex giving one.
    pub fn monomial(&self) -> Result<Expr, CrntError> {
        let factors = self
            .0
            .iter()
            .map(|(species, count)| Expr::pow(Expr::symbol(species.symbol().name()), *count));
        Ok(factors.product::<Result<Expr, _>>()?)
    }

    fn add_species(&mut self, species: Species, count: u32) -> Result<(), CrntError> {
        if count != 0 {
            let entry = self.0.entry(species).or_default();
            *entry = entry
                .checked_add(count)
                .ok_or(CrntError::StoichiometryOverflow)?;
        }
        Ok(())
    }

    fn molecularity(&self) -> Result<u64, CrntError> {
        self.0.values().try_fold(0_u64, |sum, &count| {
            sum.checked_add(u64::from(count))
                .ok_or(CrntError::StoichiometryOverflow)
        })
    }
}

impl FromStr for Complex {
    type Err = CrntError;

    /// Accepts `0`, `A`, `2 A`, `2A`, or sums such as `2 A + B`.
    fn from_str(source: &str) -> Result<Self, CrntError> {
        let mut complex = Self::default();
        let source = source.trim();
        if source == "0" {
            return Ok(complex);
        }
        for term in source.split('+') {
            let term = term.trim();
            let digits = term.bytes().take_while(u8::is_ascii_digit).count();
            let (count, name) = term.split_at(digits);
            let count = if count.is_empty() {
                1
            } else {
                count
                    .parse::<u32>()
                    .map_err(|_| CrntError::StoichiometryOverflow)?
            };
            if count == 0 || name.trim().is_empty() {
                return Err(CrntError::InvalidComplex(source.into()));
            }
            complex.add_species(Species::new(name.trim())?, count)?;
        }
        Ok(complex)
    }
}

impl Reaction {
    /// Rates are positive rationals or symbolic positive parameters. Repeated parameters are allowed.
    pub fn new(reactant: Complex, product: Complex, rate: Expr) -> Result<Self, CrntError> {
        if !rate.domain_conditions().is_empty()
            || !(rate.as_rational().is_some_and(Signed::is_positive) || rate.as_symbol().is_some())
        {
            return Err(CrntError::InvalidRateConstant);
        }
        Ok(Self {
            reactant,
            product,
            rate,
        })
    }

    /// Parses one directed reaction, for example `A + B -> 2 C`.
    pub fn parse(source: &str, rate: Expr) -> Result<Self, CrntError> {
        let (left, right) = source
            .split_once("->")
            .filter(|(left, right)| !left.contains('<') && !right.contains("->"))
            .ok_or_else(|| CrntError::InvalidReaction(source.into()))?;
        Self::new(left.parse()?, right.parse()?, rate)
    }

    pub fn endpoints(&self) -> (&Complex, &Complex) {
        (&self.reactant, &self.product)
    }

    pub fn rate_constant(&self) -> &Expr {
        &self.rate
    }
}

impl NetworkLimits {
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
        Ok(self
            .species
            .iter()
            .map(|species| {
                Expr::add(
                    self.reactions
                        .iter()
                        .zip(&rates)
                        .filter_map(|(reaction, rate)| {
                            let count = change(reaction, species);
                            (count != 0).then(|| Expr::mul([Expr::integer(count), rate.clone()]))
                        }),
                )
            })
            .collect())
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

    fn reaction_matrix(
        &self,
        transpose: bool,
        net: bool,
        limits: SymbolicMatrixLimits,
    ) -> Result<SymbolicExprMatrix, CrntError> {
        let triplets = self.reactions.iter().enumerate().flat_map(|(r, reaction)| {
            self.species
                .iter()
                .enumerate()
                .filter_map(move |(s, species)| {
                    let count = if net {
                        change(reaction, species)
                    } else {
                        i64::from(reaction.reactant.coefficient(species))
                    };
                    let (row, column) = if transpose { (r, s) } else { (s, r) };
                    (count != 0).then(|| (row, column, Expr::integer(count)))
                })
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
        })
    }
}

fn change(reaction: &Reaction, species: &Species) -> i64 {
    i64::from(reaction.product.coefficient(species))
        - i64::from(reaction.reactant.coefficient(species))
}

fn check_bound(resource: NetworkResource, used: u64, limit: u64) -> Result<(), CrntError> {
    if used > limit {
        return Err(CrntError::NetworkLimit { resource, limit });
    }
    Ok(())
}

/// Exact steady-state ideals and positive multistationarity decisions.
mod equilibria {
    use std::collections::{BTreeSet, HashMap};

    use num_rational::BigRational;
    use num_traits::Zero;
    use symrs::real_geometry::CadLimits;
    use symrs::real_geometry::formula::{RealFormula, RelationOp};
    use symrs::real_geometry::qe::{RealDecision, decide_real_sentence};
    use symrs::real_geometry::sturm_habicht::{SturmEndpoint, sturm_habicht_sequence};
    use symrs::{Expr, Polynomial, Symbol};
    use symrs_algebra::ideal::commutative::eliminate_variables_with_limits;
    use symrs_algebra::ideal::ideals::{ModuleIdealLimits, PolynomialIdeal};
    use symrs_core::substitute;

    use crate::{CrntError, exists, positive_exists, require_positive};

    use super::{ConservationLaw, Species, SteadyStateSystem};

    impl SteadyStateSystem {
        pub fn equations(&self) -> impl ExactSizeIterator<Item = &Polynomial> {
            self.odes.iter()
        }

        /// The conservation forms in the order used to assign their totals.
        pub fn conservation_forms(&self) -> impl ExactSizeIterator<Item = Expr> + '_ {
            self.laws.iter().map(ConservationLaw::linear_form)
        }

        /// The ideal generated by N v and c_j^T x − T_j. Rates and supplied
        /// symbolic totals are variables over Q, not elements of a coefficient field.
        /// Algebraic ideal operations do not impose positivity or exclude boundary roots.
        pub fn ideal(
            &self,
            totals: &[Expr],
            limits: ModuleIdealLimits,
        ) -> Result<PolynomialIdeal, CrntError> {
            let generators = self.generators(totals)?;
            let variables: BTreeSet<_> = self
                .concentrations
                .iter()
                .chain(&self.rate_parameters)
                .chain(totals.iter().filter_map(Expr::as_symbol))
                .cloned()
                .collect();
            Ok(PolynomialIdeal::new_with_limits(
                generators, variables, limits,
            )?)
        }

        /// The positive steady-state locus including conservation totals. Concentrations
        /// and rate parameters are positive; separate symbolic totals need not be.
        /// Conjoin spectral conditions or eliminate state variables with real QE.
        pub fn positive_locus(&self, totals: &[Expr]) -> Result<RealFormula, CrntError> {
            let equations = self
                .generators(totals)?
                .into_iter()
                .map(|polynomial| RealFormula::atom(polynomial, RelationOp::Eq))
                .collect();
            require_positive(
                equations,
                self.concentrations.iter().chain(&self.rate_parameters),
            )
        }

        /// Tests for an equilibrium with precisely `zero_species` at zero and the
        /// other concentrations strictly positive. Its stoichiometric class must
        /// contain a strictly positive point at the same `totals`. That point
        /// need not be an equilibrium.
        /// The class check and equilibrium check are separate exact feasibility
        /// problems, each subject to `limits`.
        ///
        /// Totals follow the order of [`Self::conservation_forms`]. Rate parameters
        /// are existentially quantified over positive values; independent symbolic
        /// totals are existentially quantified over the reals.
        ///
        /// # Errors
        ///
        /// Returns an error for an empty face specification, unknown species,
        /// invalid totals, or a failure of bounded exact real decision.
        pub fn decide_boundary_steady_state(
            &self,
            totals: &[Expr],
            zero_species: &[Species],
            limits: CadLimits,
        ) -> Result<bool, CrntError> {
            if zero_species.is_empty() {
                return Err(CrntError::EmptyBoundaryFace);
            }
            let zeros: BTreeSet<_> = zero_species.iter().map(Species::symbol).collect();
            for &symbol in &zeros {
                if self.concentrations.binary_search(symbol).is_err() {
                    return Err(CrntError::UnknownBoundarySpecies(symbol.clone()));
                }
            }
            let equations = self.generators(totals)?;
            if !self.face_touches_positive_class(&zeros, limits)? {
                return Ok(false);
            }
            #[expect(
                clippy::mutable_key_type,
                reason = "Expr only caches its immutable structural hash"
            )]
            let zero_values: HashMap<_, _> = zeros
                .iter()
                .map(|symbol| (Expr::symbol(symbol.name()), Expr::integer(0)))
                .collect();
            let clauses = equations
                .iter()
                .map(|polynomial| {
                    let restricted = substitute(&polynomial.to_expr(), &zero_values)?;
                    Ok(RealFormula::atom(
                        Polynomial::from_expr(&restricted)?,
                        RelationOp::Eq,
                    ))
                })
                .collect::<Result<_, CrntError>>()?;
            let positive = self
                .concentrations
                .iter()
                .filter(|symbol| !zeros.contains(symbol))
                .chain(&self.rate_parameters);
            let sentence = exists(require_positive(clauses, positive)?);
            Ok(decide_real_sentence(&sentence, limits)?.is_true())
        }

        /// Eliminates the listed variables from the steady-state ideal with totals.
        /// This algebraic projection does not exclude boundary components or
        /// retain inequalities on eliminated coordinates. To project only positive
        /// equilibria, apply real quantifier elimination to [`Self::positive_locus`].
        pub fn eliminate(
            &self,
            totals: &[Expr],
            eliminated: &[Symbol],
            limits: ModuleIdealLimits,
        ) -> Result<PolynomialIdeal, CrntError> {
            let ideal = self.ideal(totals, limits)?;
            Ok(eliminate_variables_with_limits(&ideal, eliminated, limits)?)
        }

        /// Decides whether some strictly positive rates and compatibility class admit
        /// two different strictly positive steady states. Fixed rates remain fixed;
        /// symbolic rates are shared by both states. Exhausted CAD limits are errors,
        /// not a non-multistationarity decision.
        pub fn decide_multistationarity(
            &self,
            limits: CadLimits,
        ) -> Result<RealDecision, CrntError> {
            let mut used: BTreeSet<_> = self
                .concentrations
                .iter()
                .chain(&self.rate_parameters)
                .cloned()
                .collect();
            let pairs = self.concentrations.iter().enumerate().map(|(i, variable)| {
                let mut fresh = format!("_crnt_other_{i}");
                while !used.insert(Symbol::new(&fresh)) {
                    fresh.push('_');
                }
                (Expr::symbol(variable.name()), Expr::symbol(fresh))
            });
            #[expect(
                clippy::mutable_key_type,
                reason = "Expr only caches its immutable structural hash"
            )]
            let replacements: HashMap<_, _> = pairs.collect();
            let mut equations = Vec::new();
            for ode in &self.odes {
                equations.push(RealFormula::atom(ode.clone(), RelationOp::Eq));
                let other = substitute(&ode.to_expr(), &replacements)?;
                equations.push(RealFormula::atom(
                    Polynomial::from_expr(&other)?,
                    RelationOp::Eq,
                ));
            }
            for form in self.conservation_forms() {
                let other = substitute(&form, &replacements)?;
                equations.push(RealFormula::atom(
                    Polynomial::from_expr(&difference(form, other))?,
                    RelationOp::Eq,
                ));
            }
            let different: Result<Vec<_>, CrntError> = self
                .concentrations
                .iter()
                .map(|variable| {
                    let x = Expr::symbol(variable.name());
                    let y = replacements[&x].clone();
                    Ok(RealFormula::atom(
                        Polynomial::from_expr(&difference(x, y))?,
                        RelationOp::Ne,
                    ))
                })
                .collect();
            equations.push(RealFormula::Or(different?));
            let sentence = positive_exists(RealFormula::And(equations))?;
            Ok(decide_real_sentence(&sentence, limits)?)
        }

        /// Counts distinct positive steady states of a single-species network with
        /// numerical rational rates. Roots at zero and multiplicities are excluded.
        pub fn count_positive_steady_states(&self, limits: CadLimits) -> Result<usize, CrntError> {
            let [variable] = self.concentrations.as_slice() else {
                return Err(CrntError::NotOneSpecies);
            };
            let ode = &self.odes[0];
            if ode.is_zero() {
                return Err(CrntError::InfiniteSteadyStates);
            }
            let sequence = sturm_habicht_sequence(ode, variable, limits)?;
            let at_zero =
                sequence.variations(&SturmEndpoint::Above(BigRational::zero()), limits)?;
            let at_infinity = sequence.variations(&SturmEndpoint::PositiveInfinity, limits)?;
            Ok(at_zero - at_infinity)
        }

        fn face_touches_positive_class(
            &self,
            zeros: &BTreeSet<&Symbol>,
            limits: CadLimits,
        ) -> Result<bool, CrntError> {
            // At any point of this face, its class meets the positive orthant
            // iff a stoichiometric direction increases every zero coordinate.
            // A sufficiently small step then preserves all positive coordinates.
            let tangent = self
                .conservation_forms()
                .map(|form| {
                    Ok(RealFormula::atom(
                        Polynomial::from_expr(&form)?,
                        RelationOp::Eq,
                    ))
                })
                .collect::<Result<_, CrntError>>()?;
            let sentence = exists(require_positive(tangent, zeros.iter().copied())?);
            Ok(decide_real_sentence(&sentence, limits)?.is_true())
        }

        fn generators(&self, totals: &[Expr]) -> Result<Vec<Polynomial>, CrntError> {
            if totals.len() != self.laws.len() {
                return Err(CrntError::TotalCount {
                    expected: self.laws.len(),
                    actual: totals.len(),
                });
            }
            let mut generators = self.odes.clone();
            for (total, form) in totals.iter().zip(self.conservation_forms()) {
                if !total.domain_conditions().is_empty()
                    || (total.as_symbol().is_none() && total.as_rational().is_none())
                {
                    return Err(CrntError::InvalidTotal);
                }
                if let Some(symbol) = total.as_symbol()
                    && self.concentrations.binary_search(symbol).is_ok()
                {
                    return Err(CrntError::SpeciesParameterConflict(symbol.clone()));
                }
                generators.push(Polynomial::from_expr(&difference(form, total.clone()))?);
            }
            Ok(generators)
        }
    }

    fn difference(left: Expr, right: Expr) -> Expr {
        Expr::add([left, Expr::mul([Expr::integer(-1), right])])
    }
}
