//! Laporta sparse reduction over exact and finite-field arithmetic.

use std::collections::{BTreeMap, BTreeSet, HashMap};

use symrs_algebra::{RationalFunction, Symbol};

use crate::ibp::batch::BatchPool;

use super::ReductionError;
use super::family::{IntegralFamily, IntegralId};
use super::generator::{IbpGenerator, IbpRelation, add_coefficient};
use super::linear::{BlockEchelon, EliminationLimits, Exact, SectorBlocks, SparseRow};
use super::reconstruct::{self, ReconstructionOptions};
use super::seeds::{SectorSeedPlan, SeedBounds, SeedOptions, SeedSelection, seed_integrals};
use super::syzygy::SyzygyIbpGenerator;

type Row = SparseRow<RationalFunction>;
type Solutions = BTreeMap<IntegralId, BTreeMap<IntegralId, RationalFunction>>;

/// Reduction backend.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ReductionMethod {
    /// Exact sparse elimination over rational functions.
    Direct,
    /// Finite-field elimination and rational reconstruction.
    Modular,
}

/// Strength of the verification performed on a successful reduction.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CertificationKind {
    /// Exact row-space verification or a structurally vanishing sector.
    Exact,
    /// Independent finite-field solves, not an exact rational-function proof.
    ModularProbes {
        /// Distinct non-fitting primes at which the lift passed.
        probes: usize,
    },
}

/// Statistics for one reduction run.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ReductionStats {
    /// Number of generated IBP identities.
    pub identities: usize,
    /// Number of integral columns in the system.
    pub columns: usize,
    /// Number of master integrals.
    pub masters: usize,
    /// Reduction backend.
    pub method: ReductionMethod,
    /// Number of primes combined in the modular rational lift.
    pub primes: usize,
    /// Maximum number of interpolation samples in one prime image.
    pub samples: usize,
    /// Whether the checks identified by `certification` passed. This does not
    /// by itself imply an exact proof.
    pub certified: bool,
    /// Distinguishes exact verification from finite-field evidence.
    pub certification: CertificationKind,
}

/// Reduced target integrals.
#[derive(Clone, Debug)]
pub struct ReductionResult {
    /// Master integrals, ordered from simplest to most complex.
    pub masters: Vec<IntegralId>,
    /// For each requested target, its expansion in the masters.
    pub solutions: BTreeMap<IntegralId, BTreeMap<IntegralId, RationalFunction>>,
    /// Reduction statistics.
    pub stats: ReductionStats,
}

/// A generated Laporta system: relations, columns, and reduced targets.
pub struct IbpSystem {
    family: IntegralFamily,
    columns: Vec<IntegralId>,
    index: BTreeMap<IntegralId, usize>,
    relations: Vec<IbpRelation>,
    limits: EliminationLimits,
}

impl IbpSystem {
    /// Generates exact IBP identities after discovering line-permutation symmetries.
    pub fn generate(
        family: &IntegralFamily,
        targets: &[IntegralId],
        bounds: SeedBounds,
    ) -> Result<Self, ReductionError> {
        Self::generate_with_seed_options(family, targets, bounds.into())
    }

    /// Generates exact IBP identities with an explicit seed enumeration budget.
    pub fn generate_with_seed_options(
        family: &IntegralFamily,
        targets: &[IntegralId],
        options: SeedOptions,
    ) -> Result<Self, ReductionError> {
        symrs_core::check_cancelled()?;
        Self::generate_ordinary(
            &family.try_with_discovered_symmetries()?,
            targets,
            options,
            SeedSelection::Ordinary,
        )
    }

    /// Generate Kira-style sector seeds with IBP equations even for sectors
    /// mapped by symmetries. Only the resulting integral columns are canonicalized.
    /// Targets do not enlarge the explicit windows; check the resulting masters
    /// against a wider plan if using numerator truncation.
    pub fn generate_sectors(
        family: &IntegralFamily,
        targets: &[IntegralId],
        plan: SectorSeedPlan<'_>,
    ) -> Result<Self, ReductionError> {
        symrs_core::check_cancelled()?;
        if let Some(target) = targets
            .iter()
            .find(|target| target.len() != family.line_count())
        {
            return Err(ReductionError::MissingTarget(target.clone()));
        }
        let family = family.try_with_discovered_symmetries()?;
        let seeds = plan.enumerate(&family)?;
        let generator = IbpGenerator::new(&family)?;
        Self::from_seeds(&family, targets, seeds, |seed| generator.identities(seed))
    }

    /// Generates the ordinary IBP system using only the supplied family symmetries.
    pub fn generate_without_symmetry_discovery(
        family: &IntegralFamily,
        targets: &[IntegralId],
        bounds: SeedBounds,
    ) -> Result<Self, ReductionError> {
        Self::generate_without_symmetry_discovery_with_seed_options(family, targets, bounds.into())
    }

    /// Generates ordinary identities with an explicit seed budget and no discovery.
    pub fn generate_without_symmetry_discovery_with_seed_options(
        family: &IntegralFamily,
        targets: &[IntegralId],
        options: SeedOptions,
    ) -> Result<Self, ReductionError> {
        Self::generate_ordinary(family, targets, options, SeedSelection::Ordinary)
    }

    /// Rank of fixed target classes modulo pinched sectors in a finite seed window.
    ///
    /// Compare this rank across increasing bounds to check stabilization. Equal
    /// ranks in two windows do not prove completeness of the full IBP ideal.
    pub fn top_sector_rank(
        family: &IntegralFamily,
        targets: &[IntegralId],
        options: SeedOptions,
    ) -> Result<usize, ReductionError> {
        symrs_core::check_cancelled()?;
        let mask = targets.first().ok_or(ReductionError::InvalidCut)?.sector();
        if mask == 0
            || targets
                .iter()
                .any(|id| id.len() != family.line_count() || id.sector() != mask)
            || (0..family.line_count())
                .any(|line| mask & (1 << line) != 0 && family.is_scalar_product_line(line))
        {
            return Err(ReductionError::InvalidCut);
        }
        let family = family.try_with_discovered_symmetries()?;
        if family.is_zero_sector_mask(mask) {
            return Ok(0);
        }
        let seeds = seed_integrals(&family, targets, options, SeedSelection::Cut(mask))?;
        let generator = IbpGenerator::new(&family)?;
        let system = Self::from_seeds(&family, targets, seeds, |seed| {
            let mut rows = generator.identities(seed)?;
            // Ordinary shifts can only remove an active propagator, never add one.
            for row in &mut rows {
                row.retain(|id, _| id.positive_line_count() == mask.count_ones());
            }
            Ok(rows)
        })?;
        let indices = targets
            .iter()
            .map(|id| system.column(id))
            .collect::<Result<Vec<_>, _>>()?;
        let echelon = system.exact_echelon(&BTreeMap::new())?;
        let blocks = SectorBlocks::new(system.columns.iter().map(IntegralId::sector));
        let images = BlockEchelon::factor(&blocks, echelon.expansions(&indices)?, Exact, false)?;
        Ok(images.pivot_columns().count())
    }

    /// Retain the union of individual derivative windows, not the box enclosing
    /// that union. Share one echelon so overlapping sectors use the same masters.
    pub(crate) fn generate_for_derivatives(
        family: &IntegralFamily,
        targets: &[IntegralId],
        bounds: SeedBounds,
    ) -> Result<Self, ReductionError> {
        symrs_core::check_cancelled()?;
        Self::generate_ordinary(
            &family.try_with_discovered_symmetries()?,
            targets,
            bounds.into(),
            SeedSelection::Derivative,
        )
    }

    /// Generates a system using only the supplied propagator-tangent IBP vectors.
    ///
    /// Seed representatives are not pruned: the protected lines are fixed by the
    /// generator and need not be invariant under all the family symmetries.
    pub fn generate_syzygy(
        generator: &SyzygyIbpGenerator<'_>,
        targets: &[IntegralId],
        options: SeedOptions,
    ) -> Result<Self, ReductionError> {
        let family = generator.family();
        let seeds = seed_integrals(family, targets, options, SeedSelection::Syzygy)?;
        Self::from_seeds(family, targets, seeds, |seed| {
            generator.sector_identities(seed)
        })
    }

    /// Bound forward elimination independently for each Laporta sector.
    /// With a budget, modular sampling uses charged block factors instead of
    /// recording or replaying an unbudgeted arithmetic trace.
    #[must_use]
    pub fn with_elimination_limits(mut self, limits: EliminationLimits) -> Self {
        self.limits = limits;
        self
    }

    /// The family this system was generated from.
    pub fn family(&self) -> &IntegralFamily {
        &self.family
    }

    /// Column order from most complex to simplest.
    pub fn columns(&self) -> &[IntegralId] {
        &self.columns
    }

    /// Generated exact identities.
    pub fn relations(&self) -> &[IbpRelation] {
        &self.relations
    }

    pub(super) fn verify_external_expansions<'a>(
        &self,
        specialization: &BTreeMap<Symbol, RationalFunction>,
        solutions: impl IntoIterator<Item = (&'a IntegralId, &'a IbpRelation)>,
    ) -> Result<(), ReductionError> {
        self.certify(solutions, &self.exact_echelon(specialization)?)
    }

    /// Reduces the targets by exact sparse elimination over rational functions.
    pub fn reduce_direct(&self, targets: &[IntegralId]) -> Result<ReductionResult, ReductionError> {
        self.reduce_direct_specialized(targets, &BTreeMap::new())
    }

    /// Specializes the IBP system before exact elimination.
    ///
    /// A kinematic specialization can change rank or make a generic elimination
    /// pivot vanish. Specialize the defining identities rather than a solved expansion.
    pub fn reduce_direct_specialized(
        &self,
        targets: &[IntegralId],
        specialization: &BTreeMap<Symbol, RationalFunction>,
    ) -> Result<ReductionResult, ReductionError> {
        let targets = self.target_columns(targets)?;
        let active = targets
            .iter()
            .filter_map(|&(_, column)| column)
            .collect::<Vec<_>>();
        if active.is_empty() {
            return Ok(self.vanishing(&targets, ReductionMethod::Direct));
        }
        let echelon = self.exact_echelon(specialization)?;
        let mut expansions = echelon.expansions(&active)?.into_iter();
        let solutions = targets
            .into_iter()
            .map(|(target, column)| {
                let mut expansion = BTreeMap::new();
                if column.is_some() {
                    expansion.extend(
                        expansions
                            .next()
                            .expect("every active target has an expansion")
                            .into_iter()
                            .map(|(master, coefficient)| {
                                (self.columns[master].clone(), coefficient)
                            }),
                    );
                }
                (target.clone(), expansion)
            })
            .collect();
        let masters = self.used_masters(&solutions);
        self.certify(&solutions, &echelon)?;
        Ok(self.finish(
            &masters,
            solutions,
            ReductionMethod::Direct,
            0,
            0,
            CertificationKind::Exact,
        ))
    }

    /// Reduces the targets by finite-field elimination and reconstructs the symbols
    /// remaining after specialization, ordered with `d` first if present.
    /// With at most one symbol, also verifies against the exact row space.
    /// Uses the current Rayon pool (global unless called from a scoped pool).
    pub fn reduce_modular(
        &self,
        targets: &[IntegralId],
        specialization: &BTreeMap<Symbol, RationalFunction>,
        prime_count: usize,
    ) -> Result<ReductionResult, ReductionError> {
        self.reduce_modular_with_options(
            targets,
            specialization,
            prime_count,
            &ReconstructionOptions::default(),
        )
    }

    /// Reduces by finite-field elimination with caller-selected reconstruction budgets.
    pub fn reduce_modular_with_options(
        &self,
        targets: &[IntegralId],
        specialization: &BTreeMap<Symbol, RationalFunction>,
        prime_count: usize,
        options: &ReconstructionOptions,
    ) -> Result<ReductionResult, ReductionError> {
        self.reduce_modular_with_workers(targets, specialization, prime_count, options, None)
    }

    /// Reduces the targets with an explicit worker limit (zero is treated as one).
    ///
    /// Prime and kinematic point batches share the same pool.
    /// Primes and sample points are consumed in the same order for every worker limit.
    pub fn reduce_modular_with_threads(
        &self,
        targets: &[IntegralId],
        specialization: &BTreeMap<Symbol, RationalFunction>,
        prime_count: usize,
        threads: usize,
    ) -> Result<ReductionResult, ReductionError> {
        self.reduce_modular_with_options_and_threads(
            targets,
            specialization,
            prime_count,
            &ReconstructionOptions::default(),
            threads,
        )
    }

    /// Sets both the sparse reconstruction budgets and the scoped worker limit.
    pub fn reduce_modular_with_options_and_threads(
        &self,
        targets: &[IntegralId],
        specialization: &BTreeMap<Symbol, RationalFunction>,
        prime_count: usize,
        options: &ReconstructionOptions,
        threads: usize,
    ) -> Result<ReductionResult, ReductionError> {
        self.reduce_modular_with_workers(
            targets,
            specialization,
            prime_count,
            options,
            Some(threads),
        )
    }

    fn reduce_modular_with_workers(
        &self,
        targets: &[IntegralId],
        specialization: &BTreeMap<Symbol, RationalFunction>,
        prime_count: usize,
        options: &ReconstructionOptions,
        threads: Option<usize>,
    ) -> Result<ReductionResult, ReductionError> {
        let targets = self.target_columns(targets)?;
        let canonical_targets = targets
            .iter()
            .filter_map(|&(_, column)| column.map(|column| self.columns[column].clone()))
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect::<Vec<_>>();
        if canonical_targets.is_empty() {
            return Ok(self.vanishing(&targets, ReductionMethod::Modular));
        }
        let specialized = self.rows_with_specialization(specialization)?;
        let variables = remaining_symbols(&specialized, &self.family.dimension());
        let pool = BatchPool::new(threads.map_or(0, |n| n.max(1)));
        let (canonical_solutions, samples, primes, probe) = reconstruct::reduce(
            &self.columns,
            &variables,
            &specialized,
            &canonical_targets,
            prime_count.max(2),
            (options, self.limits),
            &pool,
        )?;
        let solutions = targets
            .into_iter()
            .map(|(target, column)| {
                let value = column.map_or_else(BTreeMap::new, |column| {
                    canonical_solutions[&self.columns[column]].clone()
                });
                (target.clone(), value)
            })
            .collect::<BTreeMap<_, _>>();
        let used = self.used_masters(&solutions);
        let certification = if variables.len() <= 1 {
            let blocks = SectorBlocks::new(self.columns.iter().map(IntegralId::sector))
                .with_limits(self.limits);
            let witness =
                BlockEchelon::factor(&blocks, probe.witness_rows(&specialized), Exact, false)?;
            match self.certify(&solutions, &witness) {
                Ok(()) => {}
                Err(ReductionError::Certification(_)) => {
                    // A witness can lose dependencies at its probe point.
                    let echelon = BlockEchelon::factor(&blocks, specialized, Exact, false)?;
                    self.certify(&solutions, &echelon)?;
                }
                Err(error) => return Err(error),
            }
            CertificationKind::Exact
        } else {
            CertificationKind::ModularProbes {
                probes: options.verification_probes,
            }
        };
        Ok(self.finish(
            &used,
            solutions,
            ReductionMethod::Modular,
            primes,
            samples,
            certification,
        ))
    }

    fn generate_ordinary(
        family: &IntegralFamily,
        targets: &[IntegralId],
        options: SeedOptions,
        selection: SeedSelection,
    ) -> Result<Self, ReductionError> {
        symrs_core::check_cancelled()?;
        let generator = IbpGenerator::new(family)?;
        let seeds = seed_integrals(family, targets, options, selection)?;
        Self::from_seeds(family, targets, seeds, |seed| generator.identities(seed))
    }

    fn from_seeds(
        family: &IntegralFamily,
        targets: &[IntegralId],
        seeds: impl IntoIterator<Item = IntegralId>,
        identities: impl Fn(&IntegralId) -> Result<Vec<IbpRelation>, ReductionError>,
    ) -> Result<Self, ReductionError> {
        let mut relations = Vec::new();
        let mut columns = BTreeSet::new();
        for seed in seeds {
            symrs_core::check_cancelled()?;
            for relation in identities(&seed)?.into_iter().filter(|row| !row.is_empty()) {
                columns.extend(relation.keys().cloned());
                relations
                    .try_reserve(1)
                    .map_err(|_| ReductionError::Allocation)?;
                relations.push(relation);
            }
        }
        columns.extend(
            targets
                .iter()
                .filter(|target| !family.is_zero_sector(target))
                .map(|target| family.canonical(target)),
        );
        let mut columns = columns.into_iter().collect::<Vec<_>>();
        columns.sort_by(|left, right| right.cmp(left));
        let index = columns
            .iter()
            .cloned()
            .enumerate()
            .map(|(column, integral)| (integral, column))
            .collect();
        Ok(Self {
            family: family.clone(),
            columns,
            index,
            relations,
            limits: EliminationLimits::unbounded(),
        })
    }

    fn target_columns<'a>(
        &self,
        targets: &'a [IntegralId],
    ) -> Result<Vec<(&'a IntegralId, Option<usize>)>, ReductionError> {
        symrs_core::check_cancelled()?;
        targets
            .iter()
            .map(|target| {
                symrs_core::check_cancelled()?;
                if target.len() != self.family.line_count() {
                    return Err(ReductionError::MissingTarget(target.clone()));
                }
                let column = if self.family.is_zero_sector(target) {
                    None
                } else {
                    Some(self.column(target)?)
                };
                Ok((target, column))
            })
            .collect()
    }

    fn vanishing(
        &self,
        targets: &[(&IntegralId, Option<usize>)],
        method: ReductionMethod,
    ) -> ReductionResult {
        let solutions = targets
            .iter()
            .map(|&(target, _)| (target.clone(), BTreeMap::new()))
            .collect();
        self.finish(&[], solutions, method, 0, 0, CertificationKind::Exact)
    }

    fn finish(
        &self,
        masters: &[usize],
        solutions: Solutions,
        method: ReductionMethod,
        primes: usize,
        samples: usize,
        certification: CertificationKind,
    ) -> ReductionResult {
        let mut master_ids = masters
            .iter()
            .map(|&column| self.columns[column].clone())
            .collect::<Vec<_>>();
        master_ids.sort();
        ReductionResult {
            masters: master_ids,
            solutions,
            stats: ReductionStats {
                identities: self.relations.len(),
                columns: self.columns.len(),
                masters: masters.len(),
                method,
                primes,
                samples,
                certified: true,
                certification,
            },
        }
    }

    pub(super) fn exact_rows(&self) -> Result<Vec<Row>, symrs_core::Cancelled> {
        self.relations
            .iter()
            .map(|relation| {
                symrs_core::check_cancelled()?;
                let mut row = relation
                    .iter()
                    .filter(|(_, value)| !value.is_zero())
                    .map(|(integral, coefficient)| (self.index[integral], coefficient.clone()))
                    .collect::<Vec<_>>();
                row.sort_unstable_by_key(|(column, _)| *column);
                Ok(row)
            })
            .collect()
    }

    fn rows_with_specialization(
        &self,
        specialization: &BTreeMap<Symbol, RationalFunction>,
    ) -> Result<Vec<Row>, ReductionError> {
        let rows = self.exact_rows()?;
        if specialization.is_empty() {
            return Ok(rows);
        }
        let replacements = specialization
            .iter()
            .map(|(symbol, value)| (symbol.clone(), value.clone()))
            .collect::<HashMap<_, _>>();
        rows.into_iter()
            .map(|row| {
                symrs_core::check_cancelled()?;
                let mut specialized = Vec::with_capacity(row.len());
                for (column, value) in row {
                    let value = if value
                        .numerator()
                        .variables()
                        .iter()
                        .chain(value.denominator().variables())
                        .any(|symbol| replacements.contains_key(symbol))
                    {
                        value.substitute(&replacements)?
                    } else {
                        value
                    };
                    if !value.is_zero() {
                        specialized.push((column, value));
                    }
                }
                Ok(specialized)
            })
            .collect()
    }

    fn column(&self, integral: &IntegralId) -> Result<usize, ReductionError> {
        let integral = self.family.canonical(integral);
        self.index
            .get(&integral)
            .copied()
            .ok_or(ReductionError::MissingTarget(integral))
    }

    fn used_masters(&self, solutions: &Solutions) -> Vec<usize> {
        solutions
            .values()
            .flat_map(|expansion| expansion.keys())
            .map(|master| self.index[master])
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect()
    }

    fn exact_echelon(
        &self,
        specialization: &BTreeMap<Symbol, RationalFunction>,
    ) -> Result<BlockEchelon<Exact>, ReductionError> {
        let blocks =
            SectorBlocks::new(self.columns.iter().map(IntegralId::sector)).with_limits(self.limits);
        BlockEchelon::factor(
            &blocks,
            self.rows_with_specialization(specialization)?,
            Exact,
            false,
        )
    }

    fn certify<'a>(
        &self,
        solutions: impl IntoIterator<Item = (&'a IntegralId, &'a IbpRelation)>,
        echelon: &BlockEchelon<Exact>,
    ) -> Result<(), ReductionError> {
        for (target, expansion) in solutions {
            symrs_core::check_cancelled()?;
            if self.family.is_zero_sector(target) {
                continue;
            }
            let target_column = self.column(target)?;
            let mut residual = BTreeMap::from([(target_column, RationalFunction::one())]);
            for (master, coefficient) in expansion {
                add_coefficient(&mut residual, self.column(master)?, coefficient.neg())?;
            }
            if !echelon.contains(residual)? {
                return Err(ReductionError::Certification(target.clone()));
            }
        }
        Ok(())
    }
}

fn remaining_symbols(rows: &[Row], dimension: &Symbol) -> Vec<Symbol> {
    let mut symbols: BTreeSet<_> = rows
        .iter()
        .flatten()
        .flat_map(|(_, coefficient)| {
            coefficient
                .numerator()
                .variables()
                .iter()
                .chain(coefficient.denominator().variables())
        })
        .cloned()
        .collect();
    let first = symbols.remove(dimension).then(|| dimension.clone());
    first.into_iter().chain(symbols).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ibp::family::{fraction, integer};

    #[test]
    fn budget_exhaustion_is_neither_a_bad_prime_nor_a_partial_answer() {
        let family = IntegralFamily::massless_sunrise(integer(11)).unwrap();
        let targets = [IntegralId::new(vec![2, 1, 1, 0, 0])];
        let window = [crate::ibp::SectorSeed {
            sector: 7,
            r: 4,
            s: 2,
            dots: Some(1),
        }];
        let system =
            IbpSystem::generate_sectors(&family, &targets, SectorSeedPlan::new(&window)).unwrap();
        let point = BTreeMap::from([(family.dimension(), integer(5))]);
        let direct = system.reduce_direct_specialized(&targets, &point).unwrap();
        assert_ne!(direct.masters, targets);
        let system = system
            .with_elimination_limits(EliminationLimits::unbounded().with_max_sector_bytes(1 << 20));
        let finite = system.reduce_modular(&targets, &point, 2).unwrap();
        assert_eq!(finite.stats.certification, CertificationKind::Exact);
        assert_eq!(direct.solutions, finite.solutions);
        let system =
            system.with_elimination_limits(EliminationLimits::unbounded().with_max_sector_bytes(0));
        for result in [
            system.reduce_direct(&targets),
            system.reduce_modular(&targets, &point, 2),
        ] {
            assert!(matches!(
                result,
                Err(ReductionError::Elimination(
                    crate::ibp::EliminationError::SectorLimit {
                        sector: 7,
                        limit: 0
                    }
                ))
            ));
        }
    }

    #[test]
    fn truncated_multiscale_sunrise_matches_the_untruncated_exact_solve() {
        use crate::{Expr, FeynmanGraph};
        let graph = FeynmanGraph::sunrise(["m1", "m2", "m3"].map(Expr::symbol), Expr::symbol("s"));
        let family = graph
            .to_ibp_family(
                graph.external_gram(None).unwrap(),
                Vec::new(),
                Symbol::new("d"),
            )
            .unwrap()
            .unwrap();
        let targets = [
            IntegralId::new(vec![3, 1, 1, 0, 0]),
            IntegralId::new(vec![1, 1, 1, -2, 0]),
        ];
        let rules = [crate::ibp::SectorSeed {
            sector: 7,
            r: 4,
            s: 2,
            dots: Some(1),
        }];
        let plan = SectorSeedPlan::new(&rules);
        let full = IbpSystem::generate_sectors(&family, &targets, plan).unwrap();
        let narrow =
            IbpSystem::generate_sectors(&family, &targets, plan.with_truncate_sp(2)).unwrap();
        assert!(narrow.relations().len() < full.relations().len());
        let point = BTreeMap::from([
            (family.dimension(), fraction(17, 5)),
            (Symbol::new("s"), integer(13)),
            (Symbol::new("m1"), integer(2)),
            (Symbol::new("m2"), integer(3)),
            (Symbol::new("m3"), integer(7)),
        ]);
        let expected = full.reduce_direct_specialized(&targets, &point).unwrap();
        assert!(!expected.masters.contains(&targets[0]));
        let result = narrow.reduce_modular(&targets, &point, 2).unwrap();
        assert_eq!(result.stats.certification, CertificationKind::Exact);
        assert_eq!(result.solutions, expected.solutions);
    }

    fn bubble_system() -> (IbpSystem, IntegralId, BTreeMap<Symbol, RationalFunction>) {
        let external = Symbol::new("s");
        let family =
            IntegralFamily::massless_bubble(RationalFunction::variable(external.clone())).unwrap();
        let target = family.integral(&[2, 1]).expect("bubble target");
        let system = IbpSystem::generate(
            &family,
            std::slice::from_ref(&target),
            SeedBounds::new(3, 0),
        )
        .expect("bubble system");
        (system, target, BTreeMap::from([(external, fraction(7, 3))]))
    }

    #[test]
    fn explicit_worker_counts_match_the_default_pool() {
        let (system, target, specialization) = bubble_system();
        let automatic = system
            .reduce_modular(std::slice::from_ref(&target), &specialization, 3)
            .expect("automatic modular reduction");
        let serial = system
            .reduce_modular_with_threads(std::slice::from_ref(&target), &specialization, 3, 1)
            .expect("serial modular reduction");
        let zero = system
            .reduce_modular_with_threads(std::slice::from_ref(&target), &specialization, 3, 0)
            .expect("zero-worker modular reduction");
        assert!(automatic.stats.certified && serial.stats.certified && zero.stats.certified);
        assert_eq!(automatic.stats.certification, CertificationKind::Exact);
        assert_eq!(automatic.stats.primes, serial.stats.primes);
        assert_eq!(automatic.stats.samples, serial.stats.samples);
        assert_eq!(automatic.masters, serial.masters);
        assert_eq!(automatic.solutions, serial.solutions);
        assert_eq!(zero.masters, serial.masters);
        assert_eq!(zero.solutions, serial.solutions);
        let unlimited = system
            .reduce_modular_with_threads(
                std::slice::from_ref(&target),
                &specialization,
                3,
                usize::MAX,
            )
            .unwrap();
        assert_eq!(unlimited.solutions, serial.solutions);
    }

    fn synthetic_system(
        family: IntegralFamily,
        coefficient: &RationalFunction,
    ) -> (IbpSystem, IntegralId, IntegralId) {
        let target = family.integral(&[2]).unwrap();
        let master = family.integral(&[1]).unwrap();
        let system = IbpSystem {
            family,
            columns: vec![target.clone(), master.clone()],
            index: BTreeMap::from([(target.clone(), 0), (master.clone(), 1)]),
            limits: EliminationLimits::unbounded(),
            relations: vec![BTreeMap::from([
                (target.clone(), integer(1)),
                (master.clone(), coefficient.neg()),
            ])],
        };
        (system, target, master)
    }

    #[test]
    fn reconstructs_mixed_denominator_and_fractional_coefficients() {
        let family = IntegralFamily::massive_tadpole(integer(1)).unwrap();
        let dimension = family.dimension();
        let scale = Symbol::new("a");
        let d = RationalFunction::variable(dimension.clone());
        let x = RationalFunction::variable(scale.clone());
        let numerator = d
            .mul(&fraction(2, 3))
            .unwrap()
            .add(&x.mul(&fraction(5, 7)).unwrap())
            .unwrap();
        // Every point in the first outer slice has a pole at d=0.
        let coefficient = numerator.div(&d.mul(&x).unwrap()).unwrap();
        let (system, target, master) = synthetic_system(family, &coefficient);
        let targets = std::slice::from_ref(&target);
        let options = ReconstructionOptions {
            verification_probes: 3,
            ..ReconstructionOptions::default()
        };
        let result = system
            .reduce_modular_with_options_and_threads(targets, &BTreeMap::new(), 2, &options, 1)
            .unwrap();
        assert_eq!(result.solutions[&target][&master], coefficient);
        assert!(result.stats.certified);
        assert_eq!(
            result.stats.certification,
            CertificationKind::ModularProbes { probes: 3 }
        );
        let direct = system.reduce_direct(targets).unwrap();
        assert_eq!(direct.stats.certification, CertificationKind::Exact);
        assert_eq!(direct.solutions, result.solutions);
        assert_eq!(result.stats.method, ReductionMethod::Modular);
        assert_eq!(
            system
                .reduce_modular(targets, &BTreeMap::new(), 2)
                .unwrap()
                .solutions,
            result.solutions
        );

        let specialize_d = BTreeMap::from([(dimension, integer(3))]);
        let result = system.reduce_modular(targets, &specialize_d, 2).unwrap();
        assert_eq!(result.stats.certification, CertificationKind::Exact);
        assert_eq!(
            result.solutions[&target][&master],
            coefficient
                .substitute(&specialize_d.clone().into_iter().collect())
                .unwrap()
        );

        let mut specialize_all = specialize_d;
        specialize_all.insert(scale, integer(2));
        let result = system.reduce_modular(targets, &specialize_all, 2).unwrap();
        assert_eq!(result.solutions[&target][&master], fraction(4, 7));
    }

    #[test]
    fn reconstructs_three_and_four_symbol_coefficients() {
        let family = IntegralFamily::massive_tadpole(integer(1)).unwrap();
        let d = RationalFunction::variable(family.dimension());
        let s = RationalFunction::variable(Symbol::new("s"));
        let t = RationalFunction::variable(Symbol::new("t"));
        let coefficient = fraction(2, 3)
            .div(&d.mul(&s).unwrap().add(&t).unwrap())
            .unwrap();
        let (system, target, master) = synthetic_system(family.clone(), &coefficient);
        let result = system
            .reduce_modular(std::slice::from_ref(&target), &BTreeMap::new(), 2)
            .unwrap();
        assert_eq!(result.solutions[&target][&master], coefficient);

        let with_four = coefficient
            .add(&RationalFunction::variable(Symbol::new("u")))
            .unwrap();
        let (system, target, master) = synthetic_system(family, &with_four);
        let result = system
            .reduce_modular(std::slice::from_ref(&target), &BTreeMap::new(), 2)
            .unwrap();
        assert_eq!(result.solutions[&target][&master], with_four);
    }

    #[test]
    fn skips_a_prime_that_loses_the_leading_numerator_monomial() {
        use num_rational::BigRational;
        use symrs_algebra::large_primes;

        let family = IntegralFamily::massive_tadpole(integer(1)).unwrap();
        let d = RationalFunction::variable(family.dimension());
        let x = RationalFunction::variable(Symbol::new("x"));
        let first = large_primes(1).next().unwrap();
        let scale = RationalFunction::from_rational(BigRational::from_integer(first.into()));
        let coefficient = scale.mul(&d).unwrap().add(&x).unwrap();
        let (system, target, master) = synthetic_system(family, &coefficient);
        let result = system
            .reduce_modular(std::slice::from_ref(&target), &BTreeMap::new(), 3)
            .unwrap();
        assert_eq!(result.solutions[&target][&master], coefficient);
        assert_eq!(result.stats.primes, 3);
    }

    #[test]
    fn skips_an_initial_prime_with_an_unlucky_target_pivot() {
        use num_rational::BigRational;
        use symrs_algebra::large_primes;

        let family = IntegralFamily::massive_tadpole(integer(1)).unwrap();
        let d = RationalFunction::variable(family.dimension());
        let x = RationalFunction::variable(Symbol::new("x"));
        let first = large_primes(1).next().unwrap();
        let scale = RationalFunction::from_rational(BigRational::from_integer(first.into()));
        let coefficient = d.mul(&x).unwrap().add(&integer(1)).unwrap();
        let (mut system, target, master) = synthetic_system(family, &coefficient);
        system.relations[0].insert(target.clone(), scale.clone());
        let result = system
            .reduce_modular(std::slice::from_ref(&target), &BTreeMap::new(), 3)
            .unwrap();
        assert_eq!(
            result.solutions[&target][&master],
            coefficient.div(&scale).unwrap()
        );
    }

    #[test]
    fn rejects_oversized_seed_boxes_before_allocation() {
        let family = IntegralFamily::massive_tadpole(RationalFunction::one()).unwrap();
        let target = family.integral(&[i32::MAX]).unwrap();
        assert!(matches!(
            IbpSystem::generate(&family, &[target], SeedBounds::new(1, 0)),
            Err(ReductionError::IndexOverflow)
        ));
        assert!(matches!(
            IbpSystem::generate(&family, &[], SeedBounds::new(1, u32::MAX)),
            Err(ReductionError::IndexOverflow)
        ));
    }

    #[test]
    fn supports_custom_seed_budgets_without_changing_power_bounds() {
        let family = IntegralFamily::massive_tadpole(integer(1)).unwrap();
        let bounds = SeedBounds {
            positive: 2,
            negative: 1,
        };
        assert_eq!(SeedOptions::default().max_seeds, usize::MAX);
        assert!(matches!(
            IbpSystem::generate_with_seed_options(&family, &[], bounds.with_max_seeds(3)),
            Err(ReductionError::SeedLimit(4))
        ));
        let system =
            IbpSystem::generate_with_seed_options(&family, &[], bounds.with_max_seeds(4)).unwrap();
        assert!(!system.relations().is_empty());
    }

    #[test]
    fn both_solvers_eliminate_predeclared_zero_sector_targets() {
        let family = IntegralFamily::massless_tadpole().unwrap();
        let target = family.integral(&[2]).unwrap();
        let targets = std::slice::from_ref(&target);
        let system = IbpSystem::generate(&family, targets, SeedBounds::new(1, 0)).unwrap();
        let direct = system.reduce_direct(targets).unwrap();
        let modular = system.reduce_modular(targets, &BTreeMap::new(), 2).unwrap();
        assert!(direct.solutions[&target].is_empty());
        assert_eq!(direct.solutions, modular.solutions);
    }
}
