//! Laporta sparse reduction over exact and finite-field arithmetic.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::time::Instant;

use symrs_algebra::{RationalFunction, Symbol};

use super::ReductionError;
use super::family::{IntegralFamily, IntegralId};
use super::generator::{IbpGenerator, IbpRelation, add_canonical, add_coefficient};
use super::linear::{BlockEchelon, Exact, SectorBlocks, SparseRow};
use super::reconstruct::{self, ReconstructionOptions};
use super::syzygy::SyzygyIbpGenerator;

type Row = SparseRow<RationalFunction>;
type Solutions = BTreeMap<IntegralId, BTreeMap<IntegralId, RationalFunction>>;

const DEFAULT_MAX_SEEDS: usize = 1_000_000;

/// Bounds for the seed integrals around a target.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SeedBounds {
    /// Maximum positive propagator power in a seed.
    pub positive: u32,
    /// Maximum number of numerator insertions below zero on any line.
    pub negative: u32,
}

impl SeedBounds {
    /// Creates seed bounds.
    pub const fn new(positive: u32, negative: u32) -> Self {
        Self { positive, negative }
    }

    /// Applies a caller-selected seed budget without changing the box dimensions.
    #[must_use]
    pub const fn with_max_seeds(self, max_seeds: usize) -> SeedOptions {
        SeedOptions {
            bounds: self,
            max_seeds,
        }
    }
}

impl Default for SeedBounds {
    fn default() -> Self {
        Self {
            positive: 2,
            negative: 1,
        }
    }
}

/// Laporta seed box and its maximum number of candidates before symmetry pruning.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SeedOptions {
    /// Power bounds for the seed box.
    pub bounds: SeedBounds,
    /// Maximum number of candidate seeds before enumeration.
    pub max_seeds: usize,
}

impl Default for SeedOptions {
    fn default() -> Self {
        SeedBounds::default().with_max_seeds(DEFAULT_MAX_SEEDS)
    }
}

/// Reduction backend.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ReductionMethod {
    /// Exact sparse elimination over rational functions.
    Direct,
    /// Finite-field elimination and rational reconstruction.
    Modular,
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
    /// Wall-clock reduction time in milliseconds.
    pub elapsed_ms: u128,
    /// Whether every representation passed exact or independent modular certification.
    pub certified: bool,
}

/// Reduced target integrals.
#[derive(Clone, Debug)]
pub struct ReductionResult {
    /// Master integrals, ordered from simplest to most complex.
    pub masters: Vec<IntegralId>,
    /// For each requested target, its exact expansion in the masters.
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
}

impl IbpSystem {
    /// Generates exact IBP identities after discovering line-permutation symmetries.
    pub fn generate(
        family: &IntegralFamily,
        targets: &[IntegralId],
        bounds: SeedBounds,
    ) -> Result<Self, ReductionError> {
        Self::generate_with_seed_options(family, targets, bounds.with_max_seeds(DEFAULT_MAX_SEEDS))
    }

    /// Generates exact IBP identities with an explicit seed enumeration budget.
    pub fn generate_with_seed_options(
        family: &IntegralFamily,
        targets: &[IntegralId],
        options: SeedOptions,
    ) -> Result<Self, ReductionError> {
        Self::generate_ordinary(&family.with_discovered_symmetries(), targets, options)
    }

    /// Generates the ordinary IBP system using only the supplied family symmetries.
    pub fn generate_without_symmetry_discovery(
        family: &IntegralFamily,
        targets: &[IntegralId],
        bounds: SeedBounds,
    ) -> Result<Self, ReductionError> {
        Self::generate_without_symmetry_discovery_with_seed_options(
            family,
            targets,
            bounds.with_max_seeds(DEFAULT_MAX_SEEDS),
        )
    }

    /// Generates ordinary identities with an explicit seed budget and no discovery.
    pub fn generate_without_symmetry_discovery_with_seed_options(
        family: &IntegralFamily,
        targets: &[IntegralId],
        options: SeedOptions,
    ) -> Result<Self, ReductionError> {
        Self::generate_ordinary(family, targets, options)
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
        let seeds =
            seed_integrals(family, targets, options)?.filter(|seed| !family.is_zero_sector(seed));
        Self::from_seeds(family, targets, seeds, |seed| {
            generator.identities(seed).map(|identities| {
                identities
                    .into_iter()
                    .map(|relation| {
                        let mut canonical = IbpRelation::new();
                        for (integral, coefficient) in relation {
                            add_canonical(family, &mut canonical, integral, coefficient);
                        }
                        canonical
                    })
                    .collect()
            })
        })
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
        let started = Instant::now();
        let targets = self.target_columns(targets)?;
        let echelon = self.exact_echelon(specialization)?;
        let active = targets
            .iter()
            .filter_map(|&(_, column)| column)
            .collect::<Vec<_>>();
        let mut expansions = echelon.expansions(&active).into_iter();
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
        Ok(self.finish(&masters, solutions, ReductionMethod::Direct, 0, 0, started))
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
    /// Worker counts above the available CPU parallelism are clamped so the
    /// caller cannot request an unbounded pool. Primes and sample points are
    /// consumed in the same order for every worker limit.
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
        let started = Instant::now();
        let targets = self.target_columns(targets)?;
        let canonical_targets = targets
            .iter()
            .filter_map(|&(_, column)| column.map(|column| self.columns[column].clone()))
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect::<Vec<_>>();
        if canonical_targets.is_empty() {
            let solutions = targets
                .iter()
                .map(|&(target, _)| (target.clone(), BTreeMap::new()))
                .collect();
            return Ok(self.finish(&[], solutions, ReductionMethod::Modular, 0, 0, started));
        }
        let specialized = self.rows_with_specialization(specialization)?;
        let variables = remaining_symbols(&specialized, &self.family.dimension());
        let reduce = || {
            reconstruct::reduce(
                &self.columns,
                &variables,
                &specialized,
                &canonical_targets,
                prime_count.max(2),
                options,
            )
        };
        let (canonical_solutions, samples, primes, probe) = match threads {
            Some(threads) => worker_pool(threads)?.install(reduce)?,
            None => reduce()?,
        };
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
        if variables.len() <= 1 {
            let blocks = SectorBlocks::new(self.columns.iter().map(IntegralId::sector));
            let witness =
                BlockEchelon::factor(&blocks, probe.witness_rows(&specialized), Exact, false);
            if self.certify(&solutions, &witness).is_err() {
                // A witness can lose dependencies at its probe point.
                let echelon = BlockEchelon::factor(&blocks, specialized, Exact, false);
                self.certify(&solutions, &echelon)?;
            }
        }
        Ok(self.finish(
            &used,
            solutions,
            ReductionMethod::Modular,
            primes,
            samples,
            started,
        ))
    }

    fn generate_ordinary(
        family: &IntegralFamily,
        targets: &[IntegralId],
        options: SeedOptions,
    ) -> Result<Self, ReductionError> {
        let generator = IbpGenerator::new(family);
        let seeds = family.seed_representatives(seed_integrals(family, targets, options)?);
        Self::from_seeds(family, targets, seeds, |seed| {
            generator.checked_identities(seed)
        })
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
            for relation in identities(&seed)?.into_iter().filter(|row| !row.is_empty()) {
                columns.extend(relation.keys().cloned());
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
        })
    }

    fn target_columns<'a>(
        &self,
        targets: &'a [IntegralId],
    ) -> Result<Vec<(&'a IntegralId, Option<usize>)>, ReductionError> {
        targets
            .iter()
            .map(|target| {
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

    fn finish(
        &self,
        masters: &[usize],
        solutions: Solutions,
        method: ReductionMethod,
        primes: usize,
        samples: usize,
        started: Instant,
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
                elapsed_ms: started.elapsed().as_millis(),
                certified: true,
            },
        }
    }

    fn exact_rows(&self) -> Vec<Row> {
        self.relations
            .iter()
            .map(|relation| {
                let mut row = relation
                    .iter()
                    .filter(|(_, value)| !value.is_zero())
                    .map(|(integral, coefficient)| (self.index[integral], coefficient.clone()))
                    .collect::<Vec<_>>();
                row.sort_unstable_by_key(|(column, _)| *column);
                row
            })
            .collect()
    }

    fn rows_with_specialization(
        &self,
        specialization: &BTreeMap<Symbol, RationalFunction>,
    ) -> Result<Vec<Row>, ReductionError> {
        let rows = self.exact_rows();
        if specialization.is_empty() {
            return Ok(rows);
        }
        let replacements = specialization
            .iter()
            .map(|(symbol, value)| (symbol.clone(), value.clone()))
            .collect::<HashMap<_, _>>();
        rows.into_iter()
            .map(|row| {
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
        let blocks = SectorBlocks::new(self.columns.iter().map(IntegralId::sector));
        Ok(BlockEchelon::factor(
            &blocks,
            self.rows_with_specialization(specialization)?,
            Exact,
            false,
        ))
    }

    fn certify<'a>(
        &self,
        solutions: impl IntoIterator<Item = (&'a IntegralId, &'a IbpRelation)>,
        echelon: &BlockEchelon<Exact>,
    ) -> Result<(), ReductionError> {
        for (target, expansion) in solutions {
            if self.family.is_zero_sector(target) {
                continue;
            }
            let target_column = self.column(target)?;
            let mut residual = BTreeMap::from([(target_column, RationalFunction::one())]);
            for (master, coefficient) in expansion {
                add_coefficient(&mut residual, self.column(master)?, coefficient.neg());
            }
            if !echelon.contains(residual) {
                return Err(ReductionError::Certification(target.clone()));
            }
        }
        Ok(())
    }
}

/// Bounds an explicit modular-reduction worker request.
fn worker_count(threads: usize) -> usize {
    let available = std::thread::available_parallelism().map_or(1, std::num::NonZeroUsize::get);
    threads.clamp(1, available)
}

/// Builds the worker pool for an explicit modular-reduction request.
fn worker_pool(threads: usize) -> Result<rayon::ThreadPool, ReductionError> {
    rayon::ThreadPoolBuilder::new()
        .num_threads(worker_count(threads))
        .build()
        .map_err(|error| ReductionError::WorkerPool(error.to_string()))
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

fn seed_integrals(
    family: &IntegralFamily,
    targets: &[IntegralId],
    options: SeedOptions,
) -> Result<impl Iterator<Item = IntegralId>, ReductionError> {
    let bounds = options.bounds;
    let overflow = || ReductionError::SeedLimit(options.max_seeds.saturating_add(1));
    let positive = i32::try_from(bounds.positive).map_err(|_| overflow())?;
    let negative = i32::try_from(bounds.negative).map_err(|_| overflow())?;
    let mut ranges: Vec<_> = (0..family.line_count())
        .map(|line| {
            (
                -negative,
                if family.is_scalar_product_line(line) {
                    0
                } else {
                    positive
                },
            )
        })
        .collect();
    for target in targets {
        if target.len() != family.line_count() {
            return Err(ReductionError::MissingTarget(target.clone()));
        }
        for (line, ((low, high), &power)) in ranges.iter_mut().zip(target.powers()).enumerate() {
            *low = (*low).min(power);
            if !family.is_scalar_product_line(line) {
                *high = (*high).max(power);
            }
        }
    }
    let total = ranges
        .iter()
        .try_fold(1_usize, |product, &(low, high)| {
            let width = i64::from(high) - i64::from(low) + 1;
            product.checked_mul(usize::try_from(width).ok()?)
        })
        .ok_or(ReductionError::SeedLimit(usize::MAX))?;
    if total > options.max_seeds {
        return Err(ReductionError::SeedLimit(total));
    }
    let mut powers: Vec<_> = ranges.iter().map(|&(low, _)| low).collect();
    Ok((0..total).map(move |_| {
        let seed = IntegralId::new(powers.clone());
        for (power, &(low, high)) in powers.iter_mut().zip(&ranges).rev() {
            if *power < high {
                *power += 1;
                break;
            }
            *power = low;
        }
        seed
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ibp::family::{fraction, integer};

    fn bubble_system() -> (IbpSystem, IntegralId, BTreeMap<Symbol, RationalFunction>) {
        let external = Symbol::new("s");
        let family = IntegralFamily::massless_bubble(RationalFunction::variable(external.clone()));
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
        assert_eq!(automatic.stats.primes, serial.stats.primes);
        assert_eq!(automatic.stats.samples, serial.stats.samples);
        assert_eq!(automatic.masters, serial.masters);
        assert_eq!(automatic.solutions, serial.solutions);
        assert_eq!(zero.masters, serial.masters);
        assert_eq!(zero.solutions, serial.solutions);
    }

    #[test]
    fn explicit_worker_count_is_bounded() {
        let available = std::thread::available_parallelism().map_or(1, std::num::NonZeroUsize::get);
        assert_eq!(worker_count(0), 1);
        assert_eq!(worker_count(usize::MAX), available);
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
            relations: vec![BTreeMap::from([
                (target.clone(), integer(1)),
                (master.clone(), coefficient.neg()),
            ])],
        };
        (system, target, master)
    }

    #[test]
    fn reconstructs_mixed_denominator_and_fractional_coefficients() {
        let family = IntegralFamily::massive_tadpole(integer(1));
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
        let result = system
            .reduce_modular_with_threads(targets, &BTreeMap::new(), 2, 1)
            .unwrap();
        assert_eq!(result.solutions[&target][&master], coefficient);
        assert!(result.stats.certified);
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
        let family = IntegralFamily::massive_tadpole(integer(1));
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

        let family = IntegralFamily::massive_tadpole(integer(1));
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

        let family = IntegralFamily::massive_tadpole(integer(1));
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
        let family = IntegralFamily::massive_tadpole(RationalFunction::one());
        let target = family.integral(&[i32::MAX]).unwrap();
        assert!(matches!(
            IbpSystem::generate(&family, &[target], SeedBounds::new(1, 0)),
            Err(ReductionError::SeedLimit(_))
        ));
        assert!(matches!(
            IbpSystem::generate(&family, &[], SeedBounds::new(1, u32::MAX)),
            Err(ReductionError::SeedLimit(_))
        ));
    }

    #[test]
    fn supports_custom_seed_budgets_without_changing_power_bounds() {
        let family = IntegralFamily::massive_tadpole(integer(1));
        let bounds = SeedBounds {
            positive: 2,
            negative: 1,
        };
        assert_eq!(SeedOptions::default().max_seeds, 1_000_000);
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
        let family = IntegralFamily::massless_tadpole();
        let target = family.integral(&[2]).unwrap();
        let targets = std::slice::from_ref(&target);
        let system = IbpSystem::generate(&family, targets, SeedBounds::new(1, 0)).unwrap();
        let direct = system.reduce_direct(targets).unwrap();
        let modular = system.reduce_modular(targets, &BTreeMap::new(), 2).unwrap();
        assert!(direct.solutions[&target].is_empty());
        assert_eq!(direct.solutions, modular.solutions);
    }
}
