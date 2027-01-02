//! Exact IBP expansions and symbolic recurrence rules, keyed by their problem.

use std::collections::{BTreeMap, BTreeSet, HashMap, btree_map::Entry};
use std::path::Path;
use std::sync::{Arc, RwLock};

use symrs_algebra::{RationalFunction, Symbol};
use thiserror::Error;

use super::family::{IntegralFamily, IntegralId};
use super::generator::{IbpRelation, SymbolicIbpRule, add_coefficient};
use super::laporta::{CertificationKind, IbpSystem, ReductionMethod, ReductionResult};
use super::seeds::SeedBounds;
use super::{ExternalIbpTables, IbpInteropError, ReductionError};

mod codec;

/// The seed window and backend used when no cached identity or rule suffices.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CacheReductionOptions {
    /// Seed bounds for the fallback Laporta solve.
    pub bounds: SeedBounds,
    /// Simultaneous exact replacements in the IBP coefficients.
    pub specialization: BTreeMap<Symbol, RationalFunction>,
    /// Laporta backend for the unresolved leaves.
    pub method: ReductionMethod,
    /// Prime count for the modular backend (ignored by direct reduction).
    pub prime_count: usize,
}

impl Default for CacheReductionOptions {
    fn default() -> Self {
        Self {
            bounds: SeedBounds::default(),
            specialization: BTreeMap::new(),
            method: ReductionMethod::Direct,
            prime_count: 4,
        }
    }
}

/// Work accounted for by one cache-assisted reduction.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct CacheStats {
    /// Distinct canonical roots resolved from the cache or known zero sectors.
    pub hits: usize,
    /// Distinct canonical roots expanded by a symbolic rule.
    pub recurrence_hits: usize,
    /// Distinct canonical roots sent directly to the Laporta fallback.
    pub misses: usize,
    /// Distinct unresolved roots and recurrence leaves sent to Laporta.
    pub laporta_targets: usize,
}

/// Expansions of the requested targets under the supplied specialization.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CachedReduction {
    /// Each original target spelling mapped to its expansion in canonical integrals.
    pub solutions: BTreeMap<IntegralId, IbpRelation>,
    /// The ordered union of the integrals on the right of these expansions.
    pub masters: Vec<IntegralId>,
    /// Cache, recurrence, and fallback usage.
    pub stats: CacheStats,
    /// Verification of the fallback, assuming caller-supplied cache entries are valid.
    pub certification: CertificationKind,
}

/// Failure to use or persist the reduction cache.
#[derive(Debug, Error)]
pub enum IbpCacheError {
    /// The rule was derived for a different family.
    #[error("symbolic IBP rule belongs to another integral family")]
    RuleFamilyMismatch,
    /// The supplied integral has the wrong arity.
    #[error("integral {0} has invalid arity for this cache")]
    InvalidIntegral(IntegralId),
    /// An expansion would not lower the target in Laporta order.
    #[error("the expansion for {0} is neither an identity nor strictly descending")]
    NonDescendingExpansion(IntegralId),
    /// Only reductions with exact certification can be imported.
    #[error("cannot cache an IBP reduction without exact certification")]
    UncertifiedReduction,
    /// Recurrence evaluation or fallback reduction failed.
    #[error(transparent)]
    Reduction(#[from] ReductionError),
    /// An exact cache file could not be read, validated, or written.
    #[error(transparent)]
    Io(#[from] std::io::Error),
}

/// Thread-safe cache of rational reductions and certified symbolic rules.
///
/// Seed bounds are not part of the key: a result from a finite window stays
/// exact but need not use a globally minimal master basis. This includes
/// an identity for a target left free by that window. A matching rule or a
/// subsequently imported descending result can still replace such an identity.
/// Probe-only results and their compositions are returned but never cached.
/// Caller-supplied expansions can be used without verification; the cache
/// does not track trust provenance through composition or persistence.
#[derive(Debug, Default)]
pub struct IbpReductionCache {
    state: RwLock<CacheState>,
}

impl IbpReductionCache {
    /// Creates an empty cache.
    pub fn new() -> Self {
        Self::default()
    }

    /// Inserts a certified symbolic rule, shared by all specializations.
    ///
    /// # Errors
    /// Returns an error if `rule` was derived for a different family.
    pub fn insert_rule(
        &self,
        family: &IntegralFamily,
        rule: SymbolicIbpRule,
    ) -> Result<(), IbpCacheError> {
        let fingerprint = family.fingerprint();
        if fingerprint != rule.family_fingerprint() {
            return Err(IbpCacheError::RuleFamilyMismatch);
        }
        let key = codec::rule_key(&rule);
        self.state
            .write()
            .expect("IBP cache lock poisoned")
            .entry(fingerprint.clone())
            .or_default()
            .rules
            .entry(key)
            .or_insert_with(|| Arc::new(rule));
        Ok(())
    }

    /// Reduces `targets` through cached expansions and rules, then makes at most
    /// one Laporta solve over the distinct unresolved canonical leaves.
    /// Each request plans against a single snapshot of the cache.
    ///
    /// # Errors
    /// Returns an error for invalid targets, a failed recurrence evaluation, or
    /// a failed fallback solve. A failed request never publishes new entries.
    pub fn reduce_with_cache(
        &self,
        family: &IntegralFamily,
        targets: &[IntegralId],
        options: &CacheReductionOptions,
    ) -> Result<CachedReduction, IbpCacheError> {
        self.reduce_with_generator(family, targets, options, IbpSystem::generate)
    }

    pub(crate) fn reduce_with_generator(
        &self,
        family: &IntegralFamily,
        targets: &[IntegralId],
        options: &CacheReductionOptions,
        generate: impl FnOnce(
            &IntegralFamily,
            &[IntegralId],
            SeedBounds,
        ) -> Result<IbpSystem, ReductionError>,
    ) -> Result<CachedReduction, IbpCacheError> {
        let (reduction, staged) =
            self.reduce_with_generator_staged(family, targets, options, generate)?;
        staged.publish();
        Ok(reduction)
    }

    pub(crate) fn reduce_with_generator_staged<'a>(
        &'a self,
        family: &'a IntegralFamily,
        targets: &[IntegralId],
        options: &'a CacheReductionOptions,
        generate: impl FnOnce(
            &IntegralFamily,
            &[IntegralId],
            SeedBounds,
        ) -> Result<IbpSystem, ReductionError>,
    ) -> Result<(CachedReduction, StagedCachePublish<'a>), IbpCacheError> {
        symrs_core::check_cancelled().map_err(ReductionError::from)?;
        let canonical = targets
            .iter()
            .map(|target| canonical_id(family, target))
            .collect::<Result<Vec<_>, _>>()?;
        let roots: BTreeSet<_> = canonical.iter().cloned().collect();
        let context = CacheRequest::new(&self.state, family, &options.specialization);
        let (plan, snapshot) = context.plan(&roots)?;
        let mut stats = CacheStats::default();
        for root in &roots {
            match plan[root] {
                Planned::Complete(_) => stats.hits += 1,
                Planned::Recurrence(_) => stats.recurrence_hits += 1,
                Planned::Laporta => stats.misses += 1,
            }
        }
        let leaves: Vec<_> = plan
            .iter()
            .filter(|(_, step)| matches!(step, Planned::Laporta))
            .map(|(target, _)| target.clone())
            .collect();
        stats.laporta_targets = leaves.len();
        let (fallback, certification) = laporta(family, &leaves, options, generate)?;
        let (resolved, updates) = finish_plan(plan, snapshot.as_deref(), fallback)?;
        let reduction =
            build_cached_reduction(targets, &canonical, &resolved, stats, certification);
        Ok((reduction, context.stage(updates, certification)))
    }

    pub(crate) fn reduce_full_with_generator_staged<'a>(
        &'a self,
        family: &'a IntegralFamily,
        targets: &[IntegralId],
        options: &'a CacheReductionOptions,
        generate: impl FnOnce(
            &IntegralFamily,
            &[IntegralId],
            SeedBounds,
        ) -> Result<IbpSystem, ReductionError>,
    ) -> Result<(CachedReduction, StagedCachePublish<'a>), IbpCacheError> {
        symrs_core::check_cancelled().map_err(ReductionError::from)?;
        let canonical = targets
            .iter()
            .map(|target| canonical_id(family, target))
            .collect::<Result<Vec<_>, _>>()?;
        let roots: BTreeSet<_> = canonical.iter().cloned().collect();
        let leaves: Vec<_> = roots.iter().cloned().collect();
        let context = CacheRequest::new(&self.state, family, &options.specialization);
        let (fallback, certification) = laporta(family, &leaves, options, generate)?;
        let stats = CacheStats {
            hits: 0,
            recurrence_hits: 0,
            misses: leaves.len(),
            laporta_targets: leaves.len(),
        };
        let reduction =
            build_cached_reduction(targets, &canonical, &fallback, stats, certification);
        Ok((reduction, context.stage(fallback, certification)))
    }

    /// Looks up a stored exact expansion, including aliases under family symmetry.
    /// Known zero sectors return an empty expansion without requiring a stored entry.
    pub fn lookup(
        &self,
        family: &IntegralFamily,
        specialization: &BTreeMap<Symbol, RationalFunction>,
        target: &IntegralId,
    ) -> Option<IbpRelation> {
        let target = canonical_id(family, target).ok()?;
        if family.is_zero_sector(&target) {
            return Some(IbpRelation::new());
        }
        CacheRequest::new(&self.state, family, specialization)
            .get(&target)
            .map(|expansion| expansion.as_ref().clone())
    }

    /// Stores a caller-supplied exact expansion for this specialization.
    /// Canonicalizes both sides and combines equal terms. Conflicting entries
    /// favor the simpler greatest RHS integral, then fewer terms, then exact
    /// encoding order, independent of insertion order.
    ///
    /// # Errors
    /// Returns an error for invalid integral IDs or a nonidentity expansion that
    /// does not descend in Laporta order. This does not certify caller-supplied
    /// coefficients; use only identities known to hold for this problem.
    pub fn insert(
        &self,
        family: &IntegralFamily,
        specialization: &BTreeMap<Symbol, RationalFunction>,
        target: &IntegralId,
        expansion: IbpRelation,
    ) -> Result<(), IbpCacheError> {
        let (target, expansion) = canonical_expansion(family, target, expansion)?;
        CacheRequest::new(&self.state, family, specialization)
            .publish([(target, Arc::new(expansion))]);
        Ok(())
    }

    /// Imports external reductions atomically, without certifying the identities.
    ///
    /// Applies the supplied specialization simultaneously to all coefficients.
    /// Results subsequently composed from these entries are not certified. Use
    /// only identities from a trusted source, or call
    /// [`Self::import_and_verify_tables`] instead.
    ///
    /// # Errors
    /// Rejects invalid rational coefficients, mismatched integral arities, and
    /// expansions incompatible with the cache’s ordering or zero sectors.
    pub fn import_external_tables(
        &self,
        family: &IntegralFamily,
        specialization: &BTreeMap<Symbol, RationalFunction>,
        rules: &ExternalIbpTables,
    ) -> Result<(), IbpInteropError> {
        let entries = external_entries(family, specialization, rules)?;
        CacheRequest::new(&self.state, family, specialization).publish(entries);
        Ok(())
    }

    /// Proves each specialized external rule in the exact row span of the
    /// IBP system generated for `family` with the supplied seed bounds.
    ///
    /// Existing entries for these targets are replaced; unrelated entries are
    /// neither considered by the proof nor certified by this operation. The row
    /// span is finite, so an otherwise valid identity may require a larger seed
    /// window.
    ///
    /// # Errors
    /// In addition to the errors of [`Self::import_external_tables`], returns
    /// an error if any rule cannot be proved. The cache is unchanged on failure.
    pub fn import_and_verify_tables(
        &self,
        family: &IntegralFamily,
        specialization: &BTreeMap<Symbol, RationalFunction>,
        rules: &ExternalIbpTables,
        bounds: SeedBounds,
    ) -> Result<(), IbpInteropError> {
        let entries = external_entries(family, specialization, rules)?;
        if !entries.is_empty() {
            let targets = entries
                .iter()
                .map(|(target, _)| target.clone())
                .collect::<Vec<_>>();
            let system = IbpSystem::generate_without_symmetry_discovery(family, &targets, bounds)?;
            system.verify_external_expansions(
                specialization,
                entries.iter().map(|(target, rhs)| (target, rhs.as_ref())),
            )?;
            let mut verified = Expansions::new();
            for (target, expansion) in entries {
                merge_entry(&mut verified, target, expansion);
            }
            CacheRequest::new(&self.state, family, specialization)
                .publish_with(verified, |reductions, entries| reductions.extend(entries));
        }
        Ok(())
    }

    /// Imports an existing exactly certified reduction for the supplied family and
    /// specialization. These must be the ones used by the original solve.
    ///
    /// # Errors
    /// Returns an error if the result was not exactly certified or its expansions do not
    /// meet the same validity requirements as [`Self::insert`].
    pub fn insert_reduction_result(
        &self,
        family: &IntegralFamily,
        specialization: &BTreeMap<Symbol, RationalFunction>,
        result: &ReductionResult,
    ) -> Result<(), IbpCacheError> {
        if result.stats.certification != CertificationKind::Exact {
            return Err(IbpCacheError::UncertifiedReduction);
        }
        let entries = certified_entries(family, result)?;
        CacheRequest::new(&self.state, family, specialization).publish(entries);
        Ok(())
    }

    /// Saves the exact reduction entries and rules in deterministic order.
    ///
    /// # Errors
    /// Returns an error if the file exceeds the format limit or cannot be written.
    pub fn save(&self, path: impl AsRef<Path>) -> Result<(), IbpCacheError> {
        let bytes = codec::encode(&self.state.read().expect("IBP cache lock poisoned"))?;
        std::fs::write(path, bytes)?;
        Ok(())
    }

    /// Loads a cache written by [`Self::save`]. Use only trusted cache files:
    /// the checksum detects corruption, not forgery or invalid IBP coefficients.
    /// Rebuild older version-1 snapshots, which did not distinguish probe-only results.
    ///
    /// # Errors
    /// Returns an error if the file cannot be read, exceeds the format limit, or
    /// does not have the expected format and checksum.
    pub fn load(path: impl AsRef<Path>) -> Result<Self, IbpCacheError> {
        Ok(Self {
            state: RwLock::new(codec::read_file(path.as_ref())?),
        })
    }

    /// Returns the number of stored exact expansions, not the number of rules.
    pub fn len(&self) -> usize {
        self.state
            .read()
            .expect("IBP cache lock poisoned")
            .values()
            .flat_map(|family| family.reductions.values())
            .map(|entries| entries.len())
            .sum()
    }

    /// Returns whether there are no stored exact expansions.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

#[derive(Debug, Default)]
struct FamilyEntries {
    rules: BTreeMap<Vec<u8>, Arc<SymbolicIbpRule>>,
    reductions: BTreeMap<Vec<u8>, Arc<Expansions>>,
}

struct CacheRequest<'a> {
    state: &'a RwLock<CacheState>,
    family: &'a IntegralFamily,
    specialization: &'a BTreeMap<Symbol, RationalFunction>,
    specialization_key: Vec<u8>,
}

impl<'a> CacheRequest<'a> {
    fn new(
        state: &'a RwLock<CacheState>,
        family: &'a IntegralFamily,
        specialization: &'a BTreeMap<Symbol, RationalFunction>,
    ) -> Self {
        Self {
            state,
            family,
            specialization,
            specialization_key: codec::specialization_key(specialization),
        }
    }

    fn get(&self, target: &IntegralId) -> Option<Expansion> {
        let fingerprint = self.family.fingerprint();
        self.state
            .read()
            .expect("IBP cache lock poisoned")
            .get(fingerprint)?
            .reductions
            .get(self.specialization_key.as_slice())?
            .get(target)
            .cloned()
    }

    fn plan(
        &self,
        roots: &BTreeSet<IntegralId>,
    ) -> Result<(ReductionPlan, Option<Arc<Expansions>>), IbpCacheError> {
        let fingerprint = self.family.fingerprint();
        let (expansions, rules) = {
            let state = self.state.read().expect("IBP cache lock poisoned");
            state
                .get(fingerprint)
                .map_or_else(Default::default, |family| {
                    (
                        family
                            .reductions
                            .get(self.specialization_key.as_slice())
                            .cloned(),
                        family.rules.values().cloned().collect::<Vec<_>>(),
                    )
                })
        };
        let mut pending = roots.clone();
        let mut plan = BTreeMap::new();
        while let Some(target) = pending.pop_last() {
            symrs_core::check_cancelled().map_err(ReductionError::from)?;
            let step = if self.family.is_zero_sector(&target) {
                Planned::Complete(Arc::new(IbpRelation::new()))
            } else {
                match expansions
                    .as_ref()
                    .and_then(|entries| entries.get(&target))
                    .cloned()
                {
                    Some(expansion) if !is_identity(&target, &expansion) => {
                        Planned::Complete(expansion)
                    }
                    previous => {
                        if let Some(expansion) = self.apply_rule(&rules, &target)? {
                            pending.extend(expansion.keys().cloned());
                            Planned::Recurrence(expansion)
                        } else {
                            previous.map_or(Planned::Laporta, Planned::Complete)
                        }
                    }
                }
            };
            plan.insert(target, step);
        }
        Ok((plan, expansions))
    }

    fn stage(
        self,
        updates: Expansions,
        certification: CertificationKind,
    ) -> StagedCachePublish<'a> {
        // A probe-only leaf can affect every ancestor, including previously exact hits.
        let updates = match certification {
            CertificationKind::Exact => updates,
            CertificationKind::ModularProbes { .. } => Expansions::new(),
        };
        StagedCachePublish {
            context: self,
            updates,
        }
    }

    fn publish(self, entries: impl IntoIterator<Item = (IntegralId, Expansion)>) {
        self.publish_with(entries, |reductions, entries| {
            for (target, expansion) in entries {
                merge_entry(reductions, target, expansion);
            }
        });
    }

    fn publish_with<I: IntoIterator<Item = (IntegralId, Expansion)>>(
        self,
        entries: I,
        publish: impl FnOnce(&mut Expansions, std::iter::Peekable<I::IntoIter>),
    ) {
        let mut entries = entries.into_iter().peekable();
        if entries.peek().is_none() {
            return;
        }
        let fingerprint = self.family.fingerprint();
        let mut state = self.state.write().expect("IBP cache lock poisoned");
        let reductions = state
            .entry(fingerprint.clone())
            .or_default()
            .reductions
            .entry(self.specialization_key)
            .or_default();
        publish(Arc::make_mut(reductions), entries);
    }

    fn apply_rule(
        &self,
        rules: &[Arc<SymbolicIbpRule>],
        target: &IntegralId,
    ) -> Result<Option<IbpRelation>, ReductionError> {
        for rule in rules {
            symrs_core::check_cancelled()?;
            if let Some(expansion) =
                rule.apply_specialized(self.family, target, self.specialization)?
            {
                return Ok(Some(expansion));
            }
        }
        Ok(None)
    }
}

type ReductionPlan = BTreeMap<IntegralId, Planned>;

enum Planned {
    Complete(Expansion),
    Recurrence(IbpRelation),
    Laporta,
}

pub(crate) struct StagedCachePublish<'a> {
    context: CacheRequest<'a>,
    updates: Expansions,
}

impl StagedCachePublish<'_> {
    pub(crate) fn publish(self) {
        self.context.publish(self.updates);
    }
}

fn build_cached_reduction(
    targets: &[IntegralId],
    canonical: &[IntegralId],
    resolved: &Expansions,
    stats: CacheStats,
    certification: CertificationKind,
) -> CachedReduction {
    let solutions: BTreeMap<_, _> = targets
        .iter()
        .cloned()
        .zip(
            canonical
                .iter()
                .map(|target| resolved[target].as_ref().clone()),
        )
        .collect();
    let masters = solutions
        .values()
        .flat_map(|expansion| expansion.keys().cloned())
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();
    CachedReduction {
        solutions,
        masters,
        stats,
        certification,
    }
}

// Every edge except a terminal identity points strictly down in Laporta order.
// Discover dependencies largest-first, then compose each only once in reverse.
fn finish_plan(
    mut plan: ReductionPlan,
    snapshot: Option<&Expansions>,
    mut fallback: Expansions,
) -> Result<(Expansions, Expansions), ReductionError> {
    let mut pending: BTreeSet<_> = plan.keys().cloned().collect();
    let mut reachable = Vec::new();
    while let Some(target) = pending.pop_last() {
        symrs_core::check_cancelled()?;
        let (stage, raw) = match plan.remove(&target) {
            Some(Planned::Complete(cached)) => (!cached.is_empty(), cached),
            Some(Planned::Recurrence(relation)) => (true, Arc::new(relation)),
            Some(Planned::Laporta) => (
                true,
                fallback
                    .remove(&target)
                    .expect("fallback includes every leaf"),
            ),
            None => {
                let Some(cached) = snapshot.and_then(|entries| entries.get(&target)) else {
                    continue;
                };
                (false, cached.clone())
            }
        };
        if let Some(entries) = snapshot {
            for term in raw.keys() {
                symrs_core::check_cancelled()?;
                if term < &target && entries.get(term).is_some_and(|rhs| !is_identity(term, rhs)) {
                    pending.insert(term.clone());
                }
            }
        }
        reachable.push((target, raw, stage));
    }

    let mut resolved = Expansions::new();
    let mut updates = Expansions::new();
    for (target, raw, stage) in reachable.into_iter().rev() {
        symrs_core::check_cancelled()?;
        let normalized = compose(raw, &resolved)?;
        if stage && snapshot.and_then(|entries| entries.get(&target)) != Some(&normalized) {
            updates.insert(target.clone(), normalized.clone());
        }
        resolved.insert(target, normalized);
    }
    Ok((resolved, updates))
}

fn compose(raw: Expansion, resolved: &Expansions) -> Result<Expansion, ReductionError> {
    if !raw.keys().any(|term| resolved.contains_key(term)) {
        return Ok(raw);
    }
    let mut result = IbpRelation::new();
    for (term, coefficient) in raw.iter() {
        symrs_core::check_cancelled()?;
        if let Some(sub) = resolved.get(term) {
            for (master, factor) in sub.iter() {
                symrs_core::check_cancelled()?;
                add_coefficient(&mut result, master.clone(), coefficient.mul(factor)?)?;
            }
        } else {
            add_coefficient(&mut result, term.clone(), coefficient.clone())?;
        }
    }
    Ok(Arc::new(result))
}

fn laporta(
    family: &IntegralFamily,
    leaves: &[IntegralId],
    options: &CacheReductionOptions,
    generate: impl FnOnce(
        &IntegralFamily,
        &[IntegralId],
        SeedBounds,
    ) -> Result<IbpSystem, ReductionError>,
) -> Result<(Expansions, CertificationKind), IbpCacheError> {
    if leaves.is_empty() {
        return Ok((Expansions::new(), CertificationKind::Exact));
    }
    let system = generate(family, leaves, options.bounds)?;
    let result = match options.method {
        ReductionMethod::Direct => {
            system.reduce_direct_specialized(leaves, &options.specialization)?
        }
        ReductionMethod::Modular => {
            system.reduce_modular(leaves, &options.specialization, options.prime_count)?
        }
    };
    let entries = certified_entries(family, &result)?.into_iter().collect();
    Ok((entries, result.stats.certification))
}

fn external_entries(
    family: &IntegralFamily,
    specialization: &BTreeMap<Symbol, RationalFunction>,
    rules: &ExternalIbpTables,
) -> Result<Vec<(IntegralId, Expansion)>, IbpInteropError> {
    let replacements: HashMap<_, _> = specialization
        .iter()
        .map(|(symbol, value)| (symbol.clone(), value.clone()))
        .collect();
    rules
        .iter()
        .map(|(target, expansion)| {
            let expansion = expansion
                .iter()
                .map(|(term, coefficient)| {
                    let coefficient = RationalFunction::from_expr_algebraic(coefficient)
                        .and_then(|coefficient| {
                            if replacements.is_empty() {
                                Ok(coefficient)
                            } else {
                                coefficient.substitute(&replacements)
                            }
                        })
                        .map_err(|source| IbpInteropError::Coefficient {
                            target: target.clone(),
                            term: term.clone(),
                            source,
                        })?;
                    Ok((term.clone(), coefficient))
                })
                .collect::<Result<_, IbpInteropError>>()?;
            let target = canonical_id(family, target)?;
            let expansion = canonical_rhs(family, expansion, true)?;
            if family.is_zero_sector(&target) && !expansion.is_empty() {
                return Err(IbpInteropError::NonzeroZeroSector(target));
            }
            require_descending_or_identity(&target, &expansion)?;
            Ok((target, Arc::new(expansion)))
        })
        .collect()
}

fn certified_entries(
    family: &IntegralFamily,
    result: &ReductionResult,
) -> Result<Vec<(IntegralId, Expansion)>, IbpCacheError> {
    if !result.stats.certified {
        return Err(IbpCacheError::UncertifiedReduction);
    }
    result
        .solutions
        .iter()
        .map(|(target, expansion)| {
            let (target, expansion) = canonical_expansion(family, target, expansion.clone())?;
            Ok((target, Arc::new(expansion)))
        })
        .collect()
}

fn canonical_expansion(
    family: &IntegralFamily,
    target: &IntegralId,
    expansion: IbpRelation,
) -> Result<(IntegralId, IbpRelation), IbpCacheError> {
    let target = canonical_id(family, target)?;
    let expansion = canonical_rhs(family, expansion, !family.is_zero_sector(&target))?;
    require_descending_or_identity(&target, &expansion)?;
    Ok((target, expansion))
}

fn canonical_rhs(
    family: &IntegralFamily,
    expansion: IbpRelation,
    collect_rhs: bool,
) -> Result<IbpRelation, IbpCacheError> {
    let mut canonical = IbpRelation::new();
    for (term, coefficient) in expansion {
        let term = canonical_id(family, &term)?;
        if collect_rhs && !family.is_zero_sector(&term) {
            add_coefficient(&mut canonical, term, coefficient).map_err(ReductionError::from)?;
        }
    }
    Ok(canonical)
}

fn require_descending_or_identity(
    target: &IntegralId,
    expansion: &IbpRelation,
) -> Result<(), IbpCacheError> {
    if !descends(target, expansion) && !is_identity(target, expansion) {
        return Err(IbpCacheError::NonDescendingExpansion(target.clone()));
    }
    Ok(())
}

fn canonical_id(family: &IntegralFamily, target: &IntegralId) -> Result<IntegralId, IbpCacheError> {
    if target.len() != family.line_count() {
        return Err(IbpCacheError::InvalidIntegral(target.clone()));
    }
    Ok(family.canonical(target))
}

fn descends(target: &IntegralId, expansion: &IbpRelation) -> bool {
    expansion
        .last_key_value()
        .is_none_or(|(term, _)| term < target)
}

fn is_identity(target: &IntegralId, expansion: &IbpRelation) -> bool {
    expansion.len() == 1 && expansion.get(target).is_some_and(RationalFunction::is_one)
}

fn merge_entry(reductions: &mut Expansions, target: IntegralId, expansion: Expansion) {
    match reductions.entry(target) {
        Entry::Vacant(entry) => {
            entry.insert(expansion);
        }
        Entry::Occupied(mut entry) => {
            let current = entry.get();
            let greatest = expansion.last_key_value().map(|(term, _)| term);
            let greatest_current = current.last_key_value().map(|(term, _)| term);
            let rank = greatest
                .cmp(&greatest_current)
                .then_with(|| expansion.len().cmp(&current.len()))
                .then_with(|| expansion.keys().rev().cmp(current.keys().rev()));
            if rank.is_lt()
                || (rank.is_eq()
                    && &expansion != current
                    && codec::expansion_key(&expansion) < codec::expansion_key(current))
            {
                *entry.get_mut() = expansion;
            }
        }
    }
}

type CacheState = BTreeMap<Arc<[u8]>, FamilyEntries>;
type Expansions = BTreeMap<IntegralId, Expansion>;
type Expansion = Arc<IbpRelation>;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ibp::family::fraction;

    #[test]
    fn full_staged_solve_does_not_publish_probe_only_results() {
        let family =
            IntegralFamily::massive_tadpole(RationalFunction::variable(Symbol::new("x"))).unwrap();
        let options = CacheReductionOptions {
            method: ReductionMethod::Modular,
            bounds: SeedBounds::new(2, 0),
            ..Default::default()
        };
        let cache = IbpReductionCache::new();
        let targets = [IntegralId::new(vec![2])];
        let (reduction, staged) = cache
            .reduce_full_with_generator_staged(&family, &targets, &options, IbpSystem::generate)
            .unwrap();
        assert!(matches!(
            reduction.certification,
            CertificationKind::ModularProbes { .. }
        ));
        staged.publish();
        assert!(cache.is_empty());
    }

    #[test]
    fn certified_import_and_conflicts_are_independent_of_insertion_order() {
        let family = IntegralFamily::massive_tadpole(RationalFunction::one()).unwrap();
        let specialization = BTreeMap::from([(family.dimension(), fraction(3, 1))]);
        let target = IntegralId::new(vec![3]);
        let shallow = BTreeMap::from([(IntegralId::new(vec![2]), fraction(-1, 4))]);
        let preferred = BTreeMap::from([(IntegralId::new(vec![1]), fraction(-1, 8))]);
        let solve_targets = std::slice::from_ref(&target);
        let mut certified = IbpSystem::generate(&family, solve_targets, SeedBounds::new(3, 0))
            .unwrap()
            .reduce_direct_specialized(solve_targets, &specialization)
            .unwrap();
        assert_eq!(certified.solutions[&target], preferred);

        for import_first in [true, false] {
            let cache = IbpReductionCache::new();
            if import_first {
                cache
                    .insert_reduction_result(&family, &specialization, &certified)
                    .unwrap();
            }
            cache
                .insert(&family, &specialization, &target, shallow.clone())
                .unwrap();
            cache
                .insert(
                    &family,
                    &specialization,
                    &target,
                    BTreeMap::from([(target.clone(), RationalFunction::one())]),
                )
                .unwrap();
            if !import_first {
                cache
                    .insert_reduction_result(&family, &specialization, &certified)
                    .unwrap();
            }
            assert_eq!(
                cache.lookup(&family, &specialization, &target),
                Some(preferred.clone())
            );
            assert_eq!(cache.len(), 1);
            assert!(cache.lookup(&family, &BTreeMap::new(), &target).is_none());
        }

        certified.stats.certified = false;
        let cache = IbpReductionCache::new();
        assert!(matches!(
            cache.insert_reduction_result(&family, &specialization, &certified),
            Err(IbpCacheError::UncertifiedReduction)
        ));
        assert!(cache.is_empty());
    }

    #[test]
    fn wrong_arity_is_rejected_before_solving() {
        let family = IntegralFamily::massless_tadpole().unwrap();
        let cache = IbpReductionCache::new();
        let target = IntegralId::new(vec![]);
        assert!(matches!(
            cache.reduce_with_cache(&family, std::slice::from_ref(&target), &Default::default()),
            Err(IbpCacheError::InvalidIntegral(invalid)) if invalid == target
        ));
        assert!(cache.is_empty());
    }

    #[test]
    fn persistence_rejects_out_of_budget_coefficients_and_specializations() {
        let family = IntegralFamily::massive_tadpole(RationalFunction::one()).unwrap();
        let large = RationalFunction::variable(Symbol::new("x"))
            .pow(1 << 20)
            .unwrap();
        let target = IntegralId::new(vec![2]);
        let master = IntegralId::new(vec![1]);
        let cases = [
            (BTreeMap::new(), BTreeMap::from([(master, large.clone())])),
            (
                BTreeMap::from([(family.dimension(), large)]),
                BTreeMap::from([(target.clone(), RationalFunction::one())]),
            ),
        ];
        for (specialization, expansion) in cases {
            let cache = IbpReductionCache::new();
            cache
                .insert(&family, &specialization, &target, expansion)
                .unwrap();
            let error = codec::encode(&cache.state.read().unwrap()).unwrap_err();
            assert_eq!(error.kind(), std::io::ErrorKind::InvalidData);
        }
    }

    #[test]
    fn transitive_normalization_composes_fallback_and_cached_entries() {
        let family = IntegralFamily::massive_tadpole(RationalFunction::one()).unwrap();
        let spec = BTreeMap::from([(family.dimension(), fraction(3, 1))]);
        let i1 = IntegralId::new(vec![1]);
        let i2 = IntegralId::new(vec![2]);
        let i3 = IntegralId::new(vec![3]);
        let cache = IbpReductionCache::new();
        // Insert a shallower expansion i3 -> (-1/4) * i2 while i2 is not yet reduced.
        cache
            .insert(
                &family,
                &spec,
                &i3,
                BTreeMap::from([(i2.clone(), fraction(-1, 4))]),
            )
            .unwrap();
        // Requesting [i2, i3] solves i2 -> (1/2) * i1 via Laporta and transitively
        // normalizes cached i3 onto i1 -> (-1/8) * i1.
        let options = CacheReductionOptions {
            bounds: SeedBounds::new(2, 0),
            specialization: spec.clone(),
            ..CacheReductionOptions::default()
        };
        let reduced = cache
            .reduce_with_cache(&family, &[i2.clone(), i3.clone()], &options)
            .unwrap();
        assert_eq!(reduced.masters, vec![i1.clone()]);
        assert_eq!(
            reduced.solutions[&i3],
            BTreeMap::from([(i1.clone(), fraction(-1, 8))])
        );
        // The cache itself is upgraded to the normalized i1 expansion.
        assert_eq!(
            cache.lookup(&family, &spec, &i3),
            Some(BTreeMap::from([(i1, fraction(-1, 8))]))
        );
    }
}
