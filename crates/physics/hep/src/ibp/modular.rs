//! Per-prime projections and target-specific row-space probes.

use std::sync::OnceLock;

use num_rational::BigRational;
use symrs_algebra::modular::trace_vm::{EliminationTrace, TraceError};
use symrs_algebra::{Polynomial, RationalFunction, SparseMatrixZp64, Symbol, Zp64};

use super::linear::{
    BlockEchelon, EliminationError, EliminationField, RowSchedule, SectorBlocks, SparseRow,
};

pub(super) type Exponents = Vec<u32>;
pub(super) type Row = SparseRow<RationalFunction>;
pub(super) type Sample = Vec<SparseRow<u64>>;

/// Poles and deficient ranks can be retried; interrupts cannot.
#[derive(Debug, PartialEq, Eq, thiserror::Error)]
pub(super) enum SampleError {
    #[error("unusable modular image")]
    Unusable,
    #[error("could not build the sample pool: {0}")]
    WorkerPool(String),
    #[error(transparent)]
    Cancelled(#[from] symrs_core::Cancelled),
    #[error(transparent)]
    Elimination(#[from] EliminationError),
}

pub(super) type SampleResult<T> = Result<T, SampleError>;

pub(super) fn usable<T>(sample: SampleResult<T>) -> SampleResult<Option<T>> {
    match sample {
        Ok(value) => Ok(Some(value)),
        Err(SampleError::Unusable) => Ok(None),
        Err(error) => Err(error),
    }
}

pub(super) struct Probe {
    selected: RowSchedule,
    selected_pivots: Vec<usize>,
    full_pivots: Vec<usize>,
    trace: Option<EliminationTrace>,
}

impl Probe {
    pub(super) fn witness_rows(&self, rows: &[Row]) -> Vec<Row> {
        self.selected
            .order
            .iter()
            .map(|&row| rows[row].clone())
            .collect()
    }

    pub(super) fn compare_image(
        &self,
        prime: &PrimeRows<'_>,
        point: &[u64],
    ) -> SampleResult<std::cmp::Ordering> {
        let (profile, _) = prime.solve_full(point, &[])?;
        Ok(profile
            .len()
            .cmp(&self.full_pivots.len())
            .then_with(|| self.full_pivots.cmp(&profile)))
    }

    pub(super) fn has_free_columns(&self, columns: usize) -> bool {
        self.full_pivots.len() < columns
    }

    pub(super) fn precompile(&self, prime: &PrimeRows<'_>) -> SampleResult<()> {
        for &source in &self.selected.order {
            symrs_core::check_cancelled()?;
            prime.compiled_row(source).ok_or(SampleError::Unusable)?;
        }
        Ok(())
    }

    pub(super) fn sample(
        &self,
        prime: &PrimeRows<'_>,
        targets: &[usize],
        point: &[u64],
    ) -> SampleResult<Sample> {
        if self
            .trace
            .as_ref()
            .is_some_and(|trace| trace.targets() != targets)
        {
            return self.full_sample(prime, targets, point);
        }
        let rows = prime.evaluate(&self.selected.order, point)?;
        let replay = match &self.trace {
            Some(trace) => try_trace(trace.replay(prime.field, &rows))?,
            None => None,
        };
        let sample = if let Some(sample) = replay {
            sample
        } else {
            // A new structural entry need not change the pivot profile.
            let (profile, sample) = prime.solve(&self.selected, rows, targets)?;
            if profile != self.selected_pivots {
                return self.full_sample(prime, targets, point);
            }
            sample
        };
        // A witness learned at an accidental zero can expose another full
        // pivot as a master even when its own pivot profile is unchanged.
        if sample
            .iter()
            .flatten()
            .any(|&(column, _)| self.full_pivots.binary_search(&column).is_ok())
        {
            return self.full_sample(prime, targets, point);
        }
        Ok(sample)
    }

    pub(super) fn full_sample(
        &self,
        prime: &PrimeRows<'_>,
        targets: &[usize],
        point: &[u64],
    ) -> SampleResult<Sample> {
        let (profile, sample) = prime.solve_full(point, targets)?;
        if profile != self.full_pivots {
            return Err(SampleError::Unusable);
        }
        Ok(sample)
    }
}

fn try_trace<T>(result: Result<T, TraceError>) -> SampleResult<Option<T>> {
    match result {
        Ok(value) => Ok(Some(value)),
        Err(TraceError::Cancelled(reason)) => Err(reason.into()),
        Err(_) => Ok(None),
    }
}

fn pivots(matrix: &SparseMatrixZp64) -> impl Iterator<Item = usize> + '_ {
    (0..matrix.shape().0).map_while(|row| matrix.row(row)?.first().map(|entry| entry.0))
}

fn expansions(
    field: Zp64,
    reduced: &SparseMatrixZp64,
    pivots: &[usize],
    targets: &[usize],
) -> SampleResult<Sample> {
    targets
        .iter()
        .map(|&target| {
            symrs_core::check_cancelled()?;
            let Ok(row) = pivots.binary_search(&target) else {
                return Ok(vec![(target, 1)]);
            };
            let entries = reduced.row(row).expect("pivot in reduced matrix");
            Ok(entries[1..]
                .iter()
                .map(|&(column, value)| (column, field.neg(value)))
                .collect())
        })
        .collect()
}

// Trace reachability can include sources whose contributions cancel. On the
// independent traced basis W, W[:,P]^T w = e_target has a unique solution.
// Its nonzero weights give the inclusion-minimal witness in this basis.
fn trim_trace(
    field: Zp64,
    rows: &[SparseRow<u64>],
    pivots: &[usize],
    targets: &[usize],
    sources: &mut Vec<usize>,
) -> SampleResult<()> {
    let rank = sources.len();
    let mut target_rows = targets
        .iter()
        .filter_map(|t| pivots.binary_search(t).ok())
        .collect::<Vec<_>>();
    target_rows.sort_unstable();
    target_rows.dedup();
    if rank <= 1 || target_rows.len() == rank {
        return Ok(());
    }
    let coefficients = sources.iter().enumerate().flat_map(|(column, &source)| {
        rows[source].iter().filter_map(move |&(j, value)| {
            pivots
                .binary_search(&j)
                .ok()
                .map(|row| (row, column, value))
        })
    });
    let rhs = target_rows
        .iter()
        .enumerate()
        .map(|(rhs, &row)| (row, rank + rhs, 1));
    let entries = coefficients.chain(rhs);
    let matrix =
        SparseMatrixZp64::try_from_triplets(field, rank, rank + target_rows.len(), entries)?
            .ok_or(SampleError::Unusable)?;
    let weights = matrix
        .try_structured_rref(0, false)?
        .ok_or(SampleError::Unusable)?;
    let mut index = 0;
    sources.retain(|_| {
        let used = weights.row(index).expect("independent source").len() > 1;
        index += 1;
        used
    });
    Ok(())
}

pub(super) struct ActiveRows<'a> {
    sources: Vec<usize>,
    schedule: RowSchedule,
    blocks: &'a SectorBlocks,
}

impl<'a> ActiveRows<'a> {
    pub(super) fn full(rows: &[Row], blocks: &'a SectorBlocks) -> Self {
        let sources = (0..rows.len()).collect::<Vec<_>>();
        Self {
            schedule: blocks.schedule(rows, &sources),
            sources,
            blocks,
        }
    }
}

pub(super) struct PrimeRows<'a> {
    field: Zp64,
    parallel: bool,
    rows: &'a [Row],
    full: &'a ActiveRows<'a>,
    compiled: Vec<OnceLock<Option<CompiledRow>>>,
    variables: &'a [Symbol],
}

impl<'a> PrimeRows<'a> {
    pub(super) fn new(
        field: Zp64,
        rows: &'a [Row],
        full: &'a ActiveRows<'a>,
        variables: &'a [Symbol],
        parallel: bool,
    ) -> Self {
        Self {
            field,
            parallel,
            rows,
            full,
            compiled: (0..rows.len()).map(|_| OnceLock::new()).collect(),
            variables,
        }
    }

    pub(super) fn probe(&self, targets: &[usize], point: &[u64]) -> SampleResult<Probe> {
        let mut rows = self.evaluate(&self.full.sources, point)?;
        let blocks = self.full.blocks;
        // Only unbounded learning needs the original images again for the
        // transposed witness minimization and the arithmetic recorder.
        let full = if blocks.bounded() {
            BlockEchelon::factor(blocks, std::mem::take(&mut rows), self.field, true)?
        } else {
            BlockEchelon::factor(blocks, rows.iter().cloned(), self.field, true)?
        };
        let (mut sources, mut selected_pivots) = full.witness(targets);
        let full_pivots = full.pivot_columns().collect();
        drop(full);
        if blocks.bounded() {
            return Ok(Probe {
                selected: blocks.schedule(self.rows, &sources),
                full_pivots,
                selected_pivots,
                trace: None,
            });
        }
        trim_trace(self.field, &rows, &selected_pivots, targets, &mut sources)?;
        let selected = blocks.schedule(self.rows, &sources);
        let witness = selected
            .order
            .iter()
            .map(|&i| std::mem::take(&mut rows[i]))
            .collect::<Vec<_>>();
        drop(rows);
        let trace = try_trace(EliminationTrace::record_guarded(
            self.field,
            blocks.width(),
            &witness,
            targets,
        ))?;
        if sources.len() != selected_pivots.len() {
            let reduced = selected
                .reduce(self.field, witness, self.parallel)?
                .ok_or(SampleError::Unusable)?;
            selected_pivots = pivots(&reduced).collect();
        }
        let trace = trace.filter(|trace| trace.pivots() == selected_pivots);
        Ok(Probe {
            selected,
            selected_pivots,
            full_pivots,
            trace,
        })
    }

    fn solve_full(&self, point: &[u64], targets: &[usize]) -> SampleResult<(Vec<usize>, Sample)> {
        let schedule = &self.full.schedule;
        self.solve(schedule, self.evaluate(&schedule.order, point)?, targets)
    }

    fn solve(
        &self,
        schedule: &RowSchedule,
        rows: Sample,
        targets: &[usize],
    ) -> SampleResult<(Vec<usize>, Sample)> {
        if self.full.blocks.bounded() {
            let reduced = BlockEchelon::factor(self.full.blocks, rows, self.field, false)?;
            return Ok((
                reduced.pivot_columns().collect(),
                reduced.expansions(targets)?,
            ));
        }
        let reduced = schedule
            .reduce(self.field, rows, self.parallel)?
            .ok_or(SampleError::Unusable)?;
        let profile = pivots(&reduced).collect::<Vec<_>>();
        let sample = expansions(self.field, &reduced, &profile, targets)?;
        Ok((profile, sample))
    }

    fn compiled_row(&self, source: usize) -> Option<&CompiledRow> {
        self.compiled[source]
            .get_or_init(|| CompiledRow::new(self.field, &self.rows[source], self.variables))
            .as_ref()
    }

    fn evaluate(&self, sources: &[usize], point: &[u64]) -> SampleResult<Vec<SparseRow<u64>>> {
        let mut point = EvaluationPoint::new(self.field, point);
        let mut rows = Vec::with_capacity(sources.len());
        let mut denominators = Vec::new();
        let mut positions = Vec::new();
        for &source in sources {
            symrs_core::check_cancelled()?;
            let compiled = self.compiled_row(source).ok_or(SampleError::Unusable)?;
            let mut row = Vec::with_capacity(compiled.entries.len());
            for (column, coefficient) in &compiled.entries {
                let (numerator, denominator) =
                    coefficient.parts(&mut point).ok_or(SampleError::Unusable)?;
                if numerator != 0 {
                    if denominator != 1 {
                        positions.push((rows.len(), row.len()));
                        denominators.push(denominator);
                    }
                    row.push((*column, numerator));
                }
            }
            rows.push(row);
        }
        if !denominators.is_empty() {
            self.field
                .batch_inv(&mut denominators)
                .ok_or(SampleError::Unusable)?;
            for ((row, slot), inverse) in positions.into_iter().zip(denominators) {
                let value = &mut rows[row][slot].1;
                *value = self.field.mul(*value, inverse);
            }
        }
        Ok(rows)
    }
}

impl EliminationField for Zp64 {
    type Element = u64;
    type Error = SampleError;

    fn one(&self) -> u64 {
        1
    }
    fn is_zero(&self, value: &u64) -> bool {
        *value == 0
    }
    fn neg(&self, value: &u64) -> u64 {
        Zp64::neg(*self, *value)
    }
    fn mul(&self, a: &u64, b: &u64) -> Result<u64, SampleError> {
        Ok(Zp64::mul(*self, *a, *b))
    }
    fn sub(&self, a: &u64, b: &u64) -> Result<u64, SampleError> {
        Ok(Zp64::sub(*self, *a, *b))
    }
    fn divider(&self, pivot: &u64) -> impl Fn(&u64) -> Result<u64, SampleError> {
        let inverse = self.inv(*pivot).expect("nonzero finite-field pivot");
        move |&value| Ok(Zp64::mul(*self, value, inverse))
    }

    // The learning pass needs source provenance, not a fully reduced matrix.
    // Pack the pivot tail in stack tiles while retaining sparse scatter keys.
    fn scaled_tail(
        &self,
        tail: &[(usize, u64)],
        factor: &u64,
        mut visit: impl FnMut(usize, &u64) -> Result<(), SampleError>,
    ) -> Result<(), SampleError> {
        let mut tile = [0; 64];
        for chunk in tail.chunks(tile.len()) {
            let products = &mut tile[..chunk.len()];
            for (dst, &(_, value)) in products.iter_mut().zip(chunk) {
                *dst = value;
            }
            self.vec_mul_scalar_mod(products, *factor);
            for (&(column, _), value) in chunk.iter().zip(products) {
                visit(column, value)?;
            }
        }
        Ok(())
    }
}

struct CompiledRow {
    entries: Vec<(usize, ProjectedFunction)>,
}

impl CompiledRow {
    fn new(field: Zp64, row: &Row, variables: &[Symbol]) -> Option<Self> {
        let entries = row
            .iter()
            .map(|(column, value)| {
                Some((*column, ProjectedFunction::new(field, value, variables)?))
            })
            .collect::<Option<_>>()?;
        Some(Self { entries })
    }
}

pub(super) struct ProjectedFunction {
    numerator: CompiledPolynomial,
    denominator: Option<Box<CompiledPolynomial>>,
}

impl ProjectedFunction {
    pub(super) fn new(field: Zp64, value: &RationalFunction, variables: &[Symbol]) -> Option<Self> {
        let numerator = compile(field, value.numerator(), variables)?;
        // RationalFunction stores a monic denominator, so a constant is always 1.
        let denominator = if value.denominator().variables().is_empty() {
            None
        } else {
            Some(Box::new(compile(field, value.denominator(), variables)?))
        };
        Some(Self {
            numerator,
            denominator,
        })
    }

    pub(super) fn evaluate(&self, field: Zp64, point: &[u64]) -> Option<u64> {
        let (numerator, denominator) = self.parts(&mut EvaluationPoint::new(field, point))?;
        if denominator == 1 {
            Some(numerator)
        } else {
            field.div(numerator, denominator)
        }
    }

    fn parts(&self, point: &mut EvaluationPoint<'_>) -> Option<(u64, u64)> {
        let denominator = self.denominator.as_ref().map_or(1, |d| d.evaluate(point));
        // A pole invalidates the entire sample even if the numerator also vanishes.
        (denominator != 0).then(|| (self.numerator.evaluate(point), denominator))
    }
}

enum CompiledPolynomial {
    Constant(u64),
    Horner {
        axis: usize,
        coefficients: Box<[u64]>,
    },
    Sparse(Vec<Monomial>),
}

struct Monomial {
    coefficient: u64,
    powers: Box<[(usize, u32)]>,
}

impl CompiledPolynomial {
    fn evaluate(&self, point: &mut EvaluationPoint<'_>) -> u64 {
        match self {
            Self::Constant(value) => *value,
            Self::Horner { axis, coefficients } => {
                let x = u128::from(point.coordinates[*axis]);
                let modulus = u128::from(point.field.characteristic());
                let (&lead, rest) = coefficients.split_last().expect("nonempty polynomial");
                rest.iter().rev().fold(u128::from(lead), |value, &term| {
                    (value * x + u128::from(term)) % modulus
                }) as u64
            }
            Self::Sparse(terms) => {
                let field = point.field;
                terms.iter().fold(0, |sum, term| {
                    let mut value = term.coefficient;
                    for &(axis, exponent) in &term.powers {
                        value = field.mul(value, point.power(axis, exponent));
                    }
                    field.add(sum, value)
                })
            }
        }
    }
}

fn compile(
    field: Zp64,
    polynomial: &Polynomial,
    variables: &[Symbol],
) -> Option<CompiledPolynomial> {
    let Some((highest, leading)) = polynomial.terms().next_back() else {
        return Some(CompiledPolynomial::Constant(0));
    };
    let position = |symbol: &Symbol| {
        variables
            .iter()
            .position(|variable| variable == symbol)
            .expect("all coefficient symbols are sampled")
    };
    match polynomial.variables() {
        [] => Some(CompiledPolynomial::Constant(project(field, leading)?)),
        // Bound dense storage by input support, not by an absolute degree.
        [symbol] if (highest[0] as usize) < polynomial.term_count().saturating_mul(2) => {
            let mut coefficients = vec![0; highest[0] as usize + 1];
            for (exponents, coefficient) in polynomial.terms() {
                coefficients[exponents[0] as usize] = project(field, coefficient)?;
            }
            Some(CompiledPolynomial::Horner {
                axis: position(symbol),
                coefficients: coefficients.into_boxed_slice(),
            })
        }
        symbols => {
            let axes = symbols.iter().map(position).collect::<Vec<_>>();
            let mut terms = Vec::with_capacity(polynomial.term_count());
            for (exponents, coefficient) in polynomial.terms() {
                let coefficient = project(field, coefficient)?;
                if coefficient != 0 {
                    let powers = axes
                        .iter()
                        .copied()
                        .zip(exponents.iter().copied())
                        .filter(|&(_, exponent)| exponent != 0)
                        .collect();
                    terms.push(Monomial {
                        coefficient,
                        powers,
                    });
                }
            }
            Some(CompiledPolynomial::Sparse(terms))
        }
    }
}

pub(super) fn project(field: Zp64, coefficient: &BigRational) -> Option<u64> {
    field.reduce_rational(coefficient)
}

struct EvaluationPoint<'a> {
    field: Zp64,
    coordinates: &'a [u64],
    powers: Vec<Vec<u64>>,
}

impl<'a> EvaluationPoint<'a> {
    fn new(field: Zp64, coordinates: &'a [u64]) -> Self {
        Self {
            field,
            coordinates,
            powers: Vec::new(),
        }
    }

    // Grow only to the degrees encountered in the selected witness. Each
    // successive power is computed once across all rows at this point.
    fn power(&mut self, axis: usize, exponent: u32) -> u64 {
        let x = self.coordinates[axis];
        if exponent == 1 {
            return x;
        }
        if self.powers.is_empty() {
            self.powers.resize_with(self.coordinates.len(), Vec::new);
        }
        let table = &mut self.powers[axis];
        if table.is_empty() {
            table.extend([1, x]);
        }
        let degree = exponent as usize;
        // Skip a sparse gap if binary powering costs fewer multiplications.
        let bits = u32::BITS - exponent.leading_zeros();
        if degree.saturating_sub(table.len()) >= bits as usize {
            return self.field.pow(x, u64::from(exponent));
        }
        while table.len() <= degree {
            table.push(self.field.mul(table[table.len() - 1], x));
        }
        table[degree]
    }
}

#[cfg(test)]
mod tests {
    use symrs_algebra::Symbol;

    use super::*;
    use crate::ibp::family::{fraction, integer};

    #[test]
    fn trace_guards_ordered_targets_free_columns_and_changed_support() {
        let d = Symbol::new("d");
        let x = RationalFunction::variable(d.clone());
        let rows = vec![
            vec![(0, integer(1)), (2, x.sub(&integer(5)).unwrap()), (3, x)],
            vec![(1, integer(1)), (2, integer(1))],
        ];
        let blocks = test_blocks(4);
        let active = ActiveRows::full(&rows, &blocks);
        let variables = [d];
        let prime = PrimeRows::new(Zp64::new(101).unwrap(), &rows, &active, &variables, false);
        let targets = [0, 3, 0];
        let probe = prime.probe(&targets, &[5]).unwrap();
        let trace = probe.trace.as_ref().unwrap();
        assert_eq!(trace.targets(), targets);
        assert_eq!(trace.pivots(), [0]);
        let changed = prime.evaluate(&probe.selected.order, &[6]).unwrap();
        assert!(matches!(
            trace.replay(prime.field, &changed),
            Err(TraceError::LayoutChanged)
        ));
        for wanted in [&targets[..], &[3, 0, 1], &[1][..]] {
            for point in [[5], [6], [0]] {
                let expected = probe.full_sample(&prime, wanted, &point).unwrap();
                assert_eq!(probe.sample(&prime, wanted, &point).unwrap(), expected);
            }
        }
        let result = symrs_core::with_timeout(std::time::Duration::ZERO, || {
            probe.sample(&prime, &targets, &[6])
        });
        assert!(matches!(result, Err(SampleError::Cancelled(_))));
    }

    #[test]
    #[ignore = "print per-image timings for a multiscale sunrise and a planar double box"]
    fn kira_two_loop_scaling() {
        use crate::{Expr, FeynmanGraph};
        let sunrise =
            FeynmanGraph::sunrise(["m1", "m2", "m3"].map(Expr::symbol), Expr::symbol("s"));
        let box_graph = FeynmanGraph::planar_double_box();
        let scales = [Expr::symbol("s"), Expr::symbol("t")];
        for (graph, external, names, sector, dots) in [
            (sunrise, None, &["d", "s", "m1", "m2", "m3"][..], 7_u64, 1),
            (box_graph, Some(scales), &["d", "s", "t"][..], 127, 0),
        ] {
            let gram = graph.external_gram(external).unwrap();
            let family = graph
                .to_ibp_family(gram, vec![], Symbol::new("d"))
                .unwrap()
                .unwrap();
            let symbols = names
                .iter()
                .map(|&name| Symbol::new(name))
                .collect::<Vec<_>>();
            for s in 1..=3 {
                measure_sector(&family, &symbols, sector, dots, s);
            }
        }
    }

    fn measure_sector(
        family: &crate::ibp::IntegralFamily,
        symbols: &[Symbol],
        sector: u64,
        dots: u32,
        s: u32,
    ) {
        use crate::ibp::{IbpSystem, IntegralId, SectorSeed, SectorSeedPlan};
        use std::time::{Duration, Instant};
        let t = sector.count_ones();
        let rules = [SectorSeed {
            sector,
            r: t + dots,
            s,
            dots: Some(dots),
        }];
        let plan = SectorSeedPlan::new(&rules);
        let all_seeds = plan.enumerate(family).unwrap().len();
        let truncated = plan.with_truncate_sp((t - s + 1) as i32);
        let seeds = truncated.enumerate(family).unwrap().len();
        assert!(seeds <= all_seeds && (s == 1 || seeds < all_seeds));
        let mut targets = (0..=s)
            .map(|i| {
                let mut powers = vec![1; t as usize];
                powers.extend([-(i as i32), -((s - i) as i32)]);
                IntegralId::new(powers)
            })
            .collect::<Vec<_>>();
        // At the first window all degree-one moments may still be free.
        // Include a raised line generated from the boundary dot simplex.
        let mut dotted = vec![1; t as usize];
        dotted[0] += 1 + dots as i32;
        dotted.extend([0, 0]);
        targets.push(IntegralId::new(dotted));
        let start = Instant::now();
        let before = IbpSystem::generate_sectors(family, &targets, plan)
            .unwrap()
            .relations()
            .len();
        let untruncated = start.elapsed();
        let start = Instant::now();
        let system = IbpSystem::generate_sectors(family, &targets, truncated).unwrap();
        let generated = start.elapsed();
        let rows = system.exact_rows().unwrap();
        let per_seed = family.loop_count() * (family.loop_count() + family.external_count());
        assert_eq!(
            (before, rows.len()),
            (per_seed * all_seeds, per_seed * seeds)
        );
        let blocks = SectorBlocks::new(system.columns().iter().map(IntegralId::sector));
        let active = ActiveRows::full(&rows, &blocks);
        let field = Zp64::new((1 << 61) - 1).unwrap();
        let prime = PrimeRows::new(field, &rows, &active, symbols, false);
        let targets = targets
            .iter()
            .map(|id| {
                let canonical = system.family().canonical(id);
                system
                    .columns()
                    .binary_search_by(|other| canonical.cmp(other))
                    .unwrap()
            })
            .collect::<Vec<_>>();
        let point = |n: u64| {
            (0..symbols.len() as u64)
                .map(|j| 397 + n * 193 + j * 143 + j * j * (n + 9))
                .collect::<Vec<_>>()
        };
        let start = Instant::now();
        let probe = prime.probe(&targets, &point(0)).unwrap();
        let learning = start.elapsed();
        let trace = probe.trace.as_ref().unwrap();
        assert!(trace.operation_count() > 0);
        let mut replay = Duration::ZERO;
        let mut selected = Duration::ZERO;
        let mut full = Duration::ZERO;
        let probes = 4;
        for i in 1..=probes {
            let point = point(i);
            let start = Instant::now();
            let observed = probe.sample(&prime, &targets, &point).unwrap();
            replay += start.elapsed();
            let start = Instant::now();
            let witness = prime.evaluate(&probe.selected.order, &point).unwrap();
            let (_, slow) = prime.solve(&probe.selected, witness, &targets).unwrap();
            selected += start.elapsed();
            let start = Instant::now();
            let expected = probe.full_sample(&prime, &targets, &point).unwrap();
            full += start.elapsed();
            assert_eq!(observed, expected);
            assert_eq!(observed, slow);
            let witness = prime.evaluate(&probe.selected.order, &point).unwrap();
            assert_eq!(trace.replay(field, &witness).unwrap(), expected);
        }
        eprintln!(
            "sector={sector} s={s} seeds={all_seeds}->{seeds} equations={before}->{} independent={} selected={} ops={} generation={untruncated:?}->{generated:?} learn={learning:?} probes={probes} replay={replay:?} selected_solve={selected:?} full_solve={full:?}",
            rows.len(),
            probe.full_pivots.len(),
            probe.selected.order.len(),
            trace.operation_count()
        );
    }

    #[test]
    fn kira_hidden_zero_does_not_drag_in_a_lower_sector() {
        // arXiv:2505.20197, selection example (i)–(iv), x[6]..x[1].
        let rows = vec![
            vec![(0, integer(1)), (4, integer(3))],
            vec![(0, integer(1)), (5, integer(5))],
            vec![
                (1, integer(1)),
                (2, integer(7)),
                (3, integer(11)),
                (4, integer(2)),
            ],
            vec![(1, integer(1)), (4, integer(2))],
        ];
        let blocks = SectorBlocks::new([7, 7, 3, 3, 1, 1]);
        let active = ActiveRows::full(&rows, &blocks);
        let field = Zp64::new(101).unwrap();
        let prime = PrimeRows::new(field, &rows, &active, &[], false);
        let probe = prime.probe(&[2], &[]).unwrap();
        assert_eq!(probe.full_pivots.len(), 4);
        let mut selected = probe.selected.order.clone();
        selected.sort_unstable();
        assert_eq!(selected, [2, 3]);
        assert_eq!(
            probe.sample(&prime, &[2], &[]).unwrap(),
            [vec![(3, field.div(90, 7).unwrap())]]
        );
        assert_eq!(
            probe.sample(&prime, &[2], &[]),
            probe.full_sample(&prime, &[2], &[])
        );
    }

    #[test]
    fn guarded_fill_that_reappears_uses_the_selected_solve() {
        let variables = [Symbol::new("d")];
        let d = RationalFunction::variable(variables[0].clone());
        let rows = vec![
            vec![(0, integer(1)), (1, integer(1)), (2, d)],
            vec![(1, integer(1)), (2, integer(5))],
            vec![(3, integer(1))],
        ];
        let blocks = test_blocks(4);
        let active = ActiveRows::full(&rows, &blocks);
        let field = Zp64::new(101).unwrap();
        let learning = PrimeRows::new(field, &rows, &active, &variables, false);
        let probe = learning.probe(&[0], &[5]).unwrap();
        let prime = PrimeRows::new(field, &rows, &active, &variables, false);
        let witness = prime.evaluate(&probe.selected.order, &[7]).unwrap();
        let trace = probe.trace.as_ref().unwrap();
        assert_eq!(trace.replay(field, &witness), Err(TraceError::RankChanged));
        assert_eq!(probe.sample(&prime, &[0], &[7]).unwrap(), [vec![(2, 99)]]);
        assert!(prime.compiled[2].get().is_none());
        assert_eq!(probe.sample(&prime, &[0], &[5]).unwrap(), [vec![]]);
    }

    fn test_blocks(width: usize) -> SectorBlocks {
        SectorBlocks::new(std::iter::repeat_n(1, width))
    }

    #[test]
    fn replay_drops_cancelled_dependencies_and_disconnected_sector_rows() {
        for width in [64, 512, 4096] {
            let blocks = SectorBlocks::new((0..width).rev().map(|j| (j / 8) as u64));
            let mut rows = vec![
                vec![
                    (0, integer(1)),
                    (1, integer(1)),
                    (2, integer(1)),
                    (3, integer(1)),
                ],
                vec![(1, integer(1)), (2, integer(1))],
                vec![(2, integer(1)), (4, integer(1))],
            ];
            rows.extend((5..width).map(|i| vec![(i, integer(1))]));
            let active = ActiveRows::full(&rows, &blocks);
            let prime = PrimeRows::new(Zp64::new(103).unwrap(), &rows, &active, &[], false);
            let probe = prime.probe(&[0], &[]).unwrap();
            assert_eq!(probe.witness_rows(&rows), rows[..2]);
            assert!(probe.trace.as_ref().unwrap().operation_count() > 0);
            let replay = PrimeRows::new(Zp64::new(101).unwrap(), &rows, &active, &[], true);
            let sample = probe.sample(&replay, &[0], &[]).unwrap();
            assert_eq!(sample, [vec![(3, 100)]]);
            assert!(replay.compiled[2..].iter().all(|row| row.get().is_none()));
            assert_eq!(probe.full_sample(&replay, &[0], &[]).unwrap(), sample);
        }
    }

    #[test]
    fn probe_keeps_only_target_witness_and_recovers_rank_at_bad_samples() {
        let field = Zp64::new(101).unwrap();
        let variables = [Symbol::new("d")];
        let d = RationalFunction::variable(Symbol::new("d"));
        let rows = vec![
            vec![(0, d.clone()), (4, d)],
            vec![(1, integer(1)), (3, integer(1))],
            vec![(0, integer(1)), (4, integer(1))],
        ];
        let targets = &[0];
        let blocks = test_blocks(5);
        let full = ActiveRows::full(&rows, &blocks);
        let probe_prime = PrimeRows::new(Zp64::new(103).unwrap(), &rows, &full, &variables, false);
        let probe = probe_prime.probe(targets, &[5]).unwrap();
        assert_eq!(probe.witness_rows(&rows), vec![rows[0].clone()]);
        assert_eq!(probe.selected.order, vec![0]);
        let prime = PrimeRows::new(field, &rows, &full, &variables, false);
        let expected = vec![vec![(4, field.neg(1))]];
        assert_eq!(probe.sample(&prime, targets, &[5]), Ok(expected.clone()));
        assert!(prime.compiled[1..].iter().all(|row| row.get().is_none()));
        assert_eq!(probe.sample(&prime, targets, &[0]), Ok(expected));
        assert!(prime.compiled.iter().all(|row| row.get().is_some()));
    }

    #[test]
    fn probe_checks_for_dependencies_that_vanished_only_at_the_probe() {
        let field = Zp64::new(101).unwrap();
        let variables = [Symbol::new("d")];
        let d = RationalFunction::variable(Symbol::new("d"));
        let rows = vec![
            vec![
                (0, integer(1)),
                (1, d.sub(&integer(5)).unwrap()),
                (2, integer(1)),
            ],
            vec![(1, integer(1)), (2, integer(1))],
        ];
        let targets = &[0];
        let blocks = test_blocks(3);
        let full = ActiveRows::full(&rows, &blocks);
        let prime = PrimeRows::new(field, &rows, &full, &variables, false);
        let probe = prime.probe(targets, &[5]).unwrap();
        assert_eq!(probe.witness_rows(&rows), vec![rows[0].clone()]);
        assert_eq!(probe.sample(&prime, targets, &[6]), Ok(vec![vec![]]));
        assert_eq!(probe.sample(&prime, targets, &[7]), Ok(vec![vec![(2, 1)]]));
    }

    #[test]
    fn denominator_batch_rejects_any_pole_even_with_a_zero_numerator() {
        let field = Zp64::new(101).unwrap();
        let variables = [Symbol::new("d"), Symbol::new("t")];
        let [d, t] = variables.clone().map(RationalFunction::variable);
        let ratio =
            |value: &RationalFunction, root| value.div(&d.sub(&integer(root)).unwrap()).unwrap();
        let rows = vec![
            vec![
                (0, ratio(&integer(1), 2)),
                (1, integer(3)),
                (2, ratio(&t, 3)),
            ],
            vec![],
            vec![(0, ratio(&integer(1), 4)), (1, ratio(&d, 5))],
        ];
        let blocks = test_blocks(3);
        let full = ActiveRows::full(&rows, &blocks);
        let prime = PrimeRows::new(field, &rows, &full, &variables, false);
        for root in 2..=5 {
            assert_eq!(
                prime.evaluate(&full.sources, &[root, 0]),
                Err(SampleError::Unusable)
            );
        }
        assert_eq!(
            prime.evaluate(&[0], &[4, 0]),
            Ok(vec![vec![(0, field.inv(2).unwrap()), (1, 3)]])
        );
        assert_eq!(
            prime.evaluate(&full.sources, &[7, 11]),
            Ok(vec![
                vec![
                    (0, field.inv(5).unwrap()),
                    (1, 3),
                    (2, field.div(11, 4).unwrap()),
                ],
                vec![],
                vec![(0, field.inv(3).unwrap()), (1, field.div(7, 2).unwrap())],
            ])
        );
    }

    #[test]
    fn dense_and_sparse_images_above_degree_sixty_four_agree() {
        let field = Zp64::new(101).unwrap();
        let variables = [Symbol::new("x")];
        let x = RationalFunction::variable(variables[0].clone());
        let dense = (0..=96).fold(integer(0), |sum, i| sum.add(&x.pow(i).unwrap()).unwrap());
        let sparse = x.pow(96).unwrap();
        let dense = compile(field, dense.numerator(), &variables).unwrap();
        let sparse = compile(field, sparse.numerator(), &variables).unwrap();
        assert!(matches!(dense, CompiledPolynomial::Horner { .. }));
        assert!(matches!(sparse, CompiledPolynomial::Sparse(_)));
        let mut point = EvaluationPoint::new(field, &[2]);
        assert_eq!(dense.evaluate(&mut point), field.sub(field.pow(2, 97), 1));
        assert_eq!(sparse.evaluate(&mut point), field.pow(2, 96));
        assert_eq!(point.power(0, u32::MAX), field.pow(2, u64::from(u32::MAX)));
    }

    #[test]
    fn mixed_powers_and_dense_horner_match_exact_values_across_samples() {
        let variables = [Symbol::new("t"), Symbol::new("d"), Symbol::new("s")];
        let [t, d, s] = variables.clone().map(RationalFunction::variable);
        let mixed = d.pow(4).unwrap().mul(&t.pow(2).unwrap()).unwrap();
        let poly = mixed.add(&s.pow(3).unwrap()).unwrap();
        let denominator = mixed.add(&integer(1)).unwrap();
        let rows = vec![
            vec![
                (0, poly.div(&denominator).unwrap()),
                (1, d.pow(7).unwrap().sub(&fraction(2, 3)).unwrap()),
            ],
            vec![
                (0, mixed.mul(&s.pow(5).unwrap()).unwrap()),
                (2, t.pow(257).unwrap()),
            ],
        ];
        let blocks = test_blocks(3);
        let full = ActiveRows::full(&rows, &blocks);
        for modulus in [101, 18_446_744_073_709_551_557] {
            let field = Zp64::new(modulus).unwrap();
            let prime = PrimeRows::new(field, &rows, &full, &variables, false);
            for point in [
                [0, 0, 1],
                [2, 3, 5],
                [modulus - 1, modulus - 2, modulus - 3],
            ] {
                let values = variables
                    .iter()
                    .cloned()
                    .zip(point.map(|x| BigRational::from_integer(x.into())))
                    .collect();
                let mut expected = Vec::new();
                for row in &rows {
                    let mut sample = Vec::new();
                    for (column, value) in row {
                        let exact = value.evaluate(&values).unwrap();
                        let residue = project(field, &exact).unwrap();
                        let single = ProjectedFunction::new(field, value, &variables).unwrap();
                        assert_eq!(single.evaluate(field, &point), Some(residue));
                        if residue != 0 {
                            sample.push((*column, residue));
                        }
                    }
                    expected.push(sample);
                }
                assert_eq!(prime.evaluate(&full.sources, &point), Ok(expected));
            }
        }
    }

    #[test]
    fn constant_projection_rejects_a_bad_prime_and_drops_zero_residues() {
        let field = Zp64::new(101).unwrap();
        let rows = vec![
            vec![(0, integer(101)), (1, fraction(-2, 3))],
            vec![(0, fraction(1, 101))],
        ];
        let blocks = test_blocks(2);
        let full = ActiveRows::full(&rows, &blocks);
        let prime = PrimeRows::new(field, &rows, &full, &[], false);
        assert_eq!(
            prime.evaluate(&[0], &[]),
            Ok(vec![vec![(1, field.div(99, 3).unwrap())]])
        );
        assert_eq!(
            prime.evaluate(&full.sources, &[]),
            Err(SampleError::Unusable)
        );
    }

    #[test]
    fn univariate_horner_projects_fractional_coefficients_and_detects_poles() {
        let field = Zp64::new(101).unwrap();
        let variables = [Symbol::new("d")];
        let d = RationalFunction::variable(Symbol::new("d"));
        let numerator = d.pow(5).unwrap().sub(&fraction(2, 3)).unwrap();
        let denominator = d.sub(&integer(2)).unwrap();
        let rows = vec![vec![(0, numerator.div(&denominator).unwrap())]];
        let blocks = test_blocks(1);
        let full = ActiveRows::full(&rows, &blocks);
        let prime = PrimeRows::new(field, &rows, &full, &variables, false);
        assert_eq!(
            prime.evaluate(&full.sources, &[0]),
            Ok(vec![vec![(0, field.inv(3).unwrap())]])
        );
        assert_eq!(
            prime.evaluate(&full.sources, &[2]),
            Err(SampleError::Unusable)
        );
        let expected = field
            .div(field.sub(field.pow(4, 5), field.div(2, 3).unwrap()), 2)
            .unwrap();
        assert_eq!(
            prime.evaluate(&full.sources, &[4]),
            Ok(vec![vec![(0, expected)]])
        );
    }
}
