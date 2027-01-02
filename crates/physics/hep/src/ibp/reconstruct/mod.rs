//! Shared Laporta sampling, finite-field reconstruction, and rational lifting.

use std::collections::{BTreeMap, BTreeSet};

use num_bigint::BigInt;
use num_traits::Zero;
use symrs_algebra::modular::multivariate_reconstruct::{
    PrimeFunction, SparseError, SparsePrimeReconstructor, SupportPlan,
};
use symrs_algebra::{
    Monomial, Polynomial, RationalFunction, Symbol, Zp64, crt_bigint, large_primes,
    reconstruct_rational,
};

use crate::ibp::batch::BatchPool;

use super::ReductionError;
use super::family::IntegralId;
use super::linear::{EliminationLimits, SectorBlocks};
use super::modular::{
    ActiveRows, Exponents, PrimeRows, Probe, ProjectedFunction, Row, Sample, SampleError,
    SampleResult, usable,
};

type Terms = BTreeMap<Exponents, u64>;
type Image = Vec<BTreeMap<usize, PrimeFunction>>;

struct Support {
    attempt: usize,
    plan: SupportPlan<(usize, usize)>,
}

/// Bounds and verification work for modular IBP rational reconstruction.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ReconstructionOptions {
    /// Maximum total degree of each numerator and denominator on a radial line.
    pub max_line_degree: u32,
    /// Maximum number of fitting oracle calls attempted in one prime image.
    pub max_samples_per_prime: usize,
    /// Number of candidate primes; separate from the requested minimum usable images.
    pub max_primes: usize,
    /// Number of independent full solves at distinct non-fitting primes (must be positive).
    pub verification_probes: usize,
}

impl Default for ReconstructionOptions {
    fn default() -> Self {
        Self {
            max_line_degree: 128,
            max_samples_per_prime: 100_000,
            max_primes: 12,
            verification_probes: 4,
        }
    }
}

const POINT_RETRIES: usize = 16;
const EXTRA_VERIFICATION_PRIMES: usize = 4;

type PrimeProfile = Vec<BTreeMap<usize, (Exponents, Exponents)>>;
type SolutionMap = BTreeMap<IntegralId, BTreeMap<IntegralId, RationalFunction>>;

impl From<SampleError> for ReductionError {
    fn from(error: SampleError) -> Self {
        match error {
            SampleError::Unusable => Self::Reconstruction,
            SampleError::Cancelled(reason) => Self::Cancelled(reason),
            SampleError::WorkerPool(message) => Self::WorkerPool(message),
            SampleError::Elimination(error) => Self::Elimination(error),
        }
    }
}

struct Problem<'a> {
    pool: &'a BatchPool,
    rows: &'a [Row],
    active: ActiveRows<'a>,
    target_columns: Vec<usize>,
    variables: &'a [Symbol],
}

impl Problem<'_> {
    fn project(&self, field: Zp64) -> PrimeRows<'_> {
        PrimeRows::new(
            field,
            self.rows,
            &self.active,
            self.variables,
            self.pool.workers() >= rayon::current_num_threads() && self.pool.workers() > 1,
        )
    }
}

pub(super) fn reduce(
    columns: &[IntegralId],
    variables: &[Symbol],
    rows: &[Row],
    targets: &[IntegralId],
    prime_count: usize,
    (options, limits): (&ReconstructionOptions, EliminationLimits),
    pool: &BatchPool,
) -> Result<(SolutionMap, usize, usize, Probe), ReductionError> {
    symrs_core::check_cancelled()?;
    let field_count = options
        .max_primes
        .checked_add(options.verification_probes)
        .and_then(|count| count.checked_add(EXTRA_VERIFICATION_PRIMES))
        .ok_or(ReductionError::Reconstruction)?;
    if prime_count > options.max_primes
        || options.max_samples_per_prime == 0
        || options.verification_probes == 0
    {
        return Err(ReductionError::Reconstruction);
    }
    let target_columns = targets
        .iter()
        .map(|target| {
            columns
                .binary_search_by(|column| target.cmp(column))
                .map_err(|_| ReductionError::MissingTarget(target.clone()))
        })
        .collect::<Result<Vec<_>, _>>()?;
    let blocks = SectorBlocks::new(columns.iter().map(IntegralId::sector)).with_limits(limits);
    let problem = Problem {
        rows,
        pool,
        active: ActiveRows::full(rows, &blocks),
        target_columns,
        variables,
    };
    let mut fields = Vec::new();
    for prime in large_primes(field_count) {
        symrs_core::check_cancelled()?;
        fields.push(Zp64::new(prime).expect("known prime"));
    }
    if fields.len() != field_count {
        return Err(ReductionError::Reconstruction);
    }
    let (fit_fields, verify_fields) = fields.split_at(options.max_primes);
    let (first, first_rows, probe) = choose_probe(&problem, fit_fields)?;

    let mut images = Vec::new();
    let mut support = None;
    let mut profile = vec![BTreeMap::new(); targets.len()];
    let mut next = first;
    let mut wanted = prime_count;
    let mut failure = ReductionError::Reconstruction;
    let workers = pool.workers();
    let lifted = loop {
        symrs_core::check_cancelled()?;
        if images.len() < wanted {
            // Learn a single multivariate support before scheduling the remaining
            // images. The replay plan must not depend on the worker count.
            let width = if variables.len() > 1 && support.is_none() {
                1
            } else {
                workers
            };
            let batch_size = (wanted - images.len())
                .min(width)
                .min(fit_fields.len() - next);
            if batch_size == 0 {
                return Err(failure);
            }
            let fit = |&field: &Zp64| -> SampleResult<_> {
                symrs_core::check_cancelled()?;
                let other_rows;
                let projected = if field == fit_fields[first] {
                    &first_rows
                } else {
                    other_rows = problem.project(field);
                    &other_rows
                };
                probe.precompile(projected)?;
                let sampler = Sampler {
                    pool,
                    projected,
                    probe: &probe,
                    targets: &problem.target_columns,
                    field,
                    variables: variables.len(),
                };
                let (functions, samples, learned) = sampler.fit(options, support.as_ref())?;
                let profile = leading_monomials(&functions);
                Ok((
                    PrimeImage {
                        prime: field.characteristic(),
                        samples,
                        functions,
                        profile,
                    },
                    learned,
                ))
            };
            let batch = &fit_fields[next..next + batch_size];
            let results = pool.map(batch, fit).map_err(ReductionError::WorkerPool)?;
            for result in results {
                let Some((image, learned)) = usable(result)? else {
                    continue;
                };
                if support.is_none() {
                    support = learned;
                }
                for (best, observed) in profile.iter_mut().zip(&image.profile) {
                    for (&master, leading) in observed {
                        let best = best.entry(master).or_insert_with(|| leading.clone());
                        if leading > best {
                            best.clone_from(leading);
                        }
                    }
                }
                images.push(image);
            }
            images.retain(|image| image.profile == profile);
            next += batch_size;
        } else {
            match lift(&images, variables, &profile).and_then(|candidate| {
                verify_lift(
                    &candidate,
                    &probe,
                    verify_fields,
                    targets,
                    &problem,
                    options.verification_probes,
                )?;
                Ok(candidate)
            }) {
                Ok(candidate) => break candidate,
                Err(
                    error @ (ReductionError::Cancelled(_)
                    | ReductionError::WorkerPool(_)
                    | ReductionError::Elimination(_)),
                ) => {
                    return Err(error);
                }
                Err(error) => failure = error,
            }
            wanted = images.len() + 1;
        }
    };
    let solutions = targets
        .iter()
        .cloned()
        .zip(lifted.into_iter().map(|row| {
            row.into_iter()
                .map(|(master, value)| (columns[master].clone(), value))
                .collect()
        }))
        .collect();
    let samples = if targets.is_empty() || !probe.has_free_columns(columns.len()) {
        0
    } else {
        images
            .iter()
            .map(|image| image.samples)
            .max()
            .expect("lift used prime images")
    };
    Ok((solutions, samples, images.len(), probe))
}

fn choose_probe<'a>(
    problem: &'a Problem<'_>,
    fields: &[Zp64],
) -> Result<(usize, PrimeRows<'a>, Probe), ReductionError> {
    use std::cmp::Ordering;

    let mut best: Option<(usize, PrimeRows<'_>, Probe)> = None;
    'primes: for (index, &field) in fields.iter().enumerate() {
        symrs_core::check_cancelled()?;
        let projected = problem.project(field);
        for attempt in 0..POINT_RETRIES {
            let point = challenge(field, 11, attempt, problem.variables.len());
            if let Some((_, _, current)) = &best {
                // A regular image can only lose rank or move pivots right.
                // Trace sources again only if a stronger profile is found.
                let Some(order) = usable(current.compare_image(&projected, &point))? else {
                    continue;
                };
                match order {
                    Ordering::Less => continue 'primes,
                    Ordering::Equal => return best.ok_or(ReductionError::Reconstruction),
                    Ordering::Greater => {}
                }
            }
            if let Some(probe) = usable(projected.probe(&problem.target_columns, &point))? {
                best = Some((index, projected, probe));
                continue 'primes;
            }
        }
    }
    Err(ReductionError::Reconstruction)
}

struct Sampler<'a> {
    pool: &'a BatchPool,
    projected: &'a PrimeRows<'a>,
    probe: &'a Probe,
    targets: &'a [usize],
    field: Zp64,
    variables: usize,
}

impl Sampler<'_> {
    fn fit(
        &self,
        options: &ReconstructionOptions,
        support: Option<&Support>,
    ) -> SampleResult<(Image, usize, Option<Support>)> {
        let mut engine = SparsePrimeReconstructor::new(
            self.field,
            options.max_line_degree,
            options.max_samples_per_prime,
            POINT_RETRIES,
        );
        // Try the learned center first. If a term vanished at the learning
        // prime, rediscover within the same fitting budget.
        let attempts = if self.variables > 1 {
            self.variables + 4
        } else {
            1
        };
        let replay = support.map(|hint| (hint.attempt, Some(&hint.plan)));
        for (attempt, hint) in replay.into_iter().chain((0..attempts).map(|i| (i, None))) {
            if engine.samples() == options.max_samples_per_prime {
                break;
            }
            let shift = self.shift(attempt);
            let result = engine.reconstruct(&shift, hint, |_, points| {
                let solve = |point: &Vec<u64>| {
                    symrs_core::check_cancelled()?;
                    let sample = usable(self.probe.sample(self.projected, self.targets, point))?;
                    Ok(sample.map(|rows| {
                        rows.into_iter()
                            .enumerate()
                            .flat_map(|(target, row)| {
                                row.into_iter()
                                    .map(move |(master, value)| ((target, master), value))
                            })
                            .collect()
                    }))
                };
                self.pool
                    .map(points, solve)
                    .map_err(SampleError::WorkerPool)?
                    .into_iter()
                    .collect::<SampleResult<Vec<_>>>()
            });
            let functions = match result {
                Ok(image) => image,
                Err(SparseError::Unusable) => continue,
                Err(SparseError::Cancelled(reason)) => return Err(reason.into()),
                Err(SparseError::Oracle(error)) => return Err(error),
            };
            let learned = (self.variables > 1 && support.is_none()).then(|| Support {
                attempt,
                plan: SupportPlan::learn(&functions),
            });
            let mut rows = vec![BTreeMap::new(); self.targets.len()];
            for ((target, master), function) in functions {
                rows[target].insert(master, function);
            }
            return Ok((rows, engine.samples(), learned));
        }
        Err(SampleError::Unusable)
    }

    fn shift(&self, attempt: usize) -> Vec<u64> {
        let mut shift = vec![0; self.variables];
        if attempt != 0 {
            let drawn = challenge(self.field, 59, attempt, self.variables);
            if attempt <= self.variables {
                shift[attempt - 1] = drawn[attempt - 1].max(1);
            } else {
                shift = drawn;
            }
        }
        shift
    }
}

fn leading_monomials(functions: &Image) -> PrimeProfile {
    functions
        .iter()
        .map(|row| {
            row.iter()
                .map(|(&master, function)| {
                    let denominator = function
                        .denominator
                        .last_key_value()
                        .expect("nonzero denominator")
                        .0
                        .clone();
                    let numerator = function
                        .numerator
                        .last_key_value()
                        .expect("nonzero image")
                        .0
                        .clone();
                    (master, (denominator, numerator))
                })
                .collect()
        })
        .collect()
}

struct PrimeImage {
    prime: u64,
    samples: usize,
    functions: Image,
    profile: PrimeProfile,
}

fn lift(
    images: &[PrimeImage],
    variables: &[Symbol],
    profile: &PrimeProfile,
) -> Result<Vec<BTreeMap<usize, RationalFunction>>, ReductionError> {
    let primes: Vec<_> = images
        .iter()
        .map(|image| BigInt::from(image.prime))
        .collect();
    let mut order: Vec<_> = (0..variables.len()).collect();
    order.sort_unstable_by_key(|&index| &variables[index]);
    let variables: Vec<_> = order
        .iter()
        .map(|&index| variables[index].clone())
        .collect();
    profile
        .iter()
        .enumerate()
        .map(|(target, row)| {
            row.keys()
                .map(|&master| {
                    symrs_core::check_cancelled()?;
                    let functions = images.iter().map(|image| &image.functions[target][&master]);
                    let numerator = lift_polynomial(
                        functions.clone().map(|f| &f.numerator),
                        &primes,
                        &variables,
                        &order,
                    )?;
                    let denominator = lift_polynomial(
                        functions.map(|f| &f.denominator),
                        &primes,
                        &variables,
                        &order,
                    )?;
                    Ok((master, RationalFunction::new(numerator, denominator)?))
                })
                .collect()
        })
        .collect()
}

fn lift_polynomial<'a>(
    images: impl Iterator<Item = &'a Terms> + Clone,
    primes: &[BigInt],
    variables: &[Symbol],
    order: &[usize],
) -> Result<Polynomial, ReductionError> {
    let support: BTreeSet<_> = images
        .clone()
        .flat_map(|terms| terms.keys().cloned())
        .collect();
    let mut terms = BTreeMap::new();
    for exponents in support {
        symrs_core::check_cancelled()?;
        let congruences = images
            .clone()
            .zip(primes)
            .map(|(image, prime)| {
                (
                    BigInt::from(image.get(&exponents).copied().unwrap_or(0)),
                    prime.clone(),
                )
            })
            .collect::<Vec<_>>();
        let Some(coefficient) = crt_bigint(&congruences)
            .and_then(|(residue, modulus)| reconstruct_rational(&residue, &modulus))
        else {
            symrs_core::check_cancelled_now()?;
            return Err(ReductionError::Reconstruction);
        };
        if !coefficient.is_zero() {
            let powers = order.iter().map(|&index| exponents[index]).collect();
            terms.insert(Monomial(powers), coefficient);
        }
    }
    Ok(Polynomial {
        variables: variables.to_vec(),
        terms,
    })
}

fn check_sample<T>(
    candidate: &[BTreeMap<usize, T>],
    observed: &Sample,
    evaluate: impl Fn(&T) -> Option<u64>,
) -> Option<Result<(), usize>> {
    for (index, (candidate, observed)) in candidate.iter().zip(observed).enumerate() {
        let mut actual = Vec::new();
        for (&master, function) in candidate {
            let value = evaluate(function)?;
            if value != 0 {
                actual.push((master, value));
            }
        }
        if actual != *observed {
            return Some(Err(index));
        }
    }
    Some(Ok(()))
}

fn verify_lift(
    candidate: &[BTreeMap<usize, RationalFunction>],
    probe: &Probe,
    fields: &[Zp64],
    targets: &[IntegralId],
    problem: &Problem<'_>,
    required: usize,
) -> Result<(), ReductionError> {
    if required == 0 {
        return Err(ReductionError::Reconstruction);
    }
    let budget = required
        .saturating_add(EXTRA_VERIFICATION_PRIMES)
        .min(fields.len());
    let check = |&field: &Zp64| -> Result<bool, ReductionError> {
        symrs_core::check_cancelled()?;
        let functions = candidate
            .iter()
            .map(|row| {
                row.iter()
                    .map(|(&master, function)| {
                        Some((
                            master,
                            ProjectedFunction::new(field, function, problem.variables)?,
                        ))
                    })
                    .collect::<Option<BTreeMap<_, _>>>()
            })
            .collect::<Option<Vec<_>>>();
        let Some(functions) = functions else {
            return Ok(false);
        };
        let projected = problem.project(field);
        for attempt in 0..POINT_RETRIES {
            let point = challenge(field, 71, attempt, problem.variables.len());
            let Some(observed) =
                usable(probe.full_sample(&projected, &problem.target_columns, &point))?
            else {
                continue;
            };
            match check_sample(&functions, &observed, |function| {
                function.evaluate(field, &point)
            }) {
                None => continue,
                Some(Err(target)) => {
                    return Err(ReductionError::Certification(targets[target].clone()));
                }
                Some(Ok(())) => return Ok(true),
            }
        }
        Ok(false)
    };
    let mut verified = 0;
    let mut remaining = &fields[..budget];
    while verified < required && remaining.len() >= required - verified {
        let count = (required - verified).min(problem.pool.workers());
        let (batch, rest) = remaining.split_at(count);
        let results = problem
            .pool
            .map(batch, check)
            .map_err(ReductionError::WorkerPool)?;
        for result in results {
            verified += usize::from(result?);
        }
        remaining = rest;
    }
    if verified == required {
        Ok(())
    } else {
        Err(ReductionError::Reconstruction)
    }
}

fn challenge(field: Zp64, domain: u64, index: usize, variables: usize) -> Vec<u64> {
    let seed = mix(mix(field.characteristic() ^ domain) ^ mix(index as u64));
    (0..variables)
        .map(|axis| field.normalize(mix(seed ^ axis as u64)))
        .collect()
}

fn mix(mut value: u64) -> u64 {
    value = (value ^ (value >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    value = (value ^ (value >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    value ^ (value >> 31)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ibp::family::integer;

    #[test]
    fn independent_full_solves_reject_an_incorrect_lift() {
        let d = Symbol::new("d");
        let x = Symbol::new("x");
        let dimensions = [d.clone(), x];
        let d = RationalFunction::variable(d);
        let rows = [vec![(0, integer(1)), (1, d.neg())]];
        let blocks = SectorBlocks::new([1, 1]);
        let problem = Problem {
            rows: &rows,
            pool: &BatchPool::new(1),
            active: ActiveRows::full(&rows, &blocks),
            target_columns: vec![0],
            variables: &dimensions,
        };
        let probe = problem
            .project(Zp64::new(101).unwrap())
            .probe(&[0], &[3, 5])
            .unwrap();
        let fields = [Zp64::new(103).unwrap(), Zp64::new(107).unwrap()];
        let target = IntegralId::new(vec![2]);
        let targets = std::slice::from_ref(&target);
        let correct = [BTreeMap::from([(1, d)])];
        let wrong = [BTreeMap::from([(1, integer(3))])];
        assert!(verify_lift(&correct, &probe, &fields, targets, &problem, 2).is_ok());
        assert!(
            matches!(verify_lift(&wrong, &probe, &fields, targets, &problem, 2), Err(ReductionError::Certification(id)) if id == target)
        );
    }

    #[test]
    fn unusable_denominators_consume_only_the_spare_verification_primes() {
        let fields = [103, 107, 109, 113, 127, 131].map(|p| Zp64::new(p).unwrap());
        let target = IntegralId::new(vec![2]);
        let coefficient = crate::ibp::family::fraction(1, 103 * 107 * 109 * 113 * 127);
        let rows = [vec![(0, integer(1)), (1, coefficient.neg())]];
        let blocks = SectorBlocks::new([1, 1]);
        let problem = Problem {
            rows: &rows,
            pool: &BatchPool::new(1),
            active: ActiveRows::full(&rows, &blocks),
            target_columns: vec![0],
            variables: &[],
        };
        let probe = problem
            .project(Zp64::new(101).unwrap())
            .probe(&[0], &[])
            .unwrap();
        let candidate = [BTreeMap::from([(1, coefficient)])];
        let verify = |fields: &[Zp64]| {
            verify_lift(
                &candidate,
                &probe,
                fields,
                std::slice::from_ref(&target),
                &problem,
                1,
            )
        };
        assert!(verify(&fields[1..]).is_ok());
        assert!(matches!(
            verify(&fields),
            Err(ReductionError::Reconstruction)
        ));
    }

    #[test]
    fn reconstructs_sparse_total_degree_twenty_five_with_a_singular_origin() {
        let variables = ["d", "x", "y", "z"].map(Symbol::new);
        let [d, x, y, z] = variables.clone().map(RationalFunction::variable);
        let numerator = d
            .pow(23)
            .unwrap()
            .mul(&x.pow(2).unwrap())
            .unwrap()
            .add(&x.mul(&y.pow(3).unwrap()).unwrap())
            .unwrap()
            .add(&z)
            .unwrap();
        let denominator = y
            .mul(
                &integer(2)
                    .add(&d.mul(&x).unwrap())
                    .unwrap()
                    .add(&z.pow(2).unwrap())
                    .unwrap(),
            )
            .unwrap();
        let expected = numerator.div(&denominator).unwrap();
        let target = IntegralId::new(vec![2]);
        let master = IntegralId::new(vec![1]);
        let columns = [target.clone(), master.clone()];
        let rows = [vec![(0, integer(1)), (1, expected.neg())]];
        let options = ReconstructionOptions {
            max_line_degree: 25,
            max_samples_per_prime: 5_000,
            max_primes: 2,
            ..ReconstructionOptions::default()
        };
        let (solution, samples, primes, _) = reduce(
            &columns,
            &variables,
            &rows,
            std::slice::from_ref(&target),
            2,
            (&options, EliminationLimits::unbounded()),
            &BatchPool::new(0),
        )
        .unwrap();
        assert_eq!(solution[&target][&master], expected);
        assert_eq!(primes, 2);
        assert!(samples < options.max_samples_per_prime);
        let too_small = ReconstructionOptions {
            max_line_degree: 16,
            ..options
        };
        assert!(matches!(
            reduce(
                &columns,
                &variables,
                &rows,
                &[target],
                2,
                (&too_small, EliminationLimits::unbounded()),
                &BatchPool::new(0)
            ),
            Err(ReductionError::Reconstruction)
        ));
    }

    #[test]
    fn adds_primes_when_the_minimum_images_cannot_lift_the_coefficient() {
        let expected = RationalFunction::from_rational(num_rational::BigRational::from_integer(
            BigInt::from(1) << 150_usize,
        ));
        let target = IntegralId::new(vec![2]);
        let master = IntegralId::new(vec![1]);
        let columns = [target.clone(), master.clone()];
        let rows = [vec![(0, integer(1)), (1, expected.neg())]];
        let (solution, _, primes, _) = reduce(
            &columns,
            &[],
            &rows,
            std::slice::from_ref(&target),
            2,
            (
                &ReconstructionOptions::default(),
                EliminationLimits::unbounded(),
            ),
            &BatchPool::new(0),
        )
        .unwrap();
        assert_eq!(solution[&target][&master], expected);
        assert!(primes > 2);
    }

    #[test]
    fn sparse_support_replay_samples_once_per_moment_not_per_axis() {
        let fields = large_primes(2)
            .map(|p| Zp64::new(p).unwrap())
            .collect::<Vec<_>>();
        for axes in [4, 8, 16] {
            let variables = (0..axes)
                .map(|i| Symbol::new(format!("y_{i}")))
                .collect::<Vec<_>>();
            let sum = variables
                .iter()
                .cloned()
                .map(RationalFunction::variable)
                .fold(integer(0), |sum, term| sum.add(&term).unwrap());
            let rows = [vec![(0, integer(1)), (1, sum.neg())]];
            let blocks = SectorBlocks::new([2, 1]);
            let problem = Problem {
                pool: &BatchPool::new(4),
                rows: &rows,
                active: ActiveRows::full(&rows, &blocks),
                target_columns: vec![0],
                variables: &variables,
            };
            let (_, _, probe) = choose_probe(&problem, &fields).unwrap();
            let fit = |field, hint| {
                let prime = problem.project(field);
                Sampler {
                    pool: problem.pool,
                    projected: &prime,
                    probe: &probe,
                    targets: &problem.target_columns,
                    field,
                    variables: axes,
                }
                .fit(&ReconstructionOptions::default(), hint)
                .unwrap()
            };
            let (_, discovery, support) = fit(fields[0], None);
            let (image, replay, _) = fit(fields[1], support.as_ref());
            assert!(replay < discovery);
            assert!(replay <= 4 * axes + 2);
            assert_eq!(image[0][&1].numerator.len(), axes);
            assert_eq!(
                image[0][&1].evaluate(fields[1], &vec![3; axes]),
                Some(3 * axes as u64)
            );
        }
    }

    #[test]
    fn reconstructs_all_eighteen_scale_axes() {
        let variables = (0..18)
            .map(|i| Symbol::new(format!("scale_{i}")))
            .collect::<Vec<_>>();
        let numerator = variables
            .iter()
            .cloned()
            .map(RationalFunction::variable)
            .fold(integer(0), |sum, term| sum.add(&term).unwrap());
        let denominator = integer(1)
            .add(&RationalFunction::variable(variables[17].clone()))
            .unwrap();
        let expected = numerator.div(&denominator).unwrap();
        let target = IntegralId::new(vec![2]);
        let master = IntegralId::new(vec![1]);
        let columns = [target.clone(), master.clone()];
        let rows = [vec![(0, integer(1)), (1, expected.neg())]];
        let options = ReconstructionOptions {
            max_line_degree: 1,
            max_samples_per_prime: 5_000,
            max_primes: 2,
            ..ReconstructionOptions::default()
        };
        let (solution, samples, primes, _) = reduce(
            &columns,
            &variables,
            &rows,
            std::slice::from_ref(&target),
            2,
            (&options, EliminationLimits::unbounded()),
            &BatchPool::new(0),
        )
        .unwrap();
        assert_eq!(solution[&target][&master], expected);
        assert_eq!(primes, 2);
        assert!(samples < options.max_samples_per_prime);
    }
}
