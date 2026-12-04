//! Shared Laporta sampling, finite-field reconstruction, and rational lifting.

#[path = "reconstruct_interpolation.rs"]
mod interpolation;

use std::collections::{BTreeMap, BTreeSet, HashSet};

use num_bigint::BigInt;
use num_traits::Zero;
use rayon::prelude::*;
use symrs_algebra::{
    Monomial, Polynomial, RationalFunction, Symbol, Zp64, crt_bigint, large_primes,
    reconstruct_rational,
};

use super::ReductionError;
use super::family::IntegralId;
use super::linear::SectorBlocks;
use super::modular::{ActiveRows, Exponents, PrimeRows, Probe, ProjectedFunction, Row, Sample};
use interpolation::{Image, Terms, interpolate};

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

struct Problem<'a> {
    rows: &'a [Row],
    active: ActiveRows<'a>,
    target_columns: Vec<usize>,
    variables: &'a [Symbol],
}

impl Problem<'_> {
    fn project(&self, field: Zp64) -> PrimeRows<'_> {
        PrimeRows::new(field, self.rows, &self.active, self.variables)
    }
}

pub(super) fn reduce(
    columns: &[IntegralId],
    variables: &[Symbol],
    rows: &[Row],
    targets: &[IntegralId],
    prime_count: usize,
    options: &ReconstructionOptions,
) -> Result<(SolutionMap, usize, usize, Probe), ReductionError> {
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
    let blocks = SectorBlocks::new(columns.iter().map(IntegralId::sector));
    let problem = Problem {
        rows,
        active: ActiveRows::full(rows, &blocks),
        target_columns,
        variables,
    };
    let fields = large_primes(field_count)
        .map(|prime| Zp64::new(prime).expect("known prime"))
        .collect::<Vec<_>>();
    let (fit_fields, verify_fields) = fields.split_at(options.max_primes);
    let (first, first_rows, probe) =
        choose_probe(&problem, fit_fields).ok_or(ReductionError::Reconstruction)?;

    let mut images = Vec::new();
    let mut profile = vec![BTreeMap::new(); targets.len()];
    let mut next = first;
    let mut wanted = prime_count;
    let mut failure = ReductionError::Reconstruction;
    let workers = rayon::current_num_threads();
    let lifted = loop {
        if images.len() < wanted {
            let batch_size = (wanted - images.len())
                .min(workers)
                .min(fit_fields.len() - next);
            if batch_size == 0 {
                return Err(failure);
            }
            let fit = |&field: &Zp64| {
                let other_rows;
                let projected = if field == fit_fields[first] {
                    &first_rows
                } else {
                    other_rows = problem.project(field);
                    &other_rows
                };
                probe.precompile(projected)?;
                let sampler = Sampler {
                    projected,
                    probe: &probe,
                    targets: &problem.target_columns,
                    field,
                    variables: variables.len(),
                };
                let (functions, samples) = sampler.fit(options)?;
                let profile = leading_monomials(&functions);
                Some(PrimeImage {
                    prime: field.characteristic(),
                    samples,
                    functions,
                    profile,
                })
            };
            let batch = &fit_fields[next..next + batch_size];
            let results = if batch_size == 1 {
                vec![fit(&batch[0])]
            } else {
                batch.par_iter().map(fit).collect::<Vec<_>>()
            };
            for image in results.into_iter().flatten() {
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
) -> Option<(usize, PrimeRows<'a>, Probe)> {
    use std::cmp::Ordering;

    let mut best: Option<(usize, PrimeRows<'_>, Probe)> = None;
    for (index, &field) in fields.iter().enumerate() {
        let projected = problem.project(field);
        let Some(probe) = (0..POINT_RETRIES).find_map(|attempt| {
            let point = challenge(field, 11, attempt, problem.variables.len());
            projected.probe(&problem.target_columns, &point)
        }) else {
            continue;
        };
        if let Some((_, _, current)) = &best {
            // A singular image can only lose rank or move its leading pivots
            // right. Require the strongest profile on two independent primes.
            match probe.profile_cmp(current) {
                Ordering::Less => continue,
                Ordering::Equal => return best,
                Ordering::Greater => {}
            }
        }
        best = Some((index, projected, probe));
    }
    None
}

struct Sampler<'a> {
    projected: &'a PrimeRows<'a>,
    probe: &'a Probe,
    targets: &'a [usize],
    field: Zp64,
    variables: usize,
}

impl Sampler<'_> {
    fn fit(&self, options: &ReconstructionOptions) -> Option<(Image, usize)> {
        let mut visited = HashSet::new();
        let mut samples = 0;
        // Prefer no translation, then translations of one coordinate; a full
        // shift can inflate support even when the unshifted answer is sparse.
        let attempts = if self.variables > 1 {
            self.variables + 4
        } else {
            1
        };
        for attempt in 0..attempts {
            if samples == options.max_samples_per_prime {
                break;
            }
            let shift = self.shift(attempt);
            let mut sample = |point: &[u64]| {
                if samples == options.max_samples_per_prime {
                    return None;
                }
                samples += 1;
                visited.insert(point.to_vec());
                self.probe.sample(self.projected, self.targets, point)
            };
            // A pole may cancel on every radial line without canceling as a
            // multivariate function. Require a regular solve at its center.
            if self.variables > 1 && sample(&shift).is_none() {
                continue;
            }
            let functions =
                interpolate(self.field, &shift, attempt, options.max_line_degree, sample);
            if let Some(functions) = functions
                && (self.variables == 0 || self.check(&functions, &visited, attempt))
            {
                return Some((functions, samples));
            }
        }
        None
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

    fn check(&self, candidate: &Image, visited: &HashSet<Vec<u64>>, attempt: usize) -> bool {
        let mut checks = HashSet::new();
        for index in 0..POINT_RETRIES {
            let point = challenge(self.field, 29 + attempt as u64, index, self.variables);
            if visited.contains(&point) || checks.contains(&point) {
                continue;
            }
            let Some(observed) = self.probe.sample(self.projected, self.targets, &point) else {
                continue;
            };
            match check_sample(candidate, &observed, |function| {
                function.evaluate(self.field, &point)
            }) {
                None => continue,
                Some(Err(_)) => return false,
                Some(Ok(())) => {
                    checks.insert(point);
                }
            }
            if checks.len() == 2 {
                return true;
            }
        }
        false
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
        let (residue, modulus) = crt_bigint(&congruences).expect("distinct reconstruction primes");
        let coefficient =
            reconstruct_rational(&residue, &modulus).ok_or(ReductionError::Reconstruction)?;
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
    let mut verified = 0;
    for &field in fields {
        let projected = problem.project(field);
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
        let Some(functions) = functions else { continue };
        for attempt in 0..POINT_RETRIES {
            let point = challenge(field, 71, attempt, problem.variables.len());
            let Some(observed) = probe.full_sample(&projected, &problem.target_columns, &point)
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
                Some(Ok(())) => {
                    verified += 1;
                    break;
                }
            }
        }
        if verified == required {
            return Ok(());
        }
    }
    Err(ReductionError::Reconstruction)
}

fn coordinate(field: Zp64, axis: u64, index: u64) -> u64 {
    let stride = mix(0x9e37_u64.wrapping_add(axis)) % (field.characteristic() - 1) + 1;
    field.add(field.normalize(mix(axis)), field.mul(stride, index))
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
            &options,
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
            reduce(&columns, &variables, &rows, &[target], 2, &too_small),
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
            &ReconstructionOptions::default(),
        )
        .unwrap();
        assert_eq!(solution[&target][&master], expected);
        assert!(primes > 2);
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
            &options,
        )
        .unwrap();
        assert_eq!(solution[&target][&master], expected);
        assert_eq!(primes, 2);
        assert!(samples < options.max_samples_per_prime);
    }
}
