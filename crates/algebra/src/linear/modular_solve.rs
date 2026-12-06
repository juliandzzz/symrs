//! Exact sparse solves by specialization, coefficient lifting, and certification.

use std::collections::BTreeMap;

use num_bigint::BigInt;
use num_traits::One;
use rayon::prelude::*;

use super::sparse_matrix::SparseRationalFunctionMatrix;
use super::sparse_zp64::SparseMatrixZp64;
use crate::Symbol;
#[cfg(test)]
use crate::modular::large_primes;
use crate::modular::{
    CrtPrimeStep, PrimePool, WangReconstruction, Zp64, interpolate_rational_adaptive,
    large_prime_fields,
};
use crate::polynomial::Polynomial;
use crate::rational::rational_function::{
    RationalFunction, RationalFunctionError, subtract_polynomials,
};
use crate::rational::univariate::UniPolynomial;

const MIN_PARALLEL_ENTRIES: usize = 128;
const SAMPLE_BATCH_SIZE: usize = 8;

type Coefficients<T> = (Vec<T>, Vec<T>);
type RankProfile = Vec<usize>;
type ImageProfile = (RankProfile, Vec<(usize, usize)>);
type Sample = (u64, Vec<u64>);
type Image = (Vec<Coefficients<u64>>, RankProfile);

/// Search limits for the modular solver. Every returned solution is exact, regardless of these limits.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ModularSolveLimits {
    max_primes: usize,
    max_total_degree: u32,
}

impl ModularSolveLimits {
    /// Bounds the prime trials and the numerator-plus-denominator degree per solution coordinate.
    pub const fn new(max_primes: usize, max_total_degree: u32) -> Self {
        Self {
            max_primes,
            max_total_degree,
        }
    }
}

impl Default for ModularSolveLimits {
    fn default() -> Self {
        Self::new(32, 128)
    }
}

/// Finds an exact solution of `A x = b` over Q or Q(t) with the default search limits.
/// Rectangular and rank-deficient systems are supported. A `None` result is not a
/// proof of inconsistency: it also covers unsupported inputs and exhausted search.
pub fn solve_sparse_rational_modular(
    matrix: &SparseRationalFunctionMatrix,
    rhs: &[RationalFunction],
) -> Option<Vec<RationalFunction>> {
    solve_sparse_rational_modular_with_limits(matrix, rhs, ModularSolveLimits::default())
}

/// Finds an exact solution with caller-selected prime and interpolation budgets.
/// Primes that divide coefficient denominators and specializations at poles are
/// skipped. An exact polynomial identity in each row is required before a
/// candidate is returned.
pub fn solve_sparse_rational_modular_with_limits(
    matrix: &SparseRationalFunctionMatrix,
    rhs: &[RationalFunction],
    limits: ModularSolveLimits,
) -> Option<Vec<RationalFunction>> {
    solve_with_fields(matrix, rhs, limits, large_prime_fields(limits.max_primes))
}

/// Finds an exact solution using only the supplied fields, in pool order,
/// subject to the supplied limits. Exhaustion returns `None`, not a proof of
/// inconsistency.
pub fn solve_sparse_rational_modular_with_primes(
    matrix: &SparseRationalFunctionMatrix,
    rhs: &[RationalFunction],
    limits: ModularSolveLimits,
    primes: &PrimePool,
) -> Option<Vec<RationalFunction>> {
    solve_with_fields(matrix, rhs, limits, primes.fields().take(limits.max_primes))
}

fn solve_with_fields(
    matrix: &SparseRationalFunctionMatrix,
    rhs: &[RationalFunction],
    limits: ModularSolveLimits,
    fields: impl Iterator<Item = Zp64>,
) -> Option<Vec<RationalFunction>> {
    if matrix.rows() != rhs.len() {
        return None;
    }
    let variable = input_variable(matrix, rhs)?;
    let max_samples = (limits.max_total_degree as usize).checked_add(2)?;
    let mut lifts = BTreeMap::new();
    for field in fields {
        let Some(system) = ProjectedSystem::new(field, matrix, rhs) else {
            continue;
        };
        let image = if variable.is_some() {
            system.interpolate(max_samples)
        } else {
            system.evaluate(0).map(|(values, pivots)| {
                let functions = values
                    .into_iter()
                    .map(|value| (vec![value], Vec::new()))
                    .collect();
                (functions, pivots)
            })
        };
        let Some((functions, pivots)) = image else {
            continue;
        };
        let profile: ImageProfile = (
            pivots,
            functions.iter().map(|(n, d)| (n.len(), d.len())).collect(),
        );
        let lift = lifts
            .entry(profile)
            .or_insert_with(|| Lift::new(&functions));
        lift.merge(field, &functions);
        if let Some(candidate) = lift.reconstruct(variable)
            && matches!(certifies(matrix, rhs, &candidate), Ok(true))
        {
            return Some(candidate);
        }
    }
    None
}

fn input_variable<'a>(
    matrix: &'a SparseRationalFunctionMatrix,
    rhs: &'a [RationalFunction],
) -> Option<Option<&'a Symbol>> {
    let mut variable = None;
    for value in matrix.iter_nonzero().map(|(_, _, value)| value).chain(rhs) {
        for symbol in value
            .numerator()
            .variables()
            .iter()
            .chain(value.denominator().variables())
        {
            if variable.is_some_and(|previous| previous != symbol) {
                return None;
            }
            variable = Some(symbol);
        }
    }
    Some(variable)
}

struct ProjectedSystem {
    field: Zp64,
    columns: usize,
    entries: Vec<(usize, usize, ProjectedFraction)>,
    rhs: Vec<ProjectedFraction>,
}

impl ProjectedSystem {
    fn new(
        field: Zp64,
        matrix: &SparseRationalFunctionMatrix,
        rhs: &[RationalFunction],
    ) -> Option<Self> {
        let entries = matrix
            .iter_nonzero()
            .map(|(row, col, value)| Some((row, col, ProjectedFraction::new(field, value)?)))
            .collect::<Option<_>>()?;
        let rhs = rhs
            .iter()
            .map(|value| ProjectedFraction::new(field, value))
            .collect::<Option<_>>()?;
        Some(Self {
            field,
            columns: matrix.columns(),
            entries,
            rhs,
        })
    }

    fn evaluate(&self, x: u64) -> Option<(Vec<u64>, RankProfile)> {
        let (mut values, mut denominators): (Vec<_>, Vec<_>) = self
            .entries
            .iter()
            .map(|(_, _, value)| value)
            .chain(&self.rhs)
            .map(|value| value.evaluate(self.field, x))
            .unzip();
        if denominators.iter().any(|&value| value != 1) {
            self.field.batch_inv(&mut denominators)?;
            for (value, inverse) in values.iter_mut().zip(denominators) {
                *value = self.field.mul(*value, inverse);
            }
        }
        let (coefficients, rhs) = values.split_at(self.entries.len());
        let entries = self
            .entries
            .iter()
            .zip(coefficients)
            .map(|(&(row, column, _), &value)| (row, column, value));
        SparseMatrixZp64::from_triplets(self.field, rhs.len(), self.columns, entries)?
            .solve_with_profile(rhs)
    }

    fn interpolate(&self, max_samples: usize) -> Option<Image> {
        if max_samples >= 4
            && self.entries.len() >= MIN_PARALLEL_ENTRIES
            && rayon::current_num_threads() > 1
        {
            // Keep the ordered fitting loop on the pool between sample windows.
            rayon::scope(|_| self.interpolate_ordered(max_samples, true))
        } else {
            self.interpolate_ordered(max_samples, false)
        }
    }

    fn interpolate_ordered(&self, max_samples: usize, parallel: bool) -> Option<Image> {
        let mut samples = Vec::new();
        let mut best = Vec::new();
        let mut next_fit = max_samples.min(4);
        let mut last_fit = 0;
        let mut points =
            evaluation_points(self.field).take(max_samples.saturating_mul(2).saturating_add(32));
        let mut pending = Vec::new().into_iter();
        loop {
            let sample = pending.next().or_else(|| {
                if parallel && next_fit - samples.len() > 1 {
                    // Bound lookahead by the next fit for the current rank profile.
                    let batch: Vec<_> = points
                        .by_ref()
                        .take((next_fit - samples.len()).min(SAMPLE_BATCH_SIZE))
                        .collect();
                    pending = batch
                        .par_iter()
                        .map(|&point| (point, self.evaluate(point)))
                        .collect::<Vec<_>>()
                        .into_iter();
                    pending.next()
                } else {
                    points.next().map(|point| (point, self.evaluate(point)))
                }
            });
            let Some((point, evaluation)) = sample else {
                break;
            };
            let Some((values, pivots)) = evaluation else {
                continue;
            };
            if pivots.len() > best.len() || (pivots.len() == best.len() && pivots < best) {
                best = pivots;
                samples.clear();
                last_fit = 0;
                next_fit = max_samples.min(4);
            } else if pivots != best {
                continue;
            }
            samples.push((point, values));
            if samples.len() == next_fit {
                last_fit = samples.len();
                if let Some(functions) = interpolate_columns(self.field, self.columns, &samples) {
                    return Some((functions, best));
                }
                if next_fit == max_samples {
                    return None;
                }
                next_fit = max_samples.min((next_fit - 1).saturating_mul(2));
            }
        }
        // A finite field or its non-pole points can run out between fit sizes.
        // Use the last distinct samples before declining the image.
        if samples.len() > last_fit {
            return interpolate_columns(self.field, self.columns, &samples)
                .map(|functions| (functions, best));
        }
        None
    }
}

fn evaluation_points(field: Zp64) -> impl Iterator<Item = u64> {
    let start = field.normalize(0x9e37_79b9_7f4a_7c15 ^ field.characteristic().rotate_left(21));
    let step = field.normalize(0xd134_2543_de82_ef95).max(1);
    (0..field.characteristic()).scan(start, move |point, _| {
        *point = field.add(*point, step);
        Some(*point)
    })
}

fn interpolate_columns(
    field: Zp64,
    columns: usize,
    samples: &[Sample],
) -> Option<Vec<Coefficients<u64>>> {
    let ((x, values), fit) = samples.split_last()?;
    let mut points = Vec::with_capacity(fit.len());
    (0..columns)
        .map(|column| {
            points.clear();
            points.extend(fit.iter().map(|(x, values)| (*x, values[column])));
            interpolate_rational_adaptive(field, &points, (*x, values[column]))
        })
        .collect()
}

struct ProjectedFraction {
    numerator: Vec<(u32, u64)>,
    denominator: Vec<(u32, u64)>,
}

impl ProjectedFraction {
    fn new(field: Zp64, value: &RationalFunction) -> Option<Self> {
        let project = |poly: &Polynomial| -> Option<_> {
            let mut terms = Vec::with_capacity(poly.term_count());
            for (exponents, coefficient) in poly.terms() {
                let n = field.reduce_bigint(coefficient.numer());
                let d = field.reduce_bigint(coefficient.denom());
                let value = if d == 1 { n } else { field.div(n, d)? };
                if value != 0 {
                    terms.push((exponents.first().copied().unwrap_or(0), value));
                }
            }
            Some(terms)
        };
        Some(Self {
            numerator: project(value.numerator())?,
            denominator: project(value.denominator())?,
        })
    }

    fn evaluate(&self, field: Zp64, point: u64) -> (u64, u64) {
        (
            evaluate_polynomial(field, &self.numerator, point),
            evaluate_polynomial(field, &self.denominator, point),
        )
    }
}

fn evaluate_polynomial(field: Zp64, terms: &[(u32, u64)], point: u64) -> u64 {
    let Some((&(mut degree, mut value), rest)) = terms.split_last() else {
        return 0;
    };
    for &(next, coefficient) in rest.iter().rev() {
        value = field.add(
            field.mul(value, field.pow(point, u64::from(degree - next))),
            coefficient,
        );
        degree = next;
    }
    if degree == 0 {
        value
    } else {
        field.mul(value, field.pow(point, u64::from(degree)))
    }
}

struct Lift {
    modulus: BigInt,
    functions: Vec<Coefficients<BigInt>>,
}

impl Lift {
    fn new(functions: &[Coefficients<u64>]) -> Self {
        Self {
            modulus: BigInt::one(),
            functions: functions
                .iter()
                .map(|(n, d)| {
                    (
                        vec![BigInt::default(); n.len()],
                        vec![BigInt::default(); d.len()],
                    )
                })
                .collect(),
        }
    }

    fn merge(&mut self, field: Zp64, functions: &[Coefficients<u64>]) {
        let step =
            CrtPrimeStep::new(&self.modulus, field).expect("each prime is used at most once");
        for ((num, den), (new_num, new_den)) in self.functions.iter_mut().zip(functions) {
            for (current, &next) in num.iter_mut().chain(den).zip(new_num.iter().chain(new_den)) {
                *current = step.merge(current, next);
            }
        }
        self.modulus = step.combined_modulus();
    }

    fn reconstruct(&self, variable: Option<&Symbol>) -> Option<Vec<RationalFunction>> {
        let wang = WangReconstruction::new(&self.modulus)?;
        self.functions
            .iter()
            .map(|(n, d)| {
                if let Some(variable) = variable {
                    let polynomial = |residues: &[BigInt]| {
                        let coefficients = residues
                            .iter()
                            .map(|r| wang.recover(r))
                            .collect::<Option<Vec<_>>>()?;
                        Some(UniPolynomial::from_coefficients(coefficients))
                    };
                    polynomial(n)?
                        .to_rational_function(&polynomial(d)?, variable)
                        .ok()
                } else {
                    Some(RationalFunction::from_rational(wang.recover(&n[0])?))
                }
            })
            .collect()
    }
}

fn certifies(
    matrix: &SparseRationalFunctionMatrix,
    rhs: &[RationalFunction],
    candidate: &[RationalFunction],
) -> Result<bool, RationalFunctionError> {
    let mut nonzeros = matrix.iter_nonzero().peekable();
    let one = Polynomial::one();
    let product = |a: &Polynomial, b: &Polynomial| {
        if a == &one {
            Ok(b.clone())
        } else if b == &one {
            Ok(a.clone())
        } else {
            a.mul(b)
        }
    };
    for (row, expected) in rhs.iter().enumerate() {
        let mut residual = expected.numerator().clone();
        let mut denominator = expected.denominator().clone();
        while nonzeros.peek().is_some_and(|entry| entry.0 == row) {
            let (_, col, a) = nonzeros.next().expect("nonzero in this row");
            let x = &candidate[col];
            if x.is_zero() {
                continue;
            }
            let n = product(a.numerator(), x.numerator())?;
            let d = product(a.denominator(), x.denominator())?;
            // Clear denominators without a rational-function GCD at every term.
            if denominator == d {
                residual = subtract_polynomials(&residual, &n)?;
            } else if residual.is_zero() {
                residual = subtract_polynomials(&residual, &n)?;
                denominator = d;
            } else {
                residual =
                    subtract_polynomials(&product(&residual, &d)?, &product(&n, &denominator)?)?;
                denominator = product(&denominator, &d)?;
            }
        }
        if !residual.is_zero() {
            return Ok(false);
        }
    }
    Ok(true)
}

#[cfg(test)]
mod tests {
    use num_rational::BigRational;

    use super::*;

    fn integer(value: i64) -> RationalFunction {
        RationalFunction::from_rational(BigRational::from_integer(value.into()))
    }

    #[test]
    fn never_accepts_a_solution_that_only_holds_modulo_a_prime() {
        let a = SparseRationalFunctionMatrix::identity(1).unwrap();
        let prime = large_primes(1).next().unwrap();
        let rhs =
            RationalFunction::from_rational(BigRational::from_integer(BigInt::from(prime) + 1));
        assert_eq!(
            solve_sparse_rational_modular_with_limits(
                &a,
                std::slice::from_ref(&rhs),
                ModularSolveLimits::new(1, 0)
            ),
            None,
        );
        assert_eq!(
            solve_sparse_rational_modular(&a, std::slice::from_ref(&rhs)),
            Some(vec![rhs.clone()])
        );
        let rhs = RationalFunction::from_rational(BigRational::new(1.into(), prime.into()));
        assert_eq!(
            solve_sparse_rational_modular(&a, std::slice::from_ref(&rhs)),
            Some(vec![rhs.clone()])
        );
    }

    #[test]
    fn handles_consistent_rectangular_and_rank_deficient_systems() {
        let prime = large_primes(1).next().unwrap();
        let q = RationalFunction::from_rational(BigRational::from_integer(prime.into()));
        let a = SparseRationalFunctionMatrix::from_triplets(
            2,
            3,
            [(0, 0, q.clone()), (0, 1, integer(1))],
        )
        .unwrap();
        assert_eq!(
            solve_sparse_rational_modular(&a, &[q, integer(0)]),
            Some(vec![integer(1), integer(0), integer(0)]),
        );
        assert!(solve_sparse_rational_modular(&a, &[integer(0), integer(1)]).is_none());
        assert!(solve_sparse_rational_modular(&a, &[]).is_none());
    }

    #[test]
    fn lifts_nontrivial_parameter_coefficients_across_multiple_primes() {
        let t = RationalFunction::variable(Symbol::new("t"));
        let wide = BigInt::one() << 100u32;
        let rational =
            RationalFunction::from_rational(BigRational::new(wide.clone() + 1, wide + 3));
        let expected = t
            .pow(6)
            .unwrap()
            .add(&rational)
            .unwrap()
            .div(&t.add(&integer(7)).unwrap())
            .unwrap();
        let a = SparseRationalFunctionMatrix::identity(1).unwrap();
        let rhs = std::slice::from_ref(&expected);
        assert!(
            solve_sparse_rational_modular_with_limits(&a, rhs, ModularSolveLimits::new(3, 10))
                .is_none()
        );
        assert!(
            solve_sparse_rational_modular_with_limits(&a, rhs, ModularSolveLimits::new(8, 6))
                .is_none()
        );
        assert_eq!(solve_sparse_rational_modular(&a, rhs), Some(vec![expected]));
    }

    #[test]
    fn skips_a_singular_point_and_certifies_rational_function_rows() {
        let t = RationalFunction::variable(Symbol::new("t"));
        let field = Zp64::new(large_primes(1).next().unwrap()).unwrap();
        let first = evaluation_points(field).next().unwrap();
        let factor = t.sub(&integer(first as i64)).unwrap();
        let expected = t.add(&integer(2)).unwrap().reciprocal().unwrap();
        let a =
            SparseRationalFunctionMatrix::from_triplets(1, 1, [(0, 0, factor.clone())]).unwrap();
        let rhs = factor.mul(&expected).unwrap();
        assert_eq!(
            solve_sparse_rational_modular(&a, &[rhs]),
            Some(vec![expected])
        );

        let with_pole = factor.reciprocal().unwrap();
        let identity = SparseRationalFunctionMatrix::identity(1).unwrap();
        assert_eq!(
            solve_sparse_rational_modular(&identity, std::slice::from_ref(&with_pole)),
            Some(vec![with_pole.clone()]),
        );

        let y = RationalFunction::variable(Symbol::new("y"));
        assert!(solve_sparse_rational_modular(&a, &[y]).is_none());
    }

    #[test]
    fn parallel_samples_preserve_poles_rank_changes_and_fit_limits() {
        let t = RationalFunction::variable(Symbol::new("t"));
        let field = Zp64::new(large_primes(1).next().unwrap()).unwrap();
        let mut points = evaluation_points(field);
        let at =
            |point: u64| RationalFunction::from_rational(BigRational::from_integer(point.into()));
        let pole = t.sub(&at(points.next().unwrap())).unwrap();
        let rank_drop = t.sub(&at(points.next().unwrap())).unwrap();
        let expected = t.pow(6).unwrap().div(&pole).unwrap();
        let size = MIN_PARALLEL_ENTRIES;
        let matrix = SparseRationalFunctionMatrix::from_triplets(
            size,
            size,
            (0..size).map(|i| {
                (
                    i,
                    i,
                    if i == 0 {
                        rank_drop.clone()
                    } else {
                        integer(1)
                    },
                )
            }),
        )
        .unwrap();
        let mut rhs = vec![expected.clone(); size];
        rhs[0] = rank_drop.mul(&expected).unwrap();

        for threads in [1, 4] {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap();
            pool.install(|| {
                assert_eq!(
                    solve_sparse_rational_modular_with_limits(
                        &matrix,
                        &rhs,
                        ModularSolveLimits::new(1, 3)
                    ),
                    None,
                );
                assert_eq!(
                    solve_sparse_rational_modular_with_limits(
                        &matrix,
                        &rhs,
                        ModularSolveLimits::new(6, 10)
                    ),
                    Some(vec![expected.clone(); size]),
                );
            });
        }
    }

    #[test]
    fn tiny_field_final_fit_is_deterministic_across_thread_counts() {
        let t = RationalFunction::variable(Symbol::new("t"));
        let size = MIN_PARALLEL_ENTRIES;
        let matrix = SparseRationalFunctionMatrix::identity(size).unwrap();
        let expected = vec![t.pow(3).unwrap().add(&t).unwrap(); size];
        let primes = PrimePool::new(&[5]).unwrap();
        let limits = ModularSolveLimits::new(1, 8);
        for threads in [1, 4] {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap();
            assert_eq!(
                pool.install(|| solve_sparse_rational_modular_with_primes(
                    &matrix, &expected, limits, &primes
                )),
                Some(expected.clone())
            );
        }
    }
}
