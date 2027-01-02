//! Per-point p-adic tails and independent whole-series verification.

use std::collections::{BTreeMap, HashMap, btree_map::Entry};
use std::sync::Mutex;

use num_bigint::BigInt;
use num_traits::{One, Zero};
use symrs_core::check_cancelled;

use super::{BlackBoxEvalError, LaurentError, PadicRing, PadicSample};
use crate::modular::{ff_kernel::splitmix64, large_prime_fields};
use crate::{
    BlackBoxReconstructLimits, CompactPoly, Polynomial, PrimeProbeBatch, RationalFunction,
    RationalFunctionError, Symbol, Zp64,
};

type Oracle<'a> = dyn Fn(&PadicRing, &[u64]) -> Result<PadicSample, BlackBoxEvalError> + Sync + 'a;
type Rows = Vec<Option<Vec<u64>>>;

pub(super) struct ProbeCache<'a> {
    start: i64,
    digits: usize,
    oracle: &'a Oracle<'a>,
    fields: BTreeMap<u64, FieldProbes>,
}

struct FieldProbes {
    ring: PadicRing,
    digit: PadicRing,
    points: HashMap<Vec<u64>, Mutex<Probe>>,
}

#[derive(Default)]
enum Probe {
    #[default]
    Pending,
    Singular,
    Regular(Tail),
}

impl<'a> ProbeCache<'a> {
    pub(super) fn new(start: i64, digits: usize, oracle: &'a Oracle<'a>) -> Self {
        Self {
            start,
            digits,
            oracle,
            fields: BTreeMap::new(),
        }
    }

    pub(super) fn evaluate(
        &mut self,
        batch: &PrimeProbeBatch,
        known: &[Coefficient],
        mask: &Projection,
        budget: usize,
    ) -> Result<Option<Rows>, LaurentError> {
        let field = batch.field;
        let cache = match self.fields.entry(field.characteristic()) {
            Entry::Occupied(entry) => entry.into_mut(),
            Entry::Vacant(slot) => slot.insert(FieldProbes {
                ring: PadicRing::new(field, self.digits)?,
                digit: PadicRing::new(field, 1)?,
                points: HashMap::new(),
            }),
        };
        cache.points.try_reserve(batch.points.len())?;
        for point in &batch.points {
            if !cache.points.contains_key(point) {
                if cache.points.len() == budget {
                    return Ok(None);
                }
                cache.points.insert(point.clone(), Mutex::default());
            }
        }
        // Batches may repeat coordinates. Only evaluations of the same
        // point serialize, even when two workers see it for the first time.
        let rows = batch.evaluate(|point| {
            let mut probe = cache.points[point].lock().expect("p-adic probe poisoned");
            if matches!(*probe, Probe::Pending) {
                *probe = match (self.oracle)(&cache.ring, point) {
                    Ok(sample) => Probe::Regular(Tail::new(cache.ring.align(sample, self.start)?)),
                    Err(BlackBoxEvalError::Pole | BlackBoxEvalError::Singularity) => {
                        Probe::Singular
                    }
                    Err(error) => return Err(error),
                };
            }
            let Probe::Regular(tail) = &mut *probe else {
                return Ok(None);
            };
            let Some(digit) = tail.digit(&cache.ring, field, point, known)? else {
                *probe = Probe::Singular;
                return Ok(None);
            };
            // Restore divides by the same integer multiple; the scalar cancels.
            let (factor, _) = mask.evaluate(&cache.digit, point)?;
            Ok(Some(vec![field.mul(digit, field.reduce_bigint(&factor))]))
        })?;
        Ok(Some(rows))
    }

    pub(super) fn verify(
        &self,
        arity: usize,
        coefficients: &[Coefficient],
        limits: BlackBoxReconstructLimits,
    ) -> Result<bool, BlackBoxEvalError> {
        let mut remaining = limits.verification_probes.max(1);
        let smallest = self.fields.first_key_value().expect("nonempty lift").0;
        for field in large_prime_fields(limits.max_primes) {
            check_cancelled()?;
            let p = field.characteristic();
            if p >= *smallest {
                continue;
            }
            let ring = PadicRing::new(field, self.digits)?;
            let mut seed = !p;
            let point: Vec<_> = (0..arity)
                .map(|_| field.normalize(splitmix64(&mut seed)))
                .collect();
            let actual = match (self.oracle)(&ring, &point) {
                Ok(sample) => ring.align(sample, self.start)?,
                Err(BlackBoxEvalError::Pole | BlackBoxEvalError::Singularity) => continue,
                Err(error) => return Err(error),
            };
            let Some(expected) = series_value(&ring, &point, coefficients)? else {
                continue;
            };
            if expected != actual {
                return Ok(false);
            }
            remaining -= 1;
            if remaining == 0 {
                return Ok(true);
            }
        }
        Ok(false)
    }
}

fn series_value(
    ring: &PadicRing,
    point: &[u64],
    coefficients: &[Coefficient],
) -> Result<Option<BigInt>, BlackBoxEvalError> {
    let mut value = BigInt::zero();
    for coefficient in coefficients.iter().rev() {
        let (num, den) = coefficient.evaluate(ring, point)?;
        match ring.div(&num, &den) {
            Ok(c) => value = ring.add(&(value * ring.prime()), &c),
            Err(BlackBoxEvalError::Pole) => return Ok(None),
            Err(error) => return Err(error),
        }
    }
    Ok(Some(value))
}

// N/D is the unconsumed expansion modulo p^(h - consumed). Keep D a
// unit so each probe needs only a word inverse, not one lift per order.
struct Tail {
    numerator: BigInt,
    denominator: BigInt,
    consumed: usize,
}

impl Tail {
    fn new(residue: BigInt) -> Self {
        Self {
            numerator: residue,
            denominator: BigInt::one(),
            consumed: 0,
        }
    }

    fn digit(
        &mut self,
        ring: &PadicRing,
        field: Zp64,
        point: &[u64],
        known: &[Coefficient],
    ) -> Result<Option<u64>, BlackBoxEvalError> {
        for coefficient in &known[self.consumed..] {
            let (a, b) = coefficient.evaluate(ring, point)?;
            if field.reduce_bigint(&b) == 0 {
                return Ok(None);
            }
            // (N/D - a/b)/p. Dividing a raw digit instead would silently
            // treat carries from lower rational coefficients as new terms.
            let difference = &self.numerator * &b - a * &self.denominator;
            if field.reduce_bigint(&difference) != 0 {
                return Err(BlackBoxEvalError::InvalidOutput);
            }
            self.numerator = ring.reduce(&(difference / ring.prime()));
            self.denominator = ring.mul(&self.denominator, &b);
            self.consumed += 1;
        }
        Ok(field.div(
            field.reduce_bigint(&self.numerator),
            field.reduce_bigint(&self.denominator),
        ))
    }
}

pub(super) struct Coefficient {
    numerator: Projection,
    denominator: Projection,
}

impl Coefficient {
    pub(super) fn new(variables: &[Symbol], value: &RationalFunction) -> Self {
        Self {
            numerator: Projection::new(variables, value.numerator()),
            denominator: Projection::new(variables, value.denominator()),
        }
    }

    fn evaluate(
        &self,
        ring: &PadicRing,
        point: &[u64],
    ) -> Result<(BigInt, BigInt), BlackBoxEvalError> {
        check_cancelled()?;
        let (num, a) = self.numerator.evaluate(ring, point)?;
        let (den, b) = self.denominator.evaluate(ring, point)?;
        Ok((ring.mul(&num, b), ring.mul(&den, a)))
    }
}

/// Integer polynomial and scalar denominator in probe-coordinate order.
pub(super) struct Projection {
    polynomial: CompactPoly,
    scale: BigInt,
    indices: Vec<usize>,
}

impl Projection {
    pub(super) fn new(variables: &[Symbol], polynomial: &Polynomial) -> Self {
        let (polynomial, scale) = CompactPoly::from_polynomial(polynomial);
        let indices = polynomial
            .variables()
            .iter()
            .map(|symbol| {
                variables
                    .iter()
                    .position(|v| v == symbol)
                    .expect("interpolated variable")
            })
            .collect();
        Self {
            polynomial,
            scale,
            indices,
        }
    }

    pub(super) fn restore(
        self,
        scaled: RationalFunction,
    ) -> Result<RationalFunction, RationalFunctionError> {
        if self.indices.is_empty() {
            return Ok(scaled);
        }
        scaled.div(&RationalFunction::from_polynomial(
            self.polynomial.to_polynomial(),
        ))
    }

    fn evaluate(
        &self,
        ring: &PadicRing,
        point: &[u64],
    ) -> Result<(BigInt, &BigInt), BlackBoxEvalError> {
        let mut result = BigInt::zero();
        for (powers, coefficient) in self.polynomial.terms() {
            check_cancelled()?;
            let mut term = coefficient.to_bigint();
            for (&i, exponent) in self.indices.iter().zip(powers.exponents()) {
                term = match exponent {
                    0 => continue,
                    1 => ring.reduce(&(term * point[i])),
                    _ => ring.mul(&term, &ring.power(point[i], exponent)),
                };
            }
            result += term;
        }
        Ok((ring.reduce(&result), &self.scale))
    }
}
