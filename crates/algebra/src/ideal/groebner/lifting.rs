//! Prime images in deterministic order, with one CRT inverse and Wang bound per vector.

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Zero};
use rayon::prelude::*;

use crate::Zp64;
use crate::modular::{CrtPrimeStep, WangReconstruction};

pub(super) fn prime_batch<T: Send>(
    fields: &mut impl Iterator<Item = Zp64>,
    requested: usize,
    image: impl Fn(Zp64) -> T + Sync,
) -> Vec<(Zp64, T)> {
    // A worker owns an entire matrix. Bound concurrent storage even in a large pool.
    let width = if requested > 1 {
        requested.min(8).min(rayon::current_num_threads())
    } else {
        1
    };
    let run = |field| (field, image(field));
    if width == 1 {
        return fields.next().into_iter().map(run).collect();
    }
    let batch: Vec<_> = fields.take(width).collect();
    let active = symrs_core::ActiveCancellation::snapshot();
    batch
        .into_par_iter()
        .map(|field| active.enter(|| run(field)))
        .collect()
}

pub(super) struct Residues {
    modulus: BigInt,
    values: Vec<BigInt>,
}

impl Residues {
    pub(super) fn new(field: Zp64, values: Vec<u64>) -> Self {
        Self {
            modulus: field.characteristic().into(),
            values: values.into_iter().map(BigInt::from).collect(),
        }
    }

    pub(super) fn merge(
        &mut self,
        field: Zp64,
        values: Vec<u64>,
    ) -> Result<(), symrs_core::Cancelled> {
        assert_eq!(self.values.len(), values.len());
        let step = CrtPrimeStep::new(&self.modulus, field).expect("distinct prime fields");
        let merge = |(residue, value): (&mut BigInt, u64)| {
            if value != 0 || !residue.is_zero() {
                *residue = step.merge(residue, value);
            }
        };
        if self.is_large() {
            let active = symrs_core::ActiveCancellation::snapshot();
            self.values
                .par_iter_mut()
                .zip(values)
                .with_min_len(32)
                .try_for_each(|pair| {
                    active.check()?;
                    merge(pair);
                    Ok(())
                })?;
        } else {
            for pair in self.values.iter_mut().zip(values) {
                symrs_core::check_cancelled()?;
                merge(pair);
            }
        }
        self.modulus = step.combined_modulus();
        Ok(())
    }

    pub(super) fn bits(&self) -> u64 {
        self.modulus.bits()
    }

    // Probe the last failing coordinate first. Earlier rows can stabilize
    // hundreds of primes before the largest coefficient does. The extra
    // field only rejects candidates; exact ideal membership remains mandatory.
    pub(super) fn reconstruct_checked(
        &self,
        width: usize,
        field: Zp64,
        image: &[u64],
        probe: &mut usize,
    ) -> Result<Option<Vec<BigRational>>, symrs_core::Cancelled> {
        let Some(wang) = WangReconstruction::new(&self.modulus) else {
            return Ok(None);
        };
        let matches = |n: &BigInt, d: &BigInt, index: usize| {
            let den = field.reduce_bigint(d);
            den != 0 && field.mul(image[index], den) == field.reduce_bigint(n)
        };
        if self.values.is_empty() {
            return Ok(Some(Vec::new()));
        }
        let Some(witness) = wang.recover(&self.values[*probe]) else {
            return Ok(None);
        };
        if !matches(witness.numer(), witness.denom(), *probe) {
            return Ok(None);
        }
        let mut result = Vec::with_capacity(image.len());
        for row in self.values.chunks_exact(width) {
            let mut denominator = BigInt::one();
            for value in row {
                symrs_core::check_cancelled()?;
                if value.is_zero() && image[result.len()] == 0 {
                    result.push((BigInt::zero(), BigInt::one()));
                    continue;
                }
                *probe = result.len();
                let n = self.centered(value, &denominator);
                if matches(&n, &denominator, *probe) {
                    result.push((n, denominator.clone()));
                    continue;
                }
                // If D captures only part of the row denominator, Wang on
                // D*c recovers just the missing factor q/gcd(q,D). The new
                // hint lcm(D,q) still covers every earlier denominator.
                if !denominator.is_one()
                    && let Some(scaled) = wang.recover(&n)
                {
                    let d = &denominator * scaled.denom();
                    if d.bits() <= self.bits() && matches(scaled.numer(), &d, *probe) {
                        denominator = d;
                        result.push((scaled.into_raw().0, denominator.clone()));
                        continue;
                    }
                }
                // Unrelated denominators can put D*c outside the Wang bound.
                let Some(c) = wang.recover(value) else {
                    return Ok(None);
                };
                if !matches(c.numer(), c.denom(), *probe) {
                    return Ok(None);
                }
                denominator.clone_from(c.denom());
                result.push(c.into_raw());
            }
        }
        // Canonicalization is expensive at tens of thousands of bits. Defer
        // all per-entry gcds until the whole candidate survives the probe.
        if self.is_large() {
            let active = symrs_core::ActiveCancellation::snapshot();
            result
                .into_par_iter()
                .map(|(n, d)| {
                    active.check()?;
                    Ok(BigRational::new(n, d))
                })
                .collect::<Result<Vec<_>, _>>()
                .map(Some)
        } else {
            Ok(Some(
                result
                    .into_iter()
                    .map(|(n, d)| BigRational::new(n, d))
                    .collect(),
            ))
        }
    }

    fn centered(&self, value: &BigInt, denominator: &BigInt) -> BigInt {
        let mut n = if denominator.is_one() {
            value.clone()
        } else {
            (value * denominator) % &self.modulus
        };
        if (&n << 1usize) > self.modulus {
            n -= &self.modulus;
        }
        n
    }

    fn is_large(&self) -> bool {
        self.bits().saturating_mul(self.values.len() as u64) >= 1 << 20
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::modular::large_prime_fields;

    #[test]
    fn prime_workers_inherit_the_callers_deadline() {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(2)
            .build()
            .unwrap();
        let batch = pool.install(|| {
            symrs_core::with_timeout(std::time::Duration::ZERO, || {
                prime_batch(&mut large_prime_fields(2), 2, |_| {
                    symrs_core::check_cancelled()
                })
            })
        });
        assert_eq!(batch.len(), 2);
        assert!(
            batch
                .into_iter()
                .all(|(_, result)| result == Err(symrs_core::Cancelled::timeout()))
        );
    }

    #[test]
    fn fresh_field_checks_every_entry_with_partly_shared_denominators() {
        // The second entry needs a factor of two missing in the first.
        let den = (BigInt::one() << 470usize) - 1u8;
        let values = [
            BigRational::new(1.into(), 3.into()),
            BigRational::new((-1).into(), 6.into()),
            BigRational::zero(),
            BigRational::new(7.into(), den.clone()),
            BigRational::new((-3).into(), den),
            BigRational::zero(),
        ];
        let image = |p: Zp64| {
            values
                .iter()
                .map(|c| p.reduce_rational(c).unwrap())
                .collect::<Vec<_>>()
        };
        let mut primes = large_prime_fields(18);
        let initial = primes.next().unwrap();
        let mut crt = Residues::new(initial, image(initial));
        let mut probe = 0;
        for p in primes.by_ref().take(15) {
            crt.merge(p, image(p)).unwrap();
        }
        let fresh = primes.next().unwrap();
        let mut corrupt = image(fresh);
        corrupt[4] = fresh.add(corrupt[4], 1);
        assert!(
            crt.reconstruct_checked(3, fresh, &corrupt, &mut probe)
                .unwrap()
                .is_none()
        );
        assert_eq!(
            crt.reconstruct_checked(3, fresh, &image(fresh), &mut probe)
                .unwrap()
                .unwrap(),
            values
        );
    }
}
