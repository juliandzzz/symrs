//! Ray class groups, minimal conductors, and arithmetic Artin symbols.

mod limits;
mod modulus;

use num_bigint::{BigInt, BigUint};
use num_integer::Integer;
use num_traits::{One, ToPrimitive, Zero};
use symrs_algebra::linear::normal_forms::{
    DenseMatrix, NormalFormLimits, integer_smith_form_with_limits,
};
use symrs_algebra::ntheory::next_prime;

pub use limits::RayClassLimits;
use modulus::LocalRay;
pub use modulus::RayClassModulus;

use crate::number_field::class_group::{ClassGroupLimits, Principality, class_group_with_limits};
use crate::number_field::{IntegralIdeal, NumberField, PrimeIdealFactor};
use crate::{AntError, Result};

/// A certified ray class group with an arithmetic Artin map.
#[derive(Debug)]
pub struct RayClassGroup {
    modulus: RayClassModulus,
    local: LocalRay,
    representatives: Vec<Representative>,
    invariant_factors: Vec<BigInt>,
    basis: Vec<CoordinateStep>,
    class_group_limits: ClassGroupLimits,
}

impl RayClassGroup {
    /// The input modulus used to specify the ray class field.
    #[must_use]
    pub fn modulus(&self) -> &RayClassModulus {
        &self.modulus
    }

    /// The minimal modulus defining the same ray class field.
    #[must_use]
    pub fn conductor(&self) -> &RayClassModulus {
        self.local.conductor()
    }

    /// Nontrivial cyclic factor orders, in divisibility order.
    #[must_use]
    pub fn invariant_factors(&self) -> &[BigInt] {
        &self.invariant_factors
    }

    /// The order of the ray class group, equal to the ray class field degree.
    #[must_use]
    pub fn order(&self) -> usize {
        self.representatives.len()
    }

    /// The arithmetic Artin symbol of a nonzero integral ideal coprime to
    /// the conductor. Coordinates are additive, modulo the corresponding
    /// [`Self::invariant_factors`].
    pub fn artin(&self, ideal: &IntegralIdeal) -> Result<Vec<BigInt>> {
        if !self.local.in_artin_domain(ideal)? {
            return Err(AntError::InvalidInput(
                "Artin map requires a nonzero ideal in the base field coprime to the conductor",
            ));
        }
        if self.order() == 1 {
            return Ok(Vec::new());
        }
        let mut tester = Principality::new(ideal.field(), self.class_group_limits)?;
        let index = locate(&self.local, &mut tester, ideal, &self.representatives)?.ok_or(
            AntError::Arithmetic("ray presentations must cover the Artin class"),
        )?;
        Ok(self.coordinates(index))
    }

    /// The arithmetic Frobenius of a prime ideal not dividing the conductor.
    /// Its action on the residue field is the norm-power map.
    pub fn frobenius(&self, prime: &PrimeIdealFactor) -> Result<Vec<BigInt>> {
        self.artin(prime.ideal())
    }

    /// The common residue degree above an unramified prime ideal.
    pub fn residue_degree(&self, prime: &PrimeIdealFactor) -> Result<BigInt> {
        Ok(self
            .frobenius(prime)?
            .iter()
            .zip(self.invariant_factors())
            .fold(BigInt::one(), |order, (coordinate, modulus)| {
                order.lcm(&(modulus / modulus.gcd(coordinate)))
            }))
    }

    /// Tests complete splitting of an unramified prime ideal in the ray class field.
    pub fn splits_completely(&self, prime: &PrimeIdealFactor) -> Result<bool> {
        Ok(self.frobenius(prime)?.iter().all(Zero::is_zero))
    }

    fn coordinates(&self, mut class_index: usize) -> Vec<BigInt> {
        let mut coordinates = vec![BigInt::zero(); self.invariant_factors.len()];
        for step in &self.basis {
            let digit = take_digit(&mut class_index, step.radix);
            for (coordinate, entry) in coordinates.iter_mut().zip(&step.smith_row) {
                *coordinate += entry * digit;
            }
        }
        for (coordinate, modulus) in coordinates.iter_mut().zip(&self.invariant_factors) {
            *coordinate = coordinate.mod_floor(modulus);
        }
        coordinates
    }
}

/// Computes the ray class group and the conductor of its full ray class field.
///
/// Uses complete ordinary class and unit computations and exact principality
/// witnesses. Supports Q, quadratic fields, and cubic fields of signature (1, 1)
/// within the configured bounds. A trivial group can also be certified in other
/// signatures when the ordinary class group is trivial and the local conditions
/// are redundant. Exhausted budgets never return a partial group.
pub fn ray_class_group(modulus: &RayClassModulus, limits: RayClassLimits) -> Result<RayClassGroup> {
    let field = modulus.finite_ideal().field();
    let local = LocalRay::compute(modulus, limits)?;
    let ordinary = class_group_with_limits(field, limits.class_group)?;
    let expected = (ordinary.class_number() * local.index())
        .to_usize()
        .filter(|&order| order <= limits.max_classes)
        .ok_or(AntError::ResourceLimit("ray class group order"))?;
    let (representatives, relations) = ray_representatives(field, &local, expected, limits)?;
    let (invariant_factors, basis) = smith_coordinates(&relations, limits.normal_forms)?;
    debug_assert_eq!(
        invariant_factors.iter().product::<BigInt>(),
        BigInt::from(expected)
    );
    Ok(RayClassGroup {
        modulus: modulus.clone(),
        local,
        representatives,
        invariant_factors,
        basis,
        class_group_limits: limits.class_group,
    })
}

fn ray_representatives(
    field: &NumberField,
    local: &LocalRay,
    expected: usize,
    limits: RayClassLimits,
) -> Result<(Vec<Representative>, Vec<Relation>)> {
    let mut representatives = vec![Representative::new(field.unit_ideal())?];
    let mut relations = Vec::new();
    if expected == 1 {
        return Ok((representatives, relations));
    }
    let mut tester = Principality::new(field, limits.class_group)?;
    let mut prime = BigUint::one();
    loop {
        symrs_core::check_cancelled()?;
        prime = next_prime(&prime);
        let p = prime
            .to_u64()
            .filter(|&p| p <= limits.max_generator_prime)
            .ok_or(AntError::ResourceLimit("ray class prime ideal generators"))?;
        // Avoid all rational primes under the finite conductor: the complement
        // of a representative then writes its inverse with a locally invertible
        // rational denominator. Weak approximation implies such ideals still
        // generate the ray group. Stop only at its independently certified order.
        if !local.admits_generator_prime(p) {
            continue;
        }
        for factor in field.prime_decomposition(p)? {
            let generator = factor.ideal();
            if locate(local, &mut tester, generator, &representatives)?.is_some() {
                continue;
            }
            relations.push(extend_subgroup(
                local,
                &mut tester,
                generator,
                &mut representatives,
                expected,
            )?);
            if representatives.len() == expected {
                return Ok((representatives, relations));
            }
        }
    }
}

fn extend_subgroup(
    local: &LocalRay,
    tester: &mut Principality<'_>,
    generator: &IntegralIdeal,
    reps: &mut Vec<Representative>,
    expected: usize,
) -> Result<Relation> {
    let previous = reps.len();
    let mut power = generator.clone();
    for order in 2.. {
        // Each added coset is disjoint from all earlier cosets until the
        // first power in the old subgroup returns the sole new relation.
        for i in 0..previous {
            let ideal = power.mul(&reps[i].ideal)?;
            assert!(reps.len() < expected);
            reps.push(Representative::new(ideal)?);
        }
        power = power.mul(generator)?;
        if let Some(target) = locate(local, tester, &power, &reps[..previous])? {
            return Ok(Relation { order, target });
        }
    }
    unreachable!("positive integers in the finite subgroup orbit")
}

fn locate(
    local: &LocalRay,
    tester: &mut Principality<'_>,
    ideal: &IntegralIdeal,
    reps: &[Representative],
) -> Result<Option<usize>> {
    for (i, rep) in reps.iter().enumerate() {
        if ideal == &rep.ideal {
            return Ok(Some(i));
        }
        let quotient_numerator = ideal.mul(&rep.complement)?;
        if let Some(generator) = tester.generator(&quotient_numerator)?
            && local.principal_is_trivial(&generator, rep.ideal.norm())?
        {
            return Ok(Some(i));
        }
    }
    Ok(None)
}

#[derive(Debug)]
struct Representative {
    ideal: IntegralIdeal,
    complement: IntegralIdeal,
}

impl Representative {
    fn new(ideal: IntegralIdeal) -> Result<Self> {
        let complement = ideal.complement()?;
        Ok(Self { ideal, complement })
    }
}

struct Relation {
    order: usize,
    target: usize,
}

#[derive(Debug)]
struct CoordinateStep {
    radix: usize,
    smith_row: Vec<BigInt>,
}

fn smith_coordinates(
    relations: &[Relation],
    limits: NormalFormLimits,
) -> Result<(Vec<BigInt>, Vec<CoordinateStep>)> {
    let count = relations.len();
    if count == 0 {
        return Ok((Vec::new(), Vec::new()));
    }
    let mut rows = vec![BigInt::zero(); count * count];
    for (i, relation) in relations.iter().enumerate() {
        let row = &mut rows[i * count..(i + 1) * count];
        row[i] = BigInt::from(relation.order);
        let mut target = relation.target;
        for (entry, prior) in row.iter_mut().zip(&relations[..i]) {
            *entry = -BigInt::from(take_digit(&mut target, prior.order));
        }
    }
    let matrix = DenseMatrix::new(count, count, rows).expect("square relation matrix");
    let (smith, _, right) = integer_smith_form_with_limits(&matrix, limits)
        .map_err(|_| AntError::ResourceLimit("ray class Smith reduction"))?;
    let nontrivial: Vec<_> = (0..count).filter(|&i| !smith[(i, i)].is_one()).collect();
    let invariant_factors = nontrivial.iter().map(|&i| smith[(i, i)].clone()).collect();
    let steps = relations
        .iter()
        .enumerate()
        .map(|(r, relation)| CoordinateStep {
            radix: relation.order,
            smith_row: nontrivial.iter().map(|&c| right[(r, c)].clone()).collect(),
        })
        .collect();
    Ok((invariant_factors, steps))
}

fn take_digit(index: &mut usize, radix: usize) -> usize {
    let digit = *index % radix;
    *index /= radix;
    digit
}

#[cfg(test)]
mod tests;
