//! Certified ideal class groups via Minkowski representatives and Smith relations.

mod minkowski;
mod principality;

use num_bigint::{BigInt, BigUint};
use num_rational::BigRational;
use num_traits::{One, Signed, ToPrimitive, Zero};
use symrs_algebra::linear::normal_forms::{
    DenseMatrix, NormalFormLimits, integer_smith_form_with_limits,
};
use symrs_algebra::ntheory::{factor_int, sieve_primes};

use super::units::UnitGroupLimits;
use super::{IntegralIdeal, NumberField};
use crate::{AntError, Result};

pub use minkowski::minkowski_bound;
pub(crate) use principality::Principality;

/// Work bounds for class group and principality computations.
#[derive(Clone, Copy, Debug)]
pub struct ClassGroupLimits {
    max_minkowski_bound: u64,
    max_ideals: usize,
    max_principality_candidates: usize,
    unit_limits: UnitGroupLimits,
    normal_form_limits: NormalFormLimits,
}

impl ClassGroupLimits {
    /// Caps the norm used in prime-ideal enumeration.
    #[must_use]
    pub const fn with_max_minkowski_bound(mut self, limit: u64) -> Self {
        self.max_minkowski_bound = limit;
        self
    }

    /// Caps the number of integral ideals enumerated within the bound.
    #[must_use]
    pub const fn with_max_ideals(mut self, limit: usize) -> Self {
        self.max_ideals = limit;
        self
    }

    /// Caps total norm candidates across all ideal-equivalence tests.
    #[must_use]
    pub const fn with_max_principality_candidates(mut self, limit: usize) -> Self {
        self.max_principality_candidates = limit;
        self
    }

    /// Sets the limits for the fundamental unit used to balance embeddings.
    #[must_use]
    pub const fn with_unit_limits(mut self, limits: UnitGroupLimits) -> Self {
        self.unit_limits = limits;
        self
    }

    /// Sets the limits for Smith reduction of the relation lattice.
    #[must_use]
    pub const fn with_normal_form_limits(mut self, limits: NormalFormLimits) -> Self {
        self.normal_form_limits = limits;
        self
    }
}

impl Default for ClassGroupLimits {
    fn default() -> Self {
        Self {
            max_minkowski_bound: 1_000,
            max_ideals: 1_000,
            max_principality_candidates: 1_000_000,
            unit_limits: UnitGroupLimits::default(),
            normal_form_limits: NormalFormLimits::default(),
        }
    }
}

/// The ordinary ideal class group, represented by its invariant factors.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ClassGroup {
    invariant_factors: Vec<BigInt>,
}

impl ClassGroup {
    /// The nontrivial cyclic factor orders, in divisibility order.
    #[must_use]
    pub fn invariant_factors(&self) -> &[BigInt] {
        &self.invariant_factors
    }

    /// The class number (one for the trivial group).
    #[must_use]
    pub fn class_number(&self) -> BigInt {
        self.invariant_factors.iter().product()
    }
}

/// Computes the certified ordinary class group with default limits.
pub fn class_group(field: &NumberField) -> Result<ClassGroup> {
    class_group_with_limits(field, ClassGroupLimits::default())
}

/// Computes the certified ordinary class group over Q, quadratic fields, and
/// cubic fields of signature `(1, 1)`. It also proves triviality in other
/// signatures when every Minkowski prime generator has a short norm witness.
/// Returns [`AntError::Unsupported`] when that check does not suffice, or
/// [`AntError::ResourceLimit`] without a partial result on budget exhaustion.
pub fn class_group_with_limits(
    field: &NumberField,
    limits: ClassGroupLimits,
) -> Result<ClassGroup> {
    let bound = minkowski_bound(field)?;
    let sieve_limit = bound
        .to_u64()
        .filter(|b| *b <= limits.max_minkowski_bound)
        .ok_or(AntError::ResourceLimit(
            "Minkowski bound exceeds class group limit",
        ))?;
    if sieve_limit < 2 {
        return Ok(ClassGroup::default());
    }
    let generators = prime_ideals_up_to(field, sieve_limit, &bound, limits.max_ideals)?;
    let mut principality = match Principality::new(field, limits) {
        Ok(test) => test,
        Err(AntError::Unsupported(reason)) => {
            let mut remaining = limits.max_principality_candidates;
            for ideal in &generators {
                if !short_principal_witness(ideal, &mut remaining)? {
                    return Err(AntError::Unsupported(reason));
                }
            }
            return Ok(ClassGroup::default());
        }
        Err(error) => return Err(error),
    };
    let representatives = minkowski_representatives(
        field,
        &bound,
        &generators,
        limits.max_ideals,
        &mut principality,
    )?;
    relation_group(
        &representatives,
        &generators,
        &mut principality,
        limits.normal_form_limits,
    )
}

fn short_principal_witness(ideal: &IntegralIdeal, remaining: &mut usize) -> Result<bool> {
    let basis = ideal.hnf_basis();
    let target = BigRational::from_integer(ideal.norm().clone());
    let mut check = |coordinates: &[BigInt]| -> Result<bool> {
        *remaining = remaining
            .checked_sub(1)
            .ok_or(AntError::ResourceLimit("principality norm candidates"))?;
        let candidate = ideal.field().integral_element(coordinates)?;
        Ok(candidate.norm().abs() == target)
    };
    // Each candidate belongs to the ideal by construction. Equal norm then
    // certifies equality with its principal ideal, independent of the signature.
    for (i, row) in basis.iter().enumerate() {
        if check(row)? {
            return Ok(true);
        }
        for other in &basis[..i] {
            for sign in [1, -1] {
                let candidate: Vec<_> = row.iter().zip(other).map(|(a, b)| a + b * sign).collect();
                if check(&candidate)? {
                    return Ok(true);
                }
            }
        }
    }
    Ok(false)
}

/// Decides whether a nonzero integral ideal is principal using bounded exact search.
/// For nontrivial ideals, supports quadratic fields and cubic fields of signature (1, 1).
/// Exhausting the candidate budget returns an error, not a negative answer.
pub fn is_principal(ideal: &IntegralIdeal, limits: ClassGroupLimits) -> Result<bool> {
    if ideal.norm().is_zero() {
        return Err(AntError::InvalidInput(
            "principality test requires a nonzero ideal",
        ));
    }
    let field = ideal.field();
    if field.degree() == 1 || ideal.norm().is_one() {
        return Ok(true);
    }
    Principality::new(field, limits)?.is_principal(ideal)
}

fn prime_ideals_up_to(
    field: &NumberField,
    sieve_limit: u64,
    bound: &BigInt,
    max_ideals: usize,
) -> Result<Vec<IntegralIdeal>> {
    let mut ideals = Vec::new();
    for p in sieve_primes(sieve_limit) {
        for factor in field.prime_decomposition(p)? {
            if factor.ideal().norm() <= bound {
                if ideals.len() == max_ideals {
                    return Err(AntError::ResourceLimit("class group ideals"));
                }
                ideals.push(factor.ideal().clone());
            }
        }
    }
    Ok(ideals)
}

struct Representative {
    ideal: IntegralIdeal,
    complement: IntegralIdeal,
    word: Vec<usize>,
}

fn minkowski_representatives(
    field: &NumberField,
    bound: &BigInt,
    generators: &[IntegralIdeal],
    max_ideals: usize,
    principality: &mut Principality<'_>,
) -> Result<Vec<Representative>> {
    if max_ideals == 0 {
        return Err(AntError::ResourceLimit("class group ideals"));
    }
    let identity = field.unit_ideal();
    let zero = vec![0; generators.len()];
    let mut ideals = vec![(identity.clone(), zero.clone())];
    for (j, generator) in generators.iter().enumerate() {
        let norm_limit = bound / generator.norm();
        for i in 0..ideals.len() {
            if ideals[i].0.norm() > &norm_limit {
                continue;
            }
            let (mut ideal, mut word) = ideals[i].clone();
            while ideal.norm() <= &norm_limit {
                if ideals.len() == max_ideals {
                    return Err(AntError::ResourceLimit("class group ideals"));
                }
                ideal = ideal.mul(generator)?;
                word[j] += 1;
                ideals.push((ideal.clone(), word.clone()));
            }
        }
    }
    let mut representatives = vec![Representative {
        ideal: identity.clone(),
        complement: identity,
        word: zero,
    }];
    for (ideal, word) in ideals.into_iter().skip(1) {
        if find_class(&ideal, &representatives, principality)?.is_none() {
            representatives.push(Representative {
                complement: ideal.complement()?,
                ideal,
                word,
            });
        }
    }
    Ok(representatives)
}

fn find_class(
    ideal: &IntegralIdeal,
    representatives: &[Representative],
    principality: &mut Principality<'_>,
) -> Result<Option<usize>> {
    if let Some(i) = representatives.iter().position(|rep| rep.ideal == *ideal) {
        return Ok(Some(i));
    }
    if principality.is_principal(ideal)? {
        return Ok(Some(0));
    }
    for (i, rep) in representatives.iter().enumerate().skip(1) {
        // B * B.complement() = (N B), so A * B.complement() is principal
        // exactly when A and B have the same ideal class.
        if principality.is_principal(&ideal.mul(&rep.complement)?)? {
            return Ok(Some(i));
        }
    }
    Ok(None)
}

fn relation_group(
    representatives: &[Representative],
    generators: &[IntegralIdeal],
    principality: &mut Principality<'_>,
    limits: NormalFormLimits,
) -> Result<ClassGroup> {
    if representatives.len() == 1 {
        return Ok(ClassGroup::default());
    }
    // A finite abelian group of squarefree order is cyclic. The representative
    // search certifies the order without constructing the large edge matrix.
    if factor_int(&BigUint::from(representatives.len()))
        .values()
        .all(|&exponent| exponent == 1)
    {
        return Ok(ClassGroup {
            invariant_factors: vec![BigInt::from(representatives.len())],
        });
    }
    let cols = generators.len();
    let rows = representatives
        .len()
        .checked_mul(cols)
        .ok_or(AntError::ResourceLimit("class group relation count"))?;
    limits
        .check_shape(rows, rows)
        .map_err(|_| AntError::ResourceLimit("class group Smith matrix size"))?;
    let mut entries = Vec::with_capacity(rows * cols);
    // The class graph has one edge for each representative times each
    // generator. These edge relations reduce every word (also inverses) to
    // its chosen representative, hence generate the full relation lattice.
    for rep in representatives {
        for (j, generator) in generators.iter().enumerate() {
            let product = rep.ideal.mul(generator)?;
            let target = find_class(&product, representatives, principality)?.ok_or(
                AntError::Arithmetic("Minkowski representatives do not cover the product class"),
            )?;
            entries.extend(
                rep.word
                    .iter()
                    .zip(&representatives[target].word)
                    .enumerate()
                    .map(|(i, (&a, &b))| BigInt::from(a) - BigInt::from(b) + BigInt::from(i == j)),
            );
        }
    }
    let matrix = DenseMatrix::new(rows, cols, entries)
        .map_err(|_| AntError::Arithmetic("class group relation matrix shape"))?;
    let (smith, _, _) = integer_smith_form_with_limits(&matrix, limits)
        .map_err(|_| AntError::ResourceLimit("class group Smith reduction"))?;
    let invariant_factors = (0..cols)
        .map(|i| &smith[(i, i)])
        .filter(|entry| !entry.is_one())
        .cloned()
        .collect();
    let group = ClassGroup { invariant_factors };
    debug_assert_eq!(group.class_number(), BigInt::from(representatives.len()));
    Ok(group)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn field(coefficients: &[i64]) -> NumberField {
        NumberField::new(coefficients.iter().copied().map(BigInt::from).collect()).unwrap()
    }

    #[test]
    fn class_numbers_and_invariant_factors() {
        for (f, bound, factors) in [
            (field(&[5, 0, 1]), 2, &[2][..]),
            (field(&[23, 0, 1]), 3, &[3][..]),
            (field(&[14, 0, 1]), 4, &[4][..]),
            (field(&[21, 0, 1]), 5, &[2, 2][..]),
            (field(&[-2, 0, 1]), 1, &[][..]),
            (field(&[-10, 0, 1]), 3, &[2][..]),
            (field(&[-2, 0, 0, 1]), 2, &[][..]),
            (field(&[1, 0, 0, 0, 1]), 2, &[][..]),
            (field(&[1_000_003, 0, 1]), 636, &[105][..]),
        ] {
            assert_eq!(minkowski_bound(&f).unwrap(), BigInt::from(bound));
            let group = class_group(&f).unwrap();
            assert_eq!(
                group.invariant_factors(),
                factors
                    .iter()
                    .copied()
                    .map(BigInt::from)
                    .collect::<Vec<_>>()
            );
            assert_eq!(
                group.class_number(),
                BigInt::from(factors.iter().product::<i64>())
            );
        }
    }

    #[test]
    fn distinguishes_a_nonprincipal_ideal_from_its_principal_square() {
        let field = field(&[5, 0, 1]);
        let primes = field.prime_decomposition(2).unwrap();
        let ideal = primes[0].ideal();
        let limits = ClassGroupLimits::default();
        assert!(!is_principal(ideal, limits).unwrap());
        assert!(is_principal(&ideal.mul(ideal).unwrap(), limits).unwrap());
        assert!(matches!(
            is_principal(ideal, limits.with_max_principality_candidates(0)),
            Err(AntError::ResourceLimit(_))
        ));
    }

    #[test]
    fn exhausted_class_group_limits_do_not_return_partial_results() {
        let f = field(&[14, 0, 1]);
        for limits in [
            ClassGroupLimits::default().with_max_minkowski_bound(3),
            ClassGroupLimits::default().with_max_ideals(1),
            ClassGroupLimits::default().with_max_principality_candidates(0),
            ClassGroupLimits::default()
                .with_normal_form_limits(NormalFormLimits::default().with_max_matrix_entries(1)),
        ] {
            assert!(matches!(
                class_group_with_limits(&f, limits),
                Err(AntError::ResourceLimit(_))
            ));
        }
    }
}
